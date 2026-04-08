import json
import time
from typing import Any, Dict, Optional, Tuple

import httpx

from ..utils.errors import AggregatorAPIError
from ..utils.logging import get_logger, mask_secret

_LOG = get_logger(__name__)


class AggregatorClient:
    def __init__(
        self,
        base_url: str,
        ak: str,
        timeout_s: int = 60,
        max_retries: int = 2,
        extra_fields: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.ak = ak
        self.timeout_s = max(1, int(timeout_s))
        self.max_retries = max(0, int(max_retries))
        self.extra_fields = extra_fields or {}
        self._client = httpx.Client(timeout=httpx.Timeout(self.timeout_s))

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "AggregatorClient":
        return cls(
            base_url=config["base_url"],
            ak=config["ak"],
            timeout_s=config.get("timeout_s", 60),
            max_retries=config.get("max_retries", 2),
            extra_fields=config.get("extra_fields", {}),
        )

    def close(self) -> None:
        self._client.close()

    def _auth_headers(self, extra_headers: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.ak}",
        }
        if extra_headers:
            headers.update(extra_headers)
        return headers

    def request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = self._auth_headers(extra_headers)
        if stream:
            return self._stream_json(method, url, headers, payload or {})
        return self._request_json_with_retry(method, url, headers, payload or {})

    def request_multipart(
        self,
        path: str,
        data: Dict[str, Any],
        files: Dict[str, Tuple[str, bytes, str]],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = self._auth_headers(extra_headers)
        return self._request_multipart_with_retry(url, headers, data, files)

    def chat_completions(
        self,
        payload: Dict[str, Any],
        stream: bool = False,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.request_json(
            "POST",
            "/v1/chat/completions",
            payload=payload,
            extra_headers=extra_headers,
            stream=stream,
        )

    def images_generate(
        self,
        payload: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.request_json(
            "POST",
            "/v1/images/generations",
            payload=payload,
            extra_headers=extra_headers,
        )

    def videos_create(
        self,
        payload: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        headers = {"X-DashScope-Async": "enable"}
        if extra_headers:
            headers.update(extra_headers)
        return self.request_json("POST", "/v1/videos", payload=payload, extra_headers=headers)

    def videos_get(
        self,
        task_id: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.request_json("GET", f"/v1/videos/{task_id}", extra_headers=extra_headers)

    def _request_json_with_retry(
        self,
        method: str,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if method.upper() == "GET":
                    response = self._client.request(method, url, headers=headers, params=payload)
                else:
                    response = self._client.request(method, url, headers=headers, json=payload)
                if response.status_code >= 400:
                    raise self._to_api_error(response)
                return response.json()
            except AggregatorAPIError as exc:
                last_exc = exc
                if not self._should_retry(exc, attempt):
                    raise
                self._sleep_backoff(attempt)
            except httpx.HTTPError as exc:
                last_exc = exc
                _LOG.warning("Network error (attempt %d/%d): %s", attempt + 1, self.max_retries + 1, exc)
                if attempt >= self.max_retries:
                    raise AggregatorAPIError(
                        408, "network_error",
                        f"{type(exc).__name__}: {exc}",
                        request_id=None,
                    ) from exc
                self._sleep_backoff(attempt)

        raise AggregatorAPIError(500, "retry_exhausted", f"Request retries exhausted: {last_exc}", request_id=None)

    def _request_multipart_with_retry(
        self,
        url: str,
        headers: Dict[str, str],
        data: Dict[str, Any],
        files: Dict[str, Tuple[str, bytes, str]],
    ) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(url, headers=headers, data=data, files=files)
                if response.status_code >= 400:
                    raise self._to_api_error(response)
                return response.json()
            except AggregatorAPIError as exc:
                last_exc = exc
                if not self._should_retry(exc, attempt):
                    raise
                self._sleep_backoff(attempt)
            except httpx.HTTPError as exc:
                last_exc = exc
                _LOG.warning("Network error (attempt %d/%d): %s", attempt + 1, self.max_retries + 1, exc)
                if attempt >= self.max_retries:
                    raise AggregatorAPIError(
                        408, "network_error",
                        f"{type(exc).__name__}: {exc}",
                        request_id=None,
                    ) from exc
                self._sleep_backoff(attempt)

        raise AggregatorAPIError(500, "retry_exhausted", f"Request retries exhausted: {last_exc}", request_id=None)

    def _stream_json(
        self,
        method: str,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        text_parts = []
        usage = None
        request_id = None
        try:
            with self._client.stream(method, url, headers=headers, json=payload) as response:
                if response.status_code >= 400:
                    response.read()
                    raise self._to_api_error(response)
                for line in response.iter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        data = line[5:].strip()
                    else:
                        data = line.strip()
                    if data == "[DONE]":
                        break
                    try:
                        payload_json = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    request_id = payload_json.get("id", request_id)
                    choices = payload_json.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        chunk = delta.get("content")
                        if chunk:
                            text_parts.append(chunk)
                    if payload_json.get("usage"):
                        usage = payload_json["usage"]
        except httpx.HTTPError as exc:
            _LOG.error("Stream error: %s", exc)
            raise AggregatorAPIError(
                408, "stream_error",
                f"{type(exc).__name__}: {exc}",
                request_id=request_id,
            ) from exc
        return {
            "choices": [{"message": {"content": "".join(text_parts)}}],
            "usage": usage,
            "id": request_id,
        }

    def _to_api_error(self, response: httpx.Response) -> AggregatorAPIError:
        request_id = response.headers.get("x-request-id")
        try:
            payload = response.json()
        except Exception:
            payload = {}
        error = payload.get("error") or payload.get("message") or payload
        if isinstance(error, dict):
            message = error.get("message") or error.get("msg") or str(error)
            code = error.get("code") or error.get("type") or "api_error"
        else:
            message = str(error)
            code = "api_error"
        _LOG.error("API error %s %s", response.status_code, self._mask_message(message))
        return AggregatorAPIError(response.status_code, code, message, request_id=request_id)

    def _mask_message(self, message: str) -> str:
        if not self.ak:
            return message
        return message.replace(self.ak, mask_secret(self.ak))

    def _should_retry(self, exc: AggregatorAPIError, attempt: int) -> bool:
        if attempt >= self.max_retries:
            return False
        return exc.http_status in (429, 500, 502, 503, 504)

    def _sleep_backoff(self, attempt: int) -> None:
        delay = min(8, 0.5 * (2 ** attempt))
        time.sleep(delay)
