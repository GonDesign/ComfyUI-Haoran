from typing import Any, Dict, List, Optional

from ..aggregator_client import AggregatorClient


class OpenAICompatProvider:
    def __init__(self, client: AggregatorClient) -> None:
        self.client = client

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        stream: bool = False,
        extra_body: Optional[Dict[str, Any]] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "stream": bool(stream),
        }
        payload.update(params)
        if extra_body:
            payload["extra_body"] = extra_body
        return self.client.chat_completions(payload, stream=stream)

    def image_generate(self, model: str, **params: Any) -> Dict[str, Any]:
        payload = {"model": model}
        payload.update(params)
        return self.client.images_generate(payload)

    def video_generate(self, model: str, **params: Any) -> Dict[str, Any]:
        payload = {"model": model}
        payload.update(params)
        return self.client.videos_create(payload)
