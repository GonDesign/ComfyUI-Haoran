import base64
import io
import json
import time
from typing import Any, Dict, Optional

import httpx
from PIL import Image

from ..utils.errors import AggregatorAPIError
from ..utils.image_io import extract_images_from_response, pil_to_tensor, tensor_to_pil
from ..utils.logging import get_logger, mask_secret

_LOG = get_logger(__name__)


class Aggregator_AliyunOutpainting:
    """
    阿里云扩图（image-out-painting）— 通过 YoukuAiModel 统一接口调用
    """

    CATEGORY = "昊然/阿里云"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "meta_json")

    RATIO_OPTIONS = ["1:1", "3:4", "4:3", "9:16", "16:9"]
    MODE_OPTIONS = ["像素扩图", "比例扩图", "宽高比扩图"]

    MODEL_NAME = "image-out-painting"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "配置": ("AGG_CONFIG",),
                "图像": ("IMAGE",),
                "扩图模式": (cls.MODE_OPTIONS, {"default": "像素扩图"}),
                "上方像素": ("INT", {"default": 0, "min": 0, "max": 2048}),
                "下方像素": ("INT", {"default": 0, "min": 0, "max": 2048}),
                "左侧像素": ("INT", {"default": 0, "min": 0, "max": 2048}),
                "右侧像素": ("INT", {"default": 0, "min": 0, "max": 2048}),
                "水平比例": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 3.0, "step": 0.1}),
                "垂直比例": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 3.0, "step": 0.1}),
                "目标宽高比": (cls.RATIO_OPTIONS, {"default": "16:9"}),
                "旋转角度": ("INT", {"default": 0, "min": 0, "max": 359}),
                "超时秒数": ("INT", {"default": 180, "min": 30, "max": 600}),
                "轮询间隔秒": ("INT", {"default": 3, "min": 1, "max": 30}),
                "最大轮询秒": ("INT", {"default": 180, "min": 30, "max": 600}),
            },
            "optional": {
                "最大边长": ("INT", {"default": 768, "min": 256, "max": 2048}),
                "JPEG质量": ("INT", {"default": 70, "min": 10, "max": 95}),
                "关闭水印": ("BOOLEAN", {"default": True}),
            },
        }

    def run(
        self,
        配置: Dict[str, Any],
        图像,
        扩图模式: str,
        上方像素: int,
        下方像素: int,
        左侧像素: int,
        右侧像素: int,
        水平比例: float,
        垂直比例: float,
        目标宽高比: str,
        旋转角度: int,
        超时秒数: int,
        轮询间隔秒: int,
        最大轮询秒: int,
        最大边长: int = 768,
        JPEG质量: int = 70,
        关闭水印: bool = True,
    ):
        ak = 配置.get("ak", "")
        if not ak:
            raise RuntimeError("配置中缺少AK")

        base_url = (配置.get("base_url") or "").rstrip("/")
        if not base_url:
            raise RuntimeError("配置中缺少 base_url")
        max_retries = int(配置.get("max_retries", 2) or 0)
        poll_base_url = (配置.get("task_base_url") or 配置.get("poll_base_url") or "").rstrip("/")
        if not poll_base_url:
            if "aimodel-cn.alibaba-inc.com" in base_url:
                poll_base_url = "https://aimodel-cn.youku.com"
            else:
                poll_base_url = base_url

        headers = {
            "Authorization": f"Bearer {ak}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }

        pil = tensor_to_pil(图像)
        pil = self._limit_size(pil, 最大边长)
        image_b64 = self._encode_jpeg_base64(pil, JPEG质量)
        image_url = f"data:image/jpeg;base64,{image_b64}"

        parameters: Dict[str, Any] = {}
        if 旋转角度 and 旋转角度 > 0:
            parameters["angle"] = 旋转角度
        parameters["add_watermark"] = not 关闭水印

        if 扩图模式 == "宽高比扩图":
            parameters["output_ratio"] = 目标宽高比
        elif 扩图模式 == "比例扩图":
            if 水平比例 > 1.0:
                parameters["x_scale"] = 水平比例
            if 垂直比例 > 1.0:
                parameters["y_scale"] = 垂直比例
            if 水平比例 <= 1.0 and 垂直比例 <= 1.0:
                raise RuntimeError("比例扩图模式需要至少一个比例 > 1.0")
        else:
            if 上方像素 > 0:
                parameters["top_offset"] = 上方像素
            if 下方像素 > 0:
                parameters["bottom_offset"] = 下方像素
            if 左侧像素 > 0:
                parameters["left_offset"] = 左侧像素
            if 右侧像素 > 0:
                parameters["right_offset"] = 右侧像素
            if not any([上方像素, 下方像素, 左侧像素, 右侧像素]):
                raise RuntimeError("像素扩图模式需要至少一个像素>0")

        payload = {
            "model": self.MODEL_NAME,
            "input": {"image_url": image_url},
            "parameters": parameters,
        }

        try:
            with httpx.Client(timeout=httpx.Timeout(超时秒数)) as client:
                def is_transient_status(status_code: int) -> bool:
                    return status_code in (408, 409, 429, 500, 502, 503, 504)

                def request_with_retry(method: str, url: str, **kwargs) -> httpx.Response:
                    last_exc: Optional[Exception] = None
                    for attempt in range(max_retries + 1):
                        try:
                            resp = client.request(method, url, **kwargs)
                        except httpx.RequestError as exc:
                            last_exc = exc
                            if attempt < max_retries:
                                time.sleep(min(2 + attempt * 2, 10))
                                continue
                            raise
                        if is_transient_status(resp.status_code) and attempt < max_retries:
                            time.sleep(min(2 + attempt * 2, 10))
                            continue
                        return resp
                    if last_exc:
                        raise last_exc
                    raise RuntimeError("请求失败")

                submit_url = f"{base_url}/v1/images/generations"
                submit_resp = request_with_retry("POST", submit_url, headers=headers, json=payload)
                if submit_resp.status_code >= 400:
                    raise self._to_api_error(submit_resp)
                submit_data = submit_resp.json()

                images, meta = extract_images_from_response(submit_data)
                if images:
                    return (pil_to_tensor(images[0]), json.dumps(meta or {}, ensure_ascii=False))

                output = (submit_data.get("extra") or {}).get("output") or submit_data.get("output") or {}
                task_id = output.get("task_id")
                task_status = (output.get("task_status") or "").upper()
                if not task_id:
                    raise RuntimeError("API 未返回图片，且没有 task_id")

                deadline = time.time() + 最大轮询秒
                last_status = task_status
                while time.time() < deadline:
                    # 优先尝试：/v1/alitasks/{task_id}（同事成功样例）
                    query_url = f"{poll_base_url}/v1/alitasks/{task_id}"
                    resp = request_with_retry("GET", query_url, headers={"Authorization": f"Bearer {ak}"})
                    if resp.status_code == 404:
                        # 兼容性尝试1：/v1/images/generations/{task_id}
                        query_url = f"{base_url}/v1/images/generations/{task_id}"
                        resp = request_with_retry("GET", query_url, headers={"Authorization": f"Bearer {ak}"})
                    if resp.status_code == 404:
                        # 兼容性尝试2：/v1/images/generations?task_id=...
                        query_url = f"{base_url}/v1/images/generations"
                        resp = request_with_retry(
                            "GET",
                            query_url,
                            headers={"Authorization": f"Bearer {ak}"},
                            params={"task_id": task_id},
                        )
                    if resp.status_code == 404:
                        # 兼容性尝试3：POST /v1/images/generations {task_id}
                        query_url = f"{base_url}/v1/images/generations"
                        resp = request_with_retry(
                            "POST",
                            query_url,
                            headers={"Authorization": f"Bearer {ak}", "Content-Type": "application/json"},
                            json={"task_id": task_id},
                        )
                    if is_transient_status(resp.status_code):
                        time.sleep(轮询间隔秒)
                        continue
                    if resp.status_code == 404:
                        time.sleep(轮询间隔秒)
                        continue
                    if resp.status_code >= 400:
                        raise self._to_api_error(resp)
                    data = resp.json()
                    images, meta = extract_images_from_response(data)
                    if images:
                        return (pil_to_tensor(images[0]), json.dumps(meta or {}, ensure_ascii=False))
                    output = (data.get("extra") or {}).get("output") or data.get("output") or {}
                    last_status = (output.get("task_status") or last_status)
                    if str(last_status).upper() in ("FAILED", "CANCELED"):
                        raise RuntimeError(f"任务失败: {last_status}")
                    time.sleep(轮询间隔秒)

                raise RuntimeError(f"任务超时，最后状态: {last_status}")
        except AggregatorAPIError as exc:
            masked = str(exc).replace(ak, mask_secret(ak))
            _LOG.error(masked)
            raise RuntimeError(masked) from exc

    def _limit_size(self, image: Image.Image, max_side: int) -> Image.Image:
        width, height = image.size
        if max(width, height) <= max_side:
            return image
        scale = max_side / float(max(width, height))
        new_size = (int(width * scale), int(height * scale))
        return image.resize(new_size, Image.LANCZOS)

    def _encode_jpeg_base64(self, image: Image.Image, quality: int) -> str:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _to_api_error(self, response: httpx.Response) -> AggregatorAPIError:
        try:
            payload = response.json()
        except Exception:
            payload = {}
        code = payload.get("code") or payload.get("message") or "api_error"
        message = payload.get("message") or response.text
        request_id = payload.get("request_id")
        return AggregatorAPIError(response.status_code, str(code), str(message), request_id=request_id)
