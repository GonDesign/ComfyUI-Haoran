import json
import time
from typing import Any, Dict

from ..client.aggregator_client import AggregatorClient
from ..client.providers import get_provider
from ..utils.errors import AggregatorAPIError
from ..utils.image_io import encode_image_base64, tensor_to_pil
from ..utils.logging import get_logger, mask_secret
from ..utils.video_io import extract_video_url, save_video_from_url

_LOG = get_logger(__name__)


class Aggregator_VideoGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config": ("AGG_CONFIG",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "image": ("IMAGE",),
                "duration_s": ("INT", {"default": 10, "min": 1, "max": 60}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 60}),
                "resolution": ("STRING", {"default": "480P"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2147483647}),
                "poll_interval_s": ("INT", {"default": 5, "min": 1, "max": 60}),
                "max_poll_time_s": ("INT", {"default": 300, "min": 30, "max": 3600}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "meta_json")
    FUNCTION = "run"
    CATEGORY = "昊然/Video"

    def run(
        self,
        config: Dict[str, Any],
        prompt: str,
        image=None,
        duration_s: int = 10,
        fps: int = 24,
        resolution: str = "480P",
        seed: int = 0,
        poll_interval_s: int = 5,
        max_poll_time_s: int = 300,
    ):
        client = AggregatorClient.from_config(config)
        try:
            provider = get_provider(config["provider"], client)
            payload: Dict[str, Any] = {
                "prompt": prompt,
                "duration": duration_s,
                "fps": fps,
                "resolution": resolution,
            }
            if seed:
                payload["seed"] = seed
            if image is not None:
                pil = tensor_to_pil(image)
                b64 = encode_image_base64(pil, fmt="PNG")
                payload["input_reference"] = f"data:image/png;base64,{b64}"
            if config.get("extra_fields"):
                payload.update(config["extra_fields"])

            response = provider.video_generate(config["model"], **payload)
            task_id = response.get("id") or response.get("task_id")
            if not task_id:
                output = response.get("output") or {}
                task_id = output.get("task_id")
            if not task_id:
                raise RuntimeError("Video task id not found in response")

            status = response
            deadline = time.time() + max_poll_time_s
            while time.time() < deadline:
                status_str = str(status.get("status") or "").lower()
                if status_str in ("completed", "succeeded", "success"):
                    break
                time.sleep(poll_interval_s)
                status = client.videos_get(task_id)

            status_str = str(status.get("status") or "").lower()
            if status_str not in ("completed", "succeeded", "success"):
                raise RuntimeError(f"Video task not completed: {status_str}")

            url = extract_video_url(status)
            if not url:
                raise RuntimeError("Video URL not found in response")
            path = save_video_from_url(url)
            meta_json = json.dumps({"task_id": task_id, "video_url": url})
            return (path, meta_json)
        except AggregatorAPIError as exc:
            masked = str(exc).replace(config.get("ak", ""), mask_secret(config.get("ak", "")))
            _LOG.error(masked)
            raise RuntimeError(masked) from exc
        finally:
            client.close()
