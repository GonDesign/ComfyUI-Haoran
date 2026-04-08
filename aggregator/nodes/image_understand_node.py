import json
from typing import Any, Dict

from PIL import Image

from ..client.aggregator_client import AggregatorClient
from ..client.providers import get_provider
from ..utils.errors import AggregatorAPIError
from ..utils.image_io import encode_image_base64, tensor_to_pil
from ..utils.logging import get_logger, mask_secret

_LOG = get_logger(__name__)


class Aggregator_ImageUnderstand:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config": ("AGG_CONFIG",),
                "image": ("IMAGE",),
                "question": ("STRING", {"default": "Describe this image", "multiline": True}),
            },
            "optional": {
                "detail_level": ("STRING", {"default": "auto"}),
                "max_side": ("INT", {"default": 2048, "min": 256, "max": 4096}),
                "max_tokens": ("INT", {"default": 512, "min": 1, "max": 8000}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "meta_json")
    FUNCTION = "run"
    CATEGORY = "昊然/Vision"

    def run(
        self,
        config: Dict[str, Any],
        image,
        question: str,
        detail_level: str = "auto",
        max_side: int = 2048,
        max_tokens: int = 512,
    ):
        client = AggregatorClient.from_config(config)
        try:
            provider = get_provider(config["provider"], client)
            pil = tensor_to_pil(image)
            pil = self._limit_size(pil, max_side)
            b64 = encode_image_base64(pil, fmt="PNG")
            content = [
                {"type": "text", "text": question},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64}",
                        "detail": detail_level,
                    },
                },
            ]
            messages = [{"role": "user", "content": content}]
            payload: Dict[str, Any] = {
                "max_tokens": max_tokens,
            }
            if config.get("extra_fields"):
                payload.update(config["extra_fields"])
            response = provider.chat(config["model"], messages, **payload)
            choice = (response.get("choices") or [{}])[0]
            text = choice.get("message", {}).get("content", "")
            meta_json = json.dumps(response.get("usage") or {})
            return (text, meta_json)
        except AggregatorAPIError as exc:
            masked = str(exc).replace(config.get("ak", ""), mask_secret(config.get("ak", "")))
            _LOG.error(masked)
            raise RuntimeError(masked) from exc
        finally:
            client.close()

    def _limit_size(self, image: Image.Image, max_side: int) -> Image.Image:
        width, height = image.size
        if max(width, height) <= max_side:
            return image
        scale = max_side / float(max(width, height))
        new_size = (int(width * scale), int(height * scale))
        return image.resize(new_size, Image.LANCZOS)
