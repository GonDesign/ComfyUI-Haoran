import json
from typing import Any, Dict, List

import torch

from ..client.aggregator_client import AggregatorClient
from ..client.providers import get_provider
from ..utils.errors import AggregatorAPIError
from ..utils.image_io import extract_images_from_response, pil_to_tensor
from ..utils.logging import get_logger, mask_secret

_LOG = get_logger(__name__)


class Aggregator_ImageGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config": ("AGG_CONFIG",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "size": ("STRING", {"default": "1024*1024"}),
                "n": ("INT", {"default": 1, "min": 1, "max": 8}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2147483647}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 200}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 30.0}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "meta_json")
    FUNCTION = "run"
    CATEGORY = "昊然/Image"

    def run(
        self,
        config: Dict[str, Any],
        prompt: str,
        negative_prompt: str = "",
        size: str = "1024*1024",
        n: int = 1,
        seed: int = 0,
        steps: int = 0,
        cfg: float = 0.0,
    ):
        client = AggregatorClient.from_config(config)
        try:
            provider = get_provider(config["provider"], client)
            payload: Dict[str, Any] = {
                "prompt": prompt,
                "size": size,
                "n": n,
            }
            if negative_prompt:
                payload["negative_prompt"] = negative_prompt
            if seed:
                payload["seed"] = seed
            if steps:
                payload["steps"] = steps
            if cfg:
                payload["cfg"] = cfg
            if config.get("extra_fields"):
                payload.update(config["extra_fields"])

            response = provider.image_generate(config["model"], **payload)
            images, meta = extract_images_from_response(response)
            if not images and self._should_try_chat(config["provider"], config["model"]):
                response = self._chat_image_generate(provider, config["model"], prompt)
                images, meta = extract_images_from_response(response)
            if not images:
                raise RuntimeError("No images returned from API")

            batch = [pil_to_tensor(img) for img in images]
            image_tensor = batch[0] if len(batch) == 1 else torch.cat(batch, dim=0)
            meta_json = json.dumps(meta or {})
            return (image_tensor, meta_json)
        except AggregatorAPIError as exc:
            masked = str(exc).replace(config.get("ak", ""), mask_secret(config.get("ak", "")))
            _LOG.error(masked)
            raise RuntimeError(masked) from exc
        finally:
            client.close()

    def _should_try_chat(self, provider: str, model: str) -> bool:
        if (provider or "").lower() != "gemini":
            return False
        lowered = (model or "").lower()
        return "image" in lowered

    def _chat_image_generate(self, provider, model: str, prompt: str) -> Dict[str, Any]:
        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": prompt},
        ]
        chat_payload = {"modalities": ["TEXT", "IMAGE"]}
        return provider.chat(model, messages, **chat_payload)
