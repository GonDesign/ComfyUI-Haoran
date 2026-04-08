import io
import json
from typing import Any, Dict, List

import torch

from ..client.aggregator_client import AggregatorClient
from ..utils.errors import AggregatorAPIError
from ..utils.image_io import encode_image_base64, extract_images_from_response, pil_to_tensor, tensor_to_pil
from ..utils.logging import get_logger, mask_secret

_LOG = get_logger(__name__)


class Aggregator_ImageEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config": ("AGG_CONFIG",),
                "image": ("IMAGE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "n": ("INT", {"default": 1, "min": 1, "max": 8}),
                "prompt_extend": ("BOOLEAN", {"default": True}),
                "watermark": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "meta_json")
    FUNCTION = "run"
    CATEGORY = "昊然/Image"

    def run(
        self,
        config: Dict[str, Any],
        image,
        prompt: str,
        n: int = 1,
        prompt_extend: bool = True,
        watermark: bool = False,
    ):
        client = AggregatorClient.from_config(config)
        try:
            pil = tensor_to_pil(image)
            if self._use_chat_edit(config.get("provider", ""), config.get("model", "")):
                response = self._chat_image_edit(client, config["model"], pil, prompt)
            else:
                buffer = io.BytesIO()
                pil.save(buffer, format="PNG")
                image_bytes = buffer.getvalue()

                data: Dict[str, Any] = {
                    "model": config["model"],
                    "prompt": prompt,
                    "n": n,
                    "prompt_extend": prompt_extend,
                    "watermark": watermark,
                }
                if config.get("extra_fields"):
                    data.update(config["extra_fields"])
                files = {
                    "image": ("image.png", image_bytes, "image/png"),
                }

                response = client.request_multipart("/v1/images/edits", data, files)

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

    def _use_chat_edit(self, provider: str, model: str) -> bool:
        if (provider or "").lower() != "gemini":
            return False
        return "gemini" in (model or "").lower()

    def _chat_image_edit(
        self,
        client: AggregatorClient,
        model: str,
        image,
        prompt: str,
    ) -> Dict[str, Any]:
        b64 = encode_image_base64(image, fmt="PNG")
        messages: List[Dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]
        payload = {
            "model": model,
            "messages": messages,
            "modalities": ["TEXT", "IMAGE"],
        }
        return client.chat_completions(payload, stream=False)
