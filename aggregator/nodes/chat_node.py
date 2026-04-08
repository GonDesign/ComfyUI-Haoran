import json
from typing import Any, Dict

from ..client.aggregator_client import AggregatorClient
from ..client.providers import get_provider
from ..utils.errors import AggregatorAPIError, AggregatorUserError
from ..utils.logging import get_logger, mask_secret
from ..utils.validators import build_messages

_LOG = get_logger(__name__)


class Aggregator_TextChat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config": ("AGG_CONFIG",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "system_prompt": ("STRING", {"default": "", "multiline": True}),
                "history": ("STRING", {"default": "", "multiline": True}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0}),
                "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 200000}),
                "top_p": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0}),
                "stream": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "usage_json")
    FUNCTION = "run"
    CATEGORY = "昊然/Text"

    def run(
        self,
        config: Dict[str, Any],
        prompt: str,
        system_prompt: str = "",
        history: str = "",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 1.0,
        stream: bool = False,
    ):
        try:
            messages = build_messages(system_prompt, history, prompt)
        except AggregatorUserError as exc:
            raise RuntimeError(str(exc)) from exc

        client = AggregatorClient.from_config(config)
        try:
            provider = get_provider(config["provider"], client)
            payload = {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "stream": bool(stream),
            }
            if config.get("extra_fields"):
                payload.update(config["extra_fields"])
            response = provider.chat(config["model"], messages, **payload)
            choice = (response.get("choices") or [{}])[0]
            text = choice.get("message", {}).get("content") or ""
            usage_json = json.dumps(response.get("usage") or {}, ensure_ascii=False)
            return (text, usage_json)
        except AggregatorAPIError as exc:
            masked = str(exc).replace(config.get("ak", ""), mask_secret(config.get("ak", "")))
            _LOG.error("API error: %s", masked)
            raise RuntimeError(masked) from exc
        except Exception as exc:
            _LOG.error("Unexpected error in TextChat: %s", exc)
            raise RuntimeError(f"[Aggregator TextChat] {type(exc).__name__}: {exc}") from exc
        finally:
            client.close()
