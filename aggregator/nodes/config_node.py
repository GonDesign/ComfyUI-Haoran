from typing import Any, Dict


class Aggregator_APIConfig:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "provider": (["gpt", "gemini", "grok"],),
                "model": ("STRING", {"default": ""}),
                "ak": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "base_url": ("STRING", {"default": "https://aimodel.youku.com"}),
                "timeout_s": ("INT", {"default": 60, "min": 1, "max": 600}),
                "max_retries": ("INT", {"default": 2, "min": 0, "max": 10}),
                "tenant_id": ("STRING", {"default": ""}),
                "org_id": ("STRING", {"default": ""}),
                "project_id": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("AGG_CONFIG",)
    RETURN_NAMES = ("config",)
    FUNCTION = "build"
    CATEGORY = "昊然/Config"

    def build(
        self,
        provider: str,
        model: str,
        ak: str,
        base_url: str = "https://aimodel.youku.com",
        timeout_s: int = 60,
        max_retries: int = 2,
        tenant_id: str = "",
        org_id: str = "",
        project_id: str = "",
    ):
        extra_fields: Dict[str, Any] = {}
        if tenant_id:
            extra_fields["tenant_id"] = tenant_id
        if org_id:
            extra_fields["org_id"] = org_id
        if project_id:
            extra_fields["project_id"] = project_id

        config = {
            "base_url": base_url,
            "provider": provider,
            "model": model,
            "ak": ak,
            "timeout_s": timeout_s,
            "max_retries": max_retries,
            "extra_fields": extra_fields,
        }
        return (config,)
