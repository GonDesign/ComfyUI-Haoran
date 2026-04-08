from typing import Any, Dict


class Aggregator_SimpleConfig:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "模型名称": ("STRING", {"default": "image-out-painting"}),
                "域名地址": ("STRING", {"default": "https://aimodel-cn.alibaba-inc.com"}),
                "AK": ("STRING", {"default": "", "multiline": False}),
            }
        }

    RETURN_TYPES = ("AGG_CONFIG",)
    RETURN_NAMES = ("config",)
    FUNCTION = "build"
    CATEGORY = "昊然/配置"

    def build(self, 模型名称: str, 域名地址: str, AK: str):
        config: Dict[str, Any] = {
            "base_url": 域名地址,
            "model": 模型名称,
            "ak": AK,
        }
        return (config,)
