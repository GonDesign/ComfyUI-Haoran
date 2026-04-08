"""节点：Haoran JSON 取值 — 从 JSON 字符串中按 key 路径提取 value。"""
from __future__ import annotations

import json
import re


def _get_by_path(obj, key_path: str):
    """
    按 key_path 取值。规则：
    - 简单：frame_color
    - 数组：[0].prompt、[3]
    - 嵌套：colors.primary
    路径按 '.' 分割，段为 [n] 时按索引取，否则按 key 取。
    """
    path = (key_path or "").strip()
    if not path:
        return None
    parts = [p.strip() for p in re.split(r"\.", path) if p.strip()]
    current = obj
    for p in parts:
        if current is None:
            return None
        m = re.match(r"^\[(\d+)\]$", p)
        if m:
            idx = int(m.group(1))
            if isinstance(current, list) and 0 <= idx < len(current):
                current = current[idx]
            else:
                return None
        else:
            if isinstance(current, dict) and p in current:
                current = current[p]
            else:
                return None
    return current


class HaoranJsonValue:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "json_text": ("STRING", {"default": "{}", "multiline": True}),
                "key_path": ("STRING", {"default": "", "placeholder": "例如 [0].prompt 或 colors.primary"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("value",)
    FUNCTION = "extract"
    CATEGORY = "昊然"

    def extract(self, json_text: str, key_path: str):
        if not (key_path or "").strip():
            print("[Haoran JSON取值] 警告: key_path 为空")
            return ("",)

        try:
            obj = json.loads(json_text or "{}")
        except json.JSONDecodeError as e:
            print("[Haoran JSON取值] JSON 格式错误:", e)
            return ("",)

        try:
            val = _get_by_path(obj, key_path)
        except (KeyError, IndexError, TypeError) as e:
            print("[Haoran JSON取值] 路径不存在或取值异常:", key_path, e)
            return ("",)

        if val is None:
            print("[Haoran JSON取值] 警告: key_path 不存在 —", key_path)
            return ("",)

        if isinstance(val, (dict, list)):
            out = json.dumps(val, ensure_ascii=False)
        else:
            out = str(val)
        return (out,)
