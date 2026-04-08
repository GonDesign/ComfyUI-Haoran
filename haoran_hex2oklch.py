"""节点：Haoran Hex → OKLCH — 将 Hex 字符串转为 OKLCH 坐标（L/C/H）及透传 hex。"""
from __future__ import annotations

import math
from typing import List, Tuple, Union

from coloraide import Color

# 解析/转换失败时的黑色兜底
_FALLBACK_L, _FALLBACK_C, _FALLBACK_H = 0.0, 0.0, 0.0
_FALLBACK_HEX = "#000000"


def _normalize_hex(raw: str) -> str:
    """去 #、去空格、转小写、截取前 6 位；空则返回 000000。"""
    s = (raw or "").strip().lstrip("#").replace(" ", "").lower()[:6]
    if len(s) < 6:
        s = (s + "0" * 6)[:6]
    return s or "000000"


def _hex_to_oklch_one(hex_color: str) -> Tuple[float, float, float, str]:
    """单条 Hex → (L, C, H, hex_original)。失败回退黑色并打日志。"""
    hex_clean = _normalize_hex(hex_color)
    hex_original = "#" + hex_clean

    if len((hex_color or "").strip().lstrip("#")) > 6:
        print("[Haoran Hex2OKLCH] Info: 8 位 Hex 已截取前 6 位，忽略 Alpha")

    try:
        color = Color("#" + hex_clean)
    except Exception:
        try:
            color = Color((hex_color or "").strip())
        except Exception:
            print("[Haoran Hex2OKLCH] 无法解析颜色，已回退黑色:", repr(hex_color)[:50])
            return (_FALLBACK_L, _FALLBACK_C, _FALLBACK_H, _FALLBACK_HEX)

    try:
        oklch = color.convert("oklch")
    except Exception:
        print("[Haoran Hex2OKLCH] 转换 OKLCH 失败，已回退黑色:", repr(hex_color)[:50])
        return (_FALLBACK_L, _FALLBACK_C, _FALLBACK_H, _FALLBACK_HEX)

    try:
        L = float(oklch["lightness"])
        C = float(oklch["chroma"])
        H = float(oklch["hue"])
    except (KeyError, TypeError):
        L, C, H = _FALLBACK_L, _FALLBACK_C, _FALLBACK_H
    if math.isnan(H) or math.isinf(H):
        H = 0.0

    return (L, C, H, hex_original)


class HaoranHex2OKLCH:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "hex_color": ("STRING", {"default": "#D4842A"}),
            },
        }

    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("L", "C", "H", "hex_original")
    OUTPUT_IS_LIST = (True, True, True, True)
    FUNCTION = "convert"
    CATEGORY = "昊然"

    def convert(self, hex_color: Union[str, List[str]]):
        raw_list: List[str] = [hex_color] if isinstance(hex_color, str) else list(hex_color)
        if not raw_list:
            raw_list = [""]

        L_list: List[float] = []
        C_list: List[float] = []
        H_list: List[float] = []
        hex_list: List[str] = []

        for h in raw_list:
            L, C, H, hex_out = _hex_to_oklch_one(h)
            L_list.append(L)
            C_list.append(C)
            H_list.append(H)
            hex_list.append(hex_out)

        return (L_list, C_list, H_list, hex_list)
