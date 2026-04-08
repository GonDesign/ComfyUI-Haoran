"""节点：Haoran OKLCH 调整 — 接收 L/C/H，按策略调整并做色域映射，输出 hex 与最终 L/C/H。"""
from __future__ import annotations

from typing import List, Union

from coloraide import Color

L_MODE_OVERWRITE = "绝对值覆盖"
L_MODE_OFFSET = "偏移量"
C_MODE_MUL = "乘法比例"
C_MODE_OFFSET = "偏移量"
C_MODE_OVERWRITE = "绝对值覆盖"
H_MODE_KEEP = "保持不变"
H_MODE_OFFSET = "偏移量"
H_MODE_OVERWRITE = "绝对值覆盖"
GAMUT_COMPRESS = "Compress"
GAMUT_CLIP = "Clip"


def _to_list(x: Union[float, List[float]]) -> List[float]:
    if isinstance(x, list):
        return list(x)
    return [float(x)]


def _apply_l(L_in: float, L_mode: str, L_value: float) -> float:
    if L_mode == L_MODE_OVERWRITE:
        return max(0.0, min(1.0, L_value))
    return max(0.0, min(1.0, L_in + L_value))


def _apply_c(C_in: float, C_mode: str, C_value: float) -> float:
    if C_mode == C_MODE_MUL:
        return max(0.0, C_in * C_value)
    if C_mode == C_MODE_OVERWRITE:
        return max(0.0, C_value)
    return max(0.0, C_in + C_value)


def _apply_h(H_in: float, H_mode: str, H_value: float) -> float:
    if H_mode == H_MODE_KEEP:
        h = H_in
    elif H_mode == H_MODE_OVERWRITE:
        h = H_value
    else:
        h = H_in + H_value
    return h % 360.0


def _compress_c(L: float, C: float, H: float) -> float:
    """保持 L、H 不变，二分搜索使 OKLCH 落入 sRGB 的最大 C。"""
    if C <= 0:
        return 0.0
    try:
        low, high = 0.0, C
        for _ in range(32):
            mid = (low + high) / 2.0
            c = Color("oklch", [L, mid, H])
            srgb = c.convert("srgb")
            if srgb.in_gamut():
                low = mid
            else:
                high = mid
        return low
    except Exception:
        return 0.0


def _oklch_to_hex_one(
    L: float, C: float, H: float,
    gamut_method: str,
) -> tuple:
    """(L,C,H) → (hex_str, L_out, C_out, H_out)。色域外时按 gamut_method 处理。"""
    L = max(0.0, min(1.0, L))
    if L >= 0.99 or L <= 0.01:
        C = 0.0

    try:
        c = Color("oklch", [L, C, H])
        srgb = c.convert("srgb")
        if not srgb.in_gamut():
            if gamut_method == GAMUT_COMPRESS:
                C = _compress_c(L, C, H)
                c = Color("oklch", [L, C, H])
                srgb = c.convert("srgb")
            else:
                srgb = c.convert("srgb")
                r, g, b = srgb[:3]
                r = max(0.0, min(1.0, r))
                g = max(0.0, min(1.0, g))
                b = max(0.0, min(1.0, b))
                srgb = Color("srgb", [r, g, b])

        out_oklch = srgb.convert("oklch")
        L_out = float(out_oklch["lightness"])
        C_out = float(out_oklch["chroma"])
        H_out = float(out_oklch["hue"])
        if H_out != H_out:
            H_out = 0.0
        H_out = H_out % 360.0

        hex_s = srgb.to_string(hex=True)
        if not hex_s.startswith("#"):
            hex_s = "#" + hex_s
        hex_s = hex_s.lower()[:7]
        if len(hex_s) < 7:
            hex_s = "#000000"
        return (hex_s, L_out, C_out, H_out)
    except Exception as e:
        print("[Haoran OKLCHAdjust] 转换失败:", e)
        return ("#000000", 0.0, 0.0, 0.0)


class HaoranOKLCHAdjust:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "L_mode": ([L_MODE_OVERWRITE, L_MODE_OFFSET], {"default": L_MODE_OVERWRITE}),
                "L_value": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "C_mode": ([C_MODE_MUL, C_MODE_OFFSET, C_MODE_OVERWRITE], {"default": C_MODE_MUL}),
                "C_value": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "H_mode": ([H_MODE_KEEP, H_MODE_OFFSET, H_MODE_OVERWRITE], {"default": H_MODE_KEEP}),
                "H_value": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0}),
                "gamut_method": ([GAMUT_COMPRESS, GAMUT_CLIP], {"default": GAMUT_COMPRESS}),
            },
            "optional": {
                "L_in": ("FLOAT", {"default": 0.5, "forceInput": True}),
                "C_in": ("FLOAT", {"default": 0.1, "forceInput": True}),
                "H_in": ("FLOAT", {"default": 0.0, "forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("hex_color", "L_out", "C_out", "H_out")
    OUTPUT_IS_LIST = (True, True, True, True)
    INPUT_IS_LIST = True
    FUNCTION = "adjust"
    CATEGORY = "昊然"

    def adjust(
        self,
        L_mode,
        L_value,
        C_mode,
        C_value,
        H_mode,
        H_value,
        gamut_method,
        L_in=None,
        C_in=None,
        H_in=None,
    ):
        # INPUT_IS_LIST=True 时，required 也可能是 list，取第一个
        L_mode = L_mode[0] if isinstance(L_mode, list) else L_mode
        L_value = L_value[0] if isinstance(L_value, list) else L_value
        C_mode = C_mode[0] if isinstance(C_mode, list) else C_mode
        C_value = C_value[0] if isinstance(C_value, list) else C_value
        H_mode = H_mode[0] if isinstance(H_mode, list) else H_mode
        H_value = H_value[0] if isinstance(H_value, list) else H_value
        gamut_method = gamut_method[0] if isinstance(gamut_method, list) else gamut_method

        if L_in is None:
            L_in = [0.5]
        if C_in is None:
            C_in = [0.1]
        if H_in is None:
            H_in = [0.0]

        L_list = L_in if isinstance(L_in, list) else _to_list(L_in)
        C_list = C_in if isinstance(C_in, list) else _to_list(C_in)
        H_list = H_in if isinstance(H_in, list) else _to_list(H_in)

        n_l, n_c, n_h = len(L_list), len(C_list), len(H_list)
        n = max(1, n_l, n_c, n_h)
        if n > 1:
            if n_l == 1:
                L_list = L_list * n
            if n_c == 1:
                C_list = C_list * n
            if n_h == 1:
                H_list = H_list * n
            actual_min = min(len(L_list), len(C_list), len(H_list))
            if actual_min < n:
                print("[Haoran OKLCHAdjust] Warning: 无法广播，截断为 %d" % actual_min)
                n = actual_min
        L_list = L_list[:n]
        C_list = C_list[:n]
        H_list = H_list[:n]

        hex_list: List[str] = []
        L_out_list: List[float] = []
        C_out_list: List[float] = []
        H_out_list: List[float] = []

        for i in range(n):
            L_f = _apply_l(L_list[i], L_mode, L_value)
            C_f = _apply_c(C_list[i], C_mode, C_value)
            H_f = _apply_h(H_list[i], H_mode, H_value)
            hex_s, Lo, Co, Ho = _oklch_to_hex_one(L_f, C_f, H_f, gamut_method)
            hex_list.append(hex_s)
            L_out_list.append(Lo)
            C_out_list.append(Co)
            H_out_list.append(Ho)

        return (hex_list, L_out_list, C_out_list, H_out_list)
