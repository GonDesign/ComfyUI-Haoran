"""节点：Haoran Smart Resize (Perfect Fit) — 倍数对齐、锁定宽高、最小拉伸、Crop/Pad。"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# 设计文档：极小值保护，未给出具体数值，使用倍数与 1 的较大值
MIN_SIDE = 1


def _align_down(x: int, m: int) -> int:
    """向下对齐到 m 的倍数。"""
    if m <= 0:
        return max(x, MIN_SIDE)
    return max(MIN_SIDE, (x // m) * m)


def _align_up(x: int, m: int) -> int:
    """向上对齐到 m 的倍数。"""
    if m <= 0:
        return max(x, MIN_SIDE)
    return max(MIN_SIDE, ((x + m - 1) // m) * m)


def _stretch_score(w_orig: int, h_orig: int, w_cand: int, h_cand: int) -> float:
    """形变评分：|1 - (w_cand * h_orig) / (h_cand * w_orig)|，越小越好。"""
    if w_orig <= 0 or h_orig <= 0 or w_cand <= 0 or h_cand <= 0:
        return float("inf")
    ratio = (w_cand * h_orig) / (h_cand * w_orig)
    return abs(1.0 - ratio)


def _compute_target_size(
    orig_w: int,
    orig_h: int,
    width_input: int,
    height_input: int,
    multiple_of: int,
) -> Tuple[int, int]:
    """
    根据设计文档计算最终目标宽高 (tw, th)。
    - 双零：原图尺寸 → 倍数修正（网格搜索取最小拉伸）。
    - 单侧锁定：一侧对齐倍数，另一侧按比例浮点再倍数修正（二选一搜索）。
    - 双侧锁定：直接对齐倍数，不做搜索。
    """
    m = max(1, int(multiple_of))
    ow, oh = max(orig_w, 1), max(orig_h, 1)

    # 双侧锁定：直接强制对齐倍数，跳过智能搜索
    if width_input > 0 and height_input > 0:
        tw = _align_down(width_input, m)
        th = _align_down(height_input, m)
        return max(tw, MIN_SIDE), max(th, MIN_SIDE)

    # 单侧锁定：定宽
    if width_input > 0:
        tw = _align_down(width_input, m)
        th_float = tw * oh / ow
        h_floor = _align_down(int(math.floor(th_float)), m)
        h_ceil = _align_up(int(math.ceil(th_float)), m)
        if _stretch_score(ow, oh, tw, h_floor) <= _stretch_score(ow, oh, tw, h_ceil):
            th = h_floor
        else:
            th = h_ceil
        return max(tw, MIN_SIDE), max(th, MIN_SIDE)

    # 单侧锁定：定高
    if height_input > 0:
        th = _align_down(height_input, m)
        tw_float = th * ow / oh
        w_floor = _align_down(int(math.floor(tw_float)), m)
        w_ceil = _align_up(int(math.ceil(tw_float)), m)
        if _stretch_score(ow, oh, w_floor, th) <= _stretch_score(ow, oh, w_ceil, th):
            tw = w_floor
        else:
            tw = w_ceil
        return max(tw, MIN_SIDE), max(th, MIN_SIDE)

    # 双零：原图尺寸，倍数修正，四点网格搜索
    w_floor = _align_down(ow, m)
    w_ceil = _align_up(ow, m)
    h_floor = _align_down(oh, m)
    h_ceil = _align_up(oh, m)
    best_score = float("inf")
    best_w, best_h = ow, oh
    for w_c in (w_floor, w_ceil):
        for h_c in (h_floor, h_ceil):
            sc = _stretch_score(ow, oh, w_c, h_c)
            if sc < best_score:
                best_score = sc
                best_w, best_h = w_c, h_c
    return max(best_w, MIN_SIDE), max(best_h, MIN_SIDE)


def _resize_tensor_image(
    img: torch.Tensor,
    target_w: int,
    target_h: int,
    interpolation: str,
) -> torch.Tensor:
    """(B,H,W,C) 0..1，缩放到 (target_h, target_w)。"""
    if img.dim() != 4:
        raise ValueError(f"Expected 4D image [B,H,W,C], got shape {tuple(img.shape)}")
    B, H, W, C = img.shape
    if H == target_h and W == target_w:
        return img
    # F.interpolate: (N, C, H, W)
    x = img.permute(0, 3, 1, 2)
    mode = "bicubic" if interpolation == "bicubic" else "nearest"
    if mode == "bicubic":
        x = F.interpolate(x, size=(target_h, target_w), mode="bicubic", align_corners=False)
    else:
        x = F.interpolate(x, size=(target_h, target_w), mode="nearest")
    x = x.permute(0, 2, 3, 1)
    return x.clamp(0.0, 1.0)


def _resize_tensor_mask(mask: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """(B,H,W) 或 (B,H,W,1) 0..1，nearest 缩放到 (target_h, target_w)。"""
    if mask.dim() == 4:
        mask = mask.squeeze(-1)
    B, H, W = mask.shape
    if H == target_h and W == target_w:
        return mask
    x = mask.unsqueeze(1)  # (B,1,H,W)
    x = F.interpolate(x, size=(target_h, target_w), mode="nearest")
    return x.squeeze(1)


def _apply_resize_mode(
    image: torch.Tensor,
    target_w: int,
    target_h: int,
    resize_mode: str,
    interpolation: str,
) -> torch.Tensor:
    """
    resize_mode: Stretch (Smart) 直接缩放；Crop 放大后中心裁剪；Pad 缩小后补边。
    """
    B, H, W, C = image.shape
    if resize_mode == "Stretch (Smart)" or resize_mode == "Stretch":
        return _resize_tensor_image(image, target_w, target_h, interpolation)

    if resize_mode == "Crop":
        scale = max(target_w / W, target_h / H)
        new_w = max(1, int(round(W * scale)))
        new_h = max(1, int(round(H * scale)))
        resized = _resize_tensor_image(image, new_w, new_h, interpolation)
        # 中心裁剪到 (target_h, target_w)
        y0 = (new_h - target_h) // 2
        x0 = (new_w - target_w) // 2
        return resized[:, y0 : y0 + target_h, x0 : x0 + target_w, :].clone()

    if resize_mode == "Pad":
        scale = min(target_w / W, target_h / H)
        new_w = max(1, int(round(W * scale)))
        new_h = max(1, int(round(H * scale)))
        resized = _resize_tensor_image(image, new_w, new_h, interpolation)
        # 右下补 0 到 (target_h, target_w)
        padded = resized.new_zeros((B, target_h, target_w, C))
        padded[:, :new_h, :new_w, :] = resized
        return padded

    return _resize_tensor_image(image, target_w, target_h, interpolation)


class HaoranSmartResize:
    """Smart Resize (Perfect Fit)：倍数对齐、锁定宽高、最小拉伸、可选 Crop/Pad。"""

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "图像": ("IMAGE",),
                "强制宽度": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "强制高度": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "目标倍数": ("INT", {"default": 32, "min": 1, "max": 256}),
                "缩放模式": (
                    ["拉伸(智能)", "裁剪", "填充"],
                    {"default": "拉伸(智能)"},
                ),
                "插值": (["双三次", "最近邻"], {"default": "双三次"}),
            },
            "optional": {
                "可选蒙版": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT")
    RETURN_NAMES = ("图像", "蒙版", "宽度", "高度")
    FUNCTION = "smart_resize"
    CATEGORY = "昊然"

    def smart_resize(
        self,
        图像: torch.Tensor,
        强制宽度: int,
        强制高度: int,
        目标倍数: int,
        缩放模式: str,
        插值: str,
        可选蒙版: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        resize_mode = {"拉伸(智能)": "Stretch (Smart)", "裁剪": "Crop", "填充": "Pad"}.get(缩放模式, "Stretch (Smart)")
        interpolation = {"双三次": "bicubic", "最近邻": "nearest"}.get(插值, "bicubic")

        B, H, W, C = 图像.shape
        orig_w, orig_h = int(W), int(H)
        target_w, target_h = _compute_target_size(
            orig_w, orig_h, 强制宽度, 强制高度, 目标倍数
        )

        out_image = _apply_resize_mode(图像, target_w, target_h, resize_mode, interpolation)

        if 可选蒙版 is not None:
            mask = 可选蒙版
            # 遮罩同步：与 Image 相同最终尺寸；Batch 不一致时对齐到 image 的 B
            if mask.shape[0] != B:
                if mask.shape[0] == 1:
                    mask = mask.repeat(B, *([1] * (mask.dim() - 1)))
                else:
                    mask = mask[:B]
            out_mask = _resize_tensor_mask(mask, target_h, target_w)
        else:
            out_mask = torch.ones((B, target_h, target_w), dtype=图像.dtype, device=图像.device)

        return (out_image, out_mask, target_w, target_h)
