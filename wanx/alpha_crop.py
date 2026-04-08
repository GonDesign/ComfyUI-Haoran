"""
Haoran Alpha Crop / Alpha Restore

- Alpha Crop: 自动识别非透明区域最小包围盒并裁剪，输出裁剪图与 crop_info
- Alpha Restore: 利用 crop_info 将处理后的裁剪图贴回原始画布位置（可选叠加到底图）
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _ensure_rgba(image: torch.Tensor) -> torch.Tensor:
    # ComfyUI IMAGE: [B, H, W, C], float32 0..1
    if image.dim() != 4:
        raise ValueError(f"IMAGE tensor 维度不正确，期望 [B,H,W,C]，实际 {tuple(image.shape)}")
    if image.shape[-1] != 4:
        raise ValueError("输入图像必须包含 Alpha 通道（RGBA，C=4）。请确保上游输出为带透明度的 IMAGE。")
    return image


def _ceil_to_multiple(x: int, m: int) -> int:
    if m <= 0:
        return x
    return ((x + m - 1) // m) * m


def _alpha_over(dst_rgba: torch.Tensor, src_rgba: torch.Tensor) -> torch.Tensor:
    """
    src over dst，非预乘 alpha 输入/输出
    dst/src: [B, h, w, 4]
    """
    src_a = src_rgba[..., 3:4].clamp(0.0, 1.0)
    dst_a = dst_rgba[..., 3:4].clamp(0.0, 1.0)

    out_a = src_a + dst_a * (1.0 - src_a)
    eps = 1e-8

    src_rgb = src_rgba[..., :3]
    dst_rgb = dst_rgba[..., :3]

    out_rgb = (src_rgb * src_a + dst_rgb * dst_a * (1.0 - src_a)) / torch.clamp(out_a, min=eps)
    out_rgb = torch.where(out_a < eps, dst_rgb, out_rgb)

    return torch.cat([out_rgb, out_a], dim=-1)


class HaoranAlphaCrop:
    """
    Alpha Crop (Alpha 自动裁剪)

    自动识别非透明区域的最小包围盒并裁剪，同时输出 crop_info（DICT）。
    """

    CATEGORY = "昊然/图像后期"
    FUNCTION = "alpha_crop"
    RETURN_TYPES = ("IMAGE", "CROP_INFO")
    RETURN_NAMES = ("IMAGE", "CROP_INFO")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "Padding (内衬)": ("INT", {"default": 0, "min": 0, "max": 512, "step": 1}),
                "Size Alignment (尺寸对齐)": (["None", "8", "16", "64"], {"default": "None"}),
            }
        }

    def alpha_crop(self, image: torch.Tensor, **kwargs):
        padding: int = int(kwargs.get("Padding (内衬)", 0))
        alignment_opt: str = str(kwargs.get("Size Alignment (尺寸对齐)", "None"))

        img = _ensure_rgba(image)
        B, H, W, C = img.shape

        if B != 1:
            raise ValueError("Alpha Crop 暂仅支持 batch=1（单张图像）。请先拆分批次后再使用。")

        # 解析对齐
        align = 0 if alignment_opt == "None" else int(alignment_opt)

        # 内存溢出预警（裁剪输出最大不会超过原图，但 padding/alignment 可能造成扩展到全图）
        # 这里按原图大小做硬阈值，避免极端 8K+ padding 导致后续处理爆内存
        bytes_est = int(B * H * W * 4 * 4)  # float32 RGBA
        if bytes_est > 1_600_000_000:  # ~1.6GB
            raise RuntimeError(f"图像分辨率过大，可能导致内存溢出：{W}x{H}，请先缩小或降低分辨率。")

        alpha = img[0, :, :, 3]  # [H, W]
        nonzero = alpha > 0.0

        if not torch.any(nonzero):
            # 全透明：返回 1x1 透明图
            cropped = torch.zeros((1, 1, 1, 4), device=img.device, dtype=img.dtype)
            crop_info = {
                "x": 0,
                "y": 0,
                "w": 1,
                "h": 1,
                "orig_w": int(W),
                "orig_h": int(H),
                "all_transparent": True,
            }
            ui_text = f"Cropped: {W}x{H} -> 1x1 (Offset: 0, 0) [all transparent]"
            return {"ui": {"text": [ui_text]}, "result": (cropped, crop_info)}

        ys, xs = torch.where(nonzero)
        x0 = int(xs.min().item())
        x1 = int(xs.max().item())
        y0 = int(ys.min().item())
        y1 = int(ys.max().item())

        # padding 扩展并 clamp
        x0 = max(0, x0 - padding)
        y0 = max(0, y0 - padding)
        x1 = min(W - 1, x1 + padding)
        y1 = min(H - 1, y1 + padding)

        w = x1 - x0 + 1
        h = y1 - y0 + 1

        # 尺寸对齐：采用向上取整到倍数（不裁掉内容）
        if align > 0:
            target_w = _ceil_to_multiple(w, align)
            target_h = _ceil_to_multiple(h, align)

            # 若超出原图，退化为原图可用最大
            target_w = min(target_w, W)
            target_h = min(target_h, H)

            # 居中扩展 bbox（必要时平移以保持在边界内）
            dx = target_w - w
            dy = target_h - h

            new_x0 = x0 - dx // 2
            new_y0 = y0 - dy // 2

            new_x0 = max(0, min(new_x0, W - target_w))
            new_y0 = max(0, min(new_y0, H - target_h))

            x0, y0, w, h = int(new_x0), int(new_y0), int(target_w), int(target_h)

        cropped = img[:, y0 : y0 + h, x0 : x0 + w, :]

        # 全不透明：不裁剪，透传（但仍输出 crop_info）
        if x0 == 0 and y0 == 0 and w == W and h == H:
            crop_info = {
                "x": 0,
                "y": 0,
                "w": int(W),
                "h": int(H),
                "orig_w": int(W),
                "orig_h": int(H),
                "all_opaque_or_full": True,
                "alignment": int(align),
                "padding": int(padding),
            }
            ui_text = f"Cropped: {W}x{H} -> {W}x{H} (Offset: 0, 0)"
            return {"ui": {"text": [ui_text]}, "result": (img, crop_info)}

        crop_info = {
            "x": int(x0),
            "y": int(y0),
            "w": int(w),
            "h": int(h),
            "orig_w": int(W),
            "orig_h": int(H),
            "alignment": int(align),
            "padding": int(padding),
        }

        ui_text = f"Cropped: {W}x{H} -> {w}x{h} (Offset: {x0}, {y0})"
        return {"ui": {"text": [ui_text]}, "result": (cropped, crop_info)}


class HaoranAlphaRestore:
    """
    Alpha Restore (Alpha 原位还原)

    利用 crop_info，将处理后的裁剪图贴回原始画布的对应位置。
    """

    CATEGORY = "昊然/图像后期"
    FUNCTION = "alpha_restore"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cropped_image": ("IMAGE",),
                "crop_info": ("CROP_INFO",),
            },
            "optional": {
                "base_image": ("IMAGE",),
            },
        }

    def alpha_restore(
        self,
        cropped_image: torch.Tensor,
        crop_info: Dict[str, Any],
        base_image: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor]:
        cropped = _ensure_rgba(cropped_image)
        if cropped.shape[0] != 1:
            raise ValueError("Alpha Restore 暂仅支持 batch=1（单张图像）。请先拆分批次后再使用。")

        try:
            x = int(crop_info["x"])
            y = int(crop_info["y"])
            w = int(crop_info["w"])
            h = int(crop_info["h"])
            orig_w = int(crop_info["orig_w"])
            orig_h = int(crop_info["orig_h"])
        except Exception as e:
            raise ValueError(f"crop_info 缺少必要字段 x/y/w/h/orig_w/orig_h: {e}")

        device = cropped.device
        dtype = cropped.dtype

        # 准备底图（RGBA）
        if base_image is None:
            canvas = torch.zeros((1, orig_h, orig_w, 4), device=device, dtype=dtype)
        else:
            base = base_image
            if base.dim() != 4:
                raise ValueError(f"base_image 维度不正确，期望 [B,H,W,C]，实际 {tuple(base.shape)}")
            if base.shape[0] != 1:
                raise ValueError("Alpha Restore 暂仅支持 batch=1 的 base_image。")
            if base.shape[1] != orig_h or base.shape[2] != orig_w:
                raise ValueError(
                    f"base_image 尺寸必须与 crop_info 原图一致：期望 {orig_w}x{orig_h}，实际 {base.shape[2]}x{base.shape[1]}"
                )
            if base.shape[-1] == 3:
                base = torch.cat([base, torch.ones((1, orig_h, orig_w, 1), device=device, dtype=dtype)], dim=-1)
            elif base.shape[-1] != 4:
                raise ValueError("base_image 必须为 RGB 或 RGBA。")
            canvas = base

        # 若中间处理改变了裁剪图尺寸：自动缩放回 crop_info 的 w/h
        if cropped.shape[1] != h or cropped.shape[2] != w:
            # resize expects NCHW
            resized = F.interpolate(
                cropped.permute(0, 3, 1, 2),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)
            cropped = resized

        # 边界校验与裁剪（防止越界）
        if x < 0 or y < 0 or x + w > orig_w or y + h > orig_h:
            raise ValueError(f"crop_info 越界：x={x}, y={y}, w={w}, h={h}, orig={orig_w}x{orig_h}")

        region = canvas[:, y : y + h, x : x + w, :]
        out_region = _alpha_over(region, cropped)
        canvas = canvas.clone()
        canvas[:, y : y + h, x : x + w, :] = out_region

        return (canvas,)

