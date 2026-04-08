"""节点：Haoran圆角处理 — 为图像添加圆角，支持像素/百分比与 SSAA 抗锯齿，输出 RGBA 与 Mask。"""
from __future__ import annotations

import numpy as np
import torch


def _point_inside_rounded_rect(x: float, y: float, w: float, h: float, r: float) -> bool:
    """连续坐标 (x,y)，矩形 [0,w]×[0,h]，圆角半径 r。点在「圆角矩形内部」返回 True（保留），外部返回 False（裁掉）。"""
    if r <= 0:
        return 0 <= x <= w and 0 <= y <= h
    # 中心矩形：完全保留
    if r <= x <= w - r and r <= y <= h - r:
        return True
    # 四角：仅在四分之一圆内保留（圆角弧线以内），弧线外的三角区域裁掉
    if x <= r and y <= r:
        return (x - r) ** 2 + (y - r) ** 2 <= r * r
    if x >= w - r and y <= r:
        return (x - (w - r)) ** 2 + (y - r) ** 2 <= r * r
    if x <= r and y >= h - r:
        return (x - r) ** 2 + (y - (h - r)) ** 2 <= r * r
    if x >= w - r and y >= h - r:
        return (x - (w - r)) ** 2 + (y - (h - r)) ** 2 <= r * r
    return True


def _build_rounded_mask_vectorized(h: int, w: int, radius: float, ssaa: int) -> np.ndarray:
    """向量化实现圆角蒙版，避免 Python 循环。"""
    sh, sw = h * ssaa, w * ssaa
    r_scaled = radius * ssaa
    w_scaled = float(sw)
    h_scaled = float(sh)

    jj = np.arange(sw, dtype=np.float32) + 0.5  # (sw,)
    ii = np.arange(sh, dtype=np.float32) + 0.5   # (sh,)
    x = np.broadcast_to(jj, (sh, sw))             # (sh, sw)
    y = np.broadcast_to(ii[:, None], (sh, sw))   # (sh, sw)

    # 圆角矩形 = 中心矩形 + 四角四分之一圆 + 四条边带（否则会裁掉上下左右四条边导致整图往里缩）
    center = (r_scaled <= x) & (x <= w_scaled - r_scaled) & (r_scaled <= y) & (y <= h_scaled - r_scaled)
    tl = (x <= r_scaled) & (y <= r_scaled) & ((x - r_scaled) ** 2 + (y - r_scaled) ** 2 <= r_scaled * r_scaled)
    tr = (x >= w_scaled - r_scaled) & (y <= r_scaled) & ((x - (w_scaled - r_scaled)) ** 2 + (y - r_scaled) ** 2 <= r_scaled * r_scaled)
    bl = (x <= r_scaled) & (y >= h_scaled - r_scaled) & ((x - r_scaled) ** 2 + (y - (h_scaled - r_scaled)) ** 2 <= r_scaled * r_scaled)
    br = (x >= w_scaled - r_scaled) & (y >= h_scaled - r_scaled) & ((x - (w_scaled - r_scaled)) ** 2 + (y - (h_scaled - r_scaled)) ** 2 <= r_scaled * r_scaled)
    top_edge = (y <= r_scaled) & (x >= r_scaled) & (x <= w_scaled - r_scaled)
    bottom_edge = (y >= h_scaled - r_scaled) & (x >= r_scaled) & (x <= w_scaled - r_scaled)
    left_edge = (x <= r_scaled) & (y >= r_scaled) & (y <= h_scaled - r_scaled)
    right_edge = (x >= w_scaled - r_scaled) & (y >= r_scaled) & (y <= h_scaled - r_scaled)

    mask_hi = np.where(
        center | tl | tr | bl | br | top_edge | bottom_edge | left_edge | right_edge,
        np.float32(1.0), np.float32(0.0)
    )

    if ssaa <= 1:
        return mask_hi
    mask_hi = mask_hi.reshape(h, ssaa, w, ssaa)
    return np.mean(mask_hi, axis=(1, 3)).astype(np.float32)


class HaoranRoundCorner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
                "圆角数值": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 10000.0, "step": 0.01}),
                "圆角单位": (["pixels (px)", "percentage (%)"], {"default": "pixels (px)"}),
                "抗锯齿": (["none", "2x (fast)", "4x (high_quality)"], {"default": "2x (fast)"}),
            },
            "optional": {},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("图像", "蒙版")
    FUNCTION = "apply_round_corner"
    CATEGORY = "昊然"

    def apply_round_corner(
        self,
        图像: torch.Tensor,
        圆角数值: float,
        圆角单位: str,
        抗锯齿: str,
    ):
        img = 图像
        if img is None or img.shape[0] == 0:
            raise ValueError("[Haoran圆角处理] 图像不能为空。")
        unit_px = 圆角单位 == "pixels (px)"
        ssaa_map = {"none": 1, "2x (fast)": 2, "4x (high_quality)": 4}
        ssaa = ssaa_map.get(抗锯齿, 2)

        batch = img.shape[0]
        h, w = int(img.shape[1]), int(img.shape[2])
        short_side = min(w, h)
        max_radius = short_side / 2.0

        # 设计：radius = 0 时短路，直接复制
        if 圆角数值 <= 0:
            out_rgba = img.detach().cpu().clamp(0, 1).float().numpy()
            if out_rgba.shape[-1] == 3:
                alpha = np.ones((batch, h, w, 1), dtype=np.float32)
                out_rgba = np.concatenate([out_rgba, alpha], axis=-1)
            mask_out = np.ones((batch, h, w), dtype=np.float32)
            return (torch.from_numpy(out_rgba).float(), torch.from_numpy(mask_out).float())

        # 有效半径：百分比基于最短边；并截断到不超过半短边
        if unit_px:
            radius = float(圆角数值)
        else:
            radius = short_side * float(圆角数值)
        radius = min(radius, max_radius)
        radius = max(0.0, radius)

        mask = _build_rounded_mask_vectorized(h, w, radius, ssaa)

        out_frames = []
        mask_frames = []
        img_np = img.detach().cpu().clamp(0, 1).float().numpy()
        for b in range(batch):
            frame = img_np[b]
            if frame.shape[-1] == 3:
                alpha = np.ones((h, w, 1), dtype=np.float32)
                rgba = np.concatenate([frame, alpha], axis=-1)
            else:
                rgba = frame.astype(np.float32)
            # 设计：与原 Alpha 相乘
            rgba[..., 3] = rgba[..., 3] * mask
            out_frames.append(rgba)
            mask_frames.append(mask)

        out_rgba = np.stack(out_frames, axis=0)
        out_mask = np.stack(mask_frames, axis=0)
        return (
            torch.from_numpy(out_rgba).float(),
            torch.from_numpy(out_mask).float(),
        )
