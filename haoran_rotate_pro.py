"""节点：Haoran 旋转 Pro — 支持任意角度、pivot、画布模式、premultiply 防黑边、蒙版与 meta_json。"""
from __future__ import annotations

import json
import math
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from . import utils

EPS = 1e-6


def _angle_norm(angle: float) -> float:
    """角度规范化：angle % 360，保留 [0, 360)。"""
    a = float(angle) % 360.0
    return a


def _pivot_pixel(
    w: int,
    h: int,
    pivot_mode: str,
    pivot_x: float,
    pivot_y: float,
    pivot_unit: str,
) -> Tuple[float, float]:
    """计算 pivot 的像素坐标 (px, py)。"""
    if pivot_mode == "center":
        return w / 2.0, h / 2.0
    if pivot_mode == "top_left":
        return 0.0, 0.0
    if pivot_mode == "top":
        return w / 2.0, 0.0
    if pivot_mode == "top_right":
        return float(w), 0.0
    if pivot_mode == "left":
        return 0.0, h / 2.0
    if pivot_mode == "right":
        return float(w), h / 2.0
    if pivot_mode == "bottom_left":
        return 0.0, float(h)
    if pivot_mode == "bottom":
        return w / 2.0, float(h)
    if pivot_mode == "bottom_right":
        return float(w), float(h)
    if pivot_mode == "custom":
        if pivot_unit == "normalized":
            pivot_x = max(0.0, min(1.0, pivot_x))
            pivot_y = max(0.0, min(1.0, pivot_y))
            return pivot_x * w, pivot_y * h
        return float(pivot_x), float(pivot_y)
    return w / 2.0, h / 2.0


def _rotated_aabb(w: int, h: int, angle_deg: float, px: float, py: float) -> Tuple[int, int, int, int]:
    """旋转后四角 AABB（含 pivot）。返回 (min_x, min_y, max_x, max_y) 像素整数。"""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    corners = [
        (0.0 - px, 0.0 - py),
        (w - px, 0.0 - py),
        (w - px, h - py),
        (0.0 - px, h - py),
    ]
    xs = []
    ys = []
    for x, y in corners:
        xr = c * x - s * y + px
        yr = s * x + c * y + py
        xs.append(xr)
        ys.append(yr)
    min_x = math.floor(min(xs))
    min_y = math.floor(min(ys))
    max_x = math.ceil(max(xs))
    max_y = math.ceil(max(ys))
    return min_x, min_y, max_x, max_y


def _premultiply(rgba: np.ndarray) -> np.ndarray:
    """straight -> premultiplied：rgb *= alpha，alpha=0 处 rgb=0。"""
    out = rgba.copy()
    a = np.clip(out[..., 3], 0, 1)
    out[..., :3] = out[..., :3] * a[..., None]
    out[..., 3] = a
    return out


def _unpremultiply(rgba: np.ndarray, eps: float = EPS) -> np.ndarray:
    """premultiplied -> straight：rgb /= alpha (alpha>eps)，alpha=0 处 rgb=0。"""
    out = rgba.copy()
    a = out[..., 3]
    mask = a > eps
    out[..., :3] = np.where(mask[..., None], out[..., :3] / np.maximum(a[..., None], eps), 0.0)
    out[..., :3] = np.clip(out[..., :3], 0, 1)
    return out


def _rotate_pil_rgba(
    rgba: np.ndarray,
    angle_deg: float,
    px: float,
    py: float,
    expand: bool,
    interp_rgb: str,
    interp_alpha: str,
    fill: Tuple[int, int, int, int],
) -> np.ndarray:
    """PIL 旋转 RGBA；RGB 与 alpha 用同一旋转（设计：同一变换矩阵）。兼容不支持 fill 的旧版 Pillow。"""
    interp_map = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
    }
    resample_rgb = interp_map.get(interp_rgb.lower(), Image.Resampling.BILINEAR)
    img_uint8 = (np.clip(rgba, 0, 1) * 255).round().astype(np.uint8)
    pil = Image.fromarray(img_uint8, mode="RGBA")
    try:
        pil = pil.rotate(-angle_deg, center=(px, py), expand=expand, resample=resample_rgb, fill=fill)
    except TypeError:
        try:
            pil = pil.rotate(-angle_deg, center=(px, py), expand=expand, resample=resample_rgb)
        except TypeError:
            pil = pil.rotate(-angle_deg, expand=expand, resample=resample_rgb)
        canvas = Image.new("RGBA", pil.size, fill)
        canvas.paste(pil, (0, 0), pil)
        pil = canvas
    out = np.array(pil, dtype=np.float32) / 255.0
    return out


def _luma(rgb: np.ndarray) -> np.ndarray:
    """RGB (H,W,3) -> luminance (H,W)。"""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


class HaoranRotatePro:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
                "角度": ("FLOAT", {"default": 0.0}),
                "画布模式": (["保持", "适应", "自定义"], {"default": "适应"}),
                "输出宽": ("INT", {"default": 512, "min": 1, "max": 8192, "step": 1}),
                "输出高": ("INT", {"default": 512, "min": 1, "max": 8192, "step": 1}),
                "轴心位置": (
                    ["中心", "左上", "上", "右上", "左", "右", "左下", "下", "右下", "自定义"],
                    {"default": "中心"},
                ),
                "轴心X": ("FLOAT", {"default": 0.5}),
                "轴心Y": ("FLOAT", {"default": 0.5}),
                "轴心单位": (["归一化", "像素"], {"default": "归一化"}),
                "RGB插值": (["双线性", "双三次", "最近邻"], {"default": "双线性"}),
                "透明插值": (["双线性", "最近邻"], {"default": "双线性"}),
                "边框模式": (["透明", "纯色", "边缘"], {"default": "透明"}),
                "边框颜色": ("STRING", {"default": "#000000"}),
                "处理模式": (["自动修复", "保持原样"], {"default": "自动修复"}),
                "透明模式": (["直接", "预乘"], {"default": "直接"}),
                "蒙版来源": (["来自透明度", "亮度阈值", "外部蒙版"], {"default": "来自透明度"}),
                "阈值": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "蒙版反选": ("BOOLEAN", {"default": False}),
                "蒙版柔和": (["柔和", "硬边"], {"default": "柔和"}),
                "硬阈值": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "外部蒙版": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("旋转图像", "旋转蒙版", "元信息")
    FUNCTION = "rotate"
    CATEGORY = "昊然"

    def _parse_border_color(self, s: str) -> Tuple[int, int, int, int]:
        s = (s or "#000000").strip()
        if s.startswith("#") and len(s) >= 7:
            r = int(s[1:3], 16)
            g = int(s[3:5], 16)
            b = int(s[5:7], 16)
            return (r, g, b, 255)
        return (0, 0, 0, 255)

    def rotate(
        self,
        图像: torch.Tensor,
        角度: float,
        画布模式: str,
        输出宽: int,
        输出高: int,
        轴心位置: str,
        轴心X: float,
        轴心Y: float,
        轴心单位: str,
        RGB插值: str,
        透明插值: str,
        边框模式: str,
        边框颜色: str,
        处理模式: str,
        透明模式: str,
        蒙版来源: str,
        阈值: float,
        蒙版反选: bool,
        蒙版柔和: str,
        硬阈值: float,
        外部蒙版: Optional[torch.Tensor] = None,
    ):
        canvas_mode = {"保持": "keep", "适应": "fit", "自定义": "custom"}.get(画布模式, "fit")
        pivot_mode = {"中心": "center", "左上": "top_left", "上": "top", "右上": "top_right", "左": "left", "右": "right", "左下": "bottom_left", "下": "bottom", "右下": "bottom_right", "自定义": "custom"}.get(轴心位置, "center")
        pivot_unit = {"归一化": "normalized", "像素": "pixel"}.get(轴心单位, "normalized")
        interp_rgb = {"双线性": "bilinear", "双三次": "bicubic", "最近邻": "nearest"}.get(RGB插值, "bilinear")
        interp_alpha = {"双线性": "bilinear", "最近邻": "nearest"}.get(透明插值, "bilinear")
        border_mode = {"透明": "transparent", "纯色": "solid_color", "边缘": "edge"}.get(边框模式, "transparent")
        process_mode = {"自动修复": "auto_fix", "保持原样": "keep_as_is"}.get(处理模式, "auto_fix")
        alpha_mode = {"直接": "straight", "预乘": "premultiplied"}.get(透明模式, "straight")
        mask_source = {"来自透明度": "from_alpha", "亮度阈值": "luma_threshold", "外部蒙版": "external_mask"}.get(蒙版来源, "from_alpha")
        mask_softness = {"柔和": "soft", "硬边": "hard"}.get(蒙版柔和, "soft")
        image = 图像
        angle = 角度
        out_w, out_h = 输出宽, 输出高
        pivot_x, pivot_y = 轴心X, 轴心Y
        border_color = 边框颜色
        threshold = 阈值
        invert_mask = 蒙版反选
        hard_threshold = 硬阈值
        external_mask = 外部蒙版

        angle_norm = _angle_norm(angle)
        batch = int(image.shape[0])
        out_images: List[torch.Tensor] = []
        out_masks: List[torch.Tensor] = []
        meta_list: List[dict] = []

        fill_transparent = (0, 0, 0, 0)
        fill_solid = self._parse_border_color(border_color)

        for b in range(batch):
            img = image[b]
            h, w = int(img.shape[0]), int(img.shape[1])
            c = int(img.shape[2])
            arr = img.detach().cpu().clamp(0, 1).numpy()
            if c == 3:
                alpha = np.ones((h, w, 1), dtype=np.float32)
                rgba = np.concatenate([arr, alpha], axis=-1)
            else:
                rgba = arr.astype(np.float32)

            px, py = _pivot_pixel(w, h, pivot_mode, pivot_x, pivot_y, pivot_unit)
            expand = canvas_mode != "keep"

            if process_mode == "auto_fix" and alpha_mode == "straight":
                rgba = _premultiply(rgba)

            fill = fill_transparent if border_mode == "transparent" else fill_solid
            if border_mode == "edge":
                fill = fill_transparent

            rotated = _rotate_pil_rgba(rgba, angle_norm, px, py, expand, interp_rgb, interp_alpha, fill)

            if process_mode == "auto_fix" and alpha_mode == "straight":
                rotated = _unpremultiply(rotated)

            rh, rw = rotated.shape[0], rotated.shape[1]
            mask_rot: Optional[np.ndarray] = None
            if mask_source == "external_mask" and external_mask is not None and external_mask.shape[0] > b:
                m = external_mask[b].detach().cpu().numpy()
                if m.ndim == 3:
                    m = m[0]
                if m.shape[0] == h and m.shape[1] == w:
                    m_pil = Image.fromarray((np.clip(m, 0, 1) * 255).round().astype(np.uint8), mode="L")
                    try:
                        m_pil = m_pil.rotate(-angle_norm, center=(px, py), expand=expand, resample=Image.Resampling.BILINEAR, fill=0)
                    except TypeError:
                        try:
                            m_pil = m_pil.rotate(-angle_norm, center=(px, py), expand=expand, resample=Image.Resampling.BILINEAR)
                        except TypeError:
                            m_pil = m_pil.rotate(-angle_norm, expand=expand, resample=Image.Resampling.BILINEAR)
                        canvas_l = Image.new("L", m_pil.size, 0)
                        canvas_l.paste(m_pil, (0, 0), m_pil)
                        m_pil = canvas_l
                    mask_rot = np.array(m_pil, dtype=np.float32) / 255.0

            if canvas_mode == "custom" and (rw != out_w or rh != out_h):
                if rw >= out_w and rh >= out_h:
                    x0 = (rw - out_w) // 2
                    y0 = (rh - out_h) // 2
                    rotated = rotated[y0 : y0 + out_h, x0 : x0 + out_w, :]
                    if mask_rot is not None:
                        mask_rot = mask_rot[y0 : y0 + out_h, x0 : x0 + out_w]
                else:
                    pad_w = max(0, out_w - rw)
                    pad_h = max(0, out_h - rh)
                    x0 = pad_w // 2
                    y0 = pad_h // 2
                    canvas = np.zeros((out_h, out_w, 4), dtype=np.float32)
                    if border_mode != "transparent":
                        r, g, b, a = fill_solid[0] / 255.0, fill_solid[1] / 255.0, fill_solid[2] / 255.0, fill_solid[3] / 255.0
                        canvas[..., 0], canvas[..., 1], canvas[..., 2], canvas[..., 3] = r, g, b, a
                    canvas[y0 : y0 + rh, x0 : x0 + rw, :] = rotated
                    rotated = canvas
                    if mask_rot is not None:
                        m_canvas = np.zeros((out_h, out_w), dtype=np.float32)
                        m_canvas[y0 : y0 + rh, x0 : x0 + rw] = mask_rot
                        mask_rot = m_canvas
                rh, rw = rotated.shape[0], rotated.shape[1]

            if mask_source == "from_alpha":
                mask = rotated[..., 3].copy()
            elif mask_source == "luma_threshold":
                luma = _luma(rotated[..., :3])
                mask = (luma >= threshold).astype(np.float32)
            elif mask_rot is not None:
                mask = mask_rot.copy()
            else:
                mask = rotated[..., 3].copy()

            if invert_mask:
                mask = 1.0 - mask
            if mask_softness == "hard":
                mask = (mask >= hard_threshold).astype(np.float32)

            min_x, min_y, max_x, max_y = _rotated_aabb(w, h, angle_norm, px, py)
            meta = {
                "angle": angle_norm,
                "canvas_mode": canvas_mode,
                "pivot": {"x": px, "y": py},
                "out_size": {"w": rw, "h": rh},
                "input_size": {"w": w, "h": h},
            }
            meta_list.append(meta)

            out_images.append(torch.from_numpy(rotated).float())
            out_masks.append(torch.from_numpy(mask).float())

        # batch 尺寸不一致时 pad 到同一尺寸再 stack（设计：方案 A）
        max_h = max(t.shape[0] for t in out_images)
        max_w = max(t.shape[1] for t in out_images)
        padded_images = []
        padded_masks = []
        for i in range(batch):
            ri = out_images[i]
            rm = out_masks[i]
            if ri.shape[0] != max_h or ri.shape[1] != max_w:
                ri = utils.pad_to_size(ri, max_h, max_w)
                rm = utils.pad_to_size(rm, max_h, max_w)
            padded_images.append(ri)
            padded_masks.append(rm)
        img_out = torch.stack(padded_images, dim=0)
        mask_out = torch.stack(padded_masks, dim=0)
        meta_str = json.dumps(meta_list[0] if meta_list else {}, ensure_ascii=False)
        return (img_out, mask_out, meta_str)

