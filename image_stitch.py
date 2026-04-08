"""节点：Haoran 高级图片拼接 — 按方向拼接多图，保留透明度，输出 layout_json。"""
from __future__ import annotations

import json
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image

from . import utils

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


def _resize_rgba(rgba: np.ndarray, nw: int, nh: int, interpolation: str) -> np.ndarray:
    """缩放 RGBA (H,W,4) 到 (nh, nw, 4)，优先 cv2 提速。"""
    h, w = rgba.shape[0], rgba.shape[1]
    if w == nw and h == nh:
        return rgba
    nw, nh = max(1, nw), max(1, nh)
    if _HAS_CV2:
        interp = {"Nearest": cv2.INTER_NEAREST, "Bilinear": cv2.INTER_LINEAR, "Bicubic": cv2.INTER_CUBIC, "Lanczos": cv2.INTER_LANCZOS4}.get(interpolation, cv2.INTER_CUBIC)
        out = cv2.resize(rgba, (nw, nh), interpolation=interp)
        return out.astype(np.float32) if out.dtype != np.float32 else out
    pil = Image.fromarray((np.clip(rgba, 0, 1) * 255).round().astype(np.uint8), mode="RGBA")
    pil = utils.resize_pil(pil, nw, nh, interpolation)
    return utils.pil_to_numpy_float(pil)


def _parse_scales(s: str, n: int) -> List[float]:
    """解析 CSV 缩放列表；不足补最后一个，超出截断，失败→全 1。"""
    s = s.strip()
    if not s:
        return [1.0] * n
    parts = [x.strip() for x in s.split(",")]
    out: List[float] = []
    for i in range(n):
        if i < len(parts):
            try:
                v = float(parts[i])
                v = max(0.01, min(8.0, v))
                out.append(v)
            except ValueError:
                out.append(1.0)
        else:
            out.append(out[-1] if out else 1.0)
    return out if out else [1.0] * n


def _parse_bg_color(s: str) -> Tuple[float, float, float, float]:
    """解析背景色 #RRGGBB 或 #RRGGBBAA -> (r,g,b,a) 0..1。"""
    s = s.strip()
    if not s.startswith("#"):
        return (0.0, 0.0, 0.0, 1.0)
    s = s[1:]
    if len(s) >= 6:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        a = int(s[6:8], 16) / 255.0 if len(s) >= 8 else 1.0
        return (r, g, b, a)
    return (0.0, 0.0, 0.0, 1.0)


class ImageStitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像列表": ("IMAGE",),
                "方向": (
                    ["左到右", "右到左", "上到下", "下到上"],
                    {"default": "左到右"},
                ),
                "匹配尺寸": ("BOOLEAN", {"default": True}),
                "参考索引": ("INT", {"default": 0, "min": 0, "max": 63, "step": 1}),
                "插值": (
                    ["最近邻", "双线性", "双三次", "兰索斯"],
                    {"default": "双三次"},
                ),
                "间距": ("INT", {"default": 0, "min": -500, "max": 500, "step": 1}),
                "边距": ("INT", {"default": 0, "min": 0, "max": 200, "step": 1}),
                "水平对齐": (["左", "中", "右"], {"default": "中"}),
                "垂直对齐": (["上", "中", "下"], {"default": "中"}),
                "对齐基准": (["画布", "参考图"], {"default": "画布"}),
                "背景模式": (["透明", "纯色"], {"default": "透明"}),
                "背景颜色": ("STRING", {"default": "#000000"}),
                "缩放模式": (["全局", "列表"], {"default": "全局"}),
                "全局缩放": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 8.0, "step": 0.01}),
                "缩放列表": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("图像", "布局信息")
    FUNCTION = "stitch"
    CATEGORY = "昊然"

    def stitch(
        self,
        图像列表: torch.Tensor,
        方向: str,
        匹配尺寸: bool,
        参考索引: int,
        插值: str,
        间距: int,
        边距: int,
        水平对齐: str,
        垂直对齐: str,
        对齐基准: str,
        背景模式: str,
        背景颜色: str,
        缩放模式: str,
        全局缩放: float,
        缩放列表: str,
    ):
        direction = {"左到右": "LEFT_TO_RIGHT", "右到左": "RIGHT_TO_LEFT", "上到下": "TOP_TO_BOTTOM", "下到上": "BOTTOM_TO_TOP"}.get(方向, "LEFT_TO_RIGHT")
        interpolation = {"最近邻": "Nearest", "双线性": "Bilinear", "双三次": "Bicubic", "兰索斯": "Lanczos"}.get(插值, "Bicubic")
        align_x = {"左": "LEFT", "中": "CENTER", "右": "RIGHT"}.get(水平对齐, "CENTER")
        align_y = {"上": "TOP", "中": "MIDDLE", "下": "BOTTOM"}.get(垂直对齐, "MIDDLE")
        align_basis = {"画布": "CANVAS", "参考图": "REFERENCE"}.get(对齐基准, "CANVAS")
        background_mode = {"透明": "TRANSPARENT", "纯色": "SOLID"}.get(背景模式, "TRANSPARENT")
        scale_mode = {"全局": "GLOBAL", "列表": "LIST"}.get(缩放模式, "GLOBAL")
        images = 图像列表
        match_size = 匹配尺寸
        ref_index = 参考索引
        gap = 间距
        padding = 边距
        background_color = 背景颜色
        global_scale = float(全局缩放)
        scales = 缩放列表

        n = int(images.shape[0])
        if n == 0:
            empty = torch.zeros((1, 1, 1, 4), dtype=torch.float32)
            return (empty, json.dumps({"canvas": {"w": 1, "h": 1}, "items": []}, ensure_ascii=False))

        # Step 0: 拆 batch，统一为 RGBA（C=3 → A=1）
        rgba_list: List[np.ndarray] = []
        for i in range(n):
            img = images[i]
            h, w = int(img.shape[0]), int(img.shape[1])
            c = int(img.shape[2])
            arr = img.detach().cpu().clamp(0, 1).numpy()
            if c == 3:
                alpha = np.ones((h, w, 1), dtype=np.float32)
                arr = np.concatenate([arr, alpha], axis=-1)
            rgba_list.append(arr)

        ref_index = max(0, min(ref_index, n - 1))
        ref_h, ref_w = int(rgba_list[ref_index].shape[0]), int(rgba_list[ref_index].shape[1])
        is_horizontal = direction in ("LEFT_TO_RIGHT", "RIGHT_TO_LEFT")

        # Step 1: 匹配尺寸 — 不裁剪，保持比例。横排：适配高度；竖排：适配宽度。
        if match_size:
            for i in range(n):
                r = rgba_list[i]
                h, w = int(r.shape[0]), int(r.shape[1])
                if is_horizontal:
                    scale = ref_h / max(h, 1)
                    nh, nw = ref_h, max(1, int(round(w * scale)))
                else:
                    scale = ref_w / max(w, 1)
                    nw, nh = ref_w, max(1, int(round(h * scale)))
                if (nw, nh) != (w, h):
                    rgba_list[i] = _resize_rgba(r, nw, nh, interpolation)

        # Step 2: 全局缩放 / 缩放列表 — 在匹配尺寸之后统一乘系数，保持比例
        scale_list = _parse_scales(scales, n)
        if scale_mode == "GLOBAL":
            scale_list = [global_scale] * n
        for i in range(n):
            s = scale_list[i]
            if s != 1.0:
                r = rgba_list[i]
                h, w = r.shape[0], r.shape[1]
                nw = max(1, int(round(w * s)))
                nh = max(1, int(round(h * s)))
                if (nw, nh) != (w, h):
                    rgba_list[i] = _resize_rgba(r, nw, nh, interpolation)

        widths = [rgba_list[i].shape[1] for i in range(n)]
        heights = [rgba_list[i].shape[0] for i in range(n)]

        # Step 3: 画布尺寸
        if is_horizontal:
            canvas_w = sum(widths) + gap * (n - 1) + 2 * padding
            canvas_h = max(heights) + 2 * padding
        else:
            canvas_h = sum(heights) + gap * (n - 1) + 2 * padding
            canvas_w = max(widths) + 2 * padding

        if background_mode == "TRANSPARENT":
            canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.float32)
        else:
            r, g, b, a = _parse_bg_color(background_color)
            canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.float32)
            canvas[..., 0], canvas[..., 1], canvas[..., 2], canvas[..., 3] = r, g, b, a

        # Step 5: 放置坐标（主轴累积 + gap；副轴按 align_x/align_y 相对 CANVAS 或 REFERENCE）
        if is_horizontal:
            if direction == "LEFT_TO_RIGHT":
                x_positions = [padding + sum(widths[:i]) + gap * i for i in range(n)]
            else:
                x_positions = [canvas_w - padding - sum(widths[: i + 1]) - gap * i for i in range(n)]
            max_h = max(heights)
            if align_basis == "REFERENCE":
                ref_y = padding + (max_h - heights[ref_index]) // 2
                if align_y == "TOP":
                    ref_y = padding
                elif align_y == "BOTTOM":
                    ref_y = padding + max_h - heights[ref_index]
                y_positions = [ref_y + (heights[ref_index] - heights[i]) // 2 for i in range(n)]
            else:
                if align_y == "TOP":
                    y_positions = [padding] * n
                elif align_y == "BOTTOM":
                    y_positions = [padding + max_h - heights[i] for i in range(n)]
                else:
                    y_positions = [padding + (max_h - heights[i]) // 2 for i in range(n)]
        else:
            if direction == "TOP_TO_BOTTOM":
                y_positions = [padding + sum(heights[:i]) + gap * i for i in range(n)]
            else:
                y_positions = [canvas_h - padding - sum(heights[: i + 1]) - gap * i for i in range(n)]
            max_w = max(widths)
            if align_basis == "REFERENCE":
                ref_x = padding + (max_w - widths[ref_index]) // 2
                if align_x == "LEFT":
                    ref_x = padding
                elif align_x == "RIGHT":
                    ref_x = padding + max_w - widths[ref_index]
                x_positions = [ref_x + (widths[ref_index] - widths[i]) // 2 for i in range(n)]
            else:
                if align_x == "LEFT":
                    x_positions = [padding] * n
                elif align_x == "RIGHT":
                    x_positions = [padding + max_w - widths[i] for i in range(n)]
                else:
                    x_positions = [padding + (max_w - widths[i]) // 2 for i in range(n)]

        # Step 6: 逐张 alpha 合成（线性空间）
        canvas_lin = canvas.copy()
        canvas_lin[..., :3] = utils.srgb_to_linear(canvas_lin[..., :3])

        layout_items: List[dict] = []
        for i in range(n):
            src = rgba_list[i]
            sh, sw = src.shape[0], src.shape[1]
            x, y = x_positions[i], y_positions[i]
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(canvas_w, x + sw)
            y1 = min(canvas_h, y + sh)
            if x1 <= x0 or y1 <= y0:
                layout_items.append({
                    "index": i,
                    "x": int(x),
                    "y": int(y),
                    "w": sw,
                    "h": sh,
                    "scale": scale_list[i],
                    "channels": "RGBA",
                    "boxes": {"tile_box": {"x": int(x), "y": int(y), "w": sw, "h": sh}, "content_box": {"x": int(x), "y": int(y), "w": sw, "h": sh}},
                })
                continue
            sx0 = x0 - x
            sy0 = y0 - y
            sx1 = sx0 + (x1 - x0)
            sy1 = sy0 + (y1 - y0)
            patch = src[sy0:sy1, sx0:sx1, :].copy()
            patch_lin = patch.copy()
            patch_lin[..., :3] = utils.srgb_to_linear(patch_lin[..., :3])
            mask = patch_lin[..., 3:4]
            bg_region = canvas_lin[y0:y1, x0:x1, :]
            out_rgba, _ = utils.blend_over(bg_region, patch_lin, patch_lin[..., 3], 1.0)
            canvas_lin[y0:y1, x0:x1, :] = out_rgba
            layout_items.append({
                "index": i,
                "x": int(x),
                "y": int(y),
                "w": sw,
                "h": sh,
                "scale": scale_list[i],
                "channels": "RGBA",
                "boxes": {"tile_box": {"x": int(x), "y": int(y), "w": sw, "h": sh}, "content_box": {"x": int(x), "y": int(y), "w": sw, "h": sh}},
            })

        canvas_lin[..., :3] = utils.linear_to_srgb(canvas_lin[..., :3])
        out_rgba = np.clip(canvas_lin, 0, 1).astype(np.float32)

        layout_json = {
            "canvas": {"w": canvas_w, "h": canvas_h, "background_mode": background_mode},
            "direction": direction,
            "gap": gap,
            "padding": padding,
            "ref_index": ref_index,
            "align_basis": align_basis,
            "items": layout_items,
        }

        if background_mode == "SOLID":
            out_rgba = out_rgba[..., :3]
        img_t = torch.from_numpy(out_rgba).float().unsqueeze(0)
        return (img_t, json.dumps(layout_json, ensure_ascii=False, indent=2))
