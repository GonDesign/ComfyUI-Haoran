"""节点：Haoran多图拼接覆盖 — 最多 4 张图重叠/水平/垂直拼接，输出 4 路蒙版。"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from . import utils

MAX_CANVAS_SIDE = 8192


def _parse_bg_color(s: str) -> Tuple[float, float, float, float]:
    """解析背景色 #RRGGBB 或 #RRGGBBAA -> (r,g,b,a) 0..1。"""
    s = (s or "").strip()
    if not s.startswith("#"):
        return (0.0, 0.0, 0.0, 0.0)
    s = s[1:]
    if len(s) >= 6:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        a = int(s[6:8], 16) / 255.0 if len(s) >= 8 else 0.0
        return (r, g, b, a)
    return (0.0, 0.0, 0.0, 0.0)


def _tensor_to_rgba(img: torch.Tensor) -> np.ndarray:
    """单张 (H,W,C) 0..1 -> (H,W,4) 0..1，C=3 补 A=1。"""
    arr = img.detach().cpu().clamp(0, 1).numpy()
    h, w = arr.shape[0], arr.shape[1]
    c = arr.shape[2] if arr.ndim >= 3 else 1
    if c == 3:
        alpha = np.ones((h, w, 1), dtype=np.float32)
        return np.concatenate([arr, alpha], axis=-1)
    if c == 4:
        return arr.astype(np.float32)
    if c == 1:
        rgb = np.tile(arr[..., None], (1, 1, 3))
        alpha = np.ones((h, w, 1), dtype=np.float32)
        return np.concatenate([rgb, alpha], axis=-1)
    return np.zeros((h, w, 4), dtype=np.float32)


def _apply_mask_to_alpha(rgba: np.ndarray, mask: Optional[torch.Tensor]) -> np.ndarray:
    """若 mask 存在，与 rgba 的 alpha 取交集（设计：与图像 alpha 取交集）。"""
    if mask is None:
        return rgba
    m = mask.detach().cpu().clamp(0, 1).numpy()
    if m.ndim == 3:
        m = m[0]
    if m.ndim == 2 and m.shape[0] == rgba.shape[0] and m.shape[1] == rgba.shape[1]:
        rgba = rgba.copy()
        rgba[..., 3] = rgba[..., 3] * np.clip(m, 0, 1).astype(np.float32)
    return rgba


def _rescale_to_match(
    ref_h: int, ref_w: int,
    src_h: int, src_w: int,
    mode: str,
    interpolation: str,
) -> Tuple[int, int]:
    """auto_rescale：长边匹配 ref 的对应边。horizontal→匹配高；vertical→匹配宽；overlap→匹配长边。"""
    if mode == "Horizontal":
        scale = ref_h / max(src_h, 1)
    elif mode == "Vertical":
        scale = ref_w / max(src_w, 1)
    else:
        ref_long = max(ref_h, ref_w)
        src_long = max(src_h, src_w)
        scale = ref_long / max(src_long, 1)
    nw = max(1, int(round(src_w * scale)))
    nh = max(1, int(round(src_h * scale)))
    return nh, nw


class HaoranMultiStitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像1": ("IMAGE",),
                "模式": (["覆盖", "水平拼接", "垂直拼接"], {"default": "覆盖"}),
                "拼接方向": (["右侧拼接", "左侧拼接", "下拼接", "上拼接"], {"default": "右侧拼接"}),
                "自动缩放": ("BOOLEAN", {"default": True}),
                "水平对齐": (["左对齐", "居中对齐", "右对齐"], {"default": "居中对齐"}),
                "垂直对齐": (["顶对齐", "居中对齐", "底对齐"], {"default": "居中对齐"}),
                "图1X偏移": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1}),
                "图1Y偏移": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1}),
                "图2X偏移": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1}),
                "图2Y偏移": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1}),
                "图3X偏移": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1}),
                "图3Y偏移": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1}),
                "图4X偏移": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1}),
                "图4Y偏移": ("INT", {"default": 0, "min": -8192, "max": 8192, "step": 1}),
                "边距": ("INT", {"default": 0, "min": 0, "max": 500, "step": 1}),
                "间距": ("INT", {"default": 0, "min": -500, "max": 500, "step": 1}),
                "背景颜色": ("STRING", {"default": "#00000000"}),
            },
            "optional": {
                "图像2": ("IMAGE",),
                "图像3": ("IMAGE",),
                "图像4": ("IMAGE",),
                "蒙版1": ("MASK",),
                "蒙版2": ("MASK",),
                "蒙版3": ("MASK",),
                "蒙版4": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "MASK", "MASK")
    RETURN_NAMES = ("图像", "蒙版1", "蒙版2", "蒙版3", "蒙版4")
    FUNCTION = "stitch"
    CATEGORY = "昊然"

    def stitch(
        self,
        图像1: torch.Tensor,
        模式: str,
        拼接方向: str,
        自动缩放: bool,
        水平对齐: str,
        垂直对齐: str,
        图1X偏移: int,
        图1Y偏移: int,
        图2X偏移: int,
        图2Y偏移: int,
        图3X偏移: int,
        图3Y偏移: int,
        图4X偏移: int,
        图4Y偏移: int,
        边距: int,
        间距: int,
        背景颜色: str,
        图像2: Optional[torch.Tensor] = None,
        图像3: Optional[torch.Tensor] = None,
        图像4: Optional[torch.Tensor] = None,
        蒙版1: Optional[torch.Tensor] = None,
        蒙版2: Optional[torch.Tensor] = None,
        蒙版3: Optional[torch.Tensor] = None,
        蒙版4: Optional[torch.Tensor] = None,
    ):
        mode = {"覆盖": "Overlap", "水平拼接": "Horizontal", "垂直拼接": "Vertical"}.get(模式, "Overlap")
        stitch_dir = 拼接方向  # 水平时用 左/右侧拼接，垂直时用 上/下拼接；覆盖模式忽略
        align_h = {"左对齐": "Left", "居中对齐": "Center", "右对齐": "Right"}.get(水平对齐, "Center")
        align_v = {"顶对齐": "Top", "居中对齐": "Center", "底对齐": "Bottom"}.get(垂直对齐, "Center")
        auto_rescale = 自动缩放
        x_offset_1, y_offset_1 = 图1X偏移, 图1Y偏移
        x_offset_2, y_offset_2 = 图2X偏移, 图2Y偏移
        x_offset_3, y_offset_3 = 图3X偏移, 图3Y偏移
        x_offset_4, y_offset_4 = 图4X偏移, 图4Y偏移
        padding = max(0, int(边距))
        gap = int(间距)
        background_color = 背景颜色
        image_1 = 图像1
        image_2 = 图像2
        image_3 = 图像3
        image_4 = 图像4
        mask_1 = 蒙版1
        mask_2 = 蒙版2
        mask_3 = 蒙版3
        mask_4 = 蒙版4
        # image_1 为空则报错（设计：若 image_1 为空，系统报错）
        if image_1 is None or image_1.shape[0] == 0:
            raise ValueError("[Haoran多图拼接覆盖] image_1 不能为空。")
        img1 = image_1[0]
        ref_h, ref_w = int(img1.shape[0]), int(img1.shape[1])

        images: List[Optional[torch.Tensor]] = [
            image_1[0:1],
            image_2[0:1] if (image_2 is not None and image_2.shape[0] > 0) else None,
            image_3[0:1] if (image_3 is not None and image_3.shape[0] > 0) else None,
            image_4[0:1] if (image_4 is not None and image_4.shape[0] > 0) else None,
        ]
        masks: List[Optional[torch.Tensor]] = [mask_1, mask_2, mask_3, mask_4]
        x_offsets = [x_offset_1, x_offset_2, x_offset_3, x_offset_4]
        y_offsets = [y_offset_1, y_offset_2, y_offset_3, y_offset_4]

        # 收集有效层：每项 (原始槽位 0..3, rgba, mask, ox, oy)；image_2~4 为空则跳过（设计）
        layers: List[Tuple[int, np.ndarray, Optional[torch.Tensor], int, int]] = []
        for i in range(4):
            if images[i] is None or images[i].shape[0] == 0:
                continue
            img = images[i][0]
            rgba = _tensor_to_rgba(img)
            rgba = _apply_mask_to_alpha(rgba, masks[i] if masks[i] is not None else None)
            h, w = rgba.shape[0], rgba.shape[1]
            if auto_rescale and i >= 1:
                nh, nw = _rescale_to_match(ref_h, ref_w, h, w, mode, "Bicubic")
                if (nh, nw) != (h, w):
                    pil = Image.fromarray((rgba * 255).round().astype(np.uint8), mode="RGBA")
                    pil = utils.resize_pil(pil, nw, nh, "Bicubic")
                    rgba = utils.pil_to_numpy_float(pil)
                    h, w = nh, nw
            layers.append((i, rgba, masks[i], x_offsets[i], y_offsets[i]))

        if not layers:
            raise ValueError("[Haoran多图拼接覆盖] 至少需要 image_1。")

        # 槽位内对齐：Horizontal 时副轴为高（Left/Top=顶，Center=中，Right/Bottom=底）；Vertical 时副轴为宽
        slot_h = ref_h
        slot_w = ref_w
        if mode == "Horizontal":
            slot_h = max(layers[j][1].shape[0] for j in range(len(layers)))
        elif mode == "Vertical":
            slot_w = max(layers[j][1].shape[1] for j in range(len(layers)))

        def cross_offset(layer_h: int, layer_w: int) -> Tuple[int, int]:
            # 水平拼接时按垂直对齐（顶/中/底）；垂直拼接时按水平对齐（左/中/右）；覆盖模式时水平+垂直都生效（以 ref 为槽位）
            if mode == "Horizontal":
                if align_v == "Top":
                    ay = 0
                elif align_v == "Bottom":
                    ay = slot_h - layer_h
                else:
                    ay = (slot_h - layer_h) // 2
                return 0, ay
            if mode == "Vertical":
                if align_h == "Left":
                    ax = 0
                elif align_h == "Right":
                    ax = slot_w - layer_w
                else:
                    ax = (slot_w - layer_w) // 2
                return ax, 0
            # 覆盖模式：在 ref_w x ref_h 槽位内按水平+垂直对齐，xy 偏移会在此基础上继续加
            if align_h == "Left":
                ax = 0
            elif align_h == "Right":
                ax = slot_w - layer_w
            else:
                ax = (slot_w - layer_w) // 2
            if align_v == "Top":
                ay = 0
            elif align_v == "Bottom":
                ay = slot_h - layer_h
            else:
                ay = (slot_h - layer_h) // 2
            return ax, ay

        # 按 mode 计算每层在画布上的 (px, py)，含相对偏移、槽位对齐与间距
        positions: List[Tuple[int, int]] = []
        cum_x, cum_y = 0, 0
        for idx, (orig_i, rgba, _, ox, oy) in enumerate(layers):
            h, w = rgba.shape[0], rgba.shape[1]
            ax, ay = cross_offset(h, w)
            if mode == "Horizontal":
                if idx > 0:
                    cum_x += gap
                px = cum_x + ox + ax
                py = oy + ay
                cum_x += w
            elif mode == "Vertical":
                if idx > 0:
                    cum_y += gap
                px = ox + ax
                py = cum_y + oy + ay
                cum_y += h
            else:
                px = ox + ax
                py = oy + ay
            positions.append((px, py))

        # 拼接方向：水平时 左侧拼接=图1在右；垂直时 上拼接=图1在下。对位置做镜像
        if mode == "Horizontal" and stitch_dir == "左侧拼接":
            total_w = sum(layers[i][1].shape[1] for i in range(len(layers))) + gap * max(0, len(layers) - 1)
            positions = [(total_w - positions[i][0] - layers[i][1].shape[1], positions[i][1]) for i in range(len(layers))]
        elif mode == "Vertical" and stitch_dir == "上拼接":
            total_h = sum(layers[i][1].shape[0] for i in range(len(layers))) + gap * max(0, len(layers) - 1)
            positions = [(positions[i][0], total_h - positions[i][1] - layers[i][1].shape[0]) for i in range(len(layers))]

        # 画布包围盒（含负坐标扩展），再加边距
        min_x = min(positions[i][0] for i in range(len(layers)))
        min_y = min(positions[i][1] for i in range(len(layers)))
        max_x = max(positions[i][0] + layers[i][1].shape[1] for i in range(len(layers)))
        max_y = max(positions[i][1] + layers[i][1].shape[0] for i in range(len(layers)))
        canvas_w = (max_x - min_x) + 2 * padding
        canvas_h = (max_y - min_y) + 2 * padding

        if canvas_w > MAX_CANVAS_SIDE or canvas_h > MAX_CANVAS_SIDE:
            print(f"[Haoran多图拼接覆盖] Warning: 画布尺寸 {canvas_w}x{canvas_h} 超过 {MAX_CANVAS_SIDE}px，可能存在内存风险。")

        # 相对画布左上角的位置（留出边距）
        draw_positions = [(positions[i][0] - min_x + padding, positions[i][1] - min_y + padding) for i in range(len(layers))]

        bg = _parse_bg_color(background_color)
        canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.float32)
        canvas[..., 0], canvas[..., 1], canvas[..., 2], canvas[..., 3] = bg[0], bg[1], bg[2], bg[3]

        # 输出蒙版：画布大小，每层一层 mask（设计：该图层在画布上的原始占用区域）
        out_masks: List[np.ndarray] = [np.zeros((canvas_h, canvas_w), dtype=np.float32) for _ in range(4)]

        canvas_lin = canvas.copy()
        canvas_lin[..., :3] = utils.srgb_to_linear(canvas_lin[..., :3])

        for idx in range(len(layers)):
            orig_i = layers[idx][0]
            rgba = layers[idx][1]
            sh, sw = rgba.shape[0], rgba.shape[1]
            dx, dy = draw_positions[idx]
            x0 = max(0, dx)
            y0 = max(0, dy)
            x1 = min(canvas_w, dx + sw)
            y1 = min(canvas_h, dy + sh)
            if x1 <= x0 or y1 <= y0:
                continue
            sx0 = x0 - dx
            sy0 = y0 - dy
            sx1 = sx0 + (x1 - x0)
            sy1 = sy0 + (y1 - y0)
            patch = rgba[sy0:sy1, sx0:sx1, :].copy()
            patch_lin = patch.copy()
            patch_lin[..., :3] = utils.srgb_to_linear(patch_lin[..., :3])
            layer_alpha = patch_lin[..., 3]
            bg_region = canvas_lin[y0:y1, x0:x1, :]
            out_rgba, _ = utils.blend_over(bg_region, patch_lin, patch_lin[..., 3], 1.0)
            canvas_lin[y0:y1, x0:x1, :] = out_rgba
            # 蒙版：该层在画布上的原始占用区域（设计：对接 Inpaint 局部重绘）
            out_masks[orig_i][y0:y1, x0:x1] = layer_alpha

        canvas_lin[..., :3] = utils.linear_to_srgb(canvas_lin[..., :3])
        out_rgba = np.clip(canvas_lin, 0, 1).astype(np.float32)

        img_t = torch.from_numpy(out_rgba).float().unsqueeze(0)
        mask_tensors = []
        for i in range(4):
            m = out_masks[i] if i < len(out_masks) else np.zeros((canvas_h, canvas_w), dtype=np.float32)
            mask_tensors.append(torch.from_numpy(m).float().unsqueeze(0))

        return (img_t, mask_tensors[0], mask_tensors[1], mask_tensors[2], mask_tensors[3])
