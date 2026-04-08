"""节点：Haoran文字图片 — 文本渲染为透明图与蒙版。"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import utils

# 字体缓存：(font_path, font_size) -> ImageFont，避免重复加载
_font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


# ---------------------------------------------------------------------------
# 字体枚举与颜色解析（节点专用，不放入 utils）
# ---------------------------------------------------------------------------

def _get_system_font_paths() -> List[str]:
    """从系统常见路径收集 .ttf / .otf 字体路径，去重并排序。"""
    seen: set = set()
    paths: List[str] = []
    candidates: List[str] = []

    if os.name == "nt":
        windir = os.environ.get("WINDIR", "C:\\Windows")
        candidates.extend([
            os.path.join(windir, "Fonts"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
        ])
    else:
        candidates.extend([
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.expanduser("~/.local/share/fonts"),
            os.path.expanduser("~/Library/Fonts"),
            "/Library/Fonts",
            "/System/Library/Fonts",
        ])

    for base in candidates:
        if not base or not os.path.isdir(base):
            continue
        try:
            for root, _dirs, files in os.walk(base):
                for f in files:
                    if f.lower().endswith((".ttf", ".otf")):
                        full = os.path.join(root, f)
                        if full not in seen:
                            seen.add(full)
                            paths.append(full)
        except (OSError, PermissionError):
            continue

    return sorted(paths)


def _font_display_name(path: str) -> str:
    """从字体文件路径得到显示名称（仅名称，无路径）。优先读 name 表，否则用文件名。"""
    try:
        from fontTools.ttLib import TTFont
        font = TTFont(path, fontNumber=0)
        name_table = font.get("name")
        if name_table:
            for name_id in (4, 1, 16, 3):
                s = name_table.getDebugName(name_id)
                if s and s.strip():
                    return s.strip()
    except Exception:
        pass
    base = os.path.splitext(os.path.basename(path))[0]
    return base.replace("_", " ").replace("-", " ").strip() or "Font"


def _get_font_choices() -> Tuple[List[str], Dict[str, str]]:
    """返回 (下拉选项列表仅显示字体名, 选项->完整路径 映射)。"""
    paths = _get_system_font_paths()
    names: List[str] = []
    display_to_path: Dict[str, str] = {}
    seen_names: set = set()
    for p in paths:
        name = _font_display_name(p)
        if name in seen_names:
            name = f"{name} ({os.path.basename(p)})"
        seen_names.add(name)
        names.append(name)
        display_to_path[name] = p
    if not names:
        names = [""]
        display_to_path[""] = ""
    return names, display_to_path


# 常用颜色名 -> (r,g,b,a) 0..1
_COLOR_NAMES: Dict[str, Tuple[float, float, float, float]] = {
    "white": (1.0, 1.0, 1.0, 1.0),
    "black": (0.0, 0.0, 0.0, 1.0),
    "red": (1.0, 0.0, 0.0, 1.0),
    "green": (0.0, 0.5, 0.0, 1.0),
    "blue": (0.0, 0.0, 1.0, 1.0),
    "yellow": (1.0, 1.0, 0.0, 1.0),
    "cyan": (0.0, 1.0, 1.0, 1.0),
    "magenta": (1.0, 0.0, 1.0, 1.0),
    "transparent": (0.0, 0.0, 0.0, 0.0),
}


def _parse_hex_color(s: str) -> Tuple[float, float, float, float]:
    """解析十六进制颜色为 (r,g,b,a) 0..1。支持 #RGB #RGBA #RRGGBB #RRGGBBAA。"""
    s = s.strip()
    if not s.startswith("#"):
        return (1.0, 1.0, 1.0, 1.0)
    s = s[1:]
    if len(s) == 3:
        r, g, b = int(s[0] * 2, 16), int(s[1] * 2, 16), int(s[2] * 2, 16)
        return (r / 255.0, g / 255.0, b / 255.0, 1.0)
    if len(s) == 4:
        r = int(s[0] * 2, 16) / 255.0
        g = int(s[1] * 2, 16) / 255.0
        b = int(s[2] * 2, 16) / 255.0
        a = int(s[3] * 2, 16) / 255.0
        return (r, g, b, a)
    if len(s) == 6:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return (r, g, b, 1.0)
    if len(s) == 8:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        a = int(s[6:8], 16) / 255.0
        return (r, g, b, a)
    return (1.0, 1.0, 1.0, 1.0)


def _parse_color(s: str) -> Tuple[float, float, float, float]:
    """解析颜色：十六进制 #xxx、RGBA 数字 "r,g,b" 或 "r,g,b,a"（0-255）、或颜色名。"""
    s = s.strip()
    if not s:
        return (1.0, 1.0, 1.0, 1.0)
    lower = s.lower()
    if lower in _COLOR_NAMES:
        return _COLOR_NAMES[lower]
    if s.startswith("#"):
        return _parse_hex_color(s)
    parts = [x.strip() for x in s.split(",")]
    if len(parts) == 3:
        try:
            r = max(0, min(255, int(parts[0]))) / 255.0
            g = max(0, min(255, int(parts[1]))) / 255.0
            b = max(0, min(255, int(parts[2]))) / 255.0
            return (r, g, b, 1.0)
        except (ValueError, IndexError):
            pass
    if len(parts) == 4:
        try:
            r = max(0, min(255, int(parts[0]))) / 255.0
            g = max(0, min(255, int(parts[1]))) / 255.0
            b = max(0, min(255, int(parts[2]))) / 255.0
            a = max(0, min(255, int(parts[3]))) / 255.0
            return (r, g, b, a)
        except (ValueError, IndexError):
            pass
    return (1.0, 1.0, 1.0, 1.0)


def _hex_to_pil_color(rgba: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
    """(r,g,b,a) 0..1 -> PIL 0..255 四元组。"""
    return (
        int(round(rgba[0] * 255)),
        int(round(rgba[1] * 255)),
        int(round(rgba[2] * 255)),
        int(round(rgba[3] * 255)),
    )


# ---------------------------------------------------------------------------
# 文字测量与画布尺寸（设计：getbbox + 描边/投影/边距）
# ---------------------------------------------------------------------------

def _multiline_text_bbox(
    draw: ImageDraw.ImageDraw,
    lines: List[str],
    font: ImageFont.FreeTypeFont,
    line_spacing: int,
    letter_spacing: int,
) -> Tuple[int, int, List[Tuple[int, int, int, int]], int, int]:
    """
    计算多行文字的总包围盒与每行的 (x_min, y_min, x_max, y_max)。
    返回 (total_width, total_height, line_bboxes, content_y_min, content_y_max)。
    content_y_min/max 为多行堆叠后的整体上下边界（含负值，用于避免 ascender 被裁切）。
    """
    line_bboxes: List[Tuple[int, int, int, int]] = []
    y_offset = 0
    max_w = 0
    content_y_min = 0
    content_y_max = 0
    for i, line in enumerate(lines):
        if not line.strip() and line != "":
            bbox = draw.textbbox((0, 0), " ", font=font)
            line_bboxes.append(bbox)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
        elif letter_spacing != 0 and line:
            w = 0
            h = 0
            for c in line:
                cb = draw.textbbox((0, 0), c, font=font)
                w += cb[2] - cb[0]
                h = max(h, cb[3] - cb[1])
            w = max(0, w + (len(line) - 1) * letter_spacing)
            line_bboxes.append((0, 0, w, h))
        else:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_bboxes.append(bbox)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
        if w > max_w:
            max_w = w
        line_ymin = y_offset + line_bboxes[-1][1]
        line_ymax = y_offset + line_bboxes[-1][3]
        if i == 0:
            content_y_min, content_y_max = line_ymin, line_ymax
        else:
            content_y_min = min(content_y_min, line_ymin)
            content_y_max = max(content_y_max, line_ymax)
        if i > 0:
            y_offset += line_spacing
        y_offset += h
    total_height = y_offset
    return max_w, total_height, line_bboxes, content_y_min, content_y_max


def _compute_canvas_size(
    draw: ImageDraw.ImageDraw,
    lines: List[str],
    font: ImageFont.FreeTypeFont,
    line_spacing: int,
    letter_spacing: int,
    stroke_width: int,
    shadow_offset_x: int,
    shadow_offset_y: int,
    shadow_blur: int,
    margin_left: int,
    margin_right: int,
    margin_top: int,
    margin_bottom: int,
    padding_mode: str,
) -> Tuple[int, int]:
    """
    设计：Final_Width = Text_Width + (Stroke_Width*2) + Shadow_Extent + Margins.
    padding_mode: "Compact" 仅文字笔画+描边+投影；"Standard" 再外加 margin。
    """
    tw, th, _, content_y_min, content_y_max = _multiline_text_bbox(draw, lines, font, line_spacing, letter_spacing)
    content_w = tw + 2 * stroke_width
    content_h = (content_y_max - content_y_min) + 2 * stroke_width
    # 投影范围
    shadow_extra_w = abs(shadow_offset_x) + 2 * shadow_blur
    shadow_extra_h = abs(shadow_offset_y) + 2 * shadow_blur
    block_w = content_w + shadow_extra_w
    block_h = content_h + shadow_extra_h
    if padding_mode == "Compact":
        return block_w, block_h
    return (
        block_w + margin_left + margin_right,
        block_h + margin_top + margin_bottom,
    )


class HaoranTextImage:
    _font_display_to_path: Dict[str, str] = {}

    @classmethod
    def INPUT_TYPES(cls):
        font_names, display_to_path = _get_font_choices()
        cls._font_display_to_path = display_to_path
        default_font = font_names[0] if font_names else ""

        return {
            "required": {
                "文本": ("STRING", {"default": "Hello", "multiline": True}),
                "字体": (font_names, {"default": default_font}),
                "字号": ("INT", {"default": 32, "min": 1, "max": 512, "step": 1}),
                "水平对齐": (["左", "中", "右"], {"default": "左"}),
                "垂直对齐": (["上", "中", "下"], {"default": "上"}),
                "字间距": ("INT", {"default": 0, "min": -50, "max": 100, "step": 1}),
                "行间距": ("INT", {"default": 0, "min": -20, "max": 100, "step": 1}),
                "左边距": ("INT", {"default": 0, "min": 0, "max": 200, "step": 1}),
                "右边距": ("INT", {"default": 0, "min": 0, "max": 200, "step": 1}),
                "上边距": ("INT", {"default": 0, "min": 0, "max": 200, "step": 1}),
                "下边距": ("INT", {"default": 0, "min": 0, "max": 200, "step": 1}),
                "填充颜色": ("STRING", {"default": "#FFFFFF"}),
                "描边宽度": ("INT", {"default": 0, "min": 0, "max": 50, "step": 1}),
                "描边颜色": ("STRING", {"default": "#000000"}),
                "阴影X偏移": ("INT", {"default": 0, "min": -100, "max": 100, "step": 1}),
                "阴影Y偏移": ("INT", {"default": 0, "min": -100, "max": 100, "step": 1}),
                "阴影模糊": ("INT", {"default": 0, "min": 0, "max": 50, "step": 1}),
                "阴影颜色": ("STRING", {"default": "#00000080"}),
                "边距模式": (["紧凑", "标准"], {"default": "标准"}),
                "画布模式": (["适应内容", "固定尺寸"], {"default": "适应内容"}),
                "固定宽度": ("INT", {"default": 512, "min": 1, "max": 4096, "step": 1}),
                "固定高度": ("INT", {"default": 512, "min": 1, "max": 4096, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("图像", "蒙版", "拼接信息")
    FUNCTION = "render_text"
    CATEGORY = "昊然"

    def render_text(
        self,
        文本: str,
        字体: str,
        字号: int,
        水平对齐: str,
        垂直对齐: str,
        字间距: int,
        行间距: int,
        左边距: int,
        右边距: int,
        上边距: int,
        下边距: int,
        填充颜色: str,
        描边宽度: int,
        描边颜色: str,
        阴影X偏移: int,
        阴影Y偏移: int,
        阴影模糊: int,
        阴影颜色: str,
        边距模式: str,
        画布模式: str,
        固定宽度: int,
        固定高度: int,
    ):
        # 映射为内部使用的英文，便于与现有逻辑一致
        align = {"左": "Left", "中": "Center", "右": "Right"}.get(水平对齐, "Left")
        vertical_align = {"上": "Top", "中": "Center", "下": "Bottom"}.get(垂直对齐, "Top")
        padding_mode = {"紧凑": "Compact", "标准": "Standard"}.get(边距模式, "Standard")
        canvas_mode = {"适应内容": "Fit Content", "固定尺寸": "Fixed Size"}.get(画布模式, "Fit Content")
        font_path = HaoranTextImage._font_display_to_path.get(字体, "")
        if not font_path and HaoranTextImage._font_display_to_path:
            font_path = next(iter(HaoranTextImage._font_display_to_path.values()))
        text, font_size = 文本, 字号
        letter_spacing, line_spacing = 字间距, 行间距
        margin_left, margin_right = 左边距, 右边距
        margin_top, margin_bottom = 上边距, 下边距
        fill_color, stroke_width, stroke_color = 填充颜色, 描边宽度, 描边颜色
        shadow_offset_x = 阴影X偏移
        shadow_offset_y = 阴影Y偏移
        shadow_blur, shadow_color = 阴影模糊, 阴影颜色
        fixed_width, fixed_height = 固定宽度, 固定高度

        if not text.strip():
            # 空文本：输出最小 1x1 透明图，避免下游报错
            out_pil = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
            arr = np.array(out_pil, dtype=np.float32) / 255.0
            if arr.ndim == 2:
                arr = arr[..., None]
            img_t = torch.from_numpy(arr).float().unsqueeze(0)
            mask_t = torch.zeros((1, 1, 1), dtype=torch.float32)
            return (img_t, mask_t, "{}")

        if not font_path or not os.path.isfile(font_path):
            print("[Haoran文字图片] Warning: Invalid font path, using default.")
            font = ImageFont.load_default()
        else:
            key = (font_path, font_size)
            if key not in _font_cache:
                try:
                    _font_cache[key] = ImageFont.truetype(font_path, font_size)
                except Exception:
                    print("[Haoran文字图片] Warning: Failed to load font, using default.")
                    _font_cache[key] = ImageFont.load_default()
            font = _font_cache[key]

        lines = [t for t in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        line_spacing = max(0, line_spacing)
        stroke_width = max(0, stroke_width)
        shadow_blur = max(0, shadow_blur)

        # 用临时图获取 draw 和 bbox（PIL 需要 draw 才能 textbbox）
        tmp = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        draw_tmp = ImageDraw.Draw(tmp)
        tw, th, line_bboxes, content_y_min, content_y_max = _multiline_text_bbox(draw_tmp, lines, font, line_spacing, letter_spacing)
        # 使用实际墨水上下界，避免 ascender（如 H、l 顶部）被裁切
        content_h = (content_y_max - content_y_min) + 2 * stroke_width
        content_w = tw + 2 * stroke_width
        shadow_ew = abs(shadow_offset_x) + 2 * shadow_blur
        shadow_eh = abs(shadow_offset_y) + 2 * shadow_blur
        block_w = content_w + shadow_ew
        block_h = content_h + shadow_eh
        if padding_mode == "Standard":
            canvas_w = block_w + margin_left + margin_right
            canvas_h = block_h + margin_top + margin_bottom
        else:
            canvas_w, canvas_h = block_w, block_h
            margin_left = margin_right = margin_top = margin_bottom = 0

        canvas_w += 2
        canvas_h += 2
        margin_left += 1
        margin_top += 1

        if canvas_mode == "Fixed Size":
            canvas_w = max(canvas_w, fixed_width)
            canvas_h = max(canvas_h, fixed_height)

        offset_x = max(0, -shadow_offset_x)
        offset_y = max(0, -shadow_offset_y)
        # 首行绘制原点：使整块内容上边界落在 margin_top + offset_y，避免顶部被裁
        if vertical_align == "Top":
            base_y = margin_top + offset_y - content_y_min
        elif vertical_align == "Bottom":
            base_y = canvas_h - margin_bottom - content_y_max - 2 * stroke_width - 1
        else:
            base_y = margin_top + (canvas_h - margin_top - margin_bottom - content_h) // 2 - content_y_min
        if align == "Left":
            base_x = margin_left + offset_x
        elif align == "Right":
            base_x = canvas_w - margin_right - content_w - 1
        else:
            base_x = margin_left + (canvas_w - margin_left - margin_right - content_w) // 2

        out = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(out)

        fill_rgba = _parse_color(fill_color)
        stroke_rgba = _parse_color(stroke_color)
        shadow_rgba = _parse_color(shadow_color)
        fill_pil = _hex_to_pil_color(fill_rgba)
        stroke_pil = _hex_to_pil_color(stroke_rgba)
        shadow_pil = _hex_to_pil_color(shadow_rgba)

        def _draw_line(dc: ImageDraw.ImageDraw, line: str, x0: int, y0: int, fill_pil_tuple, stroke_w: int, stroke_pil_tuple):
            if letter_spacing != 0 and line:
                x = x0
                for c in line:
                    cb = draw_tmp.textbbox((0, 0), c, font=font)
                    cw = cb[2] - cb[0]
                    dc.text((x, y0), c, font=font, fill=fill_pil_tuple, stroke_width=stroke_w, stroke_fill=stroke_pil_tuple)
                    x += cw + letter_spacing
            else:
                dc.text((x0, y0), line, font=font, fill=fill_pil_tuple, stroke_width=stroke_w, stroke_fill=stroke_pil_tuple)

        # 1) 投影层：单独图层绘制后模糊再叠上去
        if shadow_blur > 0 or shadow_offset_x != 0 or shadow_offset_y != 0:
            shadow_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
            draw_shadow = ImageDraw.Draw(shadow_layer)
            y_cur = base_y + shadow_offset_y
            for i, line in enumerate(lines):
                if i > 0:
                    y_cur += line_spacing
                lb = line_bboxes[i]
                line_h = lb[3] - lb[1]
                lw = lb[2] - lb[0]
                if align == "Center":
                    x_line = base_x + shadow_offset_x + (tw - lw) // 2
                elif align == "Right":
                    x_line = base_x + shadow_offset_x + (tw - lw)
                else:
                    x_line = base_x + shadow_offset_x
                _draw_line(draw_shadow, line, x_line, y_cur, shadow_pil, 0, shadow_pil)
                y_cur += line_h
            if shadow_blur > 0:
                shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=float(shadow_blur)))
            out = Image.alpha_composite(out, shadow_layer)

        # 2) 主体文字（填充 + 描边）
        draw = ImageDraw.Draw(out)
        y_cur = base_y
        for i, line in enumerate(lines):
            if i > 0:
                y_cur += line_spacing
            lb = line_bboxes[i]
            lw = lb[2] - lb[0]
            line_h = lb[3] - lb[1]
            if align == "Center":
                x_line = base_x + (tw - lw) // 2
            elif align == "Right":
                x_line = base_x + (tw - lw)
            else:
                x_line = base_x
            _draw_line(draw, line, x_line, y_cur, fill_pil, stroke_width, stroke_pil)
            y_cur += line_h

        # STITCH_INFO：宽度、高度、基线位置等（设计：方便下游拼接）
        stitch_info = {
            "width": canvas_w,
            "height": canvas_h,
            "base_x": int(base_x),
            "base_y": int(base_y),
        }
        stitch_info_str = json.dumps(stitch_info, ensure_ascii=False)

        # 输出：RGBA 0..1、MASK（Alpha）、STITCH_INFO（JSON 字符串）
        rgba = utils.pil_to_numpy_float(out)
        img_t = torch.from_numpy(rgba).float().unsqueeze(0)
        mask_t = torch.from_numpy(rgba[..., 3].copy()).float().unsqueeze(0)
        return (img_t, mask_t, stitch_info_str)
