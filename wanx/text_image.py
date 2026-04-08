"""
TextImage 文字图像节点
生成带样式的文字图像，支持渐变色、竖排文字
"""

import torch
import numpy as np
import json
import os
import platform
from typing import List, Tuple, Dict, Any, Optional
from PIL import Image, ImageDraw, ImageFont


class TextImage:
    """文字图像生成节点"""
    
    CATEGORY = "昊然"
    FUNCTION = "generate_text_image"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("图像", "蒙版", "元数据")
    
    # 字体缓存
    _font_cache = {}
    _font_list_cache = None
    _font_paths_cache = {}
    
    @classmethod
    def INPUT_TYPES(cls):
        font_list = cls._get_system_fonts()
        
        return {
            "required": {
                # 文本输入
                "文本": ("STRING", {"default": "Hello 你好", "multiline": True}),
                
                # 最大字数限制
                "启用字数限制": ("BOOLEAN", {"default": False}),
                "最大字数": ("INT", {"default": 20, "min": 1, "max": 1000}),
                
                # 字体设置
                "字体": (font_list, {"default": font_list[0] if font_list else ""}),
                "字号": ("INT", {"default": 48, "min": 8, "max": 500}),
                
                # 排列方向
                "排列方向": (["横排", "竖排"], {"default": "横排"}),
                
                # 对齐方式
                "对齐方式": (["左对齐", "居中", "右对齐"], {"default": "居中"}),
                
                # 间距
                "字间距": ("INT", {"default": 0, "min": -50, "max": 200}),
                "行间距": ("INT", {"default": 0, "min": -50, "max": 200}),
                
                # 边距
                "上边距": ("INT", {"default": 20, "min": 0, "max": 500}),
                "下边距": ("INT", {"default": 20, "min": 0, "max": 500}),
                "左边距": ("INT", {"default": 20, "min": 0, "max": 500}),
                "右边距": ("INT", {"default": 20, "min": 0, "max": 500}),
                
                # 画布模式
                "固定画布": ("BOOLEAN", {"default": False}),
                "画布宽度": ("INT", {"default": 512, "min": 64, "max": 4096}),
                "画布高度": ("INT", {"default": 512, "min": 64, "max": 4096}),
                
                # 字体颜色
                "颜色模式": (["纯色", "水平渐变", "垂直渐变"], {"default": "纯色"}),
                "字体颜色": ("STRING", {"default": "#FFFFFF"}),
                "渐变结束色": ("STRING", {"default": "#0080FF"}),
            },
        }
    
    @classmethod
    def _get_system_fonts(cls) -> List[str]:
        """获取系统字体列表"""
        if cls._font_list_cache is not None:
            return cls._font_list_cache
        
        system = platform.system()
        
        if system == "Windows":
            font_dirs = [
                os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts"),
                os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
            ]
        elif system == "Darwin":  # macOS
            font_dirs = [
                "/System/Library/Fonts",
                "/Library/Fonts",
                os.path.expanduser("~/Library/Fonts"),
            ]
        else:  # Linux
            font_dirs = [
                "/usr/share/fonts",
                "/usr/local/share/fonts",
                os.path.expanduser("~/.fonts"),
            ]
        
        font_extensions = (".ttf", ".otf", ".TTF", ".OTF")
        fonts = {}
        
        for font_dir in font_dirs:
            if not os.path.exists(font_dir):
                continue
            
            for root, dirs, files in os.walk(font_dir):
                for file in files:
                    if file.endswith(font_extensions):
                        font_path = os.path.join(root, file)
                        font_name = os.path.splitext(file)[0]
                        # 避免重复
                        if font_name not in fonts:
                            fonts[font_name] = font_path
        
        # 缓存路径
        cls._font_paths_cache = fonts
        
        # 按名称排序
        sorted_fonts = sorted(fonts.keys())
        
        if not sorted_fonts:
            sorted_fonts = ["Arial"]
        
        cls._font_list_cache = sorted_fonts
        return sorted_fonts
    
    @classmethod
    def _get_font_path(cls, font_name: str) -> Optional[str]:
        """获取字体文件路径"""
        # 确保缓存已初始化
        if not cls._font_paths_cache:
            cls._get_system_fonts()
        
        return cls._font_paths_cache.get(font_name)
    
    def _get_font(self, font_name: str, font_size: int) -> ImageFont.FreeTypeFont:
        """获取字体对象（带缓存）"""
        cache_key = (font_name, font_size)
        
        if cache_key in self._font_cache:
            return self._font_cache[cache_key]
        
        font_path = self._get_font_path(font_name)
        
        if font_path and os.path.exists(font_path):
            try:
                font = ImageFont.truetype(font_path, font_size)
            except Exception:
                font = ImageFont.load_default()
        else:
            try:
                font = ImageFont.truetype(font_name, font_size)
            except Exception:
                font = ImageFont.load_default()
        
        self._font_cache[cache_key] = font
        return font
    
    def _parse_color(self, color_str: str) -> Tuple[int, int, int, int]:
        """解析颜色字符串，返回 RGBA (0-255)"""
        color_str = color_str.strip()
        if color_str.startswith("#"):
            color_str = color_str[1:]
        
        try:
            if len(color_str) == 6:
                r = int(color_str[0:2], 16)
                g = int(color_str[2:4], 16)
                b = int(color_str[4:6], 16)
                return (r, g, b, 255)
            elif len(color_str) == 8:
                r = int(color_str[0:2], 16)
                g = int(color_str[2:4], 16)
                b = int(color_str[4:6], 16)
                a = int(color_str[6:8], 16)
                return (r, g, b, a)
        except:
            pass
        return (255, 255, 255, 255)
    
    def _count_text_length(self, text: str) -> float:
        """
        计算文本的等效字数
        规则：数字、字母2个算1个汉字
        """
        count = 0.0
        for char in text:
            if char == '\n':
                continue
            if ord(char) < 128:  # ASCII字符
                count += 0.5
            else:  # 汉字等
                count += 1.0
        return count
    
    def _truncate_text(self, text: str, max_chars: int) -> str:
        """截断文本到指定的等效字数"""
        result = []
        current_count = 0.0
        
        for char in text:
            if char == '\n':
                result.append(char)
                continue
            
            if ord(char) < 128:
                char_weight = 0.5
            else:
                char_weight = 1.0
            
            if current_count + char_weight <= max_chars:
                result.append(char)
                current_count += char_weight
            else:
                break
        
        return ''.join(result)
    
    def _calculate_text_size_horizontal(
        self,
        lines: List[str],
        font: ImageFont.FreeTypeFont,
        letter_spacing: int,
        line_spacing: int,
    ) -> Tuple[int, int, List[Tuple[int, int]]]:
        """计算横排文字尺寸"""
        # 使用 getmetrics 获取正确的行高
        ascent, descent = font.getmetrics()
        line_height = ascent + descent
        
        line_widths = []
        
        for line in lines:
            if not line:
                line_widths.append(0)
                continue
            
            total_width = 0
            for i, char in enumerate(line):
                bbox = font.getbbox(char)
                char_width = bbox[2] - bbox[0]
                total_width += char_width
                if i < len(line) - 1:
                    total_width += letter_spacing
            
            line_widths.append(total_width)
        
        max_width = max(line_widths) if line_widths else 0
        total_height = line_height * len(lines) + line_spacing * (len(lines) - 1) if lines else 0
        
        line_sizes = [(w, line_height) for w in line_widths]
        
        return max_width, total_height, line_sizes
    
    def _calculate_text_size_vertical(
        self,
        lines: List[str],
        font: ImageFont.FreeTypeFont,
        letter_spacing: int,
        line_spacing: int,
    ) -> Tuple[int, int, List[Tuple[int, int]]]:
        """计算竖排文字尺寸"""
        ascent, descent = font.getmetrics()
        char_height = ascent + descent
        
        col_widths = []
        col_heights = []
        
        for line in lines:
            if not line:
                bbox = font.getbbox("A")
                w = bbox[2] - bbox[0]
                col_widths.append(w)
                col_heights.append(0)
                continue
            
            # 计算每列高度
            total_height = char_height * len(line) + letter_spacing * (len(line) - 1)
            max_char_width = 0
            
            for char in line:
                bbox = font.getbbox(char)
                char_width = bbox[2] - bbox[0]
                max_char_width = max(max_char_width, char_width)
            
            col_widths.append(max_char_width)
            col_heights.append(total_height)
        
        total_width = sum(col_widths) + line_spacing * (len(lines) - 1) if lines else 0
        max_height = max(col_heights) if col_heights else 0
        
        col_sizes = list(zip(col_widths, col_heights))
        
        return total_width, max_height, col_sizes
    
    def _create_gradient(
        self,
        width: int,
        height: int,
        color1: Tuple[int, int, int, int],
        color2: Tuple[int, int, int, int],
        direction: str,
    ) -> Image.Image:
        """创建渐变图像"""
        gradient = Image.new("RGBA", (width, height))
        pixels = gradient.load()
        
        if direction == "水平渐变":
            for x in range(width):
                ratio = x / max(width - 1, 1)
                r = int(color1[0] + (color2[0] - color1[0]) * ratio)
                g = int(color1[1] + (color2[1] - color1[1]) * ratio)
                b = int(color1[2] + (color2[2] - color1[2]) * ratio)
                a = int(color1[3] + (color2[3] - color1[3]) * ratio)
                for y in range(height):
                    pixels[x, y] = (r, g, b, a)
        else:  # 垂直渐变
            for y in range(height):
                ratio = y / max(height - 1, 1)
                r = int(color1[0] + (color2[0] - color1[0]) * ratio)
                g = int(color1[1] + (color2[1] - color1[1]) * ratio)
                b = int(color1[2] + (color2[2] - color1[2]) * ratio)
                a = int(color1[3] + (color2[3] - color1[3]) * ratio)
                for x in range(width):
                    pixels[x, y] = (r, g, b, a)
        
        return gradient
    
    def _draw_text_horizontal(
        self,
        draw: ImageDraw.Draw,
        text: str,
        font: ImageFont.FreeTypeFont,
        x: int,
        y: int,
        letter_spacing: int,
        color: Tuple[int, int, int, int],
    ):
        """绘制横排文字"""
        current_x = x
        for char in text:
            draw.text((current_x, y), char, font=font, fill=color)
            bbox = font.getbbox(char)
            char_width = bbox[2] - bbox[0]
            current_x += char_width + letter_spacing
    
    def _draw_text_vertical(
        self,
        draw: ImageDraw.Draw,
        text: str,
        font: ImageFont.FreeTypeFont,
        x: int,
        y: int,
        letter_spacing: int,
        color: Tuple[int, int, int, int],
    ):
        """绘制竖排文字"""
        ascent, descent = font.getmetrics()
        char_height = ascent + descent
        
        current_y = y
        for char in text:
            draw.text((x, current_y), char, font=font, fill=color)
            current_y += char_height + letter_spacing
    
    def generate_text_image(
        self,
        文本: str,
        启用字数限制: bool,
        最大字数: int,
        字体: str,
        字号: int,
        排列方向: str,
        对齐方式: str,
        字间距: int,
        行间距: int,
        上边距: int,
        下边距: int,
        左边距: int,
        右边距: int,
        固定画布: bool,
        画布宽度: int,
        画布高度: int,
        颜色模式: str,
        字体颜色: str,
        渐变结束色: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """生成文字图像"""
        
        # 应用字数限制
        if 启用字数限制:
            文本 = self._truncate_text(文本, 最大字数)
        
        # 获取字体
        font = self._get_font(字体, 字号)
        
        # 解析颜色
        fill_color = self._parse_color(字体颜色)
        gradient_end_color = self._parse_color(渐变结束色)
        
        # 分行
        lines = 文本.split('\n')
        
        # 计算文字尺寸
        if 排列方向 == "横排":
            text_width, text_height, line_sizes = self._calculate_text_size_horizontal(
                lines, font, 字间距, 行间距
            )
        else:
            text_width, text_height, line_sizes = self._calculate_text_size_vertical(
                lines, font, 字间距, 行间距
            )
        
        # 计算画布尺寸
        if 固定画布:
            canvas_width = 画布宽度
            canvas_height = 画布高度
        else:
            canvas_width = text_width + 左边距 + 右边距
            canvas_height = text_height + 上边距 + 下边距
        
        canvas_width = max(1, canvas_width)
        canvas_height = max(1, canvas_height)
        
        # 创建画布
        canvas = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
        
        # 内容区域
        content_area_x = 左边距
        content_area_y = 上边距
        content_area_width = canvas_width - 左边距 - 右边距
        content_area_height = canvas_height - 上边距 - 下边距
        
        # 计算起始位置
        if 排列方向 == "横排":
            if 对齐方式 == "左对齐":
                start_x = content_area_x
            elif 对齐方式 == "右对齐":
                start_x = content_area_x + content_area_width - text_width
            else:
                start_x = content_area_x + (content_area_width - text_width) // 2
            start_y = content_area_y + (content_area_height - text_height) // 2
        else:
            start_x = content_area_x + (content_area_width - text_width) // 2
            if 对齐方式 == "左对齐":
                start_y = content_area_y
            elif 对齐方式 == "右对齐":
                start_y = content_area_y + content_area_height - text_height
            else:
                start_y = content_area_y + (content_area_height - text_height) // 2
        
        # 创建填充层
        fill_layer = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
        fill_draw = ImageDraw.Draw(fill_layer)
        
        # 绘制文字
        if 颜色模式 == "纯色":
            self._render_text(
                fill_draw, lines, line_sizes, font,
                start_x, start_y, 排列方向, 对齐方式,
                字间距, 行间距, fill_color, text_width
            )
        else:
            # 渐变：先用白色绘制
            white = (255, 255, 255, 255)
            self._render_text(
                fill_draw, lines, line_sizes, font,
                start_x, start_y, 排列方向, 对齐方式,
                字间距, 行间距, white, text_width
            )
            
            # 创建渐变
            gradient = self._create_gradient(
                canvas_width, canvas_height,
                fill_color, gradient_end_color, 颜色模式
            )
            
            # 用文字alpha作为遮罩
            fill_layer = Image.composite(
                gradient,
                Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0)),
                fill_layer
            )
        
        canvas = Image.alpha_composite(canvas, fill_layer)
        
        # 生成蒙版
        canvas_np = np.array(canvas).astype(np.float32) / 255.0
        mask = canvas_np[:, :, 3]
        
        # 转换为 tensor
        output_tensor = torch.from_numpy(canvas_np).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        
        # 元数据
        metadata = {
            "width": canvas_width,
            "height": canvas_height,
            "text_width": text_width,
            "text_height": text_height,
            "font": 字体,
            "font_size": 字号,
            "direction": 排列方向,
            "align": 对齐方式,
            "text_length": self._count_text_length(文本),
        }
        
        return (output_tensor, mask_tensor, json.dumps(metadata, ensure_ascii=False, indent=2))
    
    def _render_text(
        self,
        draw: ImageDraw.Draw,
        lines: List[str],
        line_sizes: List[Tuple[int, int]],
        font: ImageFont.FreeTypeFont,
        start_x: int,
        start_y: int,
        direction: str,
        align: str,
        letter_spacing: int,
        line_spacing: int,
        color: Tuple[int, int, int, int],
        total_width: int,
    ):
        """渲染文字内容"""
        if direction == "横排":
            current_y = start_y
            for i, (line, (line_width, line_height)) in enumerate(zip(lines, line_sizes)):
                if align == "左对齐":
                    line_x = start_x
                elif align == "右对齐":
                    line_x = start_x + total_width - line_width
                else:
                    line_x = start_x + (total_width - line_width) // 2
                
                self._draw_text_horizontal(draw, line, font, line_x, current_y, letter_spacing, color)
                current_y += line_height + line_spacing
        else:
            # 竖排（从右到左排列）
            current_x = start_x + sum(s[0] for s in line_sizes) + line_spacing * (len(lines) - 1)
            
            for i, (line, (col_width, col_height)) in enumerate(zip(lines, line_sizes)):
                current_x -= col_width
                self._draw_text_vertical(draw, line, font, current_x, start_y, letter_spacing, color)
                current_x -= line_spacing
