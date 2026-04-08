"""
ImageStitch 节点实现
把一组图片按方向拼接成一张，支持覆盖模式和智能多层蒙版流
"""

import torch
import numpy as np
import cv2
import json
from typing import List, Tuple, Dict, Any, Optional
from scipy.ndimage import gaussian_filter


class ImageStitch:
    """高级图片拼接节点"""
    
    CATEGORY = "昊然"
    FUNCTION = "stitch_images"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "MASK", "MASK", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("图像", "索引蒙版", "蒙版预览", "图像1蒙版", "图像2蒙版", "图像3蒙版", "图像4蒙版", "布局JSON")
    
    # 高对比预览颜色
    PREVIEW_COLORS = [
        [0, 0, 0],       # 0: 背景黑色
        [255, 0, 0],     # 1: 红
        [0, 255, 0],     # 2: 绿
        [0, 0, 255],     # 3: 蓝
        [255, 255, 0],   # 4: 黄
        [255, 0, 255],   # 5: 品红
        [0, 255, 255],   # 6: 青
        [255, 128, 0],   # 7: 橙
        [128, 0, 255],   # 8: 紫
        [0, 128, 255],   # 9: 天蓝
        [255, 128, 128], # 10: 浅红
        [128, 255, 128], # 11: 浅绿
    ]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # A. 图像 - 第一张必须
                "图像1": ("IMAGE",),
                
                # B. 方向与模式
                "拼接方向": (["左", "右", "上", "下"], {"default": "右"}),
                "拼接模式": (["普通拼接", "覆盖模式"], {"default": "普通拼接"}),
                
                # C. 尺寸策略
                "匹配尺寸": ("BOOLEAN", {"default": True}),
                "参考图索引": ("INT", {"default": 1, "min": 1, "max": 4}),
                "匹配规则": (["自动", "匹配宽度", "匹配高度", "同时匹配", "不匹配"],
                              {"default": "自动"}),
                "插值方式": (["最近邻", "双线性", "双三次", "Lanczos"],
                                 {"default": "双三次"}),
                
                # D. 布局
                "间距": ("INT", {"default": 0, "min": -1000, "max": 1000}),
                "边距": ("INT", {"default": 0, "min": 0, "max": 500}),
                "水平对齐": (["左对齐", "居中", "右对齐"], {"default": "居中"}),
                "垂直对齐": (["顶部", "居中", "底部"], {"default": "居中"}),
                "对齐基准": (["画布", "参考图"], {"default": "画布"}),
                
                # E. 背景
                "背景模式": (["透明", "纯色"], {"default": "透明"}),
                "背景颜色": ("STRING", {"default": "#000000"}),
                
                # F. 样式 - 圆角
                "圆角半径": ("INT", {"default": 0, "min": 0, "max": 500}),
                "自适应圆角": ("BOOLEAN", {"default": False}),
                
                # G. 覆盖模式专用
                "X偏移": ("INT", {"default": 0, "min": -2000, "max": 2000}),
                "Y偏移": ("INT", {"default": 0, "min": -2000, "max": 2000}),
                "绝对坐标模式": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                # 可选图像输入
                "图像2": ("IMAGE",),
                "图像3": ("IMAGE",),
                "图像4": ("IMAGE",),
                # 上游蒙版流
                "索引蒙版": ("MASK",),
            }
        }
    
    # 方向映射（用户修正后的版本）
    DIRECTION_MAP = {
        "右": "LEFT_TO_RIGHT",   # 右 = 图像从左到右排列（图1在左，图2在右）
        "左": "RIGHT_TO_LEFT",   # 左 = 图像从右到左排列
        "下": "TOP_TO_BOTTOM",   # 下 = 图像从上到下排列
        "上": "BOTTOM_TO_TOP",   # 上 = 图像从下到上排列
    }
    
    # 匹配规则映射
    MATCH_RULE_MAP = {
        "自动": "AUTO",
        "匹配宽度": "MATCH_WIDTH",
        "匹配高度": "MATCH_HEIGHT",
        "同时匹配": "MATCH_BOTH",
        "不匹配": "NONE",
    }
    
    # 插值方式映射
    INTERPOLATION_MAP = {
        "最近邻": cv2.INTER_NEAREST,
        "双线性": cv2.INTER_LINEAR,
        "双三次": cv2.INTER_CUBIC,
        "Lanczos": cv2.INTER_LANCZOS4,
    }
    
    # 水平对齐映射
    ALIGN_X_MAP = {
        "左对齐": "LEFT",
        "居中": "CENTER",
        "右对齐": "RIGHT",
    }
    
    # 垂直对齐映射
    ALIGN_Y_MAP = {
        "顶部": "TOP",
        "居中": "MIDDLE",
        "底部": "BOTTOM",
    }
    
    def stitch_images(
        self,
        图像1: torch.Tensor,
        拼接方向: str,
        拼接模式: str,
        匹配尺寸: bool,
        参考图索引: int,
        匹配规则: str,
        插值方式: str,
        间距: int,
        边距: int,
        水平对齐: str,
        垂直对齐: str,
        对齐基准: str,
        背景模式: str,
        背景颜色: str,
        圆角半径: int,
        自适应圆角: bool,
        X偏移: int,
        Y偏移: int,
        绝对坐标模式: bool,
        图像2: Optional[torch.Tensor] = None,
        图像3: Optional[torch.Tensor] = None,
        图像4: Optional[torch.Tensor] = None,
        索引蒙版: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        """执行图片拼接"""
        
        # 转换中文参数为内部值
        direction = self.DIRECTION_MAP.get(拼接方向, "LEFT_TO_RIGHT")
        match_rule = self.MATCH_RULE_MAP.get(匹配规则, "AUTO")
        interpolation = self.INTERPOLATION_MAP.get(插值方式, cv2.INTER_CUBIC)
        align_x = self.ALIGN_X_MAP.get(水平对齐, "CENTER")
        align_y = self.ALIGN_Y_MAP.get(垂直对齐, "MIDDLE")
        
        # 收集所有输入图像
        input_images = [图像1]
        if 图像2 is not None:
            input_images.append(图像2)
        if 图像3 is not None:
            input_images.append(图像3)
        if 图像4 is not None:
            input_images.append(图像4)
        
        # Step 0: 将所有输入图像转换为 RGBA numpy数组
        image_list = []
        for img_tensor in input_images:
            rgba_images = self._tensor_to_rgba_list(img_tensor)
            image_list.extend(rgba_images)
        
        n_images = len(image_list)
        
        if n_images == 0:
            raise ValueError("没有输入图片")
        
        # 确保 ref_index 有效
        ref_index = min(参考图索引 - 1, n_images - 1)
        ref_index = max(0, ref_index)
        
        # Step 1: 匹配尺寸
        if 匹配尺寸 and match_rule != "NONE":
            image_list = self._match_sizes(
                image_list, ref_index, match_rule, direction, interpolation
            )
        
        # 计算实际圆角
        actual_radii = []
        for img in image_list:
            h, w = img.shape[:2]
            if 自适应圆角 and 圆角半径 > 0:
                base_size = 375
                min_dim = min(w, h)
                actual_radius = int(圆角半径 * min_dim / base_size)
            else:
                actual_radius = 圆角半径
            actual_radii.append(actual_radius)
        
        # Step 2: 应用圆角
        if any(r > 0 for r in actual_radii):
            for i, (img, radius) in enumerate(zip(image_list, actual_radii)):
                if radius > 0:
                    corner_alpha = self._create_rounded_rect_alpha_sdf(
                        img.shape[1], img.shape[0], radius
                    )
                    image_list[i][:, :, 3] = img[:, :, 3] * corner_alpha
        
        # 根据模式执行不同的拼接逻辑
        if 拼接模式 == "覆盖模式":
            result = self._stitch_overlay_mode(
                image_list, X偏移, Y偏移, 绝对坐标模式,
                背景模式, 背景颜色, 索引蒙版
            )
        else:
            result = self._stitch_normal_mode(
                image_list, direction, 间距, 边距,
                align_x, align_y, 对齐基准, ref_index,
                背景模式, 背景颜色, 索引蒙版
            )
        
        canvas, index_mask, positions, canvas_w, canvas_h = result
        
        # 生成蒙版预览
        preview = self._create_mask_preview(index_mask)
        
        # 生成单独的图层蒙版（二值）
        layer_masks = []
        for i in range(4):
            idx = i + 1
            layer_mask = (index_mask == idx).astype(np.float32)
            layer_masks.append(layer_mask)
        
        # 构建 layout_json
        layout_json = self._build_layout_json(
            canvas_w, canvas_h, 背景模式, 拼接方向, 间距, 边距,
            positions, image_list, actual_radii
        )
        
        # 转换为 tensor
        output_tensor = torch.from_numpy(canvas).unsqueeze(0).float()
        
        # 索引蒙版归一化
        index_mask_normalized = index_mask.astype(np.float32) / 255.0
        index_mask_tensor = torch.from_numpy(index_mask_normalized).unsqueeze(0).float()
        
        preview_tensor = torch.from_numpy(preview).unsqueeze(0).float()
        
        mask_tensors = []
        for mask in layer_masks:
            mask_tensors.append(torch.from_numpy(mask).unsqueeze(0).float())
        
        return (
            output_tensor,
            index_mask_tensor,
            preview_tensor,
            mask_tensors[0],
            mask_tensors[1],
            mask_tensors[2],
            mask_tensors[3],
            json.dumps(layout_json, ensure_ascii=False, indent=2)
        )
    
    def _stitch_normal_mode(
        self,
        images: List[np.ndarray],
        direction: str,
        gap: int,
        padding: int,
        align_x: str,
        align_y: str,
        align_basis: str,
        ref_index: int,
        background_mode: str,
        background_color: str,
        input_mask: Optional[torch.Tensor],
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], int, int]:
        """普通拼接模式"""
        n = len(images)
        sizes = [(img.shape[1], img.shape[0]) for img in images]  # (w, h)
        
        is_horizontal = direction in ["LEFT_TO_RIGHT", "RIGHT_TO_LEFT"]
        is_reversed = direction in ["RIGHT_TO_LEFT", "BOTTOM_TO_TOP"]
        
        # 计算画布尺寸
        if is_horizontal:
            total_main = sum(s[0] for s in sizes) + gap * (n - 1)
            max_cross = max(s[1] for s in sizes)
            canvas_w = total_main + 2 * padding
            canvas_h = max_cross + 2 * padding
        else:
            total_main = sum(s[1] for s in sizes) + gap * (n - 1)
            max_cross = max(s[0] for s in sizes)
            canvas_w = max_cross + 2 * padding
            canvas_h = total_main + 2 * padding
        
        # 计算每张图的位置
        positions = []
        if is_horizontal:
            if is_reversed:
                main_pos = canvas_w - padding - sizes[0][0]
            else:
                main_pos = padding
            
            for i, (tw, th) in enumerate(sizes):
                if is_reversed and i > 0:
                    main_pos -= gap + tw
                
                x = main_pos
                
                if align_basis == "画布":
                    y = self._calc_cross_position(th, max_cross, align_y, padding, "vertical")
                else:
                    ref_h = sizes[ref_index][1]
                    ref_pos = self._calc_cross_position(ref_h, max_cross, align_y, padding, "vertical")
                    y = self._calc_cross_position_ref(th, ref_h, ref_pos, align_y)
                
                positions.append((x, y))
                
                if not is_reversed:
                    main_pos += tw + gap
        else:
            if is_reversed:
                main_pos = canvas_h - padding - sizes[0][1]
            else:
                main_pos = padding
            
            for i, (tw, th) in enumerate(sizes):
                if is_reversed and i > 0:
                    main_pos -= gap + th
                
                y = main_pos
                
                if align_basis == "画布":
                    x = self._calc_cross_position(tw, max_cross, align_x, padding, "horizontal")
                else:
                    ref_w = sizes[ref_index][0]
                    ref_pos = self._calc_cross_position(ref_w, max_cross, align_x, padding, "horizontal")
                    x = self._calc_cross_position_ref(tw, ref_w, ref_pos, align_x)
                
                positions.append((x, y))
                
                if not is_reversed:
                    main_pos += th + gap
        
        # 创建画布
        canvas = self._create_canvas(canvas_w, canvas_h, background_mode, background_color)
        
        # 创建索引蒙版
        index_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        
        # 处理上游蒙版
        max_existing_index = 0
        if input_mask is not None:
            max_existing_index = self._get_max_layer_index(input_mask)
            # 将上游蒙版"印"到新画布上（第一张图的位置）
            if len(positions) > 0:
                x0, y0 = positions[0]
                img0_h, img0_w = images[0].shape[:2]
                upstream_mask = self._denormalize_index_mask(input_mask)
                
                # 如果上游蒙版尺寸不同，需要缩放
                if upstream_mask.shape != (img0_h, img0_w):
                    upstream_mask = cv2.resize(
                        upstream_mask, (img0_w, img0_h),
                        interpolation=cv2.INTER_NEAREST
                    )
                
                # 印到新画布
                self._stamp_mask(index_mask, upstream_mask, x0, y0)
        
        # 逐张合成
        for i, (img, pos) in enumerate(zip(images, positions)):
            x, y = pos
            
            # 计算图层索引
            if i == 0 and input_mask is not None:
                # 图像1保留上游蒙版的索引
                layer_idx = None  # 不覆盖
            else:
                layer_idx = max_existing_index + (i + 1 if input_mask is None else i)
            
            # Alpha合成
            canvas = self._alpha_composite(canvas, img, x, y)
            
            # 更新索引蒙版
            if layer_idx is not None:
                h, w = img.shape[:2]
                alpha = img[:, :, 3]
                
                # 计算裁剪区域
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(canvas_w, x + w), min(canvas_h, y + h)
                sx1, sy1 = x1 - x, y1 - y
                sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
                
                if x2 > x1 and y2 > y1:
                    alpha_region = alpha[sy1:sy2, sx1:sx2]
                    # 新图层覆盖旧图层
                    index_mask[y1:y2, x1:x2] = np.where(
                        alpha_region > 0,
                        layer_idx,
                        index_mask[y1:y2, x1:x2]
                    )
        
        return canvas, index_mask, positions, canvas_w, canvas_h
    
    def _stitch_overlay_mode(
        self,
        images: List[np.ndarray],
        x_offset: int,
        y_offset: int,
        absolute_coords: bool,
        background_mode: str,
        background_color: str,
        input_mask: Optional[torch.Tensor],
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], int, int]:
        """覆盖模式：图片叠加在一起"""
        if len(images) == 0:
            raise ValueError("没有输入图片")
        
        # 以图像1为底
        base_img = images[0]
        base_h, base_w = base_img.shape[:2]
        
        # 计算画布尺寸（需要容纳所有图像）
        min_x, min_y = 0, 0
        max_x, max_y = base_w, base_h
        
        positions = [(0, 0)]
        
        for i, img in enumerate(images[1:], start=1):
            h, w = img.shape[:2]
            
            if absolute_coords:
                x, y = x_offset, y_offset
            else:
                # 累积偏移
                x = x_offset * i
                y = y_offset * i
            
            positions.append((x, y))
            
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x + w)
            max_y = max(max_y, y + h)
        
        canvas_w = max_x - min_x
        canvas_h = max_y - min_y
        
        # 调整位置偏移
        offset_x = -min_x
        offset_y = -min_y
        positions = [(x + offset_x, y + offset_y) for x, y in positions]
        
        # 创建画布
        canvas = self._create_canvas(canvas_w, canvas_h, background_mode, background_color)
        
        # 创建索引蒙版
        index_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        
        # 处理上游蒙版
        max_existing_index = 0
        if input_mask is not None:
            max_existing_index = self._get_max_layer_index(input_mask)
            x0, y0 = positions[0]
            img0_h, img0_w = images[0].shape[:2]
            upstream_mask = self._denormalize_index_mask(input_mask)
            
            if upstream_mask.shape != (img0_h, img0_w):
                upstream_mask = cv2.resize(
                    upstream_mask, (img0_w, img0_h),
                    interpolation=cv2.INTER_NEAREST
                )
            
            self._stamp_mask(index_mask, upstream_mask, x0, y0)
        
        # 逐张合成
        for i, (img, pos) in enumerate(zip(images, positions)):
            x, y = pos
            
            if i == 0 and input_mask is not None:
                layer_idx = None
            else:
                layer_idx = max_existing_index + (i + 1 if input_mask is None else i)
            
            canvas = self._alpha_composite(canvas, img, x, y)
            
            if layer_idx is not None:
                h, w = img.shape[:2]
                alpha = img[:, :, 3]
                
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(canvas_w, x + w), min(canvas_h, y + h)
                sx1, sy1 = x1 - x, y1 - y
                sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
                
                if x2 > x1 and y2 > y1:
                    alpha_region = alpha[sy1:sy2, sx1:sx2]
                    index_mask[y1:y2, x1:x2] = np.where(
                        alpha_region > 0,
                        layer_idx,
                        index_mask[y1:y2, x1:x2]
                    )
        
        return canvas, index_mask, positions, canvas_w, canvas_h
    
    # ==================== 辅助方法 ====================
    
    def _tensor_to_rgba_list(self, images: torch.Tensor) -> List[np.ndarray]:
        """将 tensor 转换为 RGBA numpy 数组列表"""
        images_np = images.cpu().numpy()
        result = []
        
        for i in range(images_np.shape[0]):
            img = images_np[i].copy()
            
            if img.shape[2] == 3:
                alpha = np.ones((img.shape[0], img.shape[1], 1), dtype=img.dtype)
                img = np.concatenate([img, alpha], axis=2)
            
            result.append(img)
        
        return result
    
    def _parse_color(self, color_str: str) -> Tuple[float, float, float, float]:
        """解析颜色字符串 #RRGGBB 或 #RRGGBBAA"""
        color_str = color_str.strip()
        if color_str.startswith("#"):
            color_str = color_str[1:]
        
        try:
            if len(color_str) == 6:
                r = int(color_str[0:2], 16) / 255.0
                g = int(color_str[2:4], 16) / 255.0
                b = int(color_str[4:6], 16) / 255.0
                return (r, g, b, 1.0)
            elif len(color_str) == 8:
                r = int(color_str[0:2], 16) / 255.0
                g = int(color_str[2:4], 16) / 255.0
                b = int(color_str[4:6], 16) / 255.0
                a = int(color_str[6:8], 16) / 255.0
                return (r, g, b, a)
        except:
            pass
        return (0.0, 0.0, 0.0, 1.0)
    
    def _match_sizes(
        self,
        images: List[np.ndarray],
        ref_index: int,
        match_rule: str,
        direction: str,
        interpolation: int,
    ) -> List[np.ndarray]:
        """根据参考图匹配尺寸"""
        if len(images) <= 1:
            return images
        
        ref_img = images[ref_index]
        ref_h, ref_w = ref_img.shape[:2]
        
        if match_rule == "AUTO":
            is_horizontal = direction in ["LEFT_TO_RIGHT", "RIGHT_TO_LEFT"]
            effective_rule = "MATCH_HEIGHT" if is_horizontal else "MATCH_WIDTH"
        else:
            effective_rule = match_rule
        
        result = []
        for i, img in enumerate(images):
            if i == ref_index:
                result.append(img)
                continue
            
            h, w = img.shape[:2]
            target_w, target_h = w, h
            
            if effective_rule == "MATCH_HEIGHT":
                scale = ref_h / h
                target_h = ref_h
                target_w = int(w * scale)
            elif effective_rule == "MATCH_WIDTH":
                scale = ref_w / w
                target_w = ref_w
                target_h = int(h * scale)
            elif effective_rule == "MATCH_BOTH":
                target_w = ref_w
                target_h = ref_h
            
            if target_w != w or target_h != h:
                target_w = max(1, target_w)
                target_h = max(1, target_h)
                img = self._resize_rgba_premultiplied(img, (target_w, target_h), interpolation)
            
            result.append(img)
        
        return result
    
    def _resize_rgba_premultiplied(
        self, img: np.ndarray, new_size: Tuple[int, int], interpolation: int
    ) -> np.ndarray:
        """使用预乘Alpha缩放RGBA图像，避免黑边"""
        rgb = img[:, :, :3]
        alpha = img[:, :, 3:4]
        
        # 预乘
        premul_rgb = rgb * alpha
        
        # 分别缩放
        premul_rgb_resized = cv2.resize(premul_rgb, new_size, interpolation=interpolation)
        alpha_resized = cv2.resize(alpha, new_size, interpolation=interpolation)
        
        if len(alpha_resized.shape) == 2:
            alpha_resized = alpha_resized[:, :, np.newaxis]
        
        # 反预乘
        safe_alpha = np.maximum(alpha_resized, 1e-8)
        rgb_resized = premul_rgb_resized / safe_alpha
        
        # 合并
        result = np.concatenate([rgb_resized, alpha_resized], axis=2)
        return np.clip(result, 0, 1).astype(np.float32)
    
    def _create_rounded_rect_alpha_sdf(self, w: int, h: int, radius: int) -> np.ndarray:
        """使用SDF创建抗锯齿圆角矩形alpha mask"""
        if radius <= 0:
            return np.ones((h, w), dtype=np.float32)
        
        radius = min(radius, w // 2, h // 2)
        
        # 创建坐标网格
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        
        # 计算到最近边缘的距离
        dx = np.maximum(radius - x, x - (w - 1 - radius))
        dy = np.maximum(radius - y, y - (h - 1 - radius))
        
        # 只在角落区域计算
        in_corner = (dx > 0) & (dy > 0)
        
        # 计算到圆心的距离
        dist = np.zeros((h, w), dtype=np.float32)
        dist[in_corner] = np.sqrt(dx[in_corner]**2 + dy[in_corner]**2) - radius
        
        # 抗锯齿：1像素平滑过渡
        alpha = np.clip(0.5 - dist, 0.0, 1.0)
        return alpha
    
    def _calc_cross_position(
        self, size: int, max_size: int, align: str, padding: int, axis: str
    ) -> int:
        """计算副轴位置（相对画布）"""
        if axis == "vertical":
            if align == "TOP":
                return padding
            elif align == "BOTTOM":
                return padding + max_size - size
            else:
                return padding + (max_size - size) // 2
        else:
            if align == "LEFT":
                return padding
            elif align == "RIGHT":
                return padding + max_size - size
            else:
                return padding + (max_size - size) // 2
    
    def _calc_cross_position_ref(
        self, size: int, ref_size: int, ref_pos: int, align: str
    ) -> int:
        """计算副轴位置（相对参考图）"""
        if align in ["TOP", "LEFT"]:
            return ref_pos
        elif align in ["BOTTOM", "RIGHT"]:
            return ref_pos + ref_size - size
        else:
            return ref_pos + (ref_size - size) // 2
    
    def _create_canvas(
        self, w: int, h: int, background_mode: str, background_color: str
    ) -> np.ndarray:
        """创建画布"""
        canvas = np.zeros((h, w, 4), dtype=np.float32)
        
        if background_mode == "纯色":
            rgba = self._parse_color(background_color)
            canvas[:, :, 0] = rgba[0]
            canvas[:, :, 1] = rgba[1]
            canvas[:, :, 2] = rgba[2]
            canvas[:, :, 3] = 1.0
        
        return canvas
    
    def _alpha_composite(
        self, dst: np.ndarray, src: np.ndarray, x: int, y: int
    ) -> np.ndarray:
        """Porter-Duff "over" 合成"""
        src_h, src_w = src.shape[:2]
        dst_h, dst_w = dst.shape[:2]
        
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(dst_w, x + src_w)
        y2 = min(dst_h, y + src_h)
        
        if x1 >= x2 or y1 >= y2:
            return dst
        
        sx1 = x1 - x
        sy1 = y1 - y
        sx2 = sx1 + (x2 - x1)
        sy2 = sy1 + (y2 - y1)
        
        src_region = src[sy1:sy2, sx1:sx2]
        dst_region = dst[y1:y2, x1:x2]
        
        src_a = src_region[:, :, 3:4]
        dst_a = dst_region[:, :, 3:4]
        src_rgb = src_region[:, :, :3]
        dst_rgb = dst_region[:, :, :3]
        
        out_a = src_a + dst_a * (1 - src_a)
        
        eps = 1e-8
        out_rgb = (src_rgb * src_a + dst_rgb * dst_a * (1 - src_a)) / np.maximum(out_a, eps)
        
        # 完全透明处RGB设为0
        zero_alpha_mask = out_a < eps
        out_rgb = np.where(zero_alpha_mask, 0.0, out_rgb)
        
        dst[y1:y2, x1:x2, :3] = out_rgb
        dst[y1:y2, x1:x2, 3:4] = out_a
        
        return dst
    
    def _get_max_layer_index(self, mask_tensor: torch.Tensor) -> int:
        """获取蒙版中的最大索引值"""
        if mask_tensor is None:
            return 0
        mask_np = mask_tensor[0].cpu().numpy()
        int_mask = (mask_np * 255).round().astype(np.uint8)
        return int(np.max(int_mask))
    
    def _denormalize_index_mask(self, mask_tensor: torch.Tensor) -> np.ndarray:
        """反归一化索引蒙版 float32 -> uint8"""
        mask_np = mask_tensor[0].cpu().numpy()
        return (mask_np * 255).round().astype(np.uint8)
    
    def _stamp_mask(
        self, canvas_mask: np.ndarray, src_mask: np.ndarray, x: int, y: int
    ):
        """将源蒙版"印"到画布蒙版上"""
        src_h, src_w = src_mask.shape[:2]
        dst_h, dst_w = canvas_mask.shape[:2]
        
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(dst_w, x + src_w)
        y2 = min(dst_h, y + src_h)
        
        if x1 >= x2 or y1 >= y2:
            return
        
        sx1 = x1 - x
        sy1 = y1 - y
        sx2 = sx1 + (x2 - x1)
        sy2 = sy1 + (y2 - y1)
        
        src_region = src_mask[sy1:sy2, sx1:sx2]
        canvas_mask[y1:y2, x1:x2] = np.where(
            src_region > 0,
            src_region,
            canvas_mask[y1:y2, x1:x2]
        )
    
    def _create_mask_preview(self, index_mask: np.ndarray) -> np.ndarray:
        """生成索引蒙版的彩色预览"""
        h, w = index_mask.shape
        preview = np.zeros((h, w, 3), dtype=np.float32)
        
        for idx in range(len(self.PREVIEW_COLORS)):
            mask = index_mask == idx
            if np.any(mask):
                color = np.array(self.PREVIEW_COLORS[idx]) / 255.0
                preview[mask] = color
        
        # 处理超出预定义颜色的索引
        max_idx = np.max(index_mask)
        for idx in range(len(self.PREVIEW_COLORS), max_idx + 1):
            mask = index_mask == idx
            if np.any(mask):
                # 生成随机但确定性的颜色
                np.random.seed(idx)
                color = np.random.rand(3)
                preview[mask] = color
        
        return preview
    
    def _build_layout_json(
        self,
        canvas_w: int,
        canvas_h: int,
        background_mode: str,
        direction: str,
        gap: int,
        padding: int,
        positions: List[Tuple[int, int]],
        images: List[np.ndarray],
        radii: List[int],
    ) -> Dict[str, Any]:
        """构建 layout JSON"""
        items = []
        
        for i, (pos, img, radius) in enumerate(zip(positions, images, radii)):
            x, y = pos
            h, w = img.shape[:2]
            
            item = {
                "index": i + 1,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "corner_radius": radius,
            }
            items.append(item)
        
        layout = {
            "canvas": {
                "w": canvas_w,
                "h": canvas_h,
                "background_mode": background_mode,
            },
            "direction": direction,
            "gap": gap,
            "padding": padding,
            "items": items,
        }
        
        return layout
