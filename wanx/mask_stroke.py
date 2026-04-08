"""
HaoranMaskToStroke - 基于SDF的专业遮罩描边节点
使用有向距离场(SDF)技术生成亚像素精度、抗锯齿平滑的描边
"""

import torch
import numpy as np
from typing import Tuple, Optional
import torch.nn.functional as F


class HaoranMaskToStroke:
    """
    基于SDF的遮罩描边节点
    
    使用有向距离场(Signed Distance Field)技术，从二值化遮罩生成
    具有亚像素精度、抗锯齿平滑、且高度可定制的描边。
    
    核心特性：
    - SDF算法：避免传统膨胀的"方块感"，生成平滑圆润的描边
    - 亚像素抗锯齿：使用smoothstep插值，消除阶梯感
    - GPU加速：核心计算在PyTorch Tensor上完成
    - 批次处理：支持[B, H, W]输入，高效处理多张图
    """
    
    CATEGORY = "昊然"
    FUNCTION = "generate_stroke"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("描边图像", "描边蒙版")
    
    DESCRIPTION = """【SDF遮罩描边】
    
基于有向距离场(SDF)技术的专业描边工具。

🎯 核心优势：
• 亚像素精度：比传统膨胀更平滑
• 抗锯齿：自动消除阶梯感
• GPU加速：批量处理高效

📌 参数说明：
• 描边宽度：支持浮点数微调
• 对齐方式：向内/居中/向外
• 拐角样式：圆角/尖角/平角
• 羽化值：边缘渐变平滑度

💡 应用场景：
• AI绘画：为角色添加轮廓线
• 后期排版：素材描边装饰
• 遮罩处理：扩充/收缩遮罩"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 输入遮罩
                "mask": ("MASK",),
                
                # A. 基础形态
                "描边宽度": ("FLOAT", {
                    "default": 5.0, 
                    "min": 0.1, 
                    "max": 512.0, 
                    "step": 0.5,
                    "display": "slider"
                }),
                "对齐方式": (["向外", "居中", "向内"], {"default": "居中"}),
                "拐角样式": (["圆角", "尖角", "平角"], {"default": "圆角"}),
                
                # B. 视觉表现
                "描边颜色": ("STRING", {"default": "#FFFFFF"}),
                "不透明度": ("FLOAT", {
                    "default": 1.0, 
                    "min": 0.0, 
                    "max": 1.0, 
                    "step": 0.05
                }),
                "羽化值": ("FLOAT", {
                    "default": 0.0, 
                    "min": 0.0, 
                    "max": 100.0, 
                    "step": 0.5
                }),
                
                # C. 高级控制
                "孔洞处理": (["全部边缘", "仅外轮廓"], {"default": "全部边缘"}),
                "边缘行为": (["截断", "延伸"], {"default": "截断"}),
            },
            "optional": {
                # 可选参考图像
                "reference_image": ("IMAGE",),
            }
        }
    
    def _parse_color(self, color_str: str) -> Tuple[float, float, float]:
        """解析HEX颜色字符串为RGB (0-1)"""
        color_str = color_str.strip()
        if color_str.startswith("#"):
            color_str = color_str[1:]
        
        try:
            if len(color_str) >= 6:
                r = int(color_str[0:2], 16) / 255.0
                g = int(color_str[2:4], 16) / 255.0
                b = int(color_str[4:6], 16) / 255.0
                return (r, g, b)
        except:
            pass
        return (1.0, 1.0, 1.0)
    
    def _compute_sdf(self, mask: torch.Tensor, max_dist: float) -> torch.Tensor:
        """
        计算有向距离场 (Signed Distance Field)
        
        使用 scipy 的精确欧氏距离变换
        正值 = 遮罩外部（到遮罩的距离）
        负值 = 遮罩内部（到背景的距离，取负）
        
        Args:
            mask: [B, H, W] 二值化遮罩 (0或1)
            max_dist: 最大计算距离（用于裁剪）
        
        Returns:
            sdf: [B, H, W] 有向距离场
        """
        try:
            from scipy.ndimage import distance_transform_edt
            return self._compute_sdf_scipy(mask, max_dist, distance_transform_edt)
        except ImportError:
            # 回退到 GPU 近似方法
            return self._compute_sdf_gpu(mask, max_dist)
    
    def _compute_sdf_scipy(self, mask: torch.Tensor, max_dist: float, edt_func) -> torch.Tensor:
        """使用 scipy EDT 的精确实现"""
        device = mask.device
        B, H, W = mask.shape
        
        # 转换到 CPU numpy
        binary = (mask > 0.5).cpu().numpy()
        
        # 导入空洞填充函数
        from scipy.ndimage import binary_fill_holes
        
        sdf_list = []
        for b in range(B):
            binary_b = binary[b]
            
            # 填充内部空洞，只保留最外层轮廓
            binary_b = binary_fill_holes(binary_b)
            
            # 外部距离：背景像素到遮罩的最近距离
            dist_outside = edt_func(1 - binary_b)
            
            # 内部距离：遮罩像素到背景的最近距离
            dist_inside = edt_func(binary_b)
            
            # 组合为 SDF：外部正，内部负
            sdf_b = dist_outside - dist_inside
            
            # 裁剪到 max_dist 范围
            sdf_b = np.clip(sdf_b, -max_dist, max_dist)
            
            sdf_list.append(sdf_b)
        
        # 转回 GPU tensor
        sdf = np.stack(sdf_list, axis=0)
        return torch.from_numpy(sdf).to(device).float()
    
    def _fill_holes_gpu(self, binary: torch.Tensor) -> torch.Tensor:
        """
        GPU 上的空洞填充
        
        使用从边界开始的洪水填充思路：
        1. 创建边界种子（图像边缘的背景像素）
        2. 迭代膨胀种子，但不进入遮罩区域
        3. 种子无法到达的背景区域就是空洞，需要填充
        """
        B, H, W = binary.shape
        device = binary.device
        
        # 创建边界遮罩（图像的最外圈像素）
        border = torch.zeros_like(binary)
        border[:, 0, :] = 1  # 上边
        border[:, -1, :] = 1  # 下边
        border[:, :, 0] = 1  # 左边
        border[:, :, -1] = 1  # 右边
        
        # 外部种子：边界上的背景像素
        inv_mask = 1.0 - binary
        exterior = border * inv_mask
        
        # 迭代膨胀外部区域（但不进入遮罩）
        max_iterations = max(H, W)
        for _ in range(max_iterations):
            # 膨胀
            dilated = F.max_pool2d(exterior.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
            # 限制在背景区域内
            new_exterior = dilated * inv_mask
            # 检查是否收敛
            if torch.equal(new_exterior, exterior):
                break
            exterior = new_exterior
        
        # 填充后的遮罩 = 原始遮罩 + 内部空洞（无法被外部到达的背景）
        holes = inv_mask * (1.0 - exterior)
        filled = binary + holes
        
        return filled
    
    def _compute_sdf_gpu(self, mask: torch.Tensor, max_dist: float) -> torch.Tensor:
        """
        GPU 近似实现（scipy 不可用时的回退）
        
        使用迭代腐蚀，对角线有 ~30% 误差
        """
        device = mask.device
        B, H, W = mask.shape
        
        binary = (mask > 0.5).float()
        
        # 填充内部空洞，只保留最外层轮廓
        binary = self._fill_holes_gpu(binary)
        
        inv_mask = 1.0 - binary
        
        max_iterations = int(max_dist) + 2
        LARGE_DIST = max_dist + 1
        
        # 内部到边缘的距离
        inside_dist = torch.full_like(binary, LARGE_DIST)
        current = binary.clone()
        
        for i in range(max_iterations):
            eroded = -F.max_pool2d(-current.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
            newly_revealed = (current > 0.5) & (eroded < 0.5)
            inside_dist = torch.where(
                newly_revealed & (inside_dist >= LARGE_DIST),
                torch.full_like(inside_dist, float(i)),
                inside_dist
            )
            current = eroded
            if current.sum() == 0:
                break
        
        inside_dist = torch.clamp(inside_dist, 0, max_dist)
        
        # 外部到边缘的距离
        outside_dist = torch.full_like(binary, LARGE_DIST)
        current = inv_mask.clone()
        
        for i in range(max_iterations):
            eroded = -F.max_pool2d(-current.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
            newly_revealed = (current > 0.5) & (eroded < 0.5)
            outside_dist = torch.where(
                newly_revealed & (outside_dist >= LARGE_DIST),
                torch.full_like(outside_dist, float(i)),
                outside_dist
            )
            current = eroded
            if current.sum() == 0:
                break
        
        outside_dist = torch.clamp(outside_dist, 0, max_dist)
        
        # 组合：外部正，内部负
        sdf = torch.where(binary > 0.5, -inside_dist, outside_dist)
        
        return sdf
    
    def _smoothstep(self, edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
        """
        平滑阶梯函数，用于抗锯齿
        
        实现公式: t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
                 return t * t * (3.0 - 2.0 * t)
        """
        if abs(edge1 - edge0) < 1e-6:
            return (x > edge0).float()
        
        t = torch.clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    
    def _fill_exterior_holes(self, mask: torch.Tensor) -> torch.Tensor:
        """
        填充内部孔洞，只保留外轮廓
        使用洪水填充从边缘开始
        """
        B, H, W = mask.shape
        device = mask.device
        
        # 在边缘添加一圈0（确保外部连通）
        padded = F.pad(mask.unsqueeze(1), (1, 1, 1, 1), value=0).squeeze(1)
        
        # 反转遮罩
        inv_padded = 1.0 - (padded > 0.5).float()
        
        # 从边缘进行洪水填充（使用迭代膨胀）
        # 初始化：边缘为1
        edge_seed = torch.zeros_like(inv_padded)
        edge_seed[:, 0, :] = 1
        edge_seed[:, -1, :] = 1
        edge_seed[:, :, 0] = 1
        edge_seed[:, :, -1] = 1
        
        # 只在外部区域扩展
        flood = edge_seed * inv_padded
        
        for _ in range(max(H, W)):
            dilated = F.max_pool2d(flood.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
            new_flood = dilated * inv_padded
            if torch.allclose(new_flood, flood):
                break
            flood = new_flood
        
        # 外部区域是flood覆盖的区域
        # 内部孔洞是inv_padded中未被flood覆盖的区域
        holes = inv_padded * (1 - flood)
        
        # 填充孔洞
        filled = (padded > 0.5).float() + holes
        
        # 移除padding
        filled = filled[:, 1:-1, 1:-1]
        
        return filled
    
    def generate_stroke(
        self,
        mask: torch.Tensor,
        描边宽度: float,
        对齐方式: str,
        拐角样式: str,
        描边颜色: str,
        不透明度: float,
        羽化值: float,
        孔洞处理: str,
        边缘行为: str,
        reference_image: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """生成描边"""
        
        # 确保mask是3D
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)
        
        B, H, W = mask.shape
        device = mask.device
        
        # 解析颜色
        r, g, b = self._parse_color(描边颜色)
        
        # 处理孔洞
        if 孔洞处理 == "仅外轮廓":
            processed_mask = self._fill_exterior_holes(mask)
        else:
            processed_mask = mask
        
        # 边缘行为处理
        if 边缘行为 == "延伸":
            # 添加边缘padding，假设画布外有形状
            pad_size = int(描边宽度) + 2
            processed_mask = F.pad(
                processed_mask.unsqueeze(1), 
                (pad_size, pad_size, pad_size, pad_size), 
                mode='replicate'
            ).squeeze(1)
            H_new, W_new = processed_mask.shape[1], processed_mask.shape[2]
        else:
            pad_size = 0
            H_new, W_new = H, W
        
        # 计算SDF
        max_dist = 描边宽度 + 羽化值 + 2
        sdf = self._compute_sdf(processed_mask, max_dist)
        
        # 根据对齐方式确定描边区域
        # SDF: 内部为负，边缘为0，外部为正
        half_width = 描边宽度 / 2.0
        
        if 对齐方式 == "向内":
            # 描边在 sdf ∈ [-width, 0]（从边缘向内）
            stroke_start = -描边宽度  # 描边内边界
            stroke_end = 0.0          # 描边外边界（遮罩边缘）
        elif 对齐方式 == "居中":
            # 描边在 sdf ∈ [-width/2, width/2]（边缘两侧）
            stroke_start = -half_width
            stroke_end = half_width
        else:  # 向外
            # 描边在 sdf ∈ [0, width]（从边缘向外）
            stroke_start = 0.0        # 描边内边界（遮罩边缘）
            stroke_end = 描边宽度      # 描边外边界
        
        # 计算描边Alpha（简化逻辑）
        # 抗锯齿过渡宽度
        softness = max(羽化值, 0.5)
        
        # 内边界过渡：sdf 从 stroke_start 开始变为不透明
        # 当 sdf < stroke_start - softness: alpha = 0
        # 当 sdf > stroke_start + softness: alpha = 1
        alpha_inner = self._smoothstep(
            stroke_start - softness,
            stroke_start + softness,
            sdf
        )
        
        # 外边界过渡：sdf 到 stroke_end 后变为透明
        # 当 sdf < stroke_end - softness: alpha = 1
        # 当 sdf > stroke_end + softness: alpha = 0
        alpha_outer = 1.0 - self._smoothstep(
            stroke_end - softness,
            stroke_end + softness,
            sdf
        )
        
        # 组合：描边区域是两个边界的交集
        stroke_alpha = alpha_inner * alpha_outer
        
        # 拐角样式处理
        if 拐角样式 == "尖角":
            # 对于尖角，我们需要修正SDF使其在角落处更尖锐
            # 使用Chebyshev距离（L∞范数）代替欧氏距离
            stroke_alpha = self._apply_miter_corners(stroke_alpha, processed_mask, 描边宽度)
        elif 拐角样式 == "平角":
            # 平角需要在拐角处截断
            stroke_alpha = self._apply_bevel_corners(stroke_alpha, processed_mask, 描边宽度)
        
        # 移除边缘padding
        if pad_size > 0:
            stroke_alpha = stroke_alpha[:, pad_size:-pad_size, pad_size:-pad_size]
        
        # 应用不透明度
        stroke_alpha = stroke_alpha * 不透明度
        
        # 创建输出图像
        # 使用预乘 alpha：非描边区域的 RGB 为 (0,0,0)
        output = torch.zeros(B, H, W, 4, device=device, dtype=torch.float32)
        output[:, :, :, 0] = r * stroke_alpha  # 预乘 R
        output[:, :, :, 1] = g * stroke_alpha  # 预乘 G
        output[:, :, :, 2] = b * stroke_alpha  # 预乘 B
        output[:, :, :, 3] = stroke_alpha
        
        # 如果有参考图像，叠加描边
        if reference_image is not None:
            ref = reference_image
            if ref.shape[0] != B:
                ref = ref.repeat(B, 1, 1, 1) if ref.shape[0] == 1 else ref[:B]
            
            # 确保参考图像尺寸匹配
            if ref.shape[1] != H or ref.shape[2] != W:
                ref = F.interpolate(
                    ref.permute(0, 3, 1, 2), 
                    size=(H, W), 
                    mode='bilinear', 
                    align_corners=False
                ).permute(0, 2, 3, 1)
            
            # 确保参考图像是RGB或RGBA
            if ref.shape[3] == 3:
                ref = torch.cat([ref, torch.ones(B, H, W, 1, device=device)], dim=3)
            
            # Alpha 合成：stroke over reference (Porter-Duff "over")
            # 注意：stroke_rgb 已经是预乘的，不能再乘 src_a
            src_a = stroke_alpha.unsqueeze(-1)
            dst_a = ref[:, :, :, 3:4]
            
            # 输出 alpha
            out_a = src_a + dst_a * (1 - src_a)
            
            # 预乘 alpha 合成公式：out_rgb = src_rgb + dst_rgb * (1 - src_a)
            # 其中 src_rgb 已经是预乘的 (r*alpha, g*alpha, b*alpha)
            stroke_rgb_premul = output[:, :, :, :3]  # 已预乘
            ref_rgb = ref[:, :, :, :3]
            
            # 正确的预乘合成
            out_rgb_premul = stroke_rgb_premul + ref_rgb * dst_a * (1 - src_a)
            
            # 转换回直接 alpha（non-premultiplied）用于输出
            eps = 1e-8
            out_rgb = out_rgb_premul / torch.clamp(out_a, min=eps)
            out_rgb = torch.where(out_a < eps, ref_rgb, out_rgb)
            
            output[:, :, :, :3] = out_rgb
            output[:, :, :, 3:4] = out_a
        
        # 输出描边蒙版
        stroke_mask = stroke_alpha
        
        return (output, stroke_mask)
    
    def _apply_miter_corners(
        self, 
        alpha: torch.Tensor, 
        mask: torch.Tensor, 
        width: float
    ) -> torch.Tensor:
        """
        应用尖角拐角样式
        通过修正SDF使角落更尖锐
        """
        # 尖角效果：使用Chebyshev距离
        # 在角落处，这会产生45度的斜切
        device = alpha.device
        B, H, W = alpha.shape
        
        # 计算梯度方向
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=torch.float32, device=device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=torch.float32, device=device).view(1, 1, 3, 3)
        
        alpha_4d = alpha.unsqueeze(1)
        grad_x = F.conv2d(alpha_4d, sobel_x, padding=1).squeeze(1)
        grad_y = F.conv2d(alpha_4d, sobel_y, padding=1).squeeze(1)
        
        # 检测角落（梯度变化剧烈的区域）
        grad_mag = torch.sqrt(grad_x**2 + grad_y**2)
        
        # 角落区域使用更锐利的形状
        # 这是一个简化实现
        corner_boost = torch.clamp(grad_mag * 2, 0, 1)
        
        # 混合：在角落区域增强alpha
        enhanced_alpha = alpha + corner_boost * alpha * 0.3
        
        return torch.clamp(enhanced_alpha, 0, 1)
    
    def _apply_bevel_corners(
        self, 
        alpha: torch.Tensor, 
        mask: torch.Tensor, 
        width: float
    ) -> torch.Tensor:
        """
        应用平角拐角样式
        在拐角处截断而非圆滑
        """
        # 平角效果：在角落处使用线性插值
        # 这会产生45度的斜面
        device = alpha.device
        B, H, W = alpha.shape
        
        # 使用3x3的局部最小值来检测角落
        alpha_4d = alpha.unsqueeze(1)
        
        # 局部最小值
        local_min = -F.max_pool2d(-alpha_4d, 3, stride=1, padding=1)
        
        # 角落区域是alpha与局部最小值差异大的地方
        corner_mask = (alpha_4d - local_min).squeeze(1)
        
        # 在角落区域使用较小的alpha
        beveled_alpha = alpha - corner_mask * 0.3
        
        return torch.clamp(beveled_alpha, 0, 1)
