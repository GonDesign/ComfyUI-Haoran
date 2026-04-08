"""
PureColorDetector (A)

统计图像（或遮罩区域）内的像素色相分布，归类为 7 种标准色系：
Red, Orange, Yellow, Green, Cyan, Blue, Purple
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _to_nchw(image: torch.Tensor) -> torch.Tensor:
    # IMAGE: [B,H,W,C] -> [B,C,H,W]
    if image.dim() != 4:
        raise ValueError(f"IMAGE 维度不正确，期望 [B,H,W,C]，实际 {tuple(image.shape)}")
    return image.permute(0, 3, 1, 2)


def _to_bhw(mask: torch.Tensor) -> torch.Tensor:
    # MASK 常见: [B,H,W] 或 [H,W]
    if mask.dim() == 2:
        return mask.unsqueeze(0)
    if mask.dim() == 3:
        return mask
    raise ValueError(f"MASK 维度不正确，期望 [H,W] 或 [B,H,W]，实际 {tuple(mask.shape)}")


def _resize_mask_to_image(mask_bhw: torch.Tensor, h: int, w: int, device, dtype) -> torch.Tensor:
    # [B,H,W] -> [B,1,H,W] -> interpolate -> [B,H,W]
    m = mask_bhw.to(device=device, dtype=dtype)
    if m.shape[-2] == h and m.shape[-1] == w:
        return m
    m4 = m.unsqueeze(1)
    m4 = F.interpolate(m4, size=(h, w), mode="bilinear", align_corners=False)
    return m4.squeeze(1)


def _rgb_to_hsv(rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    rgb: [...,3] in 0..1
    returns h in degrees [0,360), s [0,1], v [0,1]
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc, _ = torch.max(rgb, dim=-1)
    minc, _ = torch.min(rgb, dim=-1)
    v = maxc
    delta = maxc - minc

    s = torch.where(maxc > 0, delta / torch.clamp(maxc, min=1e-8), torch.zeros_like(delta))

    # Hue
    # Default 0 when delta==0
    h = torch.zeros_like(delta)
    mask = delta > 1e-8

    # Avoid division by zero
    rc = (maxc - r) / torch.clamp(delta, min=1e-8)
    gc = (maxc - g) / torch.clamp(delta, min=1e-8)
    bc = (maxc - b) / torch.clamp(delta, min=1e-8)

    # max is r
    cond = (maxc == r) & mask
    h = torch.where(cond, (bc - gc) % 6.0, h)
    # max is g
    cond = (maxc == g) & mask
    h = torch.where(cond, (2.0 + rc - bc), h)
    # max is b
    cond = (maxc == b) & mask
    h = torch.where(cond, (4.0 + gc - rc), h)

    h = (h * 60.0) % 360.0
    return h, s, v


def _hex_from_rgb255(r: int, g: int, b: int) -> str:
    return f"#{r:02X}{g:02X}{b:02X}"


def _hsv_full_to_hex(h_deg: float) -> str:
    """
    h in degrees, s=v=1 -> hex
    """
    h = h_deg % 360.0
    c = 1.0
    x = c * (1.0 - abs(((h / 60.0) % 2.0) - 1.0))
    if 0 <= h < 60:
        rp, gp, bp = c, x, 0.0
    elif 60 <= h < 120:
        rp, gp, bp = x, c, 0.0
    elif 120 <= h < 180:
        rp, gp, bp = 0.0, c, x
    elif 180 <= h < 240:
        rp, gp, bp = 0.0, x, c
    elif 240 <= h < 300:
        rp, gp, bp = x, 0.0, c
    else:
        rp, gp, bp = c, 0.0, x
    r = int(round(rp * 255.0))
    g = int(round(gp * 255.0))
    b = int(round(bp * 255.0))
    return _hex_from_rgb255(r, g, b)


class PureColorDetector:
    """
    PureColorDetector (A)
    - 输出主色系（7 色系）
    - 输出主色标准 hex（100%饱和/亮度）
    - 输出互补色 hex
    - 输出定制逻辑 rg_logic_hex（Red -> Green，否则 -> Red）
    """

    CATEGORY = "昊然/图像分析"
    FUNCTION = "detect"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("色系英文名", "主色HEX", "互补色HEX", "红绿逻辑HEX", "红绿逻辑文字")

    COLOR_ORDER = ["Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "饱和度阈值": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
                "亮度阈值": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
                "红色敏感度": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.01}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    def detect(
        self,
        image: torch.Tensor,
        饱和度阈值: float = 0.15,
        亮度阈值: float = 0.15,
        红色敏感度: float = 1.0,
        mask: Optional[torch.Tensor] = None,
    ):
        # 1) 预处理：降采样到 256x256，避免大图耗时/爆显存
        nchw = _to_nchw(image)
        B, C, H, W = nchw.shape
        device = nchw.device
        dtype = nchw.dtype

        if B != 1:
            raise ValueError("PureColorDetector 暂仅支持 batch=1（单张图像）。请先拆分批次后再使用。")

        has_alpha = C == 4
        if C not in (3, 4):
            raise ValueError("image 通道数必须为 3(RGB) 或 4(RGBA)。")

        # resize
        target = 256
        small = F.interpolate(nchw, size=(target, target), mode="bilinear", align_corners=False)
        rgb = small[:, :3, :, :].permute(0, 2, 3, 1).clamp(0.0, 1.0)[0]  # [256,256,3]

        if has_alpha:
            alpha = small[:, 3:4, :, :][0, 0].clamp(0.0, 1.0)  # [256,256]
            if float(alpha.max().item()) <= 0.0:
                # 全透明
                color_name = "None"
                primary_hex = "#FFFFFF"
                comp_hex = "#000000"
                rg_logic_hex = "#FF0000"
                rg_logic_text = "Red"
                ui_text = "检测结果: None (0%) [全透明]"
                return {"ui": {"text": [ui_text]}, "result": (color_name, primary_hex, comp_hex, rg_logic_hex, rg_logic_text)}
        else:
            alpha = torch.ones((target, target), device=device, dtype=dtype)

        # mask 处理：缩放到 256
        if mask is None:
            m = torch.ones((1, target, target), device=device, dtype=dtype)
        else:
            m_bhw = _to_bhw(mask)
            # 将 mask 先缩放到原图尺寸再缩放到 target，保证语义一致
            m_bhw = _resize_mask_to_image(m_bhw, H, W, device, dtype)
            m_bhw = _resize_mask_to_image(m_bhw, target, target, device, dtype)
            m = m_bhw

        m = m[0].clamp(0.0, 1.0)

        # 有效采样区域：alpha>0 且 mask>0
        region = (alpha > 0.0) & (m > 0.0)

        if not torch.any(region):
            color_name = "None"
            primary_hex = "#FFFFFF"
            comp_hex = "#000000"
            rg_logic_hex = "#FF0000"
            rg_logic_text = "Red"
            ui_text = "检测结果: None (0%) [遮罩/透明区域为空]"
            return {"ui": {"text": [ui_text]}, "result": (color_name, primary_hex, comp_hex, rg_logic_hex, rg_logic_text)}

        # 2) HSV + 阈值过滤（忽略灰、忽略阴影）
        h_deg, s, v = _rgb_to_hsv(rgb)
        valid = region & (s >= float(饱和度阈值)) & (v >= float(亮度阈值))

        if not torch.any(valid):
            # 全黑/全白/灰调：按 PRD，输出 White 或 None，且 rg_logic_hex 强制 Red
            # 简单判定：若区域平均亮度很高 -> White，否则 None
            mean_v = float(v[region].mean().item())
            color_name = "White" if mean_v >= 0.85 else "None"
            primary_hex = "#FFFFFF" if color_name == "White" else "#FFFFFF"
            comp_hex = "#000000"
            rg_logic_hex = "#FF0000"
            rg_logic_text = "Red"
            ui_text = f"检测结果: {color_name} (0%) [被阈值过滤]"
            return {"ui": {"text": [ui_text]}, "result": (color_name, primary_hex, comp_hex, rg_logic_hex, rg_logic_text)}

        h = h_deg[valid]

        # 3) 分桶（7 色系），红色跨 0° 合并
        # 红色范围：[-R,+R] around 0°, R=10*red_sensitivity
        red_half = 10.0 * float(红色敏感度)
        red_half = max(1.0, min(red_half, 20.0))

        # 其余阈值（度）
        # 约定：Orange [red_half, 40), Yellow [40, 70), Green [70, 170), Cyan [170, 200), Blue [200, 260), Purple [260, 360-red_half)
        bins = {k: 0 for k in self.COLOR_ORDER}
        total = int(h.numel())

        # Red
        is_red = (h >= (360.0 - red_half)) | (h < red_half)
        bins["Red"] = int(is_red.sum().item())

        # Others
        def count_range(a: float, b: float) -> int:
            return int(((h >= a) & (h < b)).sum().item())

        bins["Orange"] = count_range(red_half, 40.0)
        bins["Yellow"] = count_range(40.0, 70.0)
        bins["Green"] = count_range(70.0, 170.0)
        bins["Cyan"] = count_range(170.0, 200.0)
        bins["Blue"] = count_range(200.0, 260.0)
        bins["Purple"] = count_range(260.0, 360.0 - red_half)

        # 4) 选主色 + 平局规则
        best_name = "Red"
        best_cnt = -1
        # 记录按顺序遍历，天然满足"平局偏红"
        for name in self.COLOR_ORDER:
            cnt = bins[name]
            if cnt > best_cnt:
                best_cnt = cnt
                best_name = name

        # 平局阈值：0.01% 内视为平局，优先红
        # 若 best 不是 red，但与 red 的差距极小，则选 red
        tol = max(1, int(round(total * 0.0001)))
        if best_name != "Red":
            if abs(best_cnt - bins["Red"]) <= tol:
                best_name = "Red"
                best_cnt = bins["Red"]

        ratio = (best_cnt / total) if total > 0 else 0.0

        # 5) 输出 hex
        # primary_hex：该色系 100% 饱和度标准色值
        primary_hex_map = {
            "Red": "#FF0000",
            "Orange": "#FFA500",
            "Yellow": "#FFFF00",
            "Green": "#00FF00",
            "Cyan": "#00FFFF",
            "Blue": "#0000FF",
            "Purple": "#800080",
        }
        primary_hex = primary_hex_map.get(best_name, "#FFFFFF")

        # comp_hex：互补色（按色环中心 +180°，s=v=1）
        center_map = {
            "Red": 0.0,
            "Orange": 30.0,
            "Yellow": 55.0,
            "Green": 120.0,
            "Cyan": 185.0,
            "Blue": 230.0,
            "Purple": 300.0,
        }
        center = center_map.get(best_name, 0.0)
        comp_hex = _hsv_full_to_hex(center + 180.0)

        # rg_logic_hex：Red->Green，否则->Red
        rg_logic_hex = "#00FF00" if best_name == "Red" else "#FF0000"
        rg_logic_text = "Green" if rg_logic_hex == "#00FF00" else "Red"

        ui_text = f"检测结果: {best_name} ({ratio * 100.0:.1f}%)"
        return {"ui": {"text": [ui_text]}, "result": (best_name, primary_hex, comp_hex, rg_logic_hex, rg_logic_text)}

