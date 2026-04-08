"""节点：图片填充到蒙版。"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter

from . import utils


class ImageFillToMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
                "蒙版": ("MASK",),
                "适应方式": (["宽度充满", "高度充满", "拉伸"],),
                "对齐": (["居中", "上", "下", "左", "右"],),
                "蒙版反选": ("BOOLEAN", {"default": False}),
                "羽化": ("INT", {"default": 5, "min": 0, "max": 100, "step": 1}),
                "透明度混合": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "缩放插值": (["最近邻", "双线性", "双三次", "兰索斯"], {"default": "双三次"}),
                "应用蒙版": ("BOOLEAN", {"default": False}),
                "多区域策略": (["全局", "最大区域"], {"default": "全局"}),
                "旋转处理": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "背景图": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "CROP_DATA")
    RETURN_NAMES = ("图像", "蒙版", "裁剪数据")
    OUTPUT_IS_LIST = (False, False, True)
    FUNCTION = "fill_mask"
    CATEGORY = "昊然"

    def fill_mask(
        self,
        图像: torch.Tensor,
        蒙版: torch.Tensor,
        适应方式: str,
        对齐: str,
        蒙版反选: bool,
        羽化: int,
        透明度混合: float,
        缩放插值: str,
        应用蒙版: bool,
        多区域策略: str,
        旋转处理: bool,
        背景图: Optional[torch.Tensor] = None,
    ):
        # 插值名 → utils.resize_pil 用
        _interp = {"最近邻": "Nearest", "双线性": "Bilinear", "双三次": "Bicubic", "兰索斯": "Lanczos"}
        resize_interpolation = _interp.get(缩放插值, "Lanczos")
        alignment = {"居中": "center", "上": "top", "下": "bottom", "左": "left", "右": "right"}.get(对齐, "center")

        batch_size = max(
            int(图像.shape[0]),
            int(蒙版.shape[0]),
            int(背景图.shape[0]) if 背景图 is not None else 1,
        )

        images_out: List[torch.Tensor] = []
        masks_out: List[torch.Tensor] = []
        crop_data_list: List[Tuple[int, int, int, int]] = []

        alpha_blend = float(np.clip(透明度混合, 0.0, 1.0))
        feathering = int(max(羽化, 0))

        for i in range(batch_size):
            image_i = 图像[i % 图像.shape[0]]
            mask_i = 蒙版[i % 蒙版.shape[0]]
            background_i = 背景图[i % 背景图.shape[0]] if 背景图 is not None else None

            if mask_i.dim() == 3:
                mask_i = mask_i[..., 0]

            mask_np = mask_i.detach().cpu().clamp(0, 1).numpy()

            mask_h, mask_w = mask_np.shape
            if background_i is not None:
                bg_pil = utils.tensor_to_pil_image(background_i)
                bg_pil = utils.ensure_rgba(bg_pil)
                bg_w, bg_h = bg_pil.size
            else:
                bg_w, bg_h = mask_w, mask_h
                bg_pil = None

            canvas_w = max(mask_w, bg_w)
            canvas_h = max(mask_h, bg_h)

            mask_canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)
            mask_canvas[:mask_h, :mask_w] = mask_np

            if 蒙版反选:
                mask_canvas = 1.0 - mask_canvas

            if 多区域策略 == "最大区域":
                original_bbox = utils.compute_largest_bbox(mask_canvas)
            else:
                original_bbox = utils.compute_bbox(mask_canvas)

            if original_bbox is None:
                print("[图片填充到蒙版] Warning: Input mask is empty. Returning background.")
                if bg_pil is None:
                    bg_pil = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                else:
                    if bg_pil.size != (canvas_w, canvas_h):
                        bg_canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                        bg_canvas.paste(bg_pil, (0, 0))
                        bg_pil = bg_canvas

                out_rgba = utils.pil_to_numpy_float(bg_pil)
                out_mask = np.zeros((out_rgba.shape[0], out_rgba.shape[1]), dtype=np.float32)

                images_out.append(torch.from_numpy(out_rgba).float())
                masks_out.append(torch.from_numpy(out_mask).float())
                crop_data_list.append((0, 0, 0, 0))
                continue

            # Optional rotation handling (estimate orientation, rotate mask for bbox)
            angle_deg = 0.0
            mask_for_bbox = mask_canvas
            if 旋转处理:
                angle_deg = utils.compute_mask_angle(mask_canvas)
                if abs(angle_deg) > 1e-3:
                    mask_pil_base = Image.fromarray((mask_canvas * 255.0).round().astype(np.uint8), mode="L")
                    mask_rot_pil = mask_pil_base.rotate(-angle_deg, resample=Image.Resampling.NEAREST, expand=False, center=(canvas_w / 2, canvas_h / 2))
                    mask_for_bbox = np.array(mask_rot_pil, dtype=np.float32) / 255.0

            if 多区域策略 == "最大区域":
                bbox = utils.compute_largest_bbox(mask_for_bbox)
            else:
                bbox = utils.compute_bbox(mask_for_bbox)

            if bbox is None:
                print("[图片填充到蒙版] Warning: Input mask is empty after rotation handling. Returning background.")
                if bg_pil is None:
                    bg_pil = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                else:
                    if bg_pil.size != (canvas_w, canvas_h):
                        bg_canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                        bg_canvas.paste(bg_pil, (0, 0))
                        bg_pil = bg_canvas

                out_rgba = utils.pil_to_numpy_float(bg_pil)
                out_mask = np.zeros((out_rgba.shape[0], out_rgba.shape[1]), dtype=np.float32)

                images_out.append(torch.from_numpy(out_rgba).float())
                masks_out.append(torch.from_numpy(out_mask).float())
                crop_data_list.append((0, 0, 0, 0))
                continue

            x, y, target_w, target_h = bbox

            source_pil = utils.tensor_to_pil_image(image_i)
            source_pil = utils.ensure_rgba(source_pil)
            source_np = utils.pil_to_numpy_float(source_pil)
            src_h, src_w = source_np.shape[0], source_np.shape[1]

            if 适应方式 == "拉伸":
                new_w, new_h = target_w, target_h
            elif 适应方式 == "宽度充满":
                scale = target_w / max(src_w, 1)
                new_w = target_w
                new_h = max(int(round(src_h * scale)), 1)
            else:
                # 高度充满
                scale = target_h / max(src_h, 1)
                new_h = target_h
                new_w = max(int(round(src_w * scale)), 1)

            resized_pil = utils.resize_pil(source_pil, new_w, new_h, resize_interpolation)
            resized_np = utils.pil_to_numpy_float(resized_pil)

            offset_x, offset_y = utils.compute_alignment_offset(alignment, target_w, target_h, new_w, new_h)
            dest_x = x + offset_x
            dest_y = y + offset_y

            if bg_pil is None:
                bg_pil = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
            else:
                if bg_pil.size != (canvas_w, canvas_h):
                    bg_canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                    bg_canvas.paste(bg_pil, (0, 0))
                    bg_pil = bg_canvas

            background_rgba = utils.pil_to_numpy_float(bg_pil)

            layer = np.zeros((canvas_h, canvas_w, 4), dtype=np.float32)
            x0 = max(dest_x, 0)
            y0 = max(dest_y, 0)
            x1 = min(dest_x + new_w, canvas_w)
            y1 = min(dest_y + new_h, canvas_h)

            if x1 > x0 and y1 > y0:
                src_x0 = x0 - dest_x
                src_y0 = y0 - dest_y
                src_x1 = src_x0 + (x1 - x0)
                src_y1 = src_y0 + (y1 - y0)
                layer[y0:y1, x0:x1, :] = resized_np[src_y0:src_y1, src_x0:src_x1, :]

            if 旋转处理 and abs(angle_deg) > 1e-3:
                layer_pil = Image.fromarray((layer * 255.0).round().astype(np.uint8), mode="RGBA")
                layer_pil = layer_pil.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=False, center=(canvas_w / 2, canvas_h / 2))
                layer = utils.pil_to_numpy_float(layer_pil)

            # 抗锯齿：先对蒙版做小幅平滑（去锯齿），再应用用户羽化
            mask_float = np.clip(mask_canvas.astype(np.float32), 0.0, 1.0)
            mask_float = utils.smooth_mask_aa(mask_float, sigma=0.8)
            if feathering > 0:
                radius = max(1, int(round(feathering)))
                mask_pil = Image.fromarray((mask_float * 255.0).round().astype(np.uint8), mode="L")
                mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=radius))
                mask_alpha = utils.pil_to_numpy_float(mask_pil)[..., 0]
            else:
                mask_alpha = mask_float

            background_lin = background_rgba.copy()
            layer_lin = layer.copy()
            background_lin[..., :3] = utils.srgb_to_linear(background_lin[..., :3])
            layer_lin[..., :3] = utils.srgb_to_linear(layer_lin[..., :3])

            out_rgba_lin, out_mask = utils.blend_over(background_lin, layer_lin, mask_alpha, alpha_blend)
            out_rgba = out_rgba_lin.copy()
            out_rgba[..., :3] = utils.linear_to_srgb(out_rgba[..., :3])

            if 应用蒙版:
                out_rgba[..., :3] *= mask_alpha[..., None]
                out_rgba[..., 3] *= mask_alpha

            # 输出蒙版抗锯齿，避免明显锯齿
            out_mask = utils.smooth_mask_aa(out_mask, sigma=0.6)

            images_out.append(torch.from_numpy(out_rgba).float())
            masks_out.append(torch.from_numpy(out_mask).float())
            crop_data_list.append((int(original_bbox[0]), int(original_bbox[1]), int(original_bbox[2]), int(original_bbox[3])))

        images_batch = torch.stack(images_out, dim=0)
        masks_batch = torch.stack(masks_out, dim=0)
        return (images_batch, masks_batch, crop_data_list)
