"""节点：Haoran图片透明裁剪。"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

from . import utils


class HaoranTransparentCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
                "阈值": ("FLOAT", {"default": 0.01, "min": 0.0, "max": 1.0, "step": 0.001}),
                "边距": ("INT", {"default": 0, "min": 0, "max": 500, "step": 1}),
                "强制正方形": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "CROP_DATA", "MASK", "IMAGE")
    RETURN_NAMES = ("图像", "裁剪数据", "蒙版", "预览")
    OUTPUT_IS_LIST = (False, True, False, False)
    FUNCTION = "crop_transparent"
    CATEGORY = "昊然"

    def crop_transparent(
        self,
        图像: torch.Tensor,
        阈值: float,
        边距: int,
        强制正方形: bool,
    ):
        threshold = float(np.clip(阈值, 0.0, 1.0))
        padding = int(max(边距, 0))

        images_out: List[torch.Tensor] = []
        masks_out: List[torch.Tensor] = []
        previews_out: List[torch.Tensor] = []
        crop_data_list: List[Tuple[int, int, int, int]] = []
        ui_texts: List[str] = []

        for i in range(int(图像.shape[0])):
            image_i = 图像[i]
            height, width, channels = int(image_i.shape[0]), int(image_i.shape[1]), int(image_i.shape[2])

            # 统一为 RGBA：支持透明、半透明、不透明；RGB 输入补 alpha=1 后参与裁剪（结果为整图）
            if channels < 4:
                alpha_one = image_i.new_ones((height, width, 1))
                image_i = torch.cat([image_i[:, :, :3].clone(), alpha_one], dim=2)
                channels = 4

            alpha = image_i[..., 3]
            bbox = utils.compute_alpha_bbox(alpha, threshold)
            if bbox is None:
                print("[Haoran图片透明裁剪] Warning: Input image is fully transparent.")
                empty_image = image_i.new_zeros((1, 1, channels))
                empty_mask = image_i.new_zeros((1, 1))
                images_out.append(empty_image)
                masks_out.append(empty_mask)
                crop_data_list.append((0, 0, 1, 1))
                # 预览：整张图被裁掉，覆盖暗红色蒙版
                overlay_alpha = 0.35
                overlay_rgb = image_i.new_tensor([0.6, 0.0, 0.0]).view(1, 1, 3)
                preview = image_i[..., :3] * (1.0 - overlay_alpha) + overlay_rgb * overlay_alpha
                preview_alpha = torch.maximum(image_i[..., 3:4], image_i.new_full((height, width, 1), overlay_alpha))
                preview_rgba = torch.cat([preview, preview_alpha], dim=2)
                previews_out.append(preview_rgba)
                ui_texts.append(f"Original: {width}x{height} -> Cropped: 1x1 (empty)")
                continue

            x_min, y_min, x_max, y_max = bbox

            x_min = max(x_min - padding, 0)
            y_min = max(y_min - padding, 0)
            x_max = min(x_max + padding, width - 1)
            y_max = min(y_max + padding, height - 1)

            if 强制正方形:
                crop_w = x_max - x_min + 1
                crop_h = y_max - y_min + 1
                target = max(crop_w, crop_h)
                x_min, x_max = utils.expand_to_size(x_min, x_max, target, width)
                y_min, y_max = utils.expand_to_size(y_min, y_max, target, height)

            cropped = image_i[y_min : y_max + 1, x_min : x_max + 1, :].clone()
            cropped_mask = cropped[..., 3].clamp(0.0, 1.0)

            images_out.append(cropped)
            masks_out.append(cropped_mask)
            crop_data_list.append((int(x_min), int(y_min), int(x_max - x_min + 1), int(y_max - y_min + 1)))
            # 预览：裁掉区域用暗红色半透明覆盖
            overlay_alpha = 0.35
            overlay_rgb = image_i.new_tensor([0.6, 0.0, 0.0]).view(1, 1, 3)
            preview = image_i[..., :3].clone()
            overlay_mask = image_i.new_ones((height, width), dtype=torch.bool)
            overlay_mask[y_min : y_max + 1, x_min : x_max + 1] = False
            if overlay_mask.any():
                preview[overlay_mask] = preview[overlay_mask] * (1.0 - overlay_alpha) + overlay_rgb * overlay_alpha
            preview_alpha = torch.maximum(image_i[..., 3:4], image_i.new_full((height, width, 1), overlay_alpha))
            preview_rgba = torch.cat([preview, preview_alpha], dim=2)
            previews_out.append(preview_rgba)
            ui_texts.append(
                f"Original: {width}x{height} -> Cropped: {x_max - x_min + 1}x{y_max - y_min + 1}"
            )

        # 裁剪图/蒙版与预览图尺寸可能不同（预览为原图尺寸），分别取最大再填充，避免 pad 越界。
        max_h = max(int(t.shape[0]) for t in images_out)
        max_w = max(int(t.shape[1]) for t in images_out)
        max_h_preview = max(int(t.shape[0]) for t in previews_out)
        max_w_preview = max(int(t.shape[1]) for t in previews_out)

        padded_images = [utils.pad_to_size(img, max_h, max_w) for img in images_out]
        padded_masks = [utils.pad_to_size(msk, max_h, max_w) for msk in masks_out]
        padded_previews = [utils.pad_to_size(img, max_h_preview, max_w_preview) for img in previews_out]

        images_batch = torch.stack(padded_images, dim=0)
        masks_batch = torch.stack(padded_masks, dim=0)
        previews_batch = torch.stack(padded_previews, dim=0)
        return {"ui": {"text": ui_texts}, "result": (images_batch, crop_data_list, masks_batch, previews_batch)}
