"""公共工具函数，供各节点模块使用。"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter

try:
    from scipy.ndimage import gaussian_filter
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def tensor_to_pil_image(tensor: torch.Tensor) -> Image.Image:
    """Convert a single image tensor (H, W, C) in 0..1 to a PIL Image."""
    if tensor.dim() != 3:
        raise ValueError(f"Expected a 3D image tensor, got shape {tuple(tensor.shape)}")

    tensor = tensor.detach().cpu().clamp(0, 1)
    height, width, channels = tensor.shape

    if channels == 1:
        array = (tensor[..., 0] * 255.0).round().to(torch.uint8).numpy()
        return Image.fromarray(array, mode="L")

    if channels == 3:
        array = (tensor * 255.0).round().to(torch.uint8).numpy()
        return Image.fromarray(array, mode="RGB")

    if channels == 4:
        array = (tensor * 255.0).round().to(torch.uint8).numpy()
        return Image.fromarray(array, mode="RGBA")

    raise ValueError(f"Unsupported channel count: {channels}")


def pil_to_numpy_float(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL image to float32 numpy array in 0..1, shape (H, W, C)."""
    array = np.array(pil_image, dtype=np.float32)
    if array.ndim == 2:
        array = array[..., None]
    return array / 255.0


def ensure_rgba(pil_image: Image.Image) -> Image.Image:
    """Ensure a PIL image is in RGBA mode."""
    if pil_image.mode == "RGBA":
        return pil_image
    return pil_image.convert("RGBA")


def resize_pil(pil_image: Image.Image, width: int, height: int, interpolation: str = "Lanczos") -> Image.Image:
    """Resize with selectable interpolation, clamping to at least 1 pixel."""
    width = max(int(width), 1)
    height = max(int(height), 1)

    interp_map = {
        "Nearest": Image.Resampling.NEAREST,
        "Bilinear": Image.Resampling.BILINEAR,
        "Bicubic": Image.Resampling.BICUBIC,
        "Lanczos": Image.Resampling.LANCZOS,
    }
    resample = interp_map.get(interpolation, Image.Resampling.LANCZOS)
    return pil_image.resize((width, height), resample=resample)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (0..1) to linear (0..1)."""
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Convert linear (0..1) to sRGB (0..1)."""
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * (rgb ** (1.0 / 2.4)) - 0.055)


def compute_weighted_centroid(image_rgba: np.ndarray) -> Optional[Tuple[float, float]]:
    """Compute centroid from alpha if available, otherwise from luminance."""
    if image_rgba.ndim != 3 or image_rgba.shape[2] < 3:
        return None

    h, w = image_rgba.shape[0], image_rgba.shape[1]
    if image_rgba.shape[2] >= 4:
        weights = image_rgba[..., 3]
        if np.sum(weights) <= 1e-6:
            weights = None
    else:
        weights = None

    if weights is None:
        rgb = image_rgba[..., :3]
        luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        weights = luminance

    total = float(np.sum(weights))
    if total <= 1e-6:
        return None

    ys, xs = np.indices((h, w))
    cx = float(np.sum(xs * weights) / total)
    cy = float(np.sum(ys * weights) / total)
    return cx, cy


def compute_largest_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Compute bbox of the largest connected component in mask (mask > 0)."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    best_area = 0
    best_bbox = None

    for y in range(h):
        for x in range(w):
            if mask[y, x] <= 0 or visited[y, x]:
                continue

            stack = [(y, x)]
            visited[y, x] = True
            min_x = max_x = x
            min_y = max_y = y
            area = 0

            while stack:
                cy, cx = stack.pop()
                area += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy

                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx] > 0:
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            if area > best_area:
                best_area = area
                best_bbox = (min_x, min_y, (max_x - min_x + 1), (max_y - min_y + 1))

    return best_bbox


def compute_mask_angle(mask: np.ndarray) -> float:
    """Estimate mask orientation angle in degrees using PCA. Returns angle in degrees."""
    ys, xs = np.where(mask > 0)
    if xs.size < 3:
        return 0.0

    coords = np.stack([xs, ys], axis=1).astype(np.float32)
    mean = coords.mean(axis=0)
    centered = coords - mean
    cov = np.cov(centered, rowvar=False)

    try:
        eig_vals, eig_vecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return 0.0

    order = np.argsort(eig_vals)[::-1]
    principal = eig_vecs[:, order[0]]
    angle = np.degrees(np.arctan2(principal[1], principal[0]))
    return float(angle)


def compute_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Compute bounding box from a 2D mask array in 0..1. Returns (x, y, w, h)."""
    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())
    return x_min, y_min, (x_max - x_min + 1), (y_max - y_min + 1)


def smooth_mask_aa(mask: np.ndarray, sigma: float = 0.8) -> np.ndarray:
    """对蒙版做高斯平滑抗锯齿，sigma 越小保留细节越多。返回 float32 0..1。"""
    mask = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if sigma <= 0:
        return mask
    if _HAS_SCIPY:
        return np.clip(gaussian_filter(mask, sigma=sigma, mode="nearest"), 0.0, 1.0).astype(np.float32)
    # 无 scipy 时用 PIL 高斯模糊（radius 至少 1）
    radius = max(1, int(round(sigma)))
    pil = Image.fromarray((mask * 255.0).round().astype(np.uint8), mode="L")
    pil = pil.filter(ImageFilter.GaussianBlur(radius=radius))
    return (np.array(pil, dtype=np.float32) / 255.0).clip(0.0, 1.0)


def compute_alignment_offset(alignment: str, target_w: int, target_h: int, new_w: int, new_h: int) -> Tuple[int, int]:
    """Compute placement offset inside target rectangle based on alignment."""
    alignment = alignment.lower()
    if alignment == "top":
        offset_x = (target_w - new_w) / 2.0
        offset_y = 0
    elif alignment == "bottom":
        offset_x = (target_w - new_w) / 2.0
        offset_y = target_h - new_h
    elif alignment == "left":
        offset_x = 0
        offset_y = (target_h - new_h) / 2.0
    elif alignment == "right":
        offset_x = target_w - new_w
        offset_y = (target_h - new_h) / 2.0
    else:
        offset_x = (target_w - new_w) / 2.0
        offset_y = (target_h - new_h) / 2.0

    return int(round(offset_x)), int(round(offset_y))


def blend_over(
    background_rgba: np.ndarray,
    source_rgba: np.ndarray,
    mask_alpha: np.ndarray,
    alpha_blend: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Composite source over background with mask alpha. Returns (out_rgba, mask_out)."""
    bg_rgb = background_rgba[..., :3]
    bg_a = background_rgba[..., 3]

    src_rgb = source_rgba[..., :3]
    src_a_base = source_rgba[..., 3]

    mask_out = np.clip(src_a_base * mask_alpha * alpha_blend, 0.0, 1.0)
    src_a = np.clip(mask_out, 0.0, 1.0)

    out_a = src_a + bg_a * (1.0 - src_a)
    out_rgb = np.zeros_like(bg_rgb)

    non_zero = out_a > 1e-6
    if np.any(non_zero):
        src_term = src_rgb * src_a[..., None]
        bg_term = bg_rgb * bg_a[..., None] * (1.0 - src_a[..., None])
        out_rgb[non_zero] = (src_term + bg_term)[non_zero] / out_a[..., None][non_zero]

    out_rgba = np.dstack([out_rgb, out_a])
    return out_rgba, mask_out


def compute_alpha_bbox(alpha: torch.Tensor, threshold: float) -> Optional[Tuple[int, int, int, int]]:
    """Compute bounding box from an alpha tensor. Returns (x_min, y_min, x_max, y_max)."""
    mask = alpha > threshold
    if not torch.any(mask):
        return None
    ys, xs = torch.nonzero(mask, as_tuple=True)
    x_min = int(xs.min().item())
    x_max = int(xs.max().item())
    y_min = int(ys.min().item())
    y_max = int(ys.max().item())
    return x_min, y_min, x_max, y_max


def expand_to_size(min_v: int, max_v: int, target_size: int, limit: int) -> Tuple[int, int]:
    """Expand [min_v, max_v] to target_size, clamping to [0, limit-1]."""
    current = max_v - min_v + 1
    if current >= target_size:
        return min_v, max_v

    center = (min_v + max_v) / 2.0
    new_min = int(round(center - (target_size - 1) / 2.0))
    new_max = new_min + target_size - 1

    if new_min < 0:
        new_max += -new_min
        new_min = 0

    if new_max >= limit:
        shift = new_max - (limit - 1)
        new_min -= shift
        new_max -= shift

    new_min = max(new_min, 0)
    new_max = min(new_max, limit - 1)
    return new_min, new_max


def pad_to_size(image: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Pad image to target size on the bottom/right with zeros. No resampling."""
    height, width = int(image.shape[0]), int(image.shape[1])
    if height == target_h and width == target_w:
        return image

    if image.dim() == 3:
        channels = int(image.shape[2])
        padded = image.new_zeros((target_h, target_w, channels))
        padded[:height, :width, :] = image
        return padded

    padded = image.new_zeros((target_h, target_w))
    padded[:height, :width] = image
    return padded
