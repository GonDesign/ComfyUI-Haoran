"""节点：Haoran序列帧缩放 — 对 FrameSequence 进行缩放，输出缩放后序列帧 + 批次 IMAGE。"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .frame_sequence import FrameSequence

_tag = "[Haoran序列帧缩放]"


# ======================================================================
# ResizedFrameSequence 包装类
# ======================================================================

class ResizedFrameSequence:
    """对原始 FrameSequence 的缩放包装，保持相同接口以兼容下游节点。"""

    def __init__(self, source: FrameSequence, width: int, height: int):
        self._source = source
        self.width = width
        self.height = height
        self.frame_count = source.frame_count
        self.fps = source.fps
        self.folder_path = source.folder_path
        self.frame_files = source.frame_files
        self.cat_id = source.cat_id

    def get_size(self) -> tuple[int, int]:
        return (self.height, self.width)

    def get_frame(self, index: int) -> np.ndarray:
        raw = self._source.get_frame(index)
        h_raw, w_raw = raw.shape[:2]
        if h_raw == self.height and w_raw == self.width:
            return raw
        uint8 = (np.clip(raw, 0, 1) * 255).astype(np.uint8)
        pil = Image.fromarray(uint8, "RGBA")
        pil = pil.resize((self.width, self.height), Image.LANCZOS)
        return np.array(pil, dtype=np.float32) / 255.0

    def get_frames_batch(self, start: int, count: int) -> torch.Tensor:
        end = min(start + count, self.frame_count)
        frames = [self.get_frame(i) for i in range(start, end)]
        return torch.from_numpy(np.stack(frames, axis=0))

    def get_frame_path(self, index: int) -> str:
        return self._source.get_frame_path(index)

    @property
    def duration(self) -> float:
        return self.frame_count / max(self.fps, 1)

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"

    def __len__(self) -> int:
        return self.frame_count

    def __repr__(self) -> str:
        return (
            f"ResizedFrameSequence({self.cat_id}, {self.frame_count}帧, "
            f"{self.resolution}, {self.fps}fps)"
        )


# ======================================================================
# 节点类
# ======================================================================

class HaoranFrameSequenceResize:

    DESCRIPTION = (
        "对 FrameSequence 序列帧进行缩放。支持指定尺寸或按比例缩放，"
        "输出缩放后的 FRAME_SEQUENCE（可连接 Haoran动态图层拼合 等下游节点）"
        "以及批次 IMAGE 张量。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "序列帧": ("FRAME_SEQUENCE", {
                    "tooltip": "由 Haoran加载序列帧 输出的序列帧对象",
                }),
                "缩放模式": (["指定尺寸", "按比例缩放"], {
                    "default": "按比例缩放",
                    "tooltip": "指定尺寸：手动设置宽高像素值；按比例缩放：使用缩放倍率",
                }),
                "宽度": ("INT", {
                    "default": 512, "min": 1, "max": 8192, "step": 1,
                    "tooltip": "指定尺寸模式下的目标宽度（像素）",
                }),
                "高度": ("INT", {
                    "default": 512, "min": 1, "max": 8192, "step": 1,
                    "tooltip": "指定尺寸模式下的目标高度（像素）",
                }),
                "缩放比例": ("FLOAT", {
                    "default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01,
                    "tooltip": "按比例缩放模式下的缩放倍率（1.0=原尺寸，0.5=缩小一半，2.0=放大两倍）",
                }),
            },
        }

    RETURN_TYPES = ("FRAME_SEQUENCE", "IMAGE")
    RETURN_NAMES = ("缩放序列帧", "批次图片")
    FUNCTION = "resize"
    CATEGORY = "昊然"

    def resize(self, 序列帧, 缩放模式, 宽度, 高度, 缩放比例):
        if not (hasattr(序列帧, "get_frame") and hasattr(序列帧, "frame_count")):
            raise ValueError(f"{_tag} 输入不是有效的 FRAME_SEQUENCE 对象")

        src_h, src_w = 序列帧.get_size()

        if 缩放模式 == "按比例缩放":
            dst_w = max(1, round(src_w * 缩放比例))
            dst_h = max(1, round(src_h * 缩放比例))
        else:
            dst_w = max(1, int(宽度))
            dst_h = max(1, int(高度))

        print(f"{_tag} {src_w}x{src_h} → {dst_w}x{dst_h} ({序列帧.frame_count}帧)")

        resized_seq = ResizedFrameSequence(序列帧, dst_w, dst_h)

        batch = resized_seq.get_frames_batch(0, resized_seq.frame_count)
        image_out = batch[..., :3]

        print(f"{_tag} 完成: IMAGE {tuple(image_out.shape)}, FRAME_SEQUENCE {resized_seq}")
        return (resized_seq, image_out)
