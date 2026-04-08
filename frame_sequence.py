"""FrameSequence — 轻量序列帧描述对象（仅存路径，不加载像素数据）。

内存占用 ~KB 级（只存路径字符串列表），
对比 IMAGE tensor：1500帧 1080p ≈ 36GB → FrameSequence ≈ 300KB。
下游节点通过 get_frame() / iter_frames() 按需从磁盘读取帧数据。

VideoFrameSequence — 基于视频文件的 FrameSequence，随机帧访问走 cv2.VideoCapture。
compositor 管道渲染输出视频文件后，包装为 VideoFrameSequence，下游预览节点
检测 video_path 属性实现零重编码直通播放。
"""
from __future__ import annotations

import os
from typing import Generator

import numpy as np
import torch
from PIL import Image

try:
    import cv2 as _cv2

    _cv2_available = True
except ImportError:
    _cv2 = None
    _cv2_available = False


class FrameSequence:
    """序列帧描述对象，供节点间传递。"""

    def __init__(
        self,
        folder_path: str,
        frame_files: list[str],
        fps: int,
        width: int,
        height: int,
    ):
        self.folder_path = folder_path
        self.frame_files = frame_files
        self.fps = fps
        self.width = width
        self.height = height
        self.frame_count = len(frame_files)
        self.cat_id = os.path.basename(folder_path)

    # ── 与 tensor (B,H,W,C) 对齐的接口 ──

    def __len__(self) -> int:
        """等价于 tensor.shape[0]。"""
        return self.frame_count

    def get_size(self) -> tuple[int, int]:
        """返回 (height, width)，等价于 tensor.shape[1], tensor.shape[2]。"""
        return (self.height, self.width)

    # ── 帧访问 ──

    def get_frame(self, index: int) -> np.ndarray:
        """按需加载单帧，返回 numpy [H, W, 4] RGBA float32 归一化到 [0,1]。

        优先 cv2（~3x PIL），兜底 PIL。保留 alpha 通道确保透明区域正确合成。
        """
        index = max(0, min(index, self.frame_count - 1))
        path = self.frame_files[index]
        if _cv2_available:
            img = _cv2.imread(path, _cv2.IMREAD_UNCHANGED)
            if img is not None:
                if img.ndim == 2:
                    h, w = img.shape
                    rgba = np.stack(
                        [img, img, img, np.full((h, w), 255, dtype=np.uint8)],
                        axis=-1,
                    )
                elif img.shape[2] == 3:
                    rgba = _cv2.cvtColor(img, _cv2.COLOR_BGR2RGBA)
                elif img.shape[2] >= 4:
                    rgba = _cv2.cvtColor(img[..., :4], _cv2.COLOR_BGRA2RGBA)
                else:
                    rgba = img
                return rgba.astype(np.float32) / 255.0
        img = Image.open(path).convert("RGBA")
        return np.array(img, dtype=np.float32) / 255.0

    def get_frames_batch(self, start: int, count: int) -> torch.Tensor:
        """加载一批帧，返回 tensor [N, H, W, 4] RGBA。"""
        end = min(start + count, self.frame_count)
        frames = [self.get_frame(i) for i in range(start, end)]
        return torch.from_numpy(np.stack(frames, axis=0))

    def iter_frames(
        self, batch_size: int = 1
    ) -> Generator[torch.Tensor, None, None]:
        """迭代器，逐批 yield 帧 tensor，内存中同时只有 batch_size 帧。"""
        for i in range(0, self.frame_count, batch_size):
            yield self.get_frames_batch(i, batch_size)

    def get_frame_path(self, index: int) -> str:
        """获取单帧文件路径（供 FFmpeg 等直接使用）。"""
        return self.frame_files[max(0, min(index, self.frame_count - 1))]

    # ── 属性 ──

    @property
    def duration(self) -> float:
        """总时长（秒）。"""
        return self.frame_count / max(self.fps, 1)

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"

    def __repr__(self) -> str:
        return (
            f"FrameSequence({self.cat_id}, {self.frame_count}帧, "
            f"{self.resolution}, {self.fps}fps, {self.duration:.1f}s)"
        )


class VideoFrameSequence(FrameSequence):
    """基于视频文件的 FrameSequence，随机帧访问走 cv2.VideoCapture。

    compositor 管道渲染直接输出视频文件后包装为本类。下游预览节点检测
    ``video_path`` 属性即可零重编码直通播放。需要逐帧像素时仍可通过
    ``get_frame(i)`` 随机访问（适用于再次输入 compositor 等场景）。
    """

    def __init__(
        self,
        video_path: str,
        fps: int,
        width: int,
        height: int,
        frame_count: int,
        folder_path: str | None = None,
    ):
        super().__init__(
            folder_path=folder_path or os.path.dirname(video_path),
            frame_files=[],
            fps=fps,
            width=width,
            height=height,
        )
        self.video_path = video_path
        self.frame_count = frame_count

    def get_frame(self, index: int) -> np.ndarray:
        """通过 cv2.VideoCapture seek 读取单帧，返回 RGBA float32 [0,1]。"""
        index = max(0, min(index, self.frame_count - 1))
        if not _cv2_available:
            return np.zeros((self.height, self.width, 4), dtype=np.float32)
        cap = _cv2.VideoCapture(self.video_path)
        try:
            cap.set(_cv2.CAP_PROP_POS_FRAMES, index)
            ret, frame = cap.read()
        finally:
            cap.release()
        if not ret or frame is None:
            return np.zeros((self.height, self.width, 4), dtype=np.float32)
        rgba = _cv2.cvtColor(frame, _cv2.COLOR_BGR2RGBA)
        return rgba.astype(np.float32) / 255.0

    def get_frame_path(self, index: int) -> str:
        return self.video_path

    def __repr__(self) -> str:
        return (
            f"VideoFrameSequence({os.path.basename(self.video_path)}, "
            f"{self.frame_count}帧, {self.resolution}, {self.fps}fps, "
            f"{self.duration:.1f}s)"
        )
