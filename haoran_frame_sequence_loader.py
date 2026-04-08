"""节点：Haoran加载序列帧 — 扫描序列帧文件夹，构建轻量 FrameSequence 描述对象。"""
from __future__ import annotations

import os
import re
import subprocess
import time

import numpy as np
import torch
from PIL import Image

from .frame_sequence import FrameSequence

_tag = "[Haoran加载序列帧]"


# ======================================================================
# FFmpeg 工具
# ======================================================================

def _get_ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def _natural_sort_key(filename: str):
    """数字感知排序 key：'frame_002.png' → ['frame_', 2, '.png']。"""
    parts = re.split(r"(\d+)", filename)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _detect_frame_pattern(folder: str, files: list[str]):
    """尝试检测 FFmpeg 兼容帧文件模式（如 %04d.png）。

    返回 (pattern, start_number) 或 (None, None)。
    """
    if len(files) < 2:
        return None, None

    first = os.path.basename(files[0])
    name, ext = os.path.splitext(first)

    # 纯数字：0001.png → %04d.png
    if name.isdigit():
        pad = len(name)
        start = int(name)
        for i, f in enumerate(files[: min(10, len(files))]):
            n = os.path.splitext(os.path.basename(f))[0]
            if not n.isdigit() or int(n) != start + i:
                return None, None
        return f"%0{pad}d{ext}", start

    # 前缀+数字：frame_001.png → frame_%03d.png
    m = re.match(r"^(.*?)(\d+)$", name)
    if m:
        prefix, num_str = m.group(1), m.group(2)
        pad = len(num_str)
        start = int(num_str)
        for i, f in enumerate(files[: min(10, len(files))]):
            n = os.path.splitext(os.path.basename(f))[0]
            if n != f"{prefix}{str(start + i).zfill(pad)}":
                return None, None
        return f"{prefix}%0{pad}d{ext}", start

    return None, None


def _generate_preview_video(
    seq: FrameSequence, preview_width: int, temp_dir: str
):
    """用 FFmpeg 生成预览视频。返回 (filename, format_mime) 或 (None, None)。"""
    ffmpeg = _get_ffmpeg()
    pattern, start_num = _detect_frame_pattern(seq.folder_path, seq.frame_files)
    timeout = max(int(seq.duration * 3), 60)

    for codec, ext, fmt in [
        ("libvpx-vp9", ".webm", "video/webm"),
        ("libx264", ".mp4", "video/mp4"),
    ]:
        filename = f"haoran_seq_{seq.cat_id}_{seq.frame_count}{ext}"
        output = os.path.join(temp_dir, filename)

        if pattern:
            cmd = [
                ffmpeg, "-y",
                "-framerate", str(seq.fps),
                "-start_number", str(start_num),
                "-i", os.path.join(seq.folder_path, pattern),
                "-vf", f"scale={preview_width}:-2",
                "-c:v", codec,
                "-crf", "35", "-b:v", "0",
                "-pix_fmt", "yuv420p",
                "-an", output,
            ]
        else:
            list_path = os.path.join(temp_dir, f"haoran_seq_{seq.cat_id}.txt")
            with open(list_path, "w", encoding="utf-8") as f:
                for fp in seq.frame_files:
                    safe = fp.replace("\\", "/").replace("'", "'\\''")
                    f.write(f"file '{safe}'\n")
                    f.write(f"duration {1.0 / seq.fps:.6f}\n")
            cmd = [
                ffmpeg, "-y",
                "-f", "concat", "-safe", "0",
                "-i", list_path,
                "-vf", f"scale={preview_width}:-2",
                "-c:v", codec,
                "-crf", "35", "-b:v", "0",
                "-pix_fmt", "yuv420p",
                "-an", output,
            ]

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout,
            )
            if result.returncode == 0 and os.path.isfile(output):
                print(f"{_tag} 预览视频: {filename} ({codec})")
                return filename, fmt
            print(f"{_tag} Warning: {codec} 返回码 {result.returncode}")
        except subprocess.TimeoutExpired:
            print(f"{_tag} Warning: FFmpeg 超时 ({timeout}s)")
        except Exception as e:
            print(f"{_tag} Warning: FFmpeg {codec} 失败: {e}")

    print(f"{_tag} Warning: 预览视频生成失败，仅输出 FrameSequence")
    return None, None


# ======================================================================
# 节点类
# ======================================================================

class HaoranFrameSequenceLoader:

    DESCRIPTION = (
        "加载序列帧文件夹，构建轻量 FrameSequence 描述对象（仅存路径，~KB 级），"
        "自动生成预览视频。下游节点通过 FrameSequence 按需读取帧数据，"
        "可直连 Haoran动态图层拼合 的 layer 输入端口。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "文件夹路径": ("STRING", {
                    "default": "",
                    "tooltip": "序列帧文件夹的绝对路径，支持直接粘贴或从资源管理器拖入",
                }),
                "帧格式": (["png", "jpg", "webp"], {
                    "default": "png",
                    "tooltip": "帧图片文件扩展名",
                }),
                "帧率": ("INT", {
                    "default": 30, "min": 1, "max": 120, "step": 1,
                    "tooltip": "序列帧播放帧率（fps），影响预览视频和下游时长计算",
                }),
                "预览宽度": ("INT", {
                    "default": 480, "min": 240, "max": 1920, "step": 8,
                    "tooltip": (
                        "仅影响节点内预览视频的宽度（高度按比例缩放），"
                        "不影响输出的 FRAME_SEQUENCE 和预览图。"
                        "输出数据始终保持原始分辨率"
                    ),
                }),
            },
        }

    RETURN_TYPES = ("FRAME_SEQUENCE", "IMAGE")
    RETURN_NAMES = ("序列帧", "预览图")
    FUNCTION = "load_frames"
    CATEGORY = "昊然"
    OUTPUT_NODE = True

    def load_frames(
        self, 文件夹路径: str, 帧格式: str, 帧率: int, 预览宽度: int,
    ):
        # ── 1. 校验 ──
        folder = 文件夹路径.strip()
        if not folder or not os.path.isdir(folder):
            raise ValueError(f"{_tag} 文件夹不存在: {folder}")

        ext = f".{帧格式.lower()}"
        all_names = [
            f for f in os.listdir(folder)
            if f.lower().endswith(ext) and not f.startswith(".")
        ]
        if not all_names:
            raise ValueError(
                f"{_tag} 未找到 {ext} 格式的帧文件，文件夹: {folder}"
            )

        all_names.sort(key=_natural_sort_key)
        frame_paths = [os.path.join(folder, f) for f in all_names]

        with Image.open(frame_paths[0]) as img:
            w, h = img.size

        dur = len(frame_paths) / max(帧率, 1)
        print(
            f"{_tag} 扫描到 {len(frame_paths)} 帧, "
            f"{帧率}fps, 时长 {dur:.1f}s"
        )
        print(
            f"{_tag} ★ 输出分辨率: {w}x{h}（原始分辨率）| "
            f"预览视频: {预览宽度}p（仅供节点内浏览，不影响输出）"
        )

        # ── 2. 构建 FrameSequence ──
        seq = FrameSequence(folder, frame_paths, 帧率, w, h)

        # ── 3. 预览视频 ──
        import folder_paths
        temp_dir = folder_paths.get_temp_directory()
        preview_filename, video_fmt = _generate_preview_video(
            seq, 预览宽度, temp_dir,
        )

        # ── 4. 第一帧 → IMAGE（取 RGB 通道，ComfyUI IMAGE 标准为 3 通道）──
        first_np = seq.get_frame(0)
        preview_image = torch.from_numpy(first_np[..., :3].copy()).unsqueeze(0)

        # ── 5. 返回 ──
        ui_data: dict = {
            "frame_info": [{
                "cat_id": seq.cat_id,
                "frame_count": seq.frame_count,
                "resolution": seq.resolution,
                "duration": f"{dur:.1f}s",
                "fps": 帧率,
            }],
        }
        if preview_filename:
            ui_data["videos"] = [{
                "filename": preview_filename,
                "subfolder": "",
                "type": "temp",
                "format": video_fmt,
            }]

        print(f"{_tag} 完成: {seq}")
        return {"ui": ui_data, "result": (seq, preview_image)}

    @classmethod
    def IS_CHANGED(cls, 文件夹路径, 帧格式, 帧率, 预览宽度):
        try:
            folder = 文件夹路径.strip()
            if not os.path.isdir(folder):
                return str(time.time())
            stat = os.stat(folder)
            ext = f".{帧格式.lower()}"
            count = sum(
                1 for f in os.listdir(folder) if f.lower().endswith(ext)
            )
            return f"{folder}_{stat.st_mtime}_{count}_{帧率}"
        except Exception:
            return str(time.time())


# ======================================================================
# 文件夹选择器 API（注册到 ComfyUI 路由）
# ======================================================================

try:
    from server import PromptServer
    from aiohttp import web

    @PromptServer.instance.routes.post("/haoran/select_folder")
    async def _api_select_folder(request):
        """弹出系统文件夹选择对话框，返回选中路径。"""
        import asyncio

        def _open_dialog():
            try:
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                path = filedialog.askdirectory(title="选择序列帧文件夹")
                root.destroy()
                return path or ""
            except Exception:
                return ""

        loop = asyncio.get_event_loop()
        path = await loop.run_in_executor(None, _open_dialog)
        return web.json_response({"path": path})

except Exception:
    pass
