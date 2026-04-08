"""节点：Haoran图片转视频 — 将 IMAGE batch 按时间戳合成 MP4 视频，支持合并音频。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time as _time
import wave
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from . import utils

try:
    import folder_paths
except ImportError:
    folder_paths = None


def _find_ffmpeg() -> Optional[str]:
    """依次尝试系统 PATH → imageio-ffmpeg 获取 ffmpeg 可执行路径。"""
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, Exception):
        pass
    return None


def _cover_resize(pil_img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """等比缩放 + 居中裁剪到目标尺寸。"""
    src_w, src_h = pil_img.size
    if src_w == target_w and src_h == target_h:
        return pil_img
    scale = max(target_w / src_w, target_h / src_h)
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))
    resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def _save_audio_to_wav(audio_dict: dict, path: str):
    """将 ComfyUI AUDIO dict 写为 16-bit WAV 文件。"""
    waveform = audio_dict["waveform"]
    sr = audio_dict["sample_rate"]
    if waveform.dim() == 3:
        waveform = waveform.squeeze(0)
    data = (waveform.cpu().float().numpy() * 32767).clip(-32768, 32767).astype(np.int16)
    channels = data.shape[0]
    interleaved = data.T.flatten()
    with wave.open(path, "w") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())


def _get_audio_duration(audio_dict: dict) -> float:
    waveform = audio_dict["waveform"]
    sr = audio_dict["sample_rate"]
    if waveform.dim() == 3:
        waveform = waveform.squeeze(0)
    return waveform.shape[-1] / sr


def _get_image_for_time(t: float, timestamps: List[Tuple[float, float]]) -> int:
    """按设计规则为时刻 t 选择图片索引（后面的索引优先）。"""
    for i in range(len(timestamps) - 1, -1, -1):
        start, end = timestamps[i]
        if start <= t < end:
            return i
    if t < timestamps[0][0]:
        return 0
    best_idx = 0
    best_end = -float("inf")
    for i, (start, end) in enumerate(timestamps):
        if end <= t and end > best_end:
            best_idx = i
            best_end = end
    return best_idx


def _build_segments(
    total_frames: int, fps: int,
    timestamps: List[Tuple[float, float]], n_images: int
) -> List[Tuple[int, float]]:
    """预计算连续段：返回 [(image_index, duration_seconds), ...]。"""
    segments: List[Tuple[int, float]] = []
    prev_idx = -1
    seg_frames = 0
    for frame_i in range(total_frames):
        t = frame_i / fps
        img_idx = min(_get_image_for_time(t, timestamps), n_images - 1)
        if img_idx == prev_idx:
            seg_frames += 1
        else:
            if prev_idx >= 0:
                segments.append((prev_idx, seg_frames / fps))
            prev_idx = img_idx
            seg_frames = 1
    if prev_idx >= 0:
        segments.append((prev_idx, seg_frames / fps))
    return segments


class HaoranImageToVideo:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory() if folder_paths else tempfile.gettempdir()
        self.type = "output"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图片": ("IMAGE",),
                "时间戳": ("STRING", {"default": "[[0, 5]]", "multiline": True}),
                "帧率": ("INT", {"default": 24, "min": 1, "max": 60, "step": 1}),
                "音频延长": ("BOOLEAN", {"default": True}),
                "保存文件名": ("STRING", {"default": "haoran_video"}),
            },
            "optional": {
                "音频": ("AUDIO",),
            },
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("STRING", "HAORAN_VIDEO")
    RETURN_NAMES = ("视频路径", "视频")
    FUNCTION = "render"
    CATEGORY = "昊然"
    OUTPUT_NODE = True

    # ------------------------------------------------------------------

    def render(self, 图片, 时间戳, 帧率, 音频延长, 保存文件名, 音频=None):
        # ---- 诊断：打印原始输入类型 ----
        _tag = "[Haoran图片转视频]"
        print(f"{_tag} ===== 输入诊断 =====")
        print(f"{_tag} type(图片)={type(图片).__name__}, "
              f"type(时间戳)={type(时间戳).__name__}")

        # ---- INPUT_IS_LIST: 所有输入都是 list，逐一拆解 ----
        if isinstance(图片, list):
            print(f"{_tag} 图片 list 长度={len(图片)}")
            tensors = []
            for i, t in enumerate(图片):
                if not isinstance(t, torch.Tensor):
                    print(f"{_tag}   图片[{i}] 不是 Tensor: {type(t).__name__}")
                    continue
                print(f"{_tag}   图片[{i}] shape={tuple(t.shape)} dim={t.dim()}")
                if t.dim() == 3:
                    t = t.unsqueeze(0)
                tensors.append(t)
            images = torch.cat(tensors, dim=0) if tensors else None
            if images is None:
                raise ValueError(f"{_tag} 未收到有效图片")
        else:
            if isinstance(图片, torch.Tensor):
                print(f"{_tag} 图片 tensor shape={tuple(图片.shape)} dim={图片.dim()}")
                images = 图片 if 图片.dim() == 4 else 图片.unsqueeze(0)
            else:
                raise ValueError(f"{_tag} 图片类型异常: {type(图片).__name__}")

        print(f"{_tag} 最终 images shape={tuple(images.shape)}")

        ts_str:  str  = 时间戳[0]  if isinstance(时间戳,  list) else 时间戳
        fps:     int  = 帧率[0]    if isinstance(帧率,    list) else 帧率
        extend:  bool = 音频延长[0] if isinstance(音频延长, list) else 音频延长
        fname:   str  = 保存文件名[0] if isinstance(保存文件名, list) else 保存文件名

        audio = None
        if 音频 is not None:
            audio = 音频[0] if isinstance(音频, list) else 音频

        # ---- ffmpeg ----
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError(
                "[Haoran图片转视频] 未找到 ffmpeg，请安装 ffmpeg 或执行: pip install imageio-ffmpeg"
            )

        # ---- 解析时间戳 ----
        try:
            ts_list = json.loads(ts_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"[Haoran图片转视频] 时间戳 JSON 解析失败: {e}") from e

        if not ts_list:
            raise ValueError("[Haoran图片转视频] 时间戳为空")

        valid_ts: List[Tuple[float, float]] = []
        for i, item in enumerate(ts_list):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                print(f"[Haoran图片转视频] Warning: 时间戳[{i}] 格式异常，跳过")
                continue
            start, end = float(item[0]), float(item[1])
            if start > end:
                print(f"[Haoran图片转视频] Warning: 时间戳[{i}] start({start}) > end({end})，跳过")
                continue
            valid_ts.append((start, end))

        if not valid_ts:
            raise ValueError("[Haoran图片转视频] 无有效时间戳")

        # ---- 图片 / 时间戳对齐 ----
        num_images = images.shape[0]
        num_ts = len(valid_ts)
        print(f"[Haoran图片转视频] 收到 {num_images} 张图片, {num_ts} 条时间戳")
        if num_images != num_ts:
            print(f"[Haoran图片转视频] Warning: 图片数 ≠ 时间戳数，取 min({min(num_images, num_ts)})")
        n = min(num_images, num_ts)
        valid_ts = valid_ts[:n]

        # ---- 目标分辨率（偶数对齐） ----
        first_img = utils.tensor_to_pil_image(images[0])
        target_w, target_h = first_img.size
        target_w = target_w if target_w % 2 == 0 else target_w + 1
        target_h = target_h if target_h % 2 == 0 else target_h + 1

        pil_frames: List[np.ndarray] = []
        for i in range(n):
            pil = utils.tensor_to_pil_image(images[i]).convert("RGB")
            pil = _cover_resize(pil, target_w, target_h)
            pil_frames.append(np.array(pil))

        # ---- 视频总时长 ----
        last_ts_end = valid_ts[-1][1]
        audio_duration = 0.0
        if audio is not None:
            audio_duration = _get_audio_duration(audio)

        if extend and audio is not None and audio_duration > last_ts_end:
            total_duration = audio_duration
        else:
            total_duration = last_ts_end
        total_frame_count = max(1, int(round(total_duration * fps)))

        # ---- 输出路径 ----
        if folder_paths:
            full_output_folder, filename_base, counter, subfolder, _ = \
                folder_paths.get_save_image_path(fname, self.output_dir)
        else:
            full_output_folder = self.output_dir
            filename_base = fname
            counter = 1
            subfolder = ""

        os.makedirs(full_output_folder, exist_ok=True)
        video_filename = f"{filename_base}_{counter:05d}.mp4"
        video_path = os.path.join(full_output_folder, video_filename)

        # ---- 预计算连续段 ----
        t0 = _time.time()
        segments = _build_segments(total_frame_count, fps, valid_ts, n)
        print(f"{_tag} {total_frame_count} 帧 → {len(segments)} 段"
              f" ({total_duration:.1f}s, {fps}fps)")
        for si, (seg_idx, seg_dur) in enumerate(segments):
            print(f"{_tag}   段[{si}]: 图片[{seg_idx}] 持续 {seg_dur:.3f}s")

        # ---- 写入临时图片 + concat 文件 ----
        temp_dir = tempfile.mkdtemp(prefix="haoran_video_")
        video_no_audio = os.path.join(temp_dir, "video_raw.mp4")

        unique_indices = set(seg[0] for seg in segments)
        img_files: dict[int, str] = {}
        for idx in unique_indices:
            img_path = os.path.join(temp_dir, f"img_{idx:04d}.png")
            Image.fromarray(pil_frames[idx]).save(img_path)
            img_files[idx] = img_path.replace("\\", "/")

        concat_path = os.path.join(temp_dir, "concat.txt")
        with open(concat_path, "w", encoding="utf-8") as f:
            for img_idx, dur in segments:
                f.write(f"file '{img_files[img_idx]}'\n")
                f.write(f"duration {dur:.6f}\n")
            f.write(f"file '{img_files[segments[-1][0]]}'\n")

        # ---- ffmpeg concat 编码 ----
        encode_cmd = [
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0",
            "-i", concat_path,
            "-r", str(fps),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "fast",
            "-crf", "23",
            "-vsync", "cfr",
            video_no_audio,
        ]

        try:
            proc_result = subprocess.run(
                encode_cmd, capture_output=True, timeout=600
            )
        except Exception as e:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise RuntimeError(f"[Haoran图片转视频] ffmpeg 编码失败: {e}") from e

        if proc_result.returncode != 0:
            err_msg = proc_result.stderr.decode(errors="replace")[:500]
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise RuntimeError(f"[Haoran图片转视频] ffmpeg 编码失败: {err_msg}")

        encode_time = _time.time() - t0
        print(f"[Haoran图片转视频] 视频编码完成, 耗时 {encode_time:.1f}s")

        # ---- 合并音频 ----
        if audio is not None:
            audio_wav = os.path.join(temp_dir, "audio.wav")
            try:
                _save_audio_to_wav(audio, audio_wav)
            except Exception as e:
                print(f"[Haoran图片转视频] 音频写入失败，输出无声视频: {e}")
                shutil.move(video_no_audio, video_path)
                shutil.rmtree(temp_dir, ignore_errors=True)
                return self._make_result(video_path, video_filename, subfolder)

            mux_cmd = [
                ffmpeg, "-y",
                "-i", video_no_audio,
                "-i", audio_wav,
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
            ]
            if not extend:
                mux_cmd.append("-shortest")
            mux_cmd.append(video_path)

            try:
                result = subprocess.run(mux_cmd, capture_output=True, timeout=300)
                if result.returncode != 0:
                    print("[Haoran图片转视频] 音频合并失败:",
                          result.stderr.decode(errors="replace")[:500])
                    shutil.move(video_no_audio, video_path)
                else:
                    print(f"[Haoran图片转视频] 视频已保存: {video_path}")
            except Exception as e:
                print(f"[Haoran图片转视频] 音频合并异常: {e}")
                shutil.move(video_no_audio, video_path)
        else:
            shutil.move(video_no_audio, video_path)
            print(f"[Haoran图片转视频] 视频已保存（无音频）: {video_path}")

        shutil.rmtree(temp_dir, ignore_errors=True)
        return self._make_result(video_path, video_filename, subfolder)

    # ------------------------------------------------------------------

    @staticmethod
    def _make_result(video_path: str, video_filename: str, subfolder: str):
        video_info = {
            "filename": video_filename,
            "subfolder": subfolder,
            "type": "output",
        }
        return (video_path, video_info)
