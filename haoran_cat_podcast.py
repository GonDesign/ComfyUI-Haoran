"""节点：Haoran播客动画拼接 — 读取动作匹配表，按顺序拼接序列帧动画并叠加播客音频。

支持输出 MP4（H.264/H.265）或 WebM（VP9 + 透明通道）。

核心架构：单节点 + 三轨 FFmpeg 策略
  Phase 0: 环境预检（FFmpeg / Pillow / 磁盘可写）+ GPU 显存释放
  Phase 1: 解析校验（JSON / 素材 / 音频）+ 智能变速计算
  Phase 2: FFmpeg 渲染合成
    Track A: concat filter 直拼（≤15 段，最快）
    Track C: 分段并行编码 + concat demuxer 合并（>15 段，O(1) 内存）
    Track B: 临时目录 image2（兜底）
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time as _time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from .frame_sequence import FrameSequence

try:
    import folder_paths
except ImportError:
    folder_paths = None

_tag = "[Haoran播客动画拼接]"

# ============================================================
# 模块级状态：临时目录生命周期管理
# ============================================================

_temp_dirs: List[str] = []
_temp_dirs_lock = threading.Lock()
_MAX_TEMP_DIRS = 2
_TEMP_PREFIX = "catpodcast_"
_STALE_THRESHOLD = 3600  # 1 小时


def cleanup_stale_temp_dirs():
    """后台清理超过 1 小时的残留临时目录（启动时由 __init__.py 调用）。"""
    try:
        temp_root = tempfile.gettempdir()
        for entry in os.scandir(temp_root):
            if entry.name.startswith(_TEMP_PREFIX) and entry.is_dir():
                try:
                    if _time.time() - os.path.getmtime(entry.path) > _STALE_THRESHOLD:
                        shutil.rmtree(entry.path, ignore_errors=True)
                except OSError:
                    pass
    except Exception:
        pass


def _manage_temp_dirs():
    """创建前清理：当历史临时目录数 >= _MAX_TEMP_DIRS 时，清理最旧的。"""
    with _temp_dirs_lock:
        while len(_temp_dirs) >= _MAX_TEMP_DIRS:
            old = _temp_dirs.pop(0)
            shutil.rmtree(old, ignore_errors=True)


def _register_temp_dir(path: str):
    with _temp_dirs_lock:
        _temp_dirs.append(path)


def _unregister_temp_dir(path: str):
    with _temp_dirs_lock:
        if path in _temp_dirs:
            _temp_dirs.remove(path)


# ============================================================
# FFmpeg 环境检测
# ============================================================

def _find_ffmpeg() -> Optional[str]:
    """依次尝试系统 PATH → imageio-ffmpeg → ComfyUI 内置路径。"""
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, Exception):
        pass
    if folder_paths:
        candidates = [
            os.path.join(os.path.dirname(folder_paths.base_path), "bin", "ffmpeg"),
            os.path.join(os.path.dirname(folder_paths.base_path), "bin", "ffmpeg.exe"),
        ]
        for c in candidates:
            if os.path.isfile(c):
                return c
    return None


def _find_ffprobe() -> Optional[str]:
    fp = shutil.which("ffprobe")
    if fp:
        return fp
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        probe = ff.replace("ffmpeg", "ffprobe")
        if os.path.isfile(probe):
            return probe
    except (ImportError, Exception):
        pass
    if folder_paths:
        candidates = [
            os.path.join(os.path.dirname(folder_paths.base_path), "bin", "ffprobe"),
            os.path.join(os.path.dirname(folder_paths.base_path), "bin", "ffprobe.exe"),
        ]
        for c in candidates:
            if os.path.isfile(c):
                return c
    return None


def _check_ffmpeg_version(ffmpeg_path: str) -> Optional[str]:
    try:
        r = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True, timeout=10,
        )
        first_line = r.stdout.decode(errors="replace").split("\n")[0]
        m = re.search(r"ffmpeg version (\S+)", first_line)
        return m.group(1) if m else first_line.strip()
    except Exception:
        return None


# ============================================================
# 数字感知排序
# ============================================================

def _natural_sort_key(filename: str):
    """提取文件名中最后一组数字作为排序 key，无数字时 fallback 到字典序。"""
    nums = re.findall(r"\d+", filename)
    if nums:
        return (0, int(nums[-1]), filename)
    return (1, 0, filename)


# ============================================================
# 校验工具
# ============================================================

def _extract_json_from_text(raw: str) -> str:
    """从大模型输出的混杂文本中提取 JSON 数组部分。
    支持：纯 JSON、```json 代码块、前后有解说文字等各种情况。"""
    text = raw.strip()

    # 1. 尝试提取 ```json ... ``` 或 ``` ... ``` 代码块
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if m:
        text = m.group(1).strip()

    # 2. 尝试提取最外层的 JSON 数组 [...]
    bracket_start = text.find("[")
    if bracket_start != -1:
        depth = 0
        for i in range(bracket_start, len(text)):
            if text[i] == "[":
                depth += 1
            elif text[i] == "]":
                depth -= 1
                if depth == 0:
                    text = text[bracket_start:i + 1]
                    break

    return text


def _parse_json_text(raw_text: str) -> List[str]:
    """从文本输入解析 cat_id 列表。自动处理大模型输出的各种格式。"""
    if not raw_text or not raw_text.strip():
        raise ValueError(f"{_tag} JSON 匹配表为空，请输入或连接上游大模型输出")

    extracted = _extract_json_from_text(raw_text)

    try:
        data = json.loads(extracted)
    except json.JSONDecodeError:
        cat_pattern = re.compile(r"CAT-\d{2}")
        found = cat_pattern.findall(raw_text)
        if found:
            print(f"{_tag} JSON 解析失败，但从文本中提取到 {len(found)} 个 CAT-ID")
            data = found
        else:
            raise ValueError(
                f"{_tag} 无法解析 JSON。请确保输入包含有效的 JSON 数组，"
                f"或至少包含 CAT-01~CAT-26 格式的文本。\n"
                f"收到的原始内容前 200 字符: {raw_text[:200]}"
            )

    if not isinstance(data, list):
        raise ValueError(f"{_tag} JSON 根元素应为数组，实际为 {type(data).__name__}")

    cat_ids: List[str] = []
    id_pattern = re.compile(r"^CAT-\d{2}$")

    for i, item in enumerate(data):
        if isinstance(item, dict):
            cid = item.get("cat_id", "")
        elif isinstance(item, str):
            cid = item.strip()
        else:
            raise ValueError(f"{_tag} [第{i + 1}条] 无法识别的条目类型: {type(item).__name__}")

        cid_upper = cid.upper().strip()
        if id_pattern.match(cid_upper):
            cat_ids.append(cid_upper)
        else:
            m = re.search(r"CAT-(\d{1,2})", cid_upper)
            if m:
                num = int(m.group(1))
                cat_ids.append(f"CAT-{num:02d}")
                print(f"{_tag} [第{i + 1}条] 自动修正: \"{cid}\" → \"CAT-{num:02d}\"")
            else:
                raise ValueError(
                    f'{_tag} [第{i + 1}条] cat_id "{cid}" 无效，期望格式 CAT-01 ~ CAT-26'
                )

    if not cat_ids:
        raise ValueError(f"{_tag} JSON 匹配表解析结果为空")

    return cat_ids


def _validate_frames(
    cat_ids: List[str],
    frames_root: str,
    frame_format: str,
) -> Tuple[int, int, int, List[str]]:
    """校验素材完整性。返回 (frames_per_clip, width, height, warnings)。"""
    warnings: List[str] = []
    unique_ids = list(dict.fromkeys(cat_ids))

    ref_count: Optional[int] = None
    ref_width: Optional[int] = None
    ref_height: Optional[int] = None

    allowed_exts = {f".{frame_format}"}

    for cid in unique_ids:
        folder = os.path.join(frames_root, cid)
        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"{_tag} 素材文件夹缺失: {cid}，期望路径: {folder}"
            )

        files = [
            fn for fn in os.listdir(folder)
            if os.path.isfile(os.path.join(folder, fn))
            and os.path.splitext(fn)[1].lower() in allowed_exts
        ]

        if not files:
            raise FileNotFoundError(
                f"{_tag} 素材文件夹 {cid} 中没有 .{frame_format} 文件"
            )

        files.sort(key=_natural_sort_key)
        count = len(files)

        if ref_count is None:
            ref_count = count
        elif count != ref_count:
            warnings.append(
                f"帧数不一致: {cid} 有 {count} 帧，基准为 {ref_count} 帧"
            )

        first_frame_path = os.path.join(folder, files[0])
        try:
            with Image.open(first_frame_path) as img:
                w, h = img.size
        except Exception as e:
            raise RuntimeError(f"{_tag} 无法读取帧图片: {first_frame_path}, {e}") from e

        if ref_width is None:
            ref_width = w
            ref_height = h
        elif w != ref_width or h != ref_height:
            raise ValueError(
                f"{_tag} 分辨率不一致: {cid} 为 {w}x{h}，基准为 {ref_width}x{ref_height}"
            )

    return ref_count, ref_width, ref_height, warnings


def _get_audio_duration_ffprobe(ffprobe_path: str, audio_path: str) -> Optional[float]:
    try:
        r = subprocess.run(
            [
                ffprobe_path, "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                audio_path,
            ],
            capture_output=True, timeout=30,
        )
        if r.returncode == 0:
            return float(r.stdout.decode().strip())
    except Exception:
        pass
    return None


def _get_video_info_ffprobe(
    ffprobe_path: str, video_path: str,
) -> Dict[str, str]:
    info = {}
    try:
        r = subprocess.run(
            [
                ffprobe_path, "-v", "quiet",
                "-show_entries", "format=duration",
                "-show_entries", "stream=width,height,codec_name",
                "-of", "json",
                video_path,
            ],
            capture_output=True, timeout=30,
        )
        if r.returncode == 0:
            data = json.loads(r.stdout.decode())
            if "format" in data:
                info["duration"] = data["format"].get("duration", "")
            for s in data.get("streams", []):
                if s.get("codec_name"):
                    info.setdefault("codec", s["codec_name"])
                if s.get("width"):
                    info["resolution"] = f'{s["width"]}x{s["height"]}'
    except Exception:
        pass
    return info


# ============================================================
# AUDIO 工具
# ============================================================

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


def _get_audio_duration_from_tensor(audio_dict: dict) -> float:
    """从 AUDIO dict 的 waveform 张量计算时长（秒）。"""
    waveform = audio_dict["waveform"]
    sr = audio_dict["sample_rate"]
    if waveform.dim() == 3:
        waveform = waveform.squeeze(0)
    return waveform.shape[-1] / sr


# ============================================================
# 帧文件列表构建
# ============================================================

def _get_sorted_frames(folder: str, frame_format: str) -> List[str]:
    """返回排序后的帧文件绝对路径列表。"""
    allowed_exts = {f".{frame_format}"}
    files = [
        fn for fn in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, fn))
        and os.path.splitext(fn)[1].lower() in allowed_exts
    ]
    files.sort(key=_natural_sort_key)
    return [os.path.join(folder, fn) for fn in files]


# ============================================================
# 智能变速对齐
# ============================================================

_MIN_SPEED = 0.5
_MAX_SPEED = 2.0


def _compute_speed_alignment(
    cat_ids: List[str],
    clip_duration: float,
    audio_duration: Optional[float],
    threshold: float,
    log: List[str],
) -> Tuple[List[str], float]:
    """计算变速对齐。返回 (最终 cat_ids, 最后片段变速比)。
    speed < 1 表示减速（拉长），speed > 1 表示加速（压缩），speed = 1.0 表示不变速。"""
    if audio_duration is None or audio_duration <= 0:
        return cat_ids, 1.0

    base_duration = len(cat_ids) * clip_duration
    diff = audio_duration - base_duration

    if diff <= 0:
        log.append(f"变速: 视频≥音频 ({base_duration:.1f}s≥{audio_duration:.1f}s)，-shortest 截断")
        return cat_ids, 1.0

    if diff <= threshold:
        last_target = clip_duration + diff
        speed = clip_duration / last_target
        speed = max(_MIN_SPEED, min(_MAX_SPEED, speed))
        log.append(
            f"变速: 缺口 {diff:.1f}s ≤ 阈值 {threshold:.1f}s，"
            f"最后片段减速至 {speed:.2f}x（{clip_duration:.1f}s→{last_target:.1f}s）"
        )
        return cat_ids, speed

    extra_count = max(1, round(diff / clip_duration))
    extra_ids = [cat_ids[-1]] * extra_count
    final_ids = cat_ids + extra_ids
    total_clips = len(final_ids)
    last_target = audio_duration - (total_clips - 1) * clip_duration

    if last_target <= 0:
        extra_count -= 1
        final_ids = cat_ids + [cat_ids[-1]] * max(0, extra_count)
        total_clips = len(final_ids)
        last_target = audio_duration - (total_clips - 1) * clip_duration

    speed = clip_duration / last_target if last_target > 0 else 1.0
    raw_speed = speed
    speed = max(_MIN_SPEED, min(_MAX_SPEED, speed))

    if raw_speed != speed:
        log.append(f"Warning: 变速比 {raw_speed:.2f}x 超出安全范围，已 clamp 到 {speed:.2f}x")

    direction = "加速" if speed > 1.0 else "减速"
    log.append(
        f"变速: 缺口 {diff:.1f}s > 阈值 {threshold:.1f}s，"
        f"追加 {extra_count} 个片段（复用 {cat_ids[-1]}），"
        f"最后片段{direction}至 {speed:.2f}x（{clip_duration:.1f}s→{last_target:.1f}s）"
    )
    return final_ids, speed


# ============================================================
# Track A: concat filter 直拼
# ============================================================

def _detect_frame_pattern(folder: str, frame_format: str) -> Optional[str]:
    """检测帧文件命名模式，返回 FFmpeg image2 兼容的模式字符串。"""
    files = _get_sorted_frames(folder, frame_format)
    if not files:
        return None

    first_name = os.path.basename(files[0])
    nums = re.findall(r"\d+", first_name)
    if not nums:
        return None

    last_num = nums[-1]
    num_len = len(last_num)
    pattern_str = first_name.replace(last_num, f"%0{num_len}d", 1)
    return pattern_str


def _build_track_a_command(
    ffmpeg_path: str,
    cat_ids: List[str],
    frames_root: str,
    frame_format: str,
    audio_path: str,
    output_path: str,
    fps: int,
    video_codec: str,
    crf: int,
    pixel_format: str,
    last_speed: float,
    transparent: bool = False,
    png_lossless: bool = False,
) -> List[str]:
    """构建 Track A FFmpeg 命令（concat filter + 最后片段变速）。"""
    cmd = [ffmpeg_path]

    n = len(cat_ids)
    for cid in cat_ids:
        folder = os.path.join(frames_root, cid)
        pattern = _detect_frame_pattern(folder, frame_format)
        if pattern is None:
            raise RuntimeError(f"{_tag} 无法检测 {cid} 帧文件命名模式")
        cmd.extend([
            "-framerate", str(fps),
            "-i", os.path.join(folder, pattern),
        ])

    audio_stream_idx = n
    cmd.extend(["-i", audio_path])

    if n == 1:
        if last_speed != 1.0:
            filter_str = f"[0:v]setpts=PTS/{last_speed}[outv]"
        else:
            filter_str = "[0:v]null[outv]"
    elif last_speed != 1.0:
        normal_streams = "".join(f"[{i}:v]" for i in range(n - 1))
        filter_str = (
            f"[{n - 1}:v]setpts=PTS/{last_speed}[lastv];"
            f"{normal_streams}[lastv]concat=n={n}:v=1:a=0[outv]"
        )
    else:
        streams = "".join(f"[{i}:v]" for i in range(n))
        filter_str = f"{streams}concat=n={n}:v=1:a=0[outv]"

    cmd.extend([
        "-filter_complex", filter_str,
        "-map", "[outv]",
        "-map", f"{audio_stream_idx}:a",
        "-c:v", video_codec,
    ])

    if png_lossless:
        cmd.extend([
            "-pix_fmt", pixel_format,
            "-c:a", "aac", "-b:a", "192k",
        ])
    elif transparent:
        cmd.extend([
            "-crf", str(crf),
            "-pix_fmt", pixel_format,
            "-b:v", "0",
            "-auto-alt-ref", "0",
            "-cpu-used", "4",
            "-row-mt", "1",
            "-threads", "0",
            "-c:a", "libopus", "-b:a", "192k",
        ])
    else:
        cmd.extend([
            "-crf", str(crf),
            "-pix_fmt", pixel_format,
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
        ])

    cmd.extend(["-shortest", "-y", output_path])

    return cmd


def _run_track_a(
    ffmpeg_path: str,
    cat_ids: List[str],
    frames_root: str,
    frame_format: str,
    audio_path: str,
    output_path: str,
    fps: int,
    video_codec: str,
    crf: int,
    pixel_format: str,
    last_speed: float,
    video_duration: float,
    log: List[str],
    transparent: bool = False,
    png_lossless: bool = False,
) -> bool:
    """尝试 Track A。成功返回 True，失败返回 False。"""
    n = len(cat_ids)
    is_vp9 = transparent and not png_lossless
    clip_limit = 10 if is_vp9 else 15
    if n > clip_limit:
        reason = "VP9 RGBA 帧内存占用高" if is_vp9 else "输入流过多"
        log.append(f"Track A 跳过: 片段数 {n} > {clip_limit}（{reason}），直接走 Track C")
        return False

    try:
        cmd = _build_track_a_command(
            ffmpeg_path, cat_ids, frames_root, frame_format,
            audio_path, output_path, fps, video_codec, crf, pixel_format,
            last_speed, transparent, png_lossless,
        )
    except Exception as e:
        log.append(f"Track A 命令构建失败: {e}")
        return False

    mode_label = "PNG无损" if png_lossless else ("VP9透明" if is_vp9 else "标准")
    log.append(f"Track A 启动 ({mode_label}): {n} 个输入流, last_speed={last_speed:.2f}")
    print(f"{_tag} Track A ({mode_label}): 启动 FFmpeg concat filter ({n} 输入流, speed={last_speed:.2f})")

    timeout_multiplier = 30 if is_vp9 else 10
    timeout = max(video_duration * timeout_multiplier, 300 if is_vp9 else 120)
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        _, stderr_data = proc.communicate(timeout=timeout)

        if proc.returncode == 0 and os.path.isfile(output_path):
            fsize = os.path.getsize(output_path)
            if fsize > 0:
                log.append(f"Track A 成功, 文件大小 {fsize / 1024 / 1024:.1f} MB")
                print(f"{_tag} Track A 成功")
                return True

        stderr_text = stderr_data.decode(errors="replace")
        error_lines = stderr_text.strip().split("\n")[-3:]
        log.append(f"Track A 失败 (exit={proc.returncode}): {' | '.join(error_lines)}")
        print(f"{_tag} Track A 失败, 切换到 Track C")
        return False

    except subprocess.TimeoutExpired:
        proc.kill()
        log.append(f"Track A 超时 ({timeout:.0f}s), 切换到 Track C")
        print(f"{_tag} Track A 超时")
        return False
    except Exception as e:
        log.append(f"Track A 异常: {e}")
        print(f"{_tag} Track A 异常: {e}")
        return False


# ============================================================
# Track C: 分段并行编码 + concat demuxer 合并
# ============================================================

def _encode_single_segment(
    ffmpeg_path: str,
    cid: str,
    frames_root: str,
    frame_format: str,
    output_path: str,
    fps: int,
    video_codec: str,
    crf: int,
    pixel_format: str,
    transparent: bool = False,
    png_lossless: bool = False,
    resampled_dir: Optional[str] = None,
) -> Tuple[bool, str]:
    """编码单个片段为独立的中间视频文件（无音频）。
    resampled_dir 非空时使用该目录中的帧（用于最后片段变速）。
    返回 (成功, 错误信息)。"""
    if resampled_dir:
        ext = f".{frame_format}"
        input_pattern = os.path.join(resampled_dir, f"%05d{ext}")
    else:
        folder = os.path.join(frames_root, cid)
        pattern = _detect_frame_pattern(folder, frame_format)
        if pattern is None:
            return False, f"无法检测 {cid} 帧文件命名模式"
        input_pattern = os.path.join(folder, pattern)

    is_vp9 = transparent and not png_lossless

    cmd = [
        ffmpeg_path,
        "-framerate", str(fps),
        "-i", input_pattern,
        "-c:v", video_codec,
    ]

    if png_lossless:
        cmd.extend(["-pix_fmt", pixel_format])
    elif is_vp9:
        cmd.extend([
            "-crf", str(crf),
            "-pix_fmt", pixel_format,
            "-b:v", "0",
            "-auto-alt-ref", "0",
            "-cpu-used", "4",
            "-row-mt", "1",
        ])
    else:
        cmd.extend(["-crf", str(crf), "-pix_fmt", pixel_format])

    cmd.extend(["-an", "-y", output_path])

    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120)
        if proc.returncode == 0 and os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
            return True, ""
        stderr = proc.stderr.decode(errors="replace")
        return False, stderr.strip().split("\n")[-1]
    except subprocess.TimeoutExpired:
        return False, "编码超时"
    except Exception as e:
        return False, str(e)


def _run_track_c(
    ffmpeg_path: str,
    cat_ids: List[str],
    frames_root: str,
    frame_format: str,
    audio_path: str,
    output_path: str,
    fps: int,
    video_codec: str,
    crf: int,
    pixel_format: str,
    frames_per_clip: int,
    last_speed: float,
    video_duration: float,
    log: List[str],
    transparent: bool = False,
    png_lossless: bool = False,
    max_workers: int = 4,
) -> Tuple[bool, Optional[str]]:
    """Track C: 分段并行编码 + concat demuxer 流拷贝合并。
    每段独立编码为短视频，最终用 concat demuxer 以流拷贝方式合并——
    内存恒定 O(1)，无论段数多少。
    返回 (成功, 需清理的临时目录路径 或 None)。"""
    _manage_temp_dirs()

    timestamp = int(_time.time())
    rand_suffix = os.urandom(3).hex()
    temp_dir = os.path.join(
        tempfile.gettempdir(),
        f"{_TEMP_PREFIX}{timestamp}_{rand_suffix}",
    )
    os.makedirs(temp_dir, exist_ok=True)
    _register_temp_dir(temp_dir)

    segments_dir = os.path.join(temp_dir, "segments")
    os.makedirs(segments_dir, exist_ok=True)

    n = len(cat_ids)
    is_vp9 = transparent and not png_lossless

    if png_lossless:
        seg_ext = ".mov"
    elif is_vp9:
        seg_ext = ".webm"
    else:
        seg_ext = ".mp4"

    workers = min(max_workers, os.cpu_count() or 4, n)
    mode_label = "PNG无损" if png_lossless else ("VP9透明" if is_vp9 else "标准")
    log.append(f"Track C 启动 ({mode_label}): {n} 段, 并行度={workers}")
    print(f"{_tag} Track C ({mode_label}): {n} 段, 并行度={workers}, last_speed={last_speed:.2f}")

    # ---- 最后片段变速帧重采样 ----
    resample_dir: Optional[str] = None
    if last_speed != 1.0:
        resample_dir = os.path.join(temp_dir, "resample")
        os.makedirs(resample_dir, exist_ok=True)

        last_cid = cat_ids[-1]
        folder = os.path.join(frames_root, last_cid)
        clip_frames = _get_sorted_frames(folder, frame_format)
        original_count = len(clip_frames)
        clip_dur = frames_per_clip / fps
        target_duration = clip_dur / last_speed
        target_frame_count = max(1, round(target_duration * fps))

        ext = f".{frame_format}"
        for j in range(target_frame_count):
            src_idx = min(int(j * original_count / target_frame_count), original_count - 1)
            dst = os.path.join(resample_dir, f"{j + 1:05d}{ext}")
            src = clip_frames[src_idx]
            try:
                os.link(src, dst)
            except OSError:
                try:
                    os.symlink(os.path.abspath(src), dst)
                except OSError:
                    shutil.copy2(src, dst)

        log.append(f"Track C 最后段变速: {last_speed:.2f}x, 帧重采样 {original_count}→{target_frame_count}")

    # ---- 构建编码任务列表 ----
    tasks: List[Tuple[int, str, str, Optional[str]]] = []
    for i, cid in enumerate(cat_ids):
        seg_path = os.path.join(segments_dir, f"seg_{i + 1:05d}{seg_ext}")
        is_last = (i == n - 1)
        use_resample = resample_dir if (is_last and resample_dir) else None
        tasks.append((i, cid, seg_path, use_resample))

    # ---- 并行编码 ----
    segment_paths: List[Optional[str]] = [None] * n
    failed: List[Tuple[int, str, str]] = []
    t_enc = _time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {}
        for idx, cid, seg_path, resamp in tasks:
            future = executor.submit(
                _encode_single_segment,
                ffmpeg_path, cid, frames_root, frame_format,
                seg_path, fps, video_codec, crf, pixel_format,
                transparent, png_lossless, resamp,
            )
            future_map[future] = (idx, cid, seg_path)

        for future in as_completed(future_map):
            idx, cid, seg_path = future_map[future]
            try:
                ok, err_msg = future.result()
                if ok:
                    segment_paths[idx] = seg_path
                else:
                    failed.append((idx, cid, err_msg))
            except Exception as e:
                failed.append((idx, cid, str(e)))

    enc_time = _time.time() - t_enc
    log.append(f"Track C 编码完成: {n - len(failed)}/{n} 段成功, 耗时 {enc_time:.1f}s")
    print(f"{_tag} Track C 编码: {n - len(failed)}/{n} 成功, {enc_time:.1f}s")

    if failed:
        for idx, cid, err in failed[:3]:
            log.append(f"Track C 编码失败 [{cid}]: {err}")
        log.append("Track C 失败, 切换到 Track B")
        print(f"{_tag} Track C 编码失败 ({len(failed)} 段), 切换到 Track B")
        shutil.rmtree(temp_dir, ignore_errors=True)
        _unregister_temp_dir(temp_dir)
        return False, None

    # ---- 生成 concat list ----
    concat_list_path = os.path.join(temp_dir, "concat_list.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for seg_path in segment_paths:
            safe_path = seg_path.replace("\\", "/")
            f.write(f"file '{safe_path}'\n")

    # ---- 最终合并：视频流拷贝 + 音频编码 ----
    cmd = [
        ffmpeg_path,
        "-f", "concat",
        "-safe", "0",
        "-i", concat_list_path,
        "-i", audio_path,
        "-c:v", "copy",
    ]

    if png_lossless:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    elif is_vp9:
        cmd.extend(["-c:a", "libopus", "-b:a", "192k"])
    else:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"])

    cmd.extend(["-shortest", "-y", output_path])

    log.append(f"Track C 合并: concat demuxer → {output_path}")
    print(f"{_tag} Track C: 合并 {n} 段 (流拷贝)")

    timeout = max(video_duration * 5, 120)
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _, stderr_data = proc.communicate(timeout=timeout)

        if proc.returncode == 0 and os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
            fsize = os.path.getsize(output_path)
            total_c = _time.time() - t_enc
            log.append(f"Track C 成功, 文件大小 {fsize / 1024 / 1024:.1f} MB, 总耗时 {total_c:.1f}s")
            print(f"{_tag} Track C 成功")
            return True, temp_dir

        stderr_text = stderr_data.decode(errors="replace")
        error_lines = stderr_text.strip().split("\n")[-3:]
        log.append(f"Track C 合并失败 (exit={proc.returncode}): {' | '.join(error_lines)}")
        print(f"{_tag} Track C 合并失败")

    except subprocess.TimeoutExpired:
        proc.kill()
        log.append(f"Track C 合并超时 ({timeout:.0f}s)")
        print(f"{_tag} Track C 合并超时")
    except Exception as e:
        log.append(f"Track C 异常: {e}")
        print(f"{_tag} Track C 异常: {e}")

    shutil.rmtree(temp_dir, ignore_errors=True)
    _unregister_temp_dir(temp_dir)
    return False, None


# ============================================================
# Track B: 临时目录 + image2 fallback
# ============================================================

def _detect_link_strategy(temp_dir: str, sample_file: str) -> str:
    """探测可用的链接方式。返回 'hardlink' / 'symlink' / 'copy'。"""
    test_target = os.path.join(temp_dir, "__link_test__")

    is_windows = platform.system() == "Windows"
    strategies = ["hardlink", "symlink"] if is_windows else ["symlink"]

    for strategy in strategies:
        try:
            if os.path.exists(test_target):
                os.remove(test_target)

            if strategy == "hardlink":
                os.link(sample_file, test_target)
            elif strategy == "symlink":
                os.symlink(sample_file, test_target)

            os.remove(test_target)
            return strategy
        except OSError:
            if os.path.exists(test_target):
                try:
                    os.remove(test_target)
                except OSError:
                    pass

    return "copy"


def _run_track_b(
    ffmpeg_path: str,
    cat_ids: List[str],
    frames_root: str,
    frame_format: str,
    audio_path: str,
    output_path: str,
    fps: int,
    video_codec: str,
    crf: int,
    pixel_format: str,
    frames_per_clip: int,
    last_speed: float,
    video_duration: float,
    log: List[str],
    transparent: bool = False,
    png_lossless: bool = False,
) -> str:
    """Track B: 临时目录 + image2（含最后片段帧重采样变速）。返回临时目录路径。"""
    _manage_temp_dirs()

    timestamp = int(_time.time())
    rand_suffix = os.urandom(3).hex()
    temp_dir = os.path.join(
        tempfile.gettempdir(),
        f"{_TEMP_PREFIX}{timestamp}_{rand_suffix}",
    )
    os.makedirs(temp_dir, exist_ok=True)
    _register_temp_dir(temp_dir)

    frames_dir = os.path.join(temp_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    ext = f".{frame_format}"
    global_idx = 0
    n_clips = len(cat_ids)

    all_source_frames: List[str] = []
    for clip_i, cid in enumerate(cat_ids):
        folder = os.path.join(frames_root, cid)
        clip_frames = _get_sorted_frames(folder, frame_format)
        is_last = (clip_i == n_clips - 1)

        if is_last and last_speed != 1.0:
            clip_duration = frames_per_clip / fps
            target_duration = clip_duration / last_speed
            target_frame_count = max(1, round(target_duration * fps))
            original_count = len(clip_frames)

            for j in range(target_frame_count):
                src_idx = min(int(j * original_count / target_frame_count), original_count - 1)
                all_source_frames.append(clip_frames[src_idx])
        else:
            all_source_frames.extend(clip_frames)

    if not all_source_frames:
        raise RuntimeError(f"{_tag} Track B: 无帧文件可处理")

    strategy = _detect_link_strategy(temp_dir, all_source_frames[0])
    log.append(f"Track B 链接策略: {strategy}")
    print(f"{_tag} Track B: 使用 {strategy} 策略, 共 {len(all_source_frames)} 帧")

    if strategy == "copy":
        first_size = os.path.getsize(all_source_frames[0])
        estimated = first_size * len(all_source_frames) * 1.05
        free_space = shutil.disk_usage(temp_dir).free
        if estimated > free_space:
            est_gb = estimated / (1024 ** 3)
            free_gb = free_space / (1024 ** 3)
            raise RuntimeError(
                f"{_tag} 磁盘空间不足: 需要约 {est_gb:.1f}GB，可用 {free_gb:.1f}GB。"
                f"建议将素材移至与系统盘同分区以使用硬链接（零额外空间）。"
            )

    for i, src in enumerate(all_source_frames):
        dst = os.path.join(frames_dir, f"{i + 1:05d}{ext}")
        if strategy == "hardlink":
            os.link(src, dst)
        elif strategy == "symlink":
            os.symlink(os.path.abspath(src), dst)
        else:
            shutil.copy2(src, dst)

    is_vp9 = transparent and not png_lossless

    cmd = [
        ffmpeg_path,
        "-framerate", str(fps),
        "-i", os.path.join(frames_dir, f"%05d{ext}"),
        "-i", audio_path,
        "-c:v", video_codec,
    ]

    if png_lossless:
        cmd.extend(["-pix_fmt", pixel_format])
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    elif is_vp9:
        cmd.extend([
            "-crf", str(crf),
            "-pix_fmt", pixel_format,
            "-b:v", "0",
            "-auto-alt-ref", "0",
            "-cpu-used", "4",
            "-row-mt", "1",
            "-threads", "0",
        ])
        cmd.extend(["-c:a", "libopus", "-b:a", "192k"])
    else:
        cmd.extend(["-crf", str(crf), "-pix_fmt", pixel_format])
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        cmd.extend(["-movflags", "+faststart"])

    cmd.extend(["-shortest", "-y", output_path])

    timeout_multiplier = 30 if is_vp9 else 10
    timeout = max(video_duration * timeout_multiplier, 300 if is_vp9 else 120)
    log.append(f"Track B FFmpeg 启动: {len(all_source_frames)} 帧 → {output_path}")
    print(f"{_tag} Track B: 启动 FFmpeg image2 渲染")

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        _, stderr_data = proc.communicate(timeout=timeout)
        stderr_text = stderr_data.decode(errors="replace")

        if proc.returncode != 0:
            error_lines = stderr_text.strip().split("\n")[-10:]
            raise RuntimeError(
                f"{_tag} Track B FFmpeg 失败 (exit={proc.returncode}):\n"
                + "\n".join(error_lines)
            )

        if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError(f"{_tag} Track B: 输出文件不存在或为空")

        fsize = os.path.getsize(output_path)
        log.append(f"Track B 成功, 文件大小 {fsize / 1024 / 1024:.1f} MB")
        print(f"{_tag} Track B 成功")

    except subprocess.TimeoutExpired:
        proc.kill()
        raise RuntimeError(f"{_tag} Track B FFmpeg 超时 ({timeout:.0f}s)")

    return temp_dir


# ============================================================
# 输出文件名冲突处理
# ============================================================

def _resolve_output_path(output_dir: str, filename: str, mode: str) -> str:
    ext = ".mp4"
    if mode == "overwrite":
        return os.path.join(output_dir, filename + ext)

    path = os.path.join(output_dir, filename + ext)
    if not os.path.exists(path):
        return path

    counter = 1
    while os.path.exists(os.path.join(output_dir, f"{filename}_{counter:03d}{ext}")):
        counter += 1
    return os.path.join(output_dir, f"{filename}_{counter:03d}{ext}")


# ============================================================
# 压缩预览视频生成
# ============================================================

def _generate_concat_preview(
    ffmpeg_path: str,
    seq: "FrameSequence",
    preview_width: int,
    log: List[str],
) -> Optional[dict]:
    """从 FrameSequence 生成低分辨率压缩预览视频，用于前端 UI 展示。"""
    if not folder_paths:
        return None
    temp_dir = folder_paths.get_temp_directory()
    tag = int(_time.time() * 1000) % 10_000_000
    list_path = os.path.join(temp_dir, f"catpod_preview_{tag}.txt")
    fps = max(seq.fps, 1)

    try:
        with open(list_path, "w", encoding="utf-8") as f:
            for fp in seq.frame_files:
                safe = fp.replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{safe}'\n")
                f.write(f"duration {1.0 / fps:.6f}\n")

        for codec, ext, fmt in [
            ("libx264", ".mp4", "video/mp4"),
            ("libvpx-vp9", ".webm", "video/webm"),
        ]:
            filename = f"catpod_preview_{tag}{ext}"
            output = os.path.join(temp_dir, filename)
            cmd = [
                ffmpeg_path, "-y",
                "-f", "concat", "-safe", "0", "-i", list_path,
                "-vf", f"scale={preview_width}:-2",
                "-c:v", codec, "-crf", "30", "-b:v", "0",
                "-pix_fmt", "yuv420p",
                "-an", output,
            ]
            timeout = max(int(seq.frame_count / fps * 3), 120)
            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=timeout,
                )
                if result.returncode == 0 and os.path.isfile(output):
                    log.append(f"压缩预览: {filename} ({codec}, {preview_width}p)")
                    print(f"{_tag} 压缩预览: {filename}")
                    return {
                        "filename": filename,
                        "subfolder": "",
                        "type": "temp",
                        "format": fmt,
                    }
            except subprocess.TimeoutExpired:
                print(f"{_tag} 预览编码超时 ({timeout}s)")
            except Exception as e:
                print(f"{_tag} 预览编码失败: {e}")

    except Exception as e:
        print(f"{_tag} 预览生成失败: {e}")
    finally:
        if os.path.isfile(list_path):
            try:
                os.remove(list_path)
            except OSError:
                pass

    log.append("Warning: 压缩预览生成失败，前端预览不可用")
    return None


# ============================================================
# 节点类
# ============================================================

class HaoranCatPodcast:

    DESCRIPTION = (
        "读取 JSON 匹配表，自动从素材库加载序列帧动画，按顺序拼接并叠加播客音频，"
        "输出完整的播客视频。支持智能变速对齐音视频时长。"
    )

    def __init__(self):
        self.output_dir = (
            folder_paths.get_output_directory()
            if folder_paths
            else tempfile.gettempdir()
        )
        self.type = "output"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "动作匹配表": ("STRING", {
                    "default": '[{"cat_id": "CAT-01"}, {"cat_id": "CAT-05"}]',
                    "multiline": True,
                    "tooltip": (
                        "动画动作匹配表（JSON 数组），可直接从大模型输出接线或手动填写。"
                        "每条对应一个 5 秒片段。支持格式：\n"
                        '① [{"cat_id":"CAT-01"}, {"cat_id":"CAT-05"}]\n'
                        '② ["CAT-01","CAT-05"]\n'
                        "③ 大模型混杂文本（自动提取其中的 JSON 或 CAT-ID）"
                    ),
                }),
                "序列帧素材库路径": ("STRING", {
                    "default": "",
                    "tooltip": (
                        "序列帧素材库根目录，内含 CAT-01 ~ CAT-26 子文件夹，"
                        "每个子文件夹为一个动作的序列帧。"
                        "支持直接粘贴路径或从资源管理器拖入"
                        "（示例：D:/素材/cat_frames）"
                    ),
                }),
                "音频": ("AUDIO", {
                    "tooltip": "从上游节点接收的播客音频（ComfyUI 标准 AUDIO 类型）",
                }),
                "帧率": ("INT", {
                    "default": 30, "min": 1, "max": 60, "step": 1,
                    "tooltip": "输出视频帧率，建议 24 或 30。素材帧数应为 帧率×片段时长",
                }),
                "帧图片格式": (["png", "jpg", "webp"], {
                    "default": "png",
                    "tooltip": "素材帧图片的文件扩展名格式",
                }),
                "透明输出格式": (["关闭", "PNG 无损透明 (MOV)", "VP9 压缩透明 (WebM)"], {
                    "default": "关闭",
                    "tooltip": (
                        "透明视频输出模式。关闭=普通 MP4（无透明）。\n"
                        "PNG 无损透明 (MOV)：编码极快、完美无损、文件较大，推荐用于合成/剪辑。\n"
                        "VP9 压缩透明 (WebM)：编码较慢、文件小，适合最终分发/网页播放。\n"
                        "注意：素材帧必须为 PNG 等含 Alpha 通道的格式才有效"
                    ),
                }),
                "视频编码器": (["libx264", "libx265"], {
                    "default": "libx264",
                    "tooltip": "视频编码器。libx264 兼容性好（推荐），libx265 压缩率更高但编码更慢。透明模式下此项被忽略",
                }),
                "画质CRF": ("INT", {
                    "default": 18, "min": 0, "max": 63, "step": 1,
                    "tooltip": (
                        "CRF 质量参数，越小画质越好。"
                        "H.264/H.265: 0=无损, 18=高质量（推荐）, 23=默认, 51=最差；"
                        "VP9 透明模式: 0=最佳, 30=推荐, 63=最差；"
                        "PNG 无损模式下此项被忽略"
                    ),
                }),
                "像素格式": (["yuv420p", "yuv444p"], {
                    "default": "yuv420p",
                    "tooltip": "像素格式。yuv420p 兼容性最好（推荐），yuv444p 色彩保留更完整。透明模式下此项被忽略",
                }),
                "输出文件名": ("STRING", {
                    "default": "podcast_output",
                    "tooltip": "输出视频文件名（不含扩展名），保存到 ComfyUI output 目录",
                }),
                "同名文件处理": (["覆盖", "自动编号"], {
                    "default": "覆盖",
                    "tooltip": "输出文件已存在时的处理方式：覆盖直接替换，自动编号则追加 _001 后缀",
                }),
                "变速阈值": ("FLOAT", {
                    "default": 3.0, "min": 0.5, "max": 10.0, "step": 0.5,
                    "tooltip": (
                        "音视频时长对齐阈值（秒）。"
                        "差值≤此阈值：仅减速最后片段；"
                        "差值>此阈值：追加新片段+变速调整"
                    ),
                }),
            },
            "optional": {
                "并行编码数": ("INT", {
                    "default": 4, "min": 1, "max": 16, "step": 1,
                    "tooltip": (
                        "分段编码模式（Track C）下并行 FFmpeg 进程数。"
                        "仅在片段数 > 15 时启用分段编码。"
                        "建议 2~8，过高会争抢 CPU 资源"
                    ),
                }),
                "跳过视频编码": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "开启后跳过 FFmpeg 视频编码（Phase 2），仅输出 FRAME_SEQUENCE 序列帧。"
                        "当只需将数据传入下游节点（如 Haoran动态图层拼合）时可大幅节省时间。"
                        "开启后视频路径和视频预览输出为空"
                    ),
                }),
                "预览宽度": ("INT", {
                    "default": 480, "min": 240, "max": 1920, "step": 8,
                    "tooltip": (
                        "前端预览视频的宽度（高度按比例缩放）。"
                        "仅影响节点内预览，不影响输出的 FRAME_SEQUENCE 和视频文件质量"
                    ),
                }),
            },
        }

    RETURN_TYPES = ("STRING", "HAORAN_VIDEO", "IMAGE", "INT", "FLOAT", "STRING", "FRAME_SEQUENCE")
    RETURN_NAMES = ("视频路径", "视频预览", "预览图", "总片段数", "总时长", "日志", "序列帧")
    OUTPUT_TOOLTIPS = (
        "输出视频的绝对路径，可连接到下游节点使用",
        "视频预览数据，可直接连接「Haoran视频预览」节点播放",
        "视频第一帧的预览图，可连接 PreviewImage 查看",
        "最终使用的动画片段总数（含变速追加的片段）",
        "输出视频的实际总时长（秒）",
        "完整的执行日志，包含各阶段信息和警告",
        "轻量序列帧对象（KB 级），可直连 Haoran动态图层拼合 的 layer 输入端口",
    )
    FUNCTION = "generate"
    CATEGORY = "昊然"
    OUTPUT_NODE = True

    # ------------------------------------------------------------------
    # IS_CHANGED
    # ------------------------------------------------------------------

    @classmethod
    def IS_CHANGED(
        cls,
        动作匹配表="",
        序列帧素材库路径="",
        **kwargs,
    ):
        try:
            fingerprint_parts = []

            fingerprint_parts.append(hashlib.md5(动作匹配表.encode()).hexdigest())

            if os.path.isdir(序列帧素材库路径):
                for entry in sorted(os.scandir(序列帧素材库路径), key=lambda e: e.name):
                    if entry.is_dir():
                        dir_stat = os.stat(entry.path)
                        file_count = len(os.listdir(entry.path))
                        fingerprint_parts.append(
                            f"{entry.name}_{file_count}_{dir_stat.st_mtime}"
                        )

            return hashlib.md5("_".join(fingerprint_parts).encode()).hexdigest()

        except Exception:
            return str(_time.time())

    # ------------------------------------------------------------------
    # generate (主入口)
    # ------------------------------------------------------------------

    def generate(
        self,
        动作匹配表: str,
        序列帧素材库路径: str,
        音频: dict,
        帧率: int = 30,
        帧图片格式: str = "png",
        透明输出格式: str = "关闭",
        视频编码器: str = "libx264",
        画质CRF: int = 18,
        像素格式: str = "yuv420p",
        输出文件名: str = "podcast_output",
        同名文件处理: str = "覆盖",
        变速阈值: float = 3.0,
        并行编码数: int = 4,
        跳过视频编码: bool = False,
        预览宽度: int = 480,
    ):
        t_start = _time.time()
        log: List[str] = []

        # ========== GPU 显存释放 ==========
        if torch.cuda.is_available():
            waveform = 音频.get("waveform")
            if waveform is not None and hasattr(waveform, "is_cuda") and waveform.is_cuda:
                音频 = {
                    "waveform": waveform.cpu(),
                    "sample_rate": 音频["sample_rate"],
                }
                del waveform
            torch.cuda.empty_cache()
            try:
                free_mb, total_mb = (x // 1048576 for x in torch.cuda.mem_get_info())
                log.append(f"GPU 显存已释放 (可用 {free_mb}MB / {total_mb}MB)")
                print(f"{_tag} GPU 显存已释放 (可用 {free_mb}MB / {total_mb}MB)")
            except Exception:
                log.append("GPU 显存已释放")
                print(f"{_tag} GPU 显存已释放")

        # ========== Phase 0: 环境预检 ==========
        print(f"{_tag} ===== Phase 0: 环境预检 =====")

        ffmpeg_path = _find_ffmpeg()
        if not ffmpeg_path:
            raise RuntimeError(
                f"{_tag} FFmpeg 未找到。请安装 FFmpeg 并添加到 PATH，"
                "或执行: pip install imageio-ffmpeg"
            )

        ffprobe_path = _find_ffprobe()
        if not ffprobe_path:
            raise RuntimeError(f"{_tag} FFprobe 未找到。请确保 FFmpeg 安装完整。")

        ff_version = _check_ffmpeg_version(ffmpeg_path)
        log.append(f"FFmpeg: {ff_version}")
        print(f"{_tag} FFmpeg 版本: {ff_version}")

        try:
            from PIL import Image as _img_test  # noqa: F401
        except ImportError:
            raise RuntimeError(
                f"{_tag} 缺少 Pillow 依赖，请执行: pip install Pillow"
            )

        out_dir = self.output_dir
        os.makedirs(out_dir, exist_ok=True)

        try:
            test_file = os.path.join(out_dir, f"__write_test_{os.getpid()}__")
            with open(test_file, "w") as tf:
                tf.write("test")
            os.remove(test_file)
        except OSError:
            raise RuntimeError(f"{_tag} 输出目录不可写: {out_dir}")

        log.append(f"Phase 0 通过 ({_time.time() - t_start:.2f}s)")
        print(f"{_tag} Phase 0 通过")

        # ========== Phase 1: 解析校验 + 变速计算 ==========
        t1 = _time.time()
        print(f"{_tag} ===== Phase 1: 解析校验 =====")

        cat_ids = _parse_json_text(动作匹配表)
        log.append(f"JSON: {len(cat_ids)} 个片段")
        print(f"{_tag} JSON 解析: {len(cat_ids)} 个片段")

        unique_ids = list(dict.fromkeys(cat_ids))
        print(f"{_tag} 唯一动作数: {len(unique_ids)}, 引用: {unique_ids}")

        frames_per_clip, frame_w, frame_h, val_warnings = _validate_frames(
            cat_ids, 序列帧素材库路径, 帧图片格式,
        )
        log.append(f"素材: {frame_w}x{frame_h}, 每片段 {frames_per_clip} 帧")
        for w in val_warnings:
            log.append(f"Warning: {w}")
            print(f"{_tag} Warning: {w}")
        print(f"{_tag} 素材校验: {frame_w}x{frame_h}, {frames_per_clip} 帧/片段")

        if not isinstance(音频, dict) or "waveform" not in 音频 or "sample_rate" not in 音频:
            raise ValueError(f"{_tag} 音频输入无效，需要 ComfyUI 标准 AUDIO 类型")

        audio_duration = _get_audio_duration_from_tensor(音频)
        log.append(f"音频: sr={音频['sample_rate']}, 时长={audio_duration:.1f}s")
        print(f"{_tag} 音频: 采样率={音频['sample_rate']}, 时长={audio_duration:.1f}s")

        audio_temp_dir = tempfile.mkdtemp(prefix=f"{_TEMP_PREFIX}audio_")
        audio_wav_path = os.path.join(audio_temp_dir, "podcast_audio.wav")
        try:
            _save_audio_to_wav(音频, audio_wav_path)
        except Exception as e:
            shutil.rmtree(audio_temp_dir, ignore_errors=True)
            raise RuntimeError(f"{_tag} 音频写入临时 WAV 失败: {e}") from e
        clip_duration = frames_per_clip / 帧率
        base_video_duration = len(cat_ids) * clip_duration
        log.append(f"视频基准时长: {base_video_duration:.1f}s, 音频时长: {audio_duration:.1f}s")
        print(f"{_tag} 视频基准: {base_video_duration:.1f}s, 音频: {audio_duration}s")

        final_cat_ids, last_speed = _compute_speed_alignment(
            cat_ids, clip_duration, audio_duration, 变速阈值, log,
        )

        final_video_duration = (len(final_cat_ids) - 1) * clip_duration
        if last_speed != 1.0:
            final_video_duration += clip_duration / last_speed
        else:
            final_video_duration += clip_duration

        log.append(f"最终: {len(final_cat_ids)} 片段, 预计 {final_video_duration:.1f}s")
        print(f"{_tag} 最终片段数: {len(final_cat_ids)}, 预计时长: {final_video_duration:.1f}s")

        log.append(f"Phase 1 通过 ({_time.time() - t1:.2f}s)")
        print(f"{_tag} Phase 1 通过")

        # ========== 构建 FRAME_SEQUENCE（零成本，仅路径列表） ==========
        all_frame_paths: List[str] = []
        for cid in final_cat_ids[:-1]:
            all_frame_paths.extend(
                _get_sorted_frames(os.path.join(序列帧素材库路径, cid), 帧图片格式)
            )
        last_src_paths = _get_sorted_frames(
            os.path.join(序列帧素材库路径, final_cat_ids[-1]), 帧图片格式,
        )
        if last_speed != 1.0 and last_src_paths:
            target_count = max(1, round(frames_per_clip / last_speed))
            n_src = len(last_src_paths)
            resampled = [
                last_src_paths[min(int(i * n_src / target_count), n_src - 1)]
                for i in range(target_count)
            ]
            all_frame_paths.extend(resampled)
        else:
            all_frame_paths.extend(last_src_paths)

        frame_sequence = FrameSequence(
            序列帧素材库路径, all_frame_paths, 帧率, frame_w, frame_h,
        )
        log.append(
            f"FRAME_SEQUENCE: {frame_sequence.frame_count} 帧, "
            f"{frame_w}x{frame_h}, {帧率}fps"
        )
        print(f"{_tag} FRAME_SEQUENCE 已构建: {frame_sequence}")

        # ---- 预览图：取第一个动作的第一帧 ----
        first_folder = os.path.join(序列帧素材库路径, final_cat_ids[0])
        first_frames = _get_sorted_frames(first_folder, 帧图片格式)
        preview_pil = Image.open(first_frames[0]).convert("RGB")
        preview_np = np.array(preview_pil).astype(np.float32) / 255.0
        preview_tensor = torch.from_numpy(preview_np).unsqueeze(0)

        # ========== 跳过视频编码模式 ==========
        if 跳过视频编码:
            log.append("跳过视频编码模式：仅输出 FRAME_SEQUENCE，不生成视频文件")
            print(f"{_tag} 跳过视频编码模式")

            shutil.rmtree(audio_temp_dir, ignore_errors=True)

            ui_preview = _generate_concat_preview(
                ffmpeg_path, frame_sequence, 预览宽度, log,
            )
            ui_data: dict = {"videos": [ui_preview]} if ui_preview else {}

            total_time = _time.time() - t_start
            log.append(f"总耗时: {total_time:.1f}s")
            print(f"{_tag} 全部完成（跳过编码）, 耗时 {total_time:.1f}s")

            return {
                "ui": ui_data,
                "result": (
                    "",
                    ui_preview or {},
                    preview_tensor,
                    len(final_cat_ids),
                    round(final_video_duration, 2),
                    "\n".join(log),
                    frame_sequence,
                ),
            }

        # ========== Phase 2: FFmpeg 渲染合成 ==========
        t2 = _time.time()
        print(f"{_tag} ===== Phase 2: FFmpeg 渲染合成 =====")

        is_transparent = 透明输出格式 != "关闭"
        is_png_lossless = "PNG" in 透明输出格式
        is_vp9 = is_transparent and not is_png_lossless

        if is_transparent:
            if 帧图片格式 != "png":
                log.append(
                    f"Warning: 透明模式下素材格式为 {帧图片格式}，"
                    "jpg/webp 可能不含 Alpha 通道，建议使用 png"
                )

        if is_png_lossless:
            actual_codec = "png"
            actual_pix_fmt = "rgba"
            video_ext = ".mov"
            log.append("PNG 无损透明模式: 输出 MOV (PNG codec + rgba)")
            print(f"{_tag} PNG 无损透明模式: -c:v png -pix_fmt rgba → .mov")
        elif is_transparent:
            actual_codec = "libvpx-vp9"
            actual_pix_fmt = "yuva420p"
            video_ext = ".webm"
            log.append("VP9 压缩透明模式: 输出 WebM (VP9 + yuva420p)")
            print(f"{_tag} VP9 压缩透明模式: VP9 + yuva420p → .webm")
        else:
            actual_codec = 视频编码器
            actual_pix_fmt = 像素格式
            video_ext = ".mp4"

        overwrite_mode = "overwrite" if 同名文件处理 == "覆盖" else "auto_increment"

        if folder_paths:
            full_output_folder, filename_base, counter, subfolder, _ = \
                folder_paths.get_save_image_path(输出文件名, self.output_dir)
        else:
            full_output_folder = self.output_dir
            filename_base = 输出文件名
            counter = 1
            subfolder = ""

        os.makedirs(full_output_folder, exist_ok=True)

        if overwrite_mode == "auto_increment":
            video_filename = f"{filename_base}_{counter:05d}{video_ext}"
        else:
            video_filename = f"{filename_base}{video_ext}"

        output_path = os.path.join(full_output_folder, video_filename)

        if overwrite_mode == "auto_increment" and os.path.exists(output_path):
            while os.path.exists(output_path):
                counter += 1
                video_filename = f"{filename_base}_{counter:05d}{video_ext}"
                output_path = os.path.join(full_output_folder, video_filename)

        log.append(f"输出: {output_path}")

        temp_dir_to_clean: Optional[str] = None
        n_clips = len(final_cat_ids)
        track_a_limit = 10 if is_vp9 else 15
        render_ok = False

        if n_clips <= track_a_limit:
            try:
                render_ok = _run_track_a(
                    ffmpeg_path, final_cat_ids, 序列帧素材库路径, 帧图片格式,
                    audio_wav_path, output_path, 帧率, actual_codec, 画质CRF, actual_pix_fmt,
                    last_speed, final_video_duration, log, is_transparent, is_png_lossless,
                )
            except Exception as e:
                log.append(f"Track A 异常: {e}")
                print(f"{_tag} Track A 异常: {e}")

        if not render_ok:
            try:
                track_c_ok, track_c_dir = _run_track_c(
                    ffmpeg_path, final_cat_ids, 序列帧素材库路径, 帧图片格式,
                    audio_wav_path, output_path, 帧率, actual_codec, 画质CRF, actual_pix_fmt,
                    frames_per_clip, last_speed, final_video_duration, log,
                    is_transparent, is_png_lossless, 并行编码数,
                )
                if track_c_ok:
                    render_ok = True
                    temp_dir_to_clean = track_c_dir
            except Exception as e:
                log.append(f"Track C 异常: {e}")
                print(f"{_tag} Track C 异常: {e}")

        if not render_ok:
            temp_dir_to_clean = _run_track_b(
                ffmpeg_path, final_cat_ids, 序列帧素材库路径, 帧图片格式,
                audio_wav_path, output_path, 帧率, actual_codec, 画质CRF, actual_pix_fmt,
                frames_per_clip, last_speed, final_video_duration, log,
                is_transparent, is_png_lossless,
            )

        # ---- 渲染后校验 ----
        info = _get_video_info_ffprobe(ffprobe_path, output_path)
        actual_duration = final_video_duration
        if info:
            log.append(f"输出视频: {info}")
            actual_dur_str = info.get("duration", "")
            if actual_dur_str:
                try:
                    actual_duration = float(actual_dur_str)
                    if abs(actual_duration - final_video_duration) > 2:
                        log.append(
                            f"Warning: 实际时长 {actual_duration:.1f}s "
                            f"与预期 {final_video_duration:.1f}s 差异 > 2s"
                        )
                except ValueError:
                    pass

        render_time = _time.time() - t2
        log.append(f"Phase 2 完成 ({render_time:.1f}s)")
        print(f"{_tag} Phase 2 完成 ({render_time:.1f}s)")

        # ---- 清理临时目录 ----
        if temp_dir_to_clean:
            try:
                shutil.rmtree(temp_dir_to_clean, ignore_errors=True)
                _unregister_temp_dir(temp_dir_to_clean)
                log.append("帧临时目录已清理")
            except Exception:
                log.append("Warning: 帧临时目录清理失败，将在下次执行时清理")

        shutil.rmtree(audio_temp_dir, ignore_errors=True)

        # ---- HAORAN_VIDEO 预览信息 ----
        video_info = {
            "filename": video_filename,
            "subfolder": subfolder,
            "type": "output",
        }

        _MAX_PREVIEW_BYTES = 2 * 1024 * 1024 * 1024
        output_size = os.path.getsize(output_path) if os.path.isfile(output_path) else 0
        if output_size > _MAX_PREVIEW_BYTES:
            size_gb = output_size / (1024 ** 3)
            log.append(
                f"Warning: 输出文件 {size_gb:.1f}GB 超过 2GB，"
                "生成压缩预览替代内联预览。"
            )
            print(f"{_tag} 输出 {size_gb:.1f}GB > 2GB, 生成压缩预览")
            ui_preview = _generate_concat_preview(
                ffmpeg_path, frame_sequence, 预览宽度, log,
            )
            ui_data = {"videos": [ui_preview]} if ui_preview else {}
        else:
            ui_data = {"videos": [video_info]}

        total_time = _time.time() - t_start
        log.append(f"总耗时: {total_time:.1f}s")
        print(f"{_tag} 全部完成, 耗时 {total_time:.1f}s, 输出: {output_path}")

        log_text = "\n".join(log)

        return {
            "ui": ui_data,
            "result": (
                output_path,
                video_info,
                preview_tensor,
                len(final_cat_ids),
                round(actual_duration, 2),
                log_text,
                frame_sequence,
            ),
        }
