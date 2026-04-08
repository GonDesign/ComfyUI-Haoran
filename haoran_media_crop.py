"""节点：Haoran视频裁剪 — 极简物理级媒体裁剪，支持单图/序列帧/视频，零显存消耗。

自动嗅探输入类型：
  - 视频 (mp4/mov/webm/…) → FFmpeg 同编码裁剪，保留 Alpha 通道与音频
  - 单图 (png/jpg/webp/…) → PIL 瞬间裁切，保持原格式与透明通道
  - 序列帧 (文件夹) → 多线程并行 PIL 裁切，输出为新临时文件夹

全程零显存消耗，输出格式严格镜像输入格式。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

try:
    import folder_paths as _folder_paths
except ImportError:
    _folder_paths = None

_tag = "[Haoran视频裁剪]"

_VIDEO_EXTS = frozenset({
    ".mp4", ".mov", ".webm", ".avi", ".mkv", ".flv", ".ts", ".m4v",
})
_IMAGE_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp",
})


# ======================================================================
# FFmpeg / FFprobe 路径解析
# ======================================================================

def _get_ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ff = shutil.which("ffmpeg")
        return ff or "ffmpeg"


def _get_ffprobe() -> str | None:
    p = shutil.which("ffprobe")
    if p:
        return p
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        d = os.path.dirname(ffmpeg)
        for name in ("ffprobe", "ffprobe.exe"):
            candidate = os.path.join(d, name)
            if os.path.isfile(candidate):
                return candidate
    except ImportError:
        pass
    return None


# ======================================================================
# 媒体嗅探器
# ======================================================================

def _sniff_media_type(path: str) -> str:
    """返回 "video" / "image" / "sequence" / "unknown"。"""
    if os.path.isdir(path):
        return "sequence"
    ext = os.path.splitext(path)[1].lower()
    if ext in _VIDEO_EXTS:
        return "video"
    if ext in _IMAGE_EXTS:
        return "image"
    return "unknown"


def _scan_sequence_folder(folder: str) -> list[str]:
    """严格正则匹配序列帧：相同后缀且数字递增，忽略无关文件。"""
    candidates: list[tuple[str, int, str, str]] = []
    for f in os.listdir(folder):
        fp = os.path.join(folder, f)
        if not os.path.isfile(fp):
            continue
        ext = os.path.splitext(f)[1].lower()
        if ext not in _IMAGE_EXTS:
            continue
        m = re.match(r"^(.+?)(\d+)(\.\w+)$", f)
        if m:
            candidates.append((m.group(1), int(m.group(2)), m.group(3), fp))

    if not candidates:
        return []

    from collections import Counter
    keys = [(prefix, ext) for prefix, _, ext, _ in candidates]
    most_common_key = Counter(keys).most_common(1)[0][0]

    filtered = sorted(
        [(num, fp) for prefix, num, ext, fp in candidates
         if (prefix, ext) == most_common_key],
        key=lambda x: x[0],
    )
    return [fp for _, fp in filtered]


# ======================================================================
# 视频探测
# ======================================================================

def _probe_video(path: str) -> dict:
    """用 ffprobe（优先）或 ffmpeg -i 探测视频信息。"""
    ffprobe = _get_ffprobe()
    if ffprobe:
        return _probe_with_ffprobe(path, ffprobe)
    return _probe_with_ffmpeg(path)


def _probe_with_ffprobe(path: str, ffprobe: str) -> dict:
    cmd = [
        ffprobe, "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            return json.loads(result.stdout)
        print(f"{_tag} Warning: ffprobe 返回码 {result.returncode}")
    except Exception as e:
        print(f"{_tag} Warning: ffprobe 异常: {e}")
    return {"streams": []}


def _probe_with_ffmpeg(path: str) -> dict:
    """兜底：解析 ffmpeg -i 的 stderr 输出获取基本信息。"""
    ffmpeg = _get_ffmpeg()
    try:
        result = subprocess.run(
            [ffmpeg, "-i", path], capture_output=True, text=True, timeout=30,
        )
    except Exception as e:
        print(f"{_tag} Warning: ffmpeg 探测异常: {e}")
        return {"streams": []}

    stderr = result.stderr
    info: dict = {"streams": []}

    vm = re.search(
        r"Stream #\d+:\d+.*?Video:\s*(\w+).*?,\s*(\w+).*?,\s*(\d+)x(\d+)",
        stderr,
    )
    if vm:
        info["streams"].append({
            "codec_type": "video",
            "codec_name": vm.group(1),
            "pix_fmt": vm.group(2),
            "width": int(vm.group(3)),
            "height": int(vm.group(4)),
        })

    am = re.search(
        r"Stream #\d+:\d+.*?Audio:\s*(\w+).*?,\s*(\d+)\s*Hz.*?,\s*(\w+)",
        stderr,
    )
    if am:
        ch_str = am.group(3)
        channels = 2 if "stereo" in ch_str else 1
        info["streams"].append({
            "codec_type": "audio",
            "codec_name": am.group(1),
            "sample_rate": am.group(2),
            "channels": channels,
        })

    return info


def _has_alpha_channel(probe: dict) -> bool:
    for stream in probe.get("streams", []):
        if stream.get("codec_type") != "video":
            continue
        pix_fmt = stream.get("pix_fmt", "")
        if any(tag in pix_fmt for tag in ("yuva", "rgba", "bgra", "gbrap")):
            return True
    return False


def _has_audio_stream(probe: dict) -> bool:
    return any(
        s.get("codec_type") == "audio" for s in probe.get("streams", [])
    )


def _get_video_dimensions(probe: dict) -> tuple[int, int]:
    for stream in probe.get("streams", []):
        if stream.get("codec_type") == "video":
            return int(stream.get("width", 0)), int(stream.get("height", 0))
    return 0, 0


def _get_video_codec(probe: dict) -> str:
    for stream in probe.get("streams", []):
        if stream.get("codec_type") == "video":
            return stream.get("codec_name", "")
    return ""


def _get_audio_info(probe: dict) -> tuple[int, int]:
    """返回 (sample_rate, channels)。"""
    for stream in probe.get("streams", []):
        if stream.get("codec_type") == "audio":
            sr = int(stream.get("sample_rate", 44100))
            ch = int(stream.get("channels", 2))
            return sr, ch
    return 44100, 2


# ======================================================================
# 裁剪参数校验
# ======================================================================

def _clamp_crop(
    x: int, y: int, w: int, h: int, orig_w: int, orig_h: int,
) -> tuple[int, int]:
    """将宽高 clamp 到有效范围。w/h=0 表示自动取到边界。"""
    if w <= 0:
        w = orig_w - x
    if h <= 0:
        h = orig_h - y
    w = max(1, min(w, orig_w - x))
    h = max(1, min(h, orig_h - y))
    return w, h


# ======================================================================
# 视频裁剪
# ======================================================================

def _crop_video(
    input_path: str, output_path: str,
    x: int, y: int, w: int, h: int,
    probe: dict,
) -> bool:
    """FFmpeg 视频裁剪，智能选择编码器保持原格式，保留 Alpha 通道。"""
    ffmpeg = _get_ffmpeg()
    has_alpha = _has_alpha_channel(probe)
    codec = _get_video_codec(probe)
    ext = os.path.splitext(output_path)[1].lower()

    # FFmpeg 裁剪需要重编码（crop 改变像素数据）
    # 宽高必须为偶数以兼容 YUV 编码
    w_even = w if w % 2 == 0 else w - 1
    h_even = h if h % 2 == 0 else h - 1
    crop_filter = f"crop={w_even}:{h_even}:{x}:{y}"

    cmd = [ffmpeg, "-y", "-i", input_path, "-vf", crop_filter]

    if has_alpha and ext == ".webm":
        cmd += [
            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
            "-crf", "18", "-b:v", "0", "-auto-alt-ref", "0",
        ]
    elif has_alpha and ext in (".mov",):
        cmd += ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"]
    elif codec in ("prores", "prores_ks"):
        print(f"{_tag} 检测到 ProRes 编码，使用高质量预设输出")
        cmd += ["-c:v", "prores_ks", "-profile:v", "3"]
    elif codec in ("dnxhd",):
        print(f"{_tag} 检测到 DNxHR 编码，使用高码率输出")
        cmd += ["-c:v", "dnxhd", "-b:v", "185M"]
    elif ext == ".webm":
        cmd += ["-c:v", "libvpx-vp9", "-crf", "18", "-b:v", "0"]
    else:
        cmd += [
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p",
        ]

    if _has_audio_stream(probe):
        cmd += ["-c:a", "copy"]
    else:
        cmd += ["-an"]

    cmd.append(output_path)

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600,
        )
        if result.returncode == 0 and os.path.isfile(output_path):
            return True
        print(f"{_tag} FFmpeg 裁剪失败: {result.stderr[-500:]}")
    except subprocess.TimeoutExpired:
        print(f"{_tag} FFmpeg 裁剪超时（600s）")
    except Exception as e:
        print(f"{_tag} FFmpeg 异常: {e}")
    return False


# ======================================================================
# 音频提取
# ======================================================================

def _extract_audio(input_path: str, probe: dict) -> dict | None:
    """通过 FFmpeg pipe 提取音频为 ComfyUI AUDIO 格式，无临时文件。"""
    if not _has_audio_stream(probe):
        return None

    ffmpeg = _get_ffmpeg()
    sr, channels = _get_audio_info(probe)

    cmd = [
        ffmpeg, "-i", input_path,
        "-vn",
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", str(sr),
        "-ac", str(channels),
        "pipe:1",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=120)
        if result.returncode != 0 or not result.stdout:
            print(f"{_tag} Warning: 音频提取失败")
            return None

        data = np.frombuffer(result.stdout, dtype=np.float32).copy()
        if channels > 1:
            data = data.reshape(-1, channels).T
        else:
            data = data.reshape(1, -1)

        waveform = torch.from_numpy(data).unsqueeze(0)
        return {"waveform": waveform, "sample_rate": sr}
    except subprocess.TimeoutExpired:
        print(f"{_tag} Warning: 音频提取超时")
    except Exception as e:
        print(f"{_tag} Warning: 音频提取异常: {e}")
    return None


def _empty_audio() -> dict:
    """长度为 0 的合法空白 AUDIO，让数据流平滑通过。"""
    return {
        "waveform": torch.zeros(1, 1, 0, dtype=torch.float32),
        "sample_rate": 44100,
    }


# ======================================================================
# 图片裁剪
# ======================================================================

def _crop_image(
    input_path: str, output_path: str,
    x: int, y: int, w: int, h: int,
) -> bool:
    """PIL 裁剪单张图片，保持原格式与 Alpha 通道。"""
    try:
        img = Image.open(input_path)
        cropped = img.crop((x, y, x + w, y + h))

        ext = os.path.splitext(output_path)[1].lower()
        if ext == ".png":
            cropped.save(output_path, compress_level=1)
        elif ext in (".jpg", ".jpeg"):
            if cropped.mode == "RGBA":
                cropped = cropped.convert("RGB")
            cropped.save(output_path, quality=98, subsampling=0)
        elif ext == ".webp":
            cropped.save(output_path, quality=98, lossless=True)
        else:
            cropped.save(output_path)
        return True
    except Exception as e:
        print(f"{_tag} 图片裁剪失败: {e}")
        return False


def _get_image_dimensions(path: str) -> tuple[int, int]:
    try:
        with Image.open(path) as img:
            return img.size
    except Exception:
        return 0, 0


# ======================================================================
# 序列帧裁剪
# ======================================================================

def _crop_sequence(
    frame_paths: list[str], output_dir: str,
    x: int, y: int, w: int, h: int,
) -> list[str]:
    """多线程并行裁剪序列帧。"""
    os.makedirs(output_dir, exist_ok=True)
    ext = os.path.splitext(frame_paths[0])[1]

    def crop_one(args: tuple[int, str]) -> str:
        idx, src = args
        dst = os.path.join(output_dir, f"frame_{idx:06d}{ext}")
        _crop_image(src, dst, x, y, w, h)
        return dst

    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(crop_one, enumerate(frame_paths)))


# ======================================================================
# 临时目录工具
# ======================================================================

def _temp_dir() -> str:
    if _folder_paths:
        return _folder_paths.get_temp_directory()
    return tempfile.gettempdir()


def _unique_tag() -> int:
    return int(time.time() * 1000) % 10_000_000


# ======================================================================
# 节点类
# ======================================================================

class HaoranMediaCrop:

    DESCRIPTION = (
        "极简物理级媒体裁剪节点。自动识别输入类型（单图/序列帧文件夹/视频文件），"
        "全程 FFmpeg + PIL 处理零显存消耗，输出格式严格镜像输入格式。"
        "自动保留 Alpha 透明通道，自动提取音频流。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "媒体路径": ("STRING", {
                    "default": "",
                    "tooltip": (
                        "支持三种输入：\n"
                        "① 单一文件路径（如 D:/images/photo.png、D:/videos/clip.mp4）\n"
                        "② 文件夹路径（序列帧，如 D:/render_output/，自动识别内部序列帧）\n"
                        "支持直接粘贴路径或从资源管理器拖入"
                    ),
                }),
                "X": ("INT", {
                    "default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "裁剪区域左上角 X 坐标（像素）",
                }),
                "Y": ("INT", {
                    "default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "裁剪区域左上角 Y 坐标（像素）",
                }),
                "宽度": ("INT", {
                    "default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "裁剪区域宽度（像素），0 表示自动（从 X 到右边界）",
                }),
                "高度": ("INT", {
                    "default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "裁剪区域高度（像素），0 表示自动（从 Y 到下边界）",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "AUDIO", "STRING", "HAORAN_VIDEO")
    RETURN_NAMES = ("输出路径", "音频", "裁剪数据", "视频预览")
    OUTPUT_TOOLTIPS = (
        "裁剪后的文件/文件夹路径，格式与输入完全一致",
        "提取的音频流（视频输入有效，图片/序列帧输入为空白音频）",
        "裁剪坐标元数据 JSON：[x, y, w, h, orig_w, orig_h]",
        "视频预览引用（仅视频输入有效，可连接「Haoran视频预览」节点）",
    )
    FUNCTION = "crop"
    CATEGORY = "昊然"
    OUTPUT_NODE = True

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return True

    def crop(self, 媒体路径: str, X: int, Y: int, 宽度: int, 高度: int):
        path = 媒体路径.strip()

        if not path:
            print(f"{_tag} Warning: 媒体路径为空")
            return self._empty_result()

        if not os.path.exists(path):
            print(f"{_tag} Warning: 路径不存在: {path}")
            return self._empty_result()

        media_type = _sniff_media_type(path)
        print(f"{_tag} 输入类型: {media_type}, 路径: {path}")

        if media_type == "video":
            return self._crop_video_flow(path, X, Y, 宽度, 高度)
        elif media_type == "image":
            return self._crop_image_flow(path, X, Y, 宽度, 高度)
        elif media_type == "sequence":
            return self._crop_sequence_flow(path, X, Y, 宽度, 高度)

        print(
            f"{_tag} Warning: 无法识别的媒体类型: "
            f"{os.path.splitext(path)[1]}"
        )
        return self._empty_result()

    # ── 视频裁剪流程 ──

    def _crop_video_flow(
        self, path: str, x: int, y: int, w: int, h: int,
    ):
        probe = _probe_video(path)
        orig_w, orig_h = _get_video_dimensions(probe)
        if orig_w == 0 or orig_h == 0:
            print(f"{_tag} Warning: 无法获取视频尺寸")
            return self._empty_result()

        w, h = _clamp_crop(x, y, w, h, orig_w, orig_h)
        print(f"{_tag} 视频裁剪: {orig_w}×{orig_h} → crop({x},{y},{w},{h})")

        tag = _unique_tag()
        ext = os.path.splitext(path)[1]
        out_name = f"haoran_crop_{tag}{ext}"
        out_path = os.path.join(_temp_dir(), out_name)

        ok = _crop_video(path, out_path, x, y, w, h, probe)
        if not ok:
            return self._empty_result()

        audio = _extract_audio(path, probe) or _empty_audio()
        crop_data = json.dumps([x, y, w, h, orig_w, orig_h])

        video_info = {"filename": out_name, "subfolder": "", "type": "temp"}
        print(f"{_tag} 视频裁剪完成: {out_path}")
        return {
            "ui": {"videos": [video_info]},
            "result": (out_path, audio, crop_data, video_info),
        }

    # ── 图片裁剪流程 ──

    def _crop_image_flow(
        self, path: str, x: int, y: int, w: int, h: int,
    ):
        orig_w, orig_h = _get_image_dimensions(path)
        if orig_w == 0 or orig_h == 0:
            print(f"{_tag} Warning: 无法获取图片尺寸")
            return self._empty_result()

        w, h = _clamp_crop(x, y, w, h, orig_w, orig_h)
        print(f"{_tag} 图片裁剪: {orig_w}×{orig_h} → crop({x},{y},{w},{h})")

        tag = _unique_tag()
        ext = os.path.splitext(path)[1]
        out_path = os.path.join(_temp_dir(), f"haoran_crop_{tag}{ext}")

        ok = _crop_image(path, out_path, x, y, w, h)
        if not ok:
            return self._empty_result()

        crop_data = json.dumps([x, y, w, h, orig_w, orig_h])
        print(f"{_tag} 图片裁剪完成: {out_path}")
        return {"ui": {}, "result": (out_path, _empty_audio(), crop_data, None)}

    # ── 序列帧裁剪流程 ──

    def _crop_sequence_flow(
        self, folder: str, x: int, y: int, w: int, h: int,
    ):
        frames = _scan_sequence_folder(folder)
        if not frames:
            print(f"{_tag} Warning: 文件夹中未找到有效序列帧: {folder}")
            return self._empty_result()

        orig_w, orig_h = _get_image_dimensions(frames[0])
        if orig_w == 0 or orig_h == 0:
            print(f"{_tag} Warning: 无法获取序列帧尺寸")
            return self._empty_result()

        w, h = _clamp_crop(x, y, w, h, orig_w, orig_h)
        print(
            f"{_tag} 序列帧裁剪: {len(frames)}帧, "
            f"{orig_w}×{orig_h} → crop({x},{y},{w},{h})"
        )

        tag = _unique_tag()
        out_dir = os.path.join(_temp_dir(), f"haoran_crop_seq_{tag}")

        t0 = time.perf_counter()
        _crop_sequence(frames, out_dir, x, y, w, h)
        elapsed = time.perf_counter() - t0
        fps_rate = len(frames) / max(elapsed, 1e-6)

        crop_data = json.dumps([x, y, w, h, orig_w, orig_h])
        print(
            f"{_tag} 序列帧裁剪完成: {len(frames)}帧 @ {elapsed:.1f}s "
            f"({fps_rate:.0f}fps) → {out_dir}"
        )
        return {"ui": {}, "result": (out_dir, _empty_audio(), crop_data, None)}

    # ── 空结果 ──

    @staticmethod
    def _empty_result():
        return {"ui": {}, "result": ("", _empty_audio(), "[]", None)}
