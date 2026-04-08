"""节点：Haoran视频预览 — 通用视频预览，支持 IMAGE / HAORAN_VIDEO / FRAME_SEQUENCE / 透明底 / 音频合流。"""
from __future__ import annotations

import os
import subprocess
import threading
import time
import wave

import numpy as np
import torch

_tag = "[Haoran视频预览]"

_VF_EVEN = "crop=trunc(iw/2)*2:trunc(ih/2)*2"


def _get_ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


class HaoranVideoPreview:

    DESCRIPTION = (
        "通用视频预览节点。同时支持 HAORAN_VIDEO（视频文件）、IMAGE（序列帧张量）、"
        "FRAME_SEQUENCE（序列帧描述对象）三种输入，IMAGE/FRAME_SEQUENCE 自动编码为临时视频播放。"
        "接入 MASK 可预览透明底视频（WebM VP9 Alpha）。"
        "接入 AUDIO 可将音频合流到视频中一起预览播放。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "视频": ("*", {
                    "tooltip": (
                        "接受三种输入：\n"
                        "① HAORAN_VIDEO（视频文件引用）→ 直接播放\n"
                        "② IMAGE（序列帧张量 B≥1）→ 自动编码为临时视频\n"
                        "③ FRAME_SEQUENCE（序列帧对象）→ 流式编码为临时视频"
                    ),
                }),
                "保存视频": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "开启后将视频保存到指定路径（或默认 output 目录），关闭则仅输出到临时目录供预览",
                }),
            },
            "optional": {
                "蒙版": ("MASK", {
                    "tooltip": "透明通道蒙版（可选），配合 IMAGE 输入生成透明底视频（WebM VP9 Alpha）",
                }),
                "音频": ("AUDIO", {
                    "tooltip": (
                        "音频输入（可选），与视频合流后一起预览播放。"
                        "可直接连接「Haoran动态图层拼合」的音频输出端口"
                    ),
                }),
                "帧率": ("INT", {
                    "default": 30, "min": 1, "max": 120, "step": 1,
                    "tooltip": "IMAGE/FRAME_SEQUENCE 输入时的播放帧率（HAORAN_VIDEO 输入时被忽略）",
                }),
                "保存路径": ("STRING", {
                    "default": "",
                    "tooltip": (
                        "保存视频的完整文件路径（含文件名和扩展名，如 D:/output/my_video.mp4）。"
                        "留空则自动保存到 ComfyUI output 目录"
                    ),
                }),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "preview"
    OUTPUT_NODE = True
    CATEGORY = "昊然"

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return True

    def preview(self, 视频, 保存视频=False, 蒙版=None, 音频=None, 帧率=30, 保存路径=""):
        fps = int(帧率)

        if isinstance(视频, dict) and "filename" in 视频:
            if 音频 is not None:
                muxed = _mux_audio(视频, 音频)
                if muxed is not None:
                    if 保存视频:
                        _copy_to_save_path(muxed, 保存路径)
                    return {"ui": {"videos": [muxed]}}
            if 保存视频:
                _copy_to_save_path(视频, 保存路径)
            return {"ui": {"videos": [视频]}}

        if hasattr(视频, "video_path") and hasattr(视频, "frame_count"):
            video_path = getattr(视频, "video_path", "")
            if video_path and os.path.isfile(video_path):
                info = _serve_video_file(video_path, 保存视频, 保存路径)
                if info is not None:
                    if 音频 is not None:
                        muxed = _mux_audio(info, 音频)
                        if muxed is not None:
                            info = muxed
                    return {"ui": {"videos": [info]}}

        if isinstance(视频, torch.Tensor) and 视频.dim() >= 3:
            info = _encode_image_tensor(视频, 蒙版, fps, 保存视频, 保存路径)
            if info is not None and 音频 is not None:
                muxed = _mux_audio(info, 音频)
                if muxed is not None:
                    info = muxed
            return {"ui": {"videos": [info]}} if info else {"ui": {}}

        if hasattr(视频, "get_frame") and hasattr(视频, "frame_count"):
            info = _encode_frame_sequence(视频, fps, 保存视频, 保存路径)
            if info is not None and 音频 is not None:
                muxed = _mux_audio(info, 音频)
                if muxed is not None:
                    info = muxed
            return {"ui": {"videos": [info]}} if info else {"ui": {}}

        print(f"{_tag} Warning: 不支持的输入类型 ({type(视频).__name__})")
        return {"ui": {}}


# ======================================================================
# 保存路径解析
# ======================================================================

def _resolve_save_path(save_path: str, ext: str) -> tuple[str, str]:
    """解析保存路径。返回 (output_path, output_dir)。
    save_path 为空时自动保存到 ComfyUI output 目录。"""
    import folder_paths
    save_path = save_path.strip()
    if save_path:
        out_dir = os.path.dirname(save_path) or "."
        os.makedirs(out_dir, exist_ok=True)
        if not os.path.splitext(save_path)[1]:
            save_path = save_path + ext
        return save_path, out_dir
    out_dir = folder_paths.get_output_directory()
    tag = int(time.time() * 1000) % 10_000_000
    filename = f"haoran_save_{tag}{ext}"
    return os.path.join(out_dir, filename), out_dir


def _copy_to_save_path(video_info: dict, save_path: str) -> None:
    """将已有 HAORAN_VIDEO 复制到保存路径。"""
    import folder_paths
    import shutil
    src_name = video_info.get("filename", "")
    vid_type = video_info.get("type", "output")
    if vid_type == "temp":
        src_dir = folder_paths.get_temp_directory()
    else:
        src_dir = folder_paths.get_output_directory()
    src = os.path.join(src_dir, video_info.get("subfolder", ""), src_name)
    if not os.path.isfile(src):
        print(f"{_tag} Warning: 源文件不存在，跳过保存: {src}")
        return
    ext = os.path.splitext(src_name)[1] or ".mp4"
    dst, _ = _resolve_save_path(save_path, ext)
    try:
        shutil.copy2(src, dst)
        print(f"{_tag} 已保存视频: {dst}")
    except Exception as e:
        print(f"{_tag} Warning: 保存失败: {e}")


# ======================================================================
# 音视频合流
# ======================================================================

def _save_audio_wav(audio: dict, wav_path: str) -> bool:
    """将 ComfyUI AUDIO dict 保存为 PCM WAV 文件（标准库 wave，无额外依赖）。"""
    try:
        waveform = audio["waveform"].cpu()
        sr = int(audio["sample_rate"])
    except (KeyError, TypeError, AttributeError):
        print(f"{_tag} Warning: 音频格式异常，跳过合流")
        return False

    if waveform.dim() == 3:
        waveform = waveform[0]
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    channels = waveform.shape[0]
    samples = (waveform * 32767).clamp(-32768, 32767).to(torch.int16)
    interleaved = samples.t().contiguous().numpy()

    try:
        with wave.open(wav_path, "w") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(interleaved.tobytes())
        return True
    except Exception as e:
        print(f"{_tag} Warning: WAV 写入失败: {e}")
        return False


def _mux_audio(video_info: dict, audio: dict) -> dict | None:
    """将 AUDIO dict 合流到已编码视频文件中（视频流不重编码）。

    流程: AUDIO → 临时 WAV → FFmpeg -c:v copy + audio encode → 合流输出
    """
    import folder_paths

    filename = video_info.get("filename", "")
    vid_type = video_info.get("type", "temp")
    if not filename:
        return None

    if vid_type == "temp":
        src_dir = folder_paths.get_temp_directory()
    else:
        src_dir = folder_paths.get_output_directory()

    video_path = os.path.join(src_dir, video_info.get("subfolder", ""), filename)
    if not os.path.isfile(video_path):
        print(f"{_tag} Warning: 视频文件不存在，跳过音频合流: {video_path}")
        return None

    temp_dir = folder_paths.get_temp_directory()
    tag = int(time.time() * 1000) % 10_000_000

    wav_path = os.path.join(temp_dir, f"haoran_audio_{tag}.wav")
    if not _save_audio_wav(audio, wav_path):
        return None

    ext = os.path.splitext(filename)[1].lower()
    muxed_name = f"haoran_vp_mux_{tag}{ext}"
    muxed_path = os.path.join(temp_dir, muxed_name)

    ffmpeg = _get_ffmpeg()
    if ext == ".webm":
        audio_codec = ["-c:a", "libopus", "-b:a", "128k"]
    else:
        audio_codec = ["-c:a", "aac", "-b:a", "128k"]

    cmd = [
        ffmpeg, "-y",
        "-i", video_path,
        "-i", wav_path,
        "-c:v", "copy",
        *audio_codec,
        "-shortest",
        "-map", "0:v:0", "-map", "1:a:0",
        muxed_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and os.path.isfile(muxed_path):
            fmt = "video/webm" if ext == ".webm" else "video/mp4"
            print(f"{_tag} 音频合流完成: {muxed_name}")
            try:
                os.remove(wav_path)
            except OSError:
                pass
            return {"filename": muxed_name, "subfolder": "", "type": "temp", "format": fmt}
        print(f"{_tag} 音频合流失败: {result.stderr[-300:]}")
    except subprocess.TimeoutExpired:
        print(f"{_tag} 音频合流超时")
    except Exception as e:
        print(f"{_tag} 音频合流异常: {e}")

    try:
        os.remove(wav_path)
    except OSError:
        pass
    return None


# ======================================================================
# VideoFrameSequence 直通（零重编码）
# ======================================================================

def _serve_video_file(
    video_path: str, save: bool = False, save_path: str = "",
) -> dict | None:
    """将视频文件复制到 ComfyUI temp 目录供前端播放，零重编码。"""
    import folder_paths
    import shutil

    temp_dir = folder_paths.get_temp_directory()
    tag = int(time.time() * 1000) % 10_000_000
    ext = os.path.splitext(video_path)[1] or ".mp4"
    filename = f"haoran_vp_{tag}{ext}"
    dest = os.path.join(temp_dir, filename)

    try:
        shutil.copy2(video_path, dest)
    except Exception as e:
        print(f"{_tag} 视频文件复制失败: {e}")
        return None

    fmt = "video/webm" if ext.lower() == ".webm" else "video/mp4"
    print(f"{_tag} 视频直通: {filename} (零重编码)")

    if save:
        dst, _ = _resolve_save_path(save_path, ext)
        try:
            shutil.copy2(video_path, dst)
            print(f"{_tag} 已保存视频: {dst}")
        except Exception as e:
            print(f"{_tag} Warning: 保存失败: {e}")

    return {"filename": filename, "subfolder": "", "type": "temp", "format": fmt}


# ======================================================================
# 通用 FFmpeg pipe 编码（后台线程排空 stderr 防止 Windows 死锁）
# ======================================================================

def _ffmpeg_pipe(
    cmd: list, feed_fn, frame_count: int, label: str,
    save: bool = False, save_path: str = "",
) -> dict | None:
    """通用 FFmpeg pipe 编码。feed_fn(proc, i) 负责将第 i 帧原始像素写入 proc.stdin。"""
    stderr_buf: list[bytes] = []

    def _drain(pipe):
        try:
            stderr_buf.append(pipe.read())
        except Exception:
            pass

    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        drain = threading.Thread(target=_drain, args=(proc.stderr,), daemon=True)
        drain.start()

        t0 = time.perf_counter()
        for i in range(frame_count):
            feed_fn(proc, i)
        proc.stdin.close()

        timeout = max(frame_count * 2, 180)
        proc.wait(timeout=timeout)
        drain.join(timeout=5)

        output_path = cmd[-1]
        if proc.returncode == 0 and os.path.isfile(output_path):
            elapsed = time.perf_counter() - t0
            filename = os.path.basename(output_path)
            print(f"{_tag} {label}: {filename} ({frame_count}帧, {elapsed:.1f}s)")

            if save:
                import shutil
                ext = os.path.splitext(output_path)[1] or ".mp4"
                dst, _ = _resolve_save_path(save_path, ext)
                try:
                    shutil.copy2(output_path, dst)
                    print(f"{_tag} 已保存视频: {dst}")
                except Exception as e:
                    print(f"{_tag} Warning: 保存失败: {e}")

            out_ext = os.path.splitext(filename)[1].lower()
            out_fmt = "video/webm" if out_ext == ".webm" else "video/mp4"
            return {"filename": filename, "subfolder": "", "type": "temp", "format": out_fmt}

        stderr_text = b"".join(stderr_buf).decode(errors="replace")
        print(f"{_tag} FFmpeg 错误: {stderr_text[-500:]}")
    except subprocess.TimeoutExpired:
        proc.kill()
        print(f"{_tag} FFmpeg 编码超时")
    except Exception as e:
        print(f"{_tag} 编码失败: {e}")
    return None


# ======================================================================
# IMAGE tensor → 临时视频
# ======================================================================

def _encode_image_tensor(
    images: torch.Tensor, mask: torch.Tensor | None, fps: int,
    save: bool = False, save_path: str = "",
) -> dict | None:
    import folder_paths

    if images.dim() == 3:
        images = images.unsqueeze(0)
    B, H, W, _C = images.shape

    temp_dir = folder_paths.get_temp_directory()
    tag = int(time.time() * 1000) % 10_000_000
    ffmpeg = _get_ffmpeg()

    has_alpha = (
        mask is not None
        and isinstance(mask, torch.Tensor)
        and mask.numel() > 0
    )

    if has_alpha:
        filename = f"haoran_vp_{tag}.webm"
        output = os.path.join(temp_dir, filename)
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba",
            "-s", f"{W}x{H}", "-r", str(fps),
            "-i", "pipe:0",
            "-vf", _VF_EVEN,
            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
            "-crf", "30", "-b:v", "0", "-auto-alt-ref", "0",
            "-an", output,
        ]

        def feed(proc, i):
            f = images[i].detach().cpu().clamp(0, 1)
            a = mask[min(i, mask.shape[0] - 1)].detach().cpu().clamp(0, 1)
            if a.dim() == 2:
                a = a.unsqueeze(-1)
            rgba = torch.cat([f[..., :3], a[..., :1]], dim=-1)
            proc.stdin.write((rgba * 255).byte().numpy().tobytes())
    else:
        filename = f"haoran_vp_{tag}.mp4"
        output = os.path.join(temp_dir, filename)
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(fps),
            "-i", "pipe:0",
            "-vf", _VF_EVEN,
            "-c:v", "libx264", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-crf", "18",
            "-an", output,
        ]

        def feed(proc, i):
            f = images[i].detach().cpu().clamp(0, 1)
            proc.stdin.write((f[..., :3] * 255).byte().numpy().tobytes())

    alpha_tag = " 透明" if has_alpha else ""
    return _ffmpeg_pipe(cmd, feed, B, f"IMAGE→视频{alpha_tag} {W}x{H} {fps}fps", save, save_path)


# ======================================================================
# FRAME_SEQUENCE → 临时视频（流式逐帧，低内存）
# ======================================================================

def _encode_frame_sequence(seq, fps: int, save: bool = False, save_path: str = "") -> dict | None:
    import folder_paths

    H, W = seq.get_size()
    temp_dir = folder_paths.get_temp_directory()
    tag = int(time.time() * 1000) % 10_000_000
    ffmpeg = _get_ffmpeg()

    sample = seq.get_frame(0)
    has_alpha = (
        sample.ndim == 3
        and sample.shape[2] >= 4
        and float(np.min(sample[..., 3])) < 0.999
    )

    if has_alpha:
        filename = f"haoran_vp_{tag}.webm"
        output = os.path.join(temp_dir, filename)
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba",
            "-s", f"{W}x{H}", "-r", str(fps),
            "-i", "pipe:0",
            "-vf", _VF_EVEN,
            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
            "-crf", "30", "-b:v", "0", "-auto-alt-ref", "0",
            "-an", output,
        ]

        def feed(proc, i):
            np_frame = seq.get_frame(i)
            c = np_frame.shape[2] if np_frame.ndim == 3 else 1
            if c < 4:
                h, w = np_frame.shape[:2]
                np_frame = np.concatenate(
                    [np_frame[..., :3], np.ones((h, w, 1), dtype=np.float32)],
                    axis=-1,
                )
            rgba = np.clip(np_frame[..., :4], 0, 1)
            proc.stdin.write((rgba * 255).astype(np.uint8).tobytes())

        alpha_label = " 透明"
    else:
        filename = f"haoran_vp_{tag}.mp4"
        output = os.path.join(temp_dir, filename)
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(fps),
            "-i", "pipe:0",
            "-vf", _VF_EVEN,
            "-c:v", "libx264", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-crf", "18",
            "-an", output,
        ]

        def feed(proc, i):
            np_frame = seq.get_frame(i)
            rgb = np.clip(np_frame[..., :3], 0, 1)
            proc.stdin.write((rgb * 255).astype(np.uint8).tobytes())

        alpha_label = ""

    return _ffmpeg_pipe(
        cmd, feed, seq.frame_count,
        f"FRAME_SEQUENCE→视频{alpha_label} {W}x{H} {fps}fps",
        save, save_path,
    )
