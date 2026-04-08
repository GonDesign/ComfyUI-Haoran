"""节点：Haoran动态图层拼合 — 多图层/视频动态合成工作台，批量 torch 加速 + 智能设备管理。

layer 输入端口接受两种类型：
  - IMAGE (torch.Tensor)  — 标准 ComfyUI 图片/视频张量
  - FRAME_SEQUENCE         — 轻量序列帧描述对象（由 Haoran加载序列帧 输出）

全局裁切：合成后对画布进行裁切（设置宽高 + 锚点），纯 tensor 切片零质量损失。

磁盘渲染模式（total_frames > 阈值时自动启用）：
  - FFmpeg 管道直出：render → raw RGB pipe → ffmpeg 一次编码为视频文件（非透明 H.264，透明 fallback 帧文件）
  - Tensor 直接索引：跳过预转磁盘，消除冗余编解码
  - 流水线双缓冲：GPU 渲染与 FFmpeg 编码并行（queue.Queue + 写线程）
  - 输出 VideoFrameSequence（视频文件支持）或 FrameSequence + 压缩预览视频
  - 内存占用恒定，支持 50,000+ 帧
"""
from __future__ import annotations

import gc
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from .frame_sequence import FrameSequence, VideoFrameSequence

try:
    import cv2 as _cv2
    _cv2_available = True
except ImportError:
    _cv2 = None
    _cv2_available = False

try:
    import folder_paths as _folder_paths
except ImportError:
    _folder_paths = None

_tag = "[Haoran动态图层拼合]"
MAX_LAYERS = 10
_DISK_TEMP_PREFIX = "haoran_comp_"
_TENSOR_PRECONVERT_THRESHOLD = 100


# ======================================================================
# 类型适配
# ======================================================================

def _is_frame_sequence(obj) -> bool:
    return hasattr(obj, "get_frame") and hasattr(obj, "frame_count")


def _layer_frame_count(data) -> int:
    if isinstance(data, torch.Tensor):
        return data.shape[0]
    return data.frame_count


def _layer_hw(data) -> tuple[int, int]:
    """返回 (H, W)。"""
    if isinstance(data, torch.Tensor):
        return int(data.shape[1]), int(data.shape[2])
    return data.get_size()


# ======================================================================
# 全局裁切
# ======================================================================

def _compute_crop_box(
    canvas_w: int, canvas_h: int,
    crop_w: int, crop_h: int,
    origin: str,
) -> tuple[int, int, int, int] | None:
    """根据裁切参数计算 (x0, y0, x1, y1)。宽或高为 0 表示不裁切，返回 None。

    裁切尺寸自动向下取偶（视频编码要求偶数维度），避免 FFmpeg _VF_EVEN
    二次裁切导致的亚像素偏移。
    """
    if crop_w <= 0 or crop_h <= 0:
        return None
    w = min(crop_w, canvas_w) & ~1 or 2
    h = min(crop_h, canvas_h) & ~1 or 2
    if w >= canvas_w and h >= canvas_h:
        return None

    if origin == "左上":
        x0, y0 = 0, 0
    elif origin == "右上":
        x0, y0 = canvas_w - w, 0
    elif origin == "左下":
        x0, y0 = 0, canvas_h - h
    elif origin == "右下":
        x0, y0 = canvas_w - w, canvas_h - h
    else:
        x0 = (canvas_w - w) // 2
        y0 = (canvas_h - h) // 2

    return (x0, y0, x0 + w, y0 + h)


def _apply_crop(
    img: torch.Tensor,
    crop_box: tuple[int, int, int, int] | None,
) -> torch.Tensor:
    """对 (B, H, W, C) 或 (B, H, W) 张量做纯切片裁切，零质量损失。"""
    if crop_box is None:
        return img
    x0, y0, x1, y1 = crop_box
    if img.dim() == 4:
        return img[:, y0:y1, x0:x1, :]
    return img[:, y0:y1, x0:x1]


def _apply_crop_np(
    frame: np.ndarray,
    crop_box: tuple[int, int, int, int] | None,
) -> np.ndarray:
    """对 (H, W, C) numpy 帧做纯切片裁切。"""
    if crop_box is None:
        return frame
    x0, y0, x1, y1 = crop_box
    return frame[y0:y1, x0:x1]


# ======================================================================
# 节点类
# ======================================================================

class HaoranDynamicLayerCompositor:

    DESCRIPTION = (
        "多图层/视频动态合成工作台。支持任意数量图层叠加（静态图片 + 视频 + 序列帧混排），"
        "自动计算最大包围盒画布尺寸，批量 torch 合成 + 智能 GPU/CPU 切换。"
        "图层从 layer_1（底）到 layer_N（顶）依次叠加，空图层自动跳过。"
        "支持全局画布裁切（设置宽高 + 锚点），纯像素选取不损失画质。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {
            "required": {
                "透明背景": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "开启：输出RGBA四通道（IMAGE含RGB+Alpha，MASK含Alpha）；关闭：透明区域垫黑底，MASK全白",
                }),
                "时长匹配": (["匹配最短", "匹配最长"], {
                    "default": "匹配最短",
                    "tooltip": (
                        "多视频帧数不一致时的处理策略。"
                        "匹配最短：以最短视频为准，长视频均匀跳帧；"
                        "匹配最长：以最长视频为准，短视频均匀补帧"
                    ),
                }),
            },
            "optional": {
                "音频输入": ("AUDIO", {
                    "tooltip": "全局音频输入（可选），输出时自动裁剪或静音填充以匹配视频时长",
                }),
            },
        }

        for i in range(1, MAX_LAYERS + 1):
            inputs["optional"][f"layer_{i}"] = ("*", {
                "tooltip": f"图层 {i}（底→顶叠加），支持 IMAGE 张量或 FRAME_SEQUENCE 序列帧",
            })
            inputs["optional"][f"L{i}_水平对齐"] = (["左对齐", "居中", "右对齐"], {
                "default": "居中",
                "tooltip": f"图层 {i} 水平对齐方式",
            })
            inputs["optional"][f"L{i}_垂直对齐"] = (["上对齐", "居中", "下对齐"], {
                "default": "居中",
                "tooltip": f"图层 {i} 垂直对齐方式",
            })
            inputs["optional"][f"L{i}_X偏移"] = ("INT", {
                "default": 0, "min": -10000, "max": 10000, "step": 1,
                "tooltip": f"图层 {i} 基于水平对齐点的 X 轴像素偏移（正值右移，负值左移）",
            })
            inputs["optional"][f"L{i}_Y偏移"] = ("INT", {
                "default": 0, "min": -10000, "max": 10000, "step": 1,
                "tooltip": f"图层 {i} 基于垂直对齐点的 Y 轴像素偏移（正值下移，负值上移）",
            })

        inputs["optional"]["裁切宽度"] = ("INT", {
            "default": 0, "min": 0, "max": 10000, "step": 2,
            "tooltip": (
                "全局裁切宽度（像素），0 表示不裁切。"
                "裁切作用于所有图层合成后的画布（画布尺寸由所有图层及偏移量共同决定）。"
                "奇数值会自动向下取偶（视频编码要求）"
            ),
        })
        inputs["optional"]["裁切高度"] = ("INT", {
            "default": 0, "min": 0, "max": 10000, "step": 2,
            "tooltip": (
                "全局裁切高度（像素），0 表示不裁切。"
                "裁切作用于所有图层合成后的画布（画布尺寸由所有图层及偏移量共同决定）。"
                "奇数值会自动向下取偶（视频编码要求）"
            ),
        })
        inputs["optional"]["裁切原点"] = (["中心", "左上", "右上", "左下", "右下"], {
            "default": "中心",
            "tooltip": (
                "裁切保留区域的锚点。例如「左上」= 保留画布左上角区域，「中心」= 保留画布中央区域。"
                "注意：裁切基于合成画布，画布尺寸由所有图层尺寸及偏移量决定"
            ),
        })

        inputs["optional"]["磁盘模式阈值"] = ("INT", {
            "default": 500, "min": 50, "max": 100000, "step": 50,
            "tooltip": (
                "总帧数超过此阈值时自动启用磁盘渲染模式。"
                "磁盘模式下帧写入磁盘而非内存，可处理 15,000+ 帧。"
                "输出通过 FRAME_SEQUENCE 端口传递（IMAGE 仅含首帧预览）"
            ),
        })
        inputs["optional"]["预览宽度"] = ("INT", {
            "default": 480, "min": 240, "max": 1920, "step": 8,
            "tooltip": (
                "磁盘模式下前端预览视频的宽度（高度按比例缩放）。"
                "仅影响节点内预览，不影响输出的 FRAME_SEQUENCE 质量"
            ),
        })

        return inputs

    RETURN_TYPES = ("*", "MASK", "AUDIO")
    RETURN_NAMES = ("合成视频", "透明蒙版", "音频输出")
    OUTPUT_TOOLTIPS = (
        "合成结果：内存模式输出 IMAGE 张量，磁盘模式输出 FRAME_SEQUENCE 序列帧对象。"
        "可直连「Haoran视频预览」节点播放，也可连接另一个「Haoran动态图层拼合」的 layer 输入",
        "透明蒙版张量（磁盘渲染模式下仅含首帧）",
        "音频输出（已同步至视频时长）",
    )
    FUNCTION = "composite"
    CATEGORY = "昊然"
    OUTPUT_NODE = True

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return True

    def composite(
        self,
        透明背景=False,
        时长匹配="匹配最短",
        音频输入=None,
        裁切宽度=0,
        裁切高度=0,
        裁切原点="中心",
        磁盘模式阈值=500,
        预览宽度=480,
        **kwargs,
    ):
        print(f"{_tag} ===== composite() 被调用 =====")
        layer_keys = {k: type(v).__name__ for k, v in kwargs.items() if k.startswith("layer_")}
        print(f"{_tag} 收到的图层输入: {layer_keys}")
        for k, v in kwargs.items():
            if k.startswith("layer_") and v is not None:
                print(f"{_tag}   {k}: type={type(v).__name__}, "
                      f"is_tensor={isinstance(v, torch.Tensor)}, "
                      f"has_get_frame={hasattr(v, 'get_frame')}, "
                      f"has_frame_count={hasattr(v, 'frame_count')}, "
                      f"repr={repr(v)[:200]}")

        layers = _collect_layers(kwargs)

        if not layers:
            print(f"{_tag} 没有有效图层输入，输出 64×64 空白帧")
            if 透明背景:
                empty_img = torch.zeros(1, 64, 64, 4)
                empty_mask = torch.zeros(1, 64, 64)
            else:
                empty_img = torch.zeros(1, 64, 64, 3)
                empty_mask = torch.ones(1, 64, 64)
            return {"ui": {}, "result": (empty_img, empty_mask, 音频输入)}

        print(f"{_tag} 有效图层数: {len(layers)}, 索引: {[l['index'] for l in layers]}")

        cw, ch, positions = _compute_canvas_and_positions(layers)
        print(f"{_tag} 画布尺寸: {cw}×{ch}")

        total_frames = _compute_total_frames(layers, 时长匹配)
        print(f"{_tag} 总帧数: {total_frames}, 策略: {时长匹配}")

        _assign_frame_indices(layers, total_frames)
        device = _select_device(layers, ch, cw)

        fps = 30
        for layer in layers:
            data = layer["data"]
            if _is_frame_sequence(data) and hasattr(data, "fps"):
                fps = data.fps
                break

        crop_box = _compute_crop_box(cw, ch, 裁切宽度, 裁切高度, 裁切原点)
        if crop_box is not None:
            out_w = crop_box[2] - crop_box[0]
            out_h = crop_box[3] - crop_box[1]
            print(
                f"{_tag} 全局裁切: 画布={cw}×{ch} → 输出={out_w}×{out_h}, "
                f"原点={裁切原点}, 像素区域=({crop_box[0]},{crop_box[1]})-({crop_box[2]},{crop_box[3]})"
            )
            if 裁切宽度 != out_w or 裁切高度 != out_h:
                print(f"{_tag}   ⚠ 裁切尺寸已取偶: {裁切宽度}×{裁切高度} → {out_w}×{out_h}")

        disk_mode = total_frames > 磁盘模式阈值

        if disk_mode:
            print(f"{_tag} ★ 磁盘渲染模式 (总帧数 {total_frames} > 阈值 {磁盘模式阈值})")
            print(
                f"{_tag} ⚠ 磁盘模式：「合成视频」输出 FRAME_SEQUENCE 序列帧对象，"
                "可直连「Haoran视频预览」播放或连接另一个拼合节点"
            )
            return _composite_disk_mode(
                layers, cw, ch, total_frames, 透明背景, device,
                positions, 音频输入, 预览宽度, crop_box,
            )

        t0 = time.perf_counter()
        img_out, alpha_out = _render_batched(
            layers, cw, ch, total_frames, 透明背景, device, positions,
        )
        elapsed = time.perf_counter() - t0
        fps_rate = total_frames / max(elapsed, 1e-6)
        print(f"{_tag} 渲染完成: {total_frames}帧 @ {elapsed:.1f}s ({fps_rate:.0f}fps), 设备: {device}")

        img_out = _apply_crop(img_out, crop_box)
        alpha_out = _apply_crop(alpha_out, crop_box)

        audio_out = _sync_audio(音频输入, total_frames, fps)

        preview_info = _generate_preview_from_tensor(img_out, fps, 预览宽度)
        ui_data: dict = {"videos": [preview_info]} if preview_info else {}

        print(f"{_tag} 合成完成: IMAGE {tuple(img_out.shape)}, MASK {tuple(alpha_out.shape)}")
        return {"ui": ui_data, "result": (img_out, alpha_out, audio_out)}


# ======================================================================
# 图层收集与帧数计算
# ======================================================================

def _collect_layers(kwargs: dict) -> list[dict]:
    layers = []
    for i in range(1, MAX_LAYERS + 1):
        data = kwargs.get(f"layer_{i}")
        if data is None:
            continue
        print(f"{_tag} _collect_layers: layer_{i} 类型={type(data).__name__}")
        if isinstance(data, torch.Tensor):
            print(f"{_tag}   -> Tensor, dim={data.dim()}, shape={data.shape}")
            if data.dim() < 3:
                print(f"{_tag}   -> 跳过: dim < 3")
                continue
        elif _is_frame_sequence(data):
            print(f"{_tag}   -> FrameSequence, frame_count={data.frame_count}")
            if data.frame_count == 0:
                print(f"{_tag}   -> 跳过: frame_count == 0")
                continue
        else:
            print(f"{_tag}   -> 不支持的类型({type(data).__name__})，已跳过")
            continue
        print(f"{_tag}   -> 已接受 layer_{i}")
        layers.append({
            "data": data,
            "h_align": kwargs.get(f"L{i}_水平对齐", "居中"),
            "v_align": kwargs.get(f"L{i}_垂直对齐", "居中"),
            "x_offset": kwargs.get(f"L{i}_X偏移", 0),
            "y_offset": kwargs.get(f"L{i}_Y偏移", 0),
            "index": i,
        })
    return layers


def _compute_canvas_and_positions(
    layers: list[dict],
) -> tuple[int, int, list[tuple[int, int]]]:
    """两遍计算画布：先以最大图层尺寸为对齐参考，再根据实际位置拓展画布使所有图层完整显示。"""
    layer_sizes: list[tuple[int, int]] = []
    ref_w = ref_h = 0
    for l in layers:
        h, w = _layer_hw(l["data"])
        ref_w = max(ref_w, w)
        ref_h = max(ref_h, h)
        layer_sizes.append((h, w))
    ref_w = max(ref_w, 1)
    ref_h = max(ref_h, 1)

    positions: list[tuple[int, int]] = []
    min_x = min_y = 0
    max_x, max_y = ref_w, ref_h
    for l, (lh, lw) in zip(layers, layer_sizes):
        x, y = _compute_position(
            ref_w, ref_h, lw, lh,
            l["h_align"], l["v_align"],
            l["x_offset"], l["y_offset"],
        )
        positions.append((x, y))
        min_x = min(min_x, x)
        min_y = min(min_y, y)
        max_x = max(max_x, x + lw)
        max_y = max(max_y, y + lh)

    cw = max(max_x - min_x, 1)
    ch = max(max_y - min_y, 1)
    adjusted = [(x - min_x, y - min_y) for x, y in positions]
    return cw, ch, adjusted


def _compute_total_frames(layers: list[dict], strategy: str) -> int:
    video_counts = [
        _layer_frame_count(l["data"]) for l in layers
        if _layer_frame_count(l["data"]) > 1
    ]
    if not video_counts:
        return 1
    return min(video_counts) if strategy == "匹配最短" else max(video_counts)


def _assign_frame_indices(layers: list[dict], total_frames: int) -> None:
    for l in layers:
        b = _layer_frame_count(l["data"])
        if b == 1:
            l["_broadcast"] = True
            l["_indices"] = None
        elif b == total_frames:
            l["_broadcast"] = False
            l["_indices"] = None
        else:
            l["_broadcast"] = False
            l["_indices"] = [
                min(int(j * b / total_frames), b - 1) for j in range(total_frames)
            ]


# ======================================================================
# 智能设备选择
# ======================================================================

def _select_device(layers: list[dict], ch: int, cw: int) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")

    gpu_dev = None
    for l in layers:
        if isinstance(l["data"], torch.Tensor) and l["data"].is_cuda:
            gpu_dev = l["data"].device
            break

    if gpu_dev is None:
        gpu_dev = torch.device("cuda", 0)

    bytes_pp = 16
    canvas_bytes = ch * cw * bytes_pp
    max_layer_bytes = max(
        _layer_hw(l["data"])[0] * _layer_hw(l["data"])[1] * bytes_pp
        for l in layers
    )
    needed = canvas_bytes + max_layer_bytes

    try:
        free, _ = torch.cuda.mem_get_info(gpu_dev)
        if free > needed * 2:
            return gpu_dev
        print(f"{_tag} GPU 显存不足 (需要≈{needed * 2 // 1048576}MB, 可用 {free // 1048576}MB), 回退 CPU")
    except Exception:
        pass

    return torch.device("cpu")


# ======================================================================
# 批量渲染引擎
# ======================================================================

def _compute_batch_size(layers: list[dict], ch: int, cw: int, device: torch.device) -> int:
    bytes_pp = 16
    canvas_per_frame = ch * cw * bytes_pp
    layer_per_frame = sum(
        _layer_hw(l["data"])[0] * _layer_hw(l["data"])[1] * bytes_pp
        for l in layers if not l.get("_broadcast")
    )
    per_frame = canvas_per_frame + max(layer_per_frame, 1)

    if device.type == "cpu":
        cpu_batch = 8
        try:
            import psutil
            avail = psutil.virtual_memory().available
            cpu_batch = max(1, int(avail * 0.3 / per_frame))
        except (ImportError, Exception):
            pass
        return max(1, min(cpu_batch, 32))

    try:
        free, _ = torch.cuda.mem_get_info(device)
        max_batch = int(free * 0.5 / per_frame)
        return max(1, min(max_batch, 64))
    except Exception:
        return 16


def _compute_position(
    canvas_w: int, canvas_h: int,
    layer_w: int, layer_h: int,
    h_align: str, v_align: str,
    x_off: int, y_off: int,
) -> tuple[int, int]:
    if h_align == "左对齐":
        x = 0
    elif h_align == "右对齐":
        x = canvas_w - layer_w
    else:
        x = (canvas_w - layer_w) // 2

    if v_align == "上对齐":
        y = 0
    elif v_align == "下对齐":
        y = canvas_h - layer_h
    else:
        y = (canvas_h - layer_h) // 2

    return x + x_off, y + y_off


def _to_rgba_batch(batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    """(B, H, W, C) → (B, H, W, 4) RGBA float32 on device。"""
    if batch.dim() == 3:
        batch = batch.unsqueeze(-1)
    B, H, W, C = batch.shape
    if C >= 4:
        return batch[..., :4]
    if C == 3:
        alpha = torch.ones(B, H, W, 1, dtype=torch.float32, device=device)
        return torch.cat([batch, alpha], dim=-1)
    rgb = batch.expand(-1, -1, -1, 3)
    alpha = torch.ones(B, H, W, 1, dtype=torch.float32, device=device)
    return torch.cat([rgb, alpha], dim=-1)


def _alpha_over_batch(
    canvas: torch.Tensor, src_rgba: torch.Tensor, x: int, y: int,
) -> None:
    """Batch Porter-Duff 'source over' (premultiplied alpha).
    canvas (B,ch,cw,4) 存储 premultiplied RGBA；src_rgba (B,lh,lw,4) 为 straight RGBA。"""
    lh, lw = src_rgba.shape[1:3]
    ch, cw = canvas.shape[1:3]

    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(lw, cw - x), min(lh, ch - y)
    if sx0 >= sx1 or sy0 >= sy1:
        return

    dx0, dy0 = max(0, x), max(0, y)
    dh, dw = sy1 - sy0, sx1 - sx0

    src = src_rgba[:, sy0:sy1, sx0:sx1]
    dst = canvas[:, dy0:dy0 + dh, dx0:dx0 + dw]

    sa = src[..., 3:4]
    inv_sa = 1.0 - sa

    canvas[:, dy0:dy0 + dh, dx0:dx0 + dw, :3] = src[..., :3] * sa + dst[..., :3] * inv_sa
    canvas[:, dy0:dy0 + dh, dx0:dx0 + dw, 3:4] = sa + dst[..., 3:4] * inv_sa


def _load_seq_frames_parallel(seq, src_indices: list[int]) -> np.ndarray:
    """多线程并行从磁盘加载 FrameSequence 帧。"""
    with ThreadPoolExecutor(max_workers=min(8, len(src_indices))) as pool:
        frames = list(pool.map(seq.get_frame, src_indices))
    return np.stack(frames)


def _get_batch_rgba(
    layer: dict, start: int, end: int, device: torch.device,
) -> torch.Tensor:
    """取 [start, end) 帧的 RGBA 批量张量 (B, H, W, 4) on device。"""
    B = end - start
    data = layer["data"]

    if layer["_broadcast"]:
        return layer["_cached_rgba"].unsqueeze(0).expand(B, -1, -1, -1)

    if layer["_indices"] is not None:
        src_indices = [layer["_indices"][fi] for fi in range(start, end)]
    else:
        src_indices = None

    if isinstance(data, torch.Tensor):
        if src_indices is not None:
            batch = data[src_indices].to(device=device, dtype=torch.float32)
        else:
            batch = data[start:end].to(device=device, dtype=torch.float32)
        return _to_rgba_batch(batch, device)

    # FrameSequence → 并行磁盘读取
    if src_indices is None:
        src_indices = list(range(start, end))
    np_batch = _load_seq_frames_parallel(data, src_indices)
    batch = torch.from_numpy(np_batch).to(device=device, dtype=torch.float32)
    return _to_rgba_batch(batch, device)


def _prepare_layers(
    layers: list[dict], device: torch.device, cw: int, ch: int,
    positions: list[tuple[int, int]] | None = None,
) -> None:
    """Pre-cache broadcast layers and assign positions."""
    for layer in layers:
        if layer["_broadcast"]:
            data = layer["data"]
            if isinstance(data, torch.Tensor):
                frame = data[0].to(device=device, dtype=torch.float32)
            else:
                frame = torch.from_numpy(data.get_frame(0)).to(device=device, dtype=torch.float32)
            if frame.dim() == 2:
                frame = frame.unsqueeze(-1)
            h, w, c = frame.shape
            if c >= 4:
                layer["_cached_rgba"] = frame[..., :4]
            elif c == 3:
                alpha = torch.ones(h, w, 1, dtype=torch.float32, device=device)
                layer["_cached_rgba"] = torch.cat([frame, alpha], dim=-1)
            else:
                rgb = frame.expand(-1, -1, 3)
                alpha = torch.ones(h, w, 1, dtype=torch.float32, device=device)
                layer["_cached_rgba"] = torch.cat([rgb, alpha], dim=-1)
            layer["_is_opaque"] = bool(layer["_cached_rgba"][..., 3].min() >= 0.999)
        else:
            layer["_cached_rgba"] = None
            layer["_is_opaque"] = False

    if positions:
        for layer, pos in zip(layers, positions):
            layer["_pos"] = pos
    else:
        for layer in layers:
            h, w = _layer_hw(layer["data"])
            x, y = _compute_position(
                cw, ch, w, h,
                layer["h_align"], layer["v_align"],
                layer["x_offset"], layer["y_offset"],
            )
            layer["_pos"] = (x, y)


def _cleanup_layers(layers: list[dict]) -> None:
    for layer in layers:
        layer.pop("_cached_rgba", None)
        layer.pop("_pos", None)
        layer.pop("_is_opaque", None)


def _render_batched(
    layers: list[dict],
    cw: int, ch: int,
    total_frames: int,
    transparent: bool,
    device: torch.device,
    positions: list[tuple[int, int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """批量 torch 渲染（premultiplied alpha 内部合成）。透明模式输出 RGBA 四通道。"""

    out_ch = 4 if transparent else 3
    img_out = torch.empty(total_frames, ch, cw, out_ch, dtype=torch.float32)
    alpha_out = torch.empty(total_frames, ch, cw, dtype=torch.float32)

    _prepare_layers(layers, device, cw, ch, positions)
    batch_size = _compute_batch_size(layers, ch, cw, device)
    print(f"{_tag} 渲染设备: {device}, 批大小: {batch_size}")

    with torch.no_grad():
        for start in range(0, total_frames, batch_size):
            end = min(start + batch_size, total_frames)
            B = end - start

            canvas = torch.zeros(B, ch, cw, 4, dtype=torch.float32, device=device)
            if not transparent:
                canvas[..., 3] = 1.0

            for li, layer in enumerate(layers):
                if (li == 0 and layer["_broadcast"]
                        and layer.get("_is_opaque") and not transparent):
                    rgba = layer["_cached_rgba"]
                    x, y = layer["_pos"]
                    lh, lw = rgba.shape[:2]
                    dy0, dx0 = max(0, y), max(0, x)
                    dy1 = min(ch, y + lh)
                    dx1 = min(cw, x + lw)
                    sy0, sx0 = dy0 - y, dx0 - x
                    canvas[:, dy0:dy1, dx0:dx1] = rgba[
                        sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0
                    ].unsqueeze(0).expand(B, -1, -1, -1)
                    continue
                rgba_batch = _get_batch_rgba(layer, start, end, device)
                _alpha_over_batch(canvas, rgba_batch, *layer["_pos"])
                if not layer["_broadcast"]:
                    del rgba_batch

            a = canvas[..., 3:4]
            if transparent:
                safe_a = torch.where(a > 1e-6, a, torch.ones_like(a))
                straight_rgb = (canvas[..., :3] / safe_a).clamp(0.0, 1.0)
                img_out[start:end, ..., :3] = straight_rgb.cpu()
                img_out[start:end, ..., 3:4] = a.cpu()
            else:
                img_out[start:end] = canvas[..., :3].clamp(0.0, 1.0).cpu()
            alpha_out[start:end] = canvas[..., 3].cpu()
            del canvas

            if start > 0:
                print(f"{_tag}   渲染进度: {start}/{total_frames}")

    _cleanup_layers(layers)

    if device.type != "cpu":
        torch.cuda.empty_cache()

    return img_out, alpha_out


# ======================================================================
# 音频同步
# ======================================================================

def _sync_audio(audio: dict | None, total_frames: int, fps: float = 30.0) -> dict | None:
    if audio is None:
        return None
    try:
        waveform = audio["waveform"]
        sr = audio["sample_rate"]
    except (KeyError, TypeError):
        print(f"{_tag} Warning: 音频格式异常，原样透传")
        return audio

    target_samples = int(total_frames / fps * sr)
    cur = waveform.shape[-1]

    if cur > target_samples:
        waveform = waveform[..., :target_samples]
        print(f"{_tag} 音频裁剪: {cur} → {target_samples} 采样点")
    elif cur < target_samples:
        pad = torch.zeros(
            *waveform.shape[:-1], target_samples - cur,
            dtype=waveform.dtype, device=waveform.device,
        )
        waveform = torch.cat([waveform, pad], dim=-1)
        print(f"{_tag} 音频填充: {cur} → {target_samples} 采样点")

    return {"waveform": waveform, "sample_rate": sr}


# ======================================================================
# 磁盘渲染模式
# ======================================================================

def _fast_save_frame(np_frame: np.ndarray, path: str, transparent: bool) -> None:
    """高速帧编码写盘（uint8 numpy HWC）：优先 cv2，兜底 PIL。"""
    c = np_frame.shape[2] if np_frame.ndim == 3 else 1
    if transparent:
        if c >= 4:
            rgba = np_frame[..., :4]
        elif c == 3:
            h, w = np_frame.shape[:2]
            rgba = np.concatenate(
                [np_frame, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1,
            )
        else:
            h, w = np_frame.shape[:2]
            rgba = np.concatenate(
                [np.broadcast_to(np_frame[..., :1], (h, w, 3)).copy(),
                 np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1,
            )
        if _cv2_available:
            _cv2.imwrite(
                path, _cv2.cvtColor(rgba, _cv2.COLOR_RGBA2BGRA),
                [_cv2.IMWRITE_PNG_COMPRESSION, 1],
            )
        else:
            Image.fromarray(rgba, "RGBA").save(path, compress_level=1)
    else:
        if c >= 3:
            rgb = np_frame[..., :3]
        else:
            rgb = np.broadcast_to(
                np_frame[..., :1], (*np_frame.shape[:2], 3),
            ).copy()
        if _cv2_available:
            _cv2.imwrite(
                path, _cv2.cvtColor(rgb, _cv2.COLOR_RGB2BGR),
                [_cv2.IMWRITE_JPEG_QUALITY, 98],
            )
        else:
            Image.fromarray(rgb, "RGB").save(path, quality=98, subsampling=0)


def _render_to_disk(
    layers: list[dict],
    cw: int, ch: int,
    total_frames: int,
    transparent: bool,
    device: torch.device,
    positions: list[tuple[int, int]],
    temp_dir: str,
    crop_box: tuple[int, int, int, int] | None = None,
) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """磁盘渲染模式：流水线双缓冲 — GPU 渲染 batch N+1 与线程池写入 batch N 并行。

    Returns:
        (frame_paths, first_frame_img, first_frame_alpha)
    """
    ext = ".png" if transparent else ".jpg"
    frame_paths: list[str] = []

    first_frame_img: torch.Tensor | None = None
    first_frame_alpha: torch.Tensor | None = None

    _prepare_layers(layers, device, cw, ch, positions)
    batch_size = _compute_batch_size(layers, ch, cw, device)
    io_workers = min(8, os.cpu_count() or 4)
    print(
        f"{_tag} 磁盘渲染: 设备={device}, 批大小={batch_size}, IO线程={io_workers}, "
        f"格式={'PNG' if transparent else 'JPEG q98'}, "
        f"编码器={'cv2' if _cv2_available else 'PIL'}"
    )

    io_pool = ThreadPoolExecutor(max_workers=io_workers)
    pending_futures: list = []
    t0 = time.perf_counter()
    next_log_at = 0
    log_interval = max(total_frames // 20, 1)

    with torch.no_grad():
        for start in range(0, total_frames, batch_size):
            end_idx = min(start + batch_size, total_frames)
            B = end_idx - start

            canvas = torch.zeros(B, ch, cw, 4, dtype=torch.float32, device=device)
            if not transparent:
                canvas[..., 3] = 1.0

            for li, layer in enumerate(layers):
                if (li == 0 and layer["_broadcast"]
                        and layer.get("_is_opaque") and not transparent):
                    rgba = layer["_cached_rgba"]
                    x, y = layer["_pos"]
                    lh, lw = rgba.shape[:2]
                    dy0, dx0 = max(0, y), max(0, x)
                    dy1 = min(ch, y + lh)
                    dx1 = min(cw, x + lw)
                    sy0, sx0 = dy0 - y, dx0 - x
                    canvas[:, dy0:dy1, dx0:dx1] = rgba[
                        sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0
                    ].unsqueeze(0).expand(B, -1, -1, -1)
                    continue
                rgba_batch = _get_batch_rgba(layer, start, end_idx, device)
                _alpha_over_batch(canvas, rgba_batch, *layer["_pos"])
                if not layer["_broadcast"]:
                    del rgba_batch

            if transparent:
                a = canvas[..., 3:4]
                safe_a = torch.where(a > 1e-6, a, torch.ones_like(a))
                out_batch = torch.cat(
                    [(canvas[..., :3] / safe_a).clamp(0.0, 1.0), a], dim=-1,
                )
            else:
                out_batch = canvas[..., :3].clamp(0.0, 1.0)

            out_batch = _apply_crop(out_batch, crop_box)

            if first_frame_img is None:
                first_frame_img = out_batch[0:1].cpu()
                alpha_frame = canvas[0, ..., 3].cpu().unsqueeze(0)
                first_frame_alpha = _apply_crop(alpha_frame, crop_box)

            np_batch = (out_batch * 255).byte().cpu().numpy()
            del canvas, out_batch

            for f in pending_futures:
                f.result()
            pending_futures.clear()

            for i in range(B):
                frame_idx = start + i
                path = os.path.join(temp_dir, f"{frame_idx:06d}{ext}")
                frame_paths.append(path)
                pending_futures.append(
                    io_pool.submit(_fast_save_frame, np_batch[i], path, transparent)
                )

            del np_batch

            if end_idx >= next_log_at or end_idx >= total_frames:
                elapsed = time.perf_counter() - t0
                pct = end_idx * 100 // total_frames
                eta = elapsed / max(end_idx, 1) * (total_frames - end_idx)
                print(f"{_tag}   磁盘渲染: {end_idx}/{total_frames} ({pct}%) ETA {eta:.0f}s")
                next_log_at = end_idx + log_interval

            if start > 0 and start % (batch_size * 10) == 0:
                gc.collect()
                if device.type != "cpu":
                    torch.cuda.empty_cache()

    for f in pending_futures:
        f.result()
    io_pool.shutdown(wait=False)

    _cleanup_layers(layers)
    if device.type != "cpu":
        torch.cuda.empty_cache()
    gc.collect()

    if first_frame_img is None:
        out_ch = 4 if transparent else 3
        fh = (crop_box[3] - crop_box[1]) if crop_box else ch
        fw = (crop_box[2] - crop_box[0]) if crop_box else cw
        first_frame_img = torch.zeros(1, fh, fw, out_ch)
        first_frame_alpha = torch.zeros(1, fh, fw)

    return frame_paths, first_frame_img, first_frame_alpha


def _get_ffmpeg() -> str:
    try:
        ff = shutil.which("ffmpeg")
        if ff:
            return ff
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, Exception):
        return "ffmpeg"


def _generate_compositor_preview(
    frame_paths: list[str],
    fps: int,
    preview_width: int,
) -> dict | None:
    """从磁盘帧文件生成低分辨率压缩预览视频。"""
    if not _folder_paths or not frame_paths:
        return None

    temp_dir = _folder_paths.get_temp_directory()
    tag = int(time.time() * 1000) % 10_000_000
    ffmpeg = _get_ffmpeg()

    list_path = os.path.join(temp_dir, f"comp_preview_{tag}.txt")
    is_transparent = bool(frame_paths and frame_paths[0].lower().endswith(".png"))

    try:
        with open(list_path, "w", encoding="utf-8") as f:
            for fp in frame_paths:
                safe = fp.replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{safe}'\n")
                f.write(f"duration {1.0 / fps:.6f}\n")

        if is_transparent:
            codec_list = [
                ("libvpx-vp9", ".webm", "video/webm", "yuva420p"),
            ]
        else:
            codec_list = [
                ("libx264", ".mp4", "video/mp4", "yuv420p"),
                ("libvpx-vp9", ".webm", "video/webm", "yuv420p"),
            ]

        for codec, ext, fmt, pix_fmt in codec_list:
            filename = f"comp_preview_{tag}{ext}"
            output = os.path.join(temp_dir, filename)
            cmd = [
                ffmpeg, "-y",
                "-f", "concat", "-safe", "0", "-i", list_path,
                "-vf", f"scale={preview_width}:-2",
                "-c:v", codec, "-crf", "30", "-b:v", "0",
                "-pix_fmt", pix_fmt,
                "-an", output,
            ]
            if pix_fmt == "yuva420p":
                cmd.insert(-2, "-auto-alt-ref")
                cmd.insert(-2, "0")
            timeout = max(int(len(frame_paths) / fps * 3), 120)
            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=timeout,
                )
                if result.returncode == 0 and os.path.isfile(output):
                    print(f"{_tag} 压缩预览: {filename} ({codec}, {preview_width}p)")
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

    return None


def _generate_preview_from_tensor(
    images: torch.Tensor,
    fps: int,
    preview_width: int,
) -> dict | None:
    """从 IMAGE 张量生成低分辨率压缩预览视频（与磁盘模式的预览格式一致）。"""
    if not _folder_paths:
        return None
    B, H, W = images.shape[:3]
    if B == 0:
        return None

    has_alpha = images.shape[-1] >= 4

    temp_dir = _folder_paths.get_temp_directory()
    tag = int(time.time() * 1000) % 10_000_000
    ffmpeg = _get_ffmpeg()

    if has_alpha:
        codec_list = [
            ("libvpx-vp9", ".webm", "video/webm", "rgba", "yuva420p"),
        ]
    else:
        codec_list = [
            ("libx264", ".mp4", "video/mp4", "rgb24", "yuv420p"),
            ("libvpx-vp9", ".webm", "video/webm", "rgb24", "yuv420p"),
        ]

    for codec, ext, fmt, pix_in, pix_out in codec_list:
        filename = f"comp_preview_{tag}{ext}"
        output = os.path.join(temp_dir, filename)
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", pix_in,
            "-s", f"{W}x{H}", "-r", str(fps),
            "-i", "pipe:0",
            "-vf", f"scale={preview_width}:-2",
            "-c:v", codec, "-crf", "30", "-b:v", "0",
            "-pix_fmt", pix_out,
            "-an", output,
        ]
        if pix_out == "yuva420p":
            cmd.insert(-2, "-auto-alt-ref")
            cmd.insert(-2, "0")

        channels = 4 if pix_in == "rgba" else 3
        stderr_buf: list[bytes] = []

        def _drain(pipe):
            try:
                stderr_buf.append(pipe.read())
            except Exception:
                pass

        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            drain = threading.Thread(
                target=_drain, args=(proc.stderr,), daemon=True,
            )
            drain.start()

            for i in range(B):
                frame = images[i].detach().cpu().clamp(0, 1)
                proc.stdin.write(
                    (frame[..., :channels] * 255).byte().numpy().tobytes()
                )
            proc.stdin.close()

            timeout = max(int(B / max(fps, 1) * 3), 120)
            proc.wait(timeout=timeout)
            drain.join(timeout=5)

            if proc.returncode == 0 and os.path.isfile(output):
                alpha_tag = " 透明" if has_alpha else ""
                print(
                    f"{_tag} 压缩预览{alpha_tag}: {filename} ({codec}, {preview_width}p)"
                )
                return {
                    "filename": filename,
                    "subfolder": "",
                    "type": "temp",
                    "format": fmt,
                }
        except subprocess.TimeoutExpired:
            proc.kill()
            print(f"{_tag} 预览编码超时 ({codec})")
        except Exception as e:
            print(f"{_tag} 预览编码失败 ({codec}): {e}")

    return None


_VF_EVEN = "crop=trunc(iw/2)*2:trunc(ih/2)*2"


def _render_to_video_pipe(
    layers: list[dict],
    cw: int, ch: int,
    total_frames: int,
    transparent: bool,
    device: torch.device,
    positions: list[tuple[int, int]],
    output_video: str,
    fps: int,
    crop_box: tuple[int, int, int, int] | None = None,
) -> tuple[str | None, torch.Tensor | None, torch.Tensor | None]:
    """FFmpeg 管道渲染：render → raw RGB/RGBA pipe → ffmpeg 一次编码为视频文件。

    比逐帧文件写入快 5-10x：消除了逐帧 JPEG/PNG 编码 + 文件系统开销。
    管道双缓冲：渲染 batch N+1 与 ffmpeg 吞入 batch N 并行。

    Returns:
        (video_path | None, first_frame_img, first_frame_alpha)
        video_path 为 None 表示 ffmpeg 编码失败，调用方应 fallback。
    """
    out_w = (crop_box[2] - crop_box[0]) if crop_box else cw
    out_h = (crop_box[3] - crop_box[1]) if crop_box else ch
    ffmpeg = _get_ffmpeg()

    if transparent:
        pix_fmt_in = "rgba"
        channels = 4
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", pix_fmt_in,
            "-s", f"{out_w}x{out_h}", "-r", str(fps),
            "-i", "pipe:0",
            "-vf", _VF_EVEN,
            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
            "-crf", "20", "-b:v", "0", "-auto-alt-ref", "0",
            "-row-mt", "1", "-threads", str(min(os.cpu_count() or 4, 8)),
            "-an", output_video,
        ]
    else:
        pix_fmt_in = "rgb24"
        channels = 3
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", pix_fmt_in,
            "-s", f"{out_w}x{out_h}", "-r", str(fps),
            "-i", "pipe:0",
            "-vf", _VF_EVEN,
            "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-an", output_video,
        ]

    first_frame_img: torch.Tensor | None = None
    first_frame_alpha: torch.Tensor | None = None

    _prepare_layers(layers, device, cw, ch, positions)
    batch_size = _compute_batch_size(layers, ch, cw, device)

    write_q: queue.Queue[bytes | None] = queue.Queue(maxsize=2)
    stderr_buf: list[bytes] = []

    def _drain_stderr(pipe):
        try:
            stderr_buf.append(pipe.read())
        except Exception:
            pass

    def _writer(proc):
        while True:
            data = write_q.get()
            if data is None:
                break
            try:
                proc.stdin.write(data)
            except (BrokenPipeError, OSError):
                break

    print(
        f"{_tag} 管道渲染: 设备={device}, 批大小={batch_size}, "
        f"编码={'VP9 Alpha' if transparent else 'H.264 veryfast'}, "
        f"输出={out_w}x{out_h}"
    )

    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        print(f"{_tag} FFmpeg 未找到，管道渲染不可用")
        _cleanup_layers(layers)
        return None, None, None

    drain_t = threading.Thread(target=_drain_stderr, args=(proc.stderr,), daemon=True)
    drain_t.start()
    writer_t = threading.Thread(target=_writer, args=(proc,), daemon=True)
    writer_t.start()

    t0 = time.perf_counter()
    next_log_at = 0
    log_interval = max(total_frames // 20, 1)

    with torch.no_grad():
        for start in range(0, total_frames, batch_size):
            end_idx = min(start + batch_size, total_frames)
            B = end_idx - start

            canvas = torch.zeros(B, ch, cw, 4, dtype=torch.float32, device=device)
            if not transparent:
                canvas[..., 3] = 1.0

            for li, layer in enumerate(layers):
                if (li == 0 and layer["_broadcast"]
                        and layer.get("_is_opaque") and not transparent):
                    rgba = layer["_cached_rgba"]
                    x, y = layer["_pos"]
                    lh, lw = rgba.shape[:2]
                    dy0, dx0 = max(0, y), max(0, x)
                    dy1 = min(ch, y + lh)
                    dx1 = min(cw, x + lw)
                    sy0, sx0 = dy0 - y, dx0 - x
                    canvas[:, dy0:dy1, dx0:dx1] = rgba[
                        sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0
                    ].unsqueeze(0).expand(B, -1, -1, -1)
                    continue
                rgba_batch = _get_batch_rgba(layer, start, end_idx, device)
                _alpha_over_batch(canvas, rgba_batch, *layer["_pos"])
                if not layer["_broadcast"]:
                    del rgba_batch

            if transparent:
                a = canvas[..., 3:4]
                safe_a = torch.where(a > 1e-6, a, torch.ones_like(a))
                out_batch = torch.cat(
                    [(canvas[..., :3] / safe_a).clamp(0.0, 1.0), a], dim=-1,
                )
            else:
                out_batch = canvas[..., :3].clamp(0.0, 1.0)

            out_batch = _apply_crop(out_batch, crop_box)

            if first_frame_img is None:
                first_frame_img = out_batch[0:1].cpu()
                alpha_frame = canvas[0, ..., 3].cpu().unsqueeze(0)
                first_frame_alpha = _apply_crop(alpha_frame, crop_box)

            np_bytes = (out_batch * 255).byte().cpu().numpy().tobytes()
            write_q.put(np_bytes)
            del canvas, out_batch

            if end_idx >= next_log_at or end_idx >= total_frames:
                elapsed = time.perf_counter() - t0
                pct = end_idx * 100 // total_frames
                eta = elapsed / max(end_idx, 1) * (total_frames - end_idx)
                print(f"{_tag}   管道渲染: {end_idx}/{total_frames} ({pct}%) ETA {eta:.0f}s")
                next_log_at = end_idx + log_interval

    write_q.put(None)
    writer_t.join(timeout=60)

    try:
        proc.stdin.close()
    except Exception:
        pass

    timeout = max(int(total_frames / max(fps, 1) * 3), 120)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        print(f"{_tag} FFmpeg 管道编码超时 ({timeout}s)")
    drain_t.join(timeout=5)

    _cleanup_layers(layers)
    if device.type != "cpu":
        torch.cuda.empty_cache()
    gc.collect()

    if proc.returncode != 0:
        stderr_text = b"".join(stderr_buf).decode(errors="replace")
        print(f"{_tag} FFmpeg 管道编码失败 (rc={proc.returncode}): {stderr_text[-500:]}")
        return None, first_frame_img, first_frame_alpha

    elapsed = time.perf_counter() - t0
    fps_rate = total_frames / max(elapsed, 1e-6)
    sz_mb = os.path.getsize(output_video) / (1024 * 1024) if os.path.isfile(output_video) else 0
    print(
        f"{_tag} 管道渲染完成: {total_frames}帧 @ {elapsed:.1f}s "
        f"({fps_rate:.0f}fps), {sz_mb:.1f}MB"
    )

    if first_frame_img is None:
        out_ch = 4 if transparent else 3
        first_frame_img = torch.zeros(1, out_h, out_w, out_ch)
        first_frame_alpha = torch.zeros(1, out_h, out_w)

    return output_video, first_frame_img, first_frame_alpha


def _generate_preview_from_video(
    video_path: str,
    preview_width: int,
    fps: int,
) -> dict | None:
    """从已编码视频快速生成缩放预览（video→video 转码，比逐帧读取快 10x+）。"""
    if not _folder_paths or not os.path.isfile(video_path):
        return None

    temp_dir = _folder_paths.get_temp_directory()
    tag = int(time.time() * 1000) % 10_000_000
    ffmpeg = _get_ffmpeg()

    is_webm = video_path.lower().endswith(".webm")
    if is_webm:
        filename = f"comp_preview_{tag}.webm"
        output = os.path.join(temp_dir, filename)
        cmd = [
            ffmpeg, "-y",
            "-i", video_path,
            "-vf", f"scale={preview_width}:-2",
            "-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0",
            "-pix_fmt", "yuva420p", "-auto-alt-ref", "0",
            "-an", output,
        ]
        codec_label = "VP9 Alpha"
        fmt = "video/webm"
    else:
        filename = f"comp_preview_{tag}.mp4"
        output = os.path.join(temp_dir, filename)
        cmd = [
            ffmpeg, "-y",
            "-i", video_path,
            "-vf", f"scale={preview_width}:-2",
            "-c:v", "libx264", "-crf", "28", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-an", output,
        ]
        codec_label = "H.264 ultrafast"
        fmt = "video/mp4"

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and os.path.isfile(output):
            print(f"{_tag} 压缩预览: {filename} ({codec_label}, {preview_width}p)")
            return {
                "filename": filename,
                "subfolder": "",
                "type": "temp",
                "format": fmt,
            }
        print(f"{_tag} 预览转码失败: {result.stderr[-300:]}")
    except subprocess.TimeoutExpired:
        print(f"{_tag} 预览转码超时")
    except Exception as e:
        print(f"{_tag} 预览转码异常: {e}")

    return None


def _preconvert_tensors_to_disk(
    layers: list[dict], temp_dir: str, transparent: bool,
) -> None:
    """将大 IMAGE tensor 图层预转为磁盘 FrameSequence，消除 swap 抖动。

    大 tensor 在 RAM 不足时会被 OS 部分换页到磁盘。渲染循环中对 tensor 的随机索引
    会反复触发 page fault 导致严重卡顿。预转为磁盘文件后，渲染阶段改为可预测的顺序
    I/O，原始 tensor 不再被访问，OS 可将其安全换出。
    """
    ext = ".png" if transparent else ".jpg"
    convert_batch = 64
    io_workers = min(8, os.cpu_count() or 4)

    for layer in layers:
        data = layer["data"]
        if not isinstance(data, torch.Tensor):
            continue
        n_frames = data.shape[0]
        if n_frames <= _TENSOR_PRECONVERT_THRESHOLD:
            continue

        h, w = int(data.shape[1]), int(data.shape[2])
        c = int(data.shape[3]) if data.dim() >= 4 else 1
        mem_mb = n_frames * h * w * c * 4 / (1024 * 1024)
        print(
            f"{_tag} ⚠ layer_{layer['index']}: {n_frames}帧 IMAGE tensor "
            f"({w}×{h}, ≈{mem_mb:.0f}MB) → 预转磁盘 FrameSequence"
        )

        if n_frames > 1000:
            print(
                f"{_tag} ★ 强烈建议：{n_frames}帧以上的长视频请使用"
                "「Haoran加载序列帧」节点输入 FRAME_SEQUENCE，"
                "可从源头避免巨量 RAM 占用"
            )

        sub_dir = os.path.join(temp_dir, f"preconv_L{layer['index']}")
        os.makedirs(sub_dir, exist_ok=True)
        paths: list[str] = []

        t0 = time.perf_counter()
        next_log_at = 0
        log_interval = max(n_frames // 20, 1)

        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            for bs in range(0, n_frames, convert_batch):
                be = min(bs + convert_batch, n_frames)
                np_chunk = (
                    data[bs:be].float().clamp(0, 1) * 255
                ).byte().cpu().numpy()

                futures = []
                for i in range(be - bs):
                    fp = os.path.join(sub_dir, f"{bs + i:06d}{ext}")
                    paths.append(fp)
                    futures.append(
                        pool.submit(_fast_save_frame, np_chunk[i], fp, transparent)
                    )

                for f in futures:
                    f.result()
                del np_chunk

                if be >= next_log_at:
                    pct = be * 100 // n_frames
                    elapsed = time.perf_counter() - t0
                    eta = elapsed / max(be, 1) * (n_frames - be)
                    print(
                        f"{_tag}   预转进度: {be}/{n_frames} ({pct}%) ETA {eta:.0f}s"
                    )
                    next_log_at = be + log_interval

        elapsed = time.perf_counter() - t0
        fps_rate = n_frames / max(elapsed, 1e-6)
        print(
            f"{_tag}   预转完成: {n_frames}帧 → 磁盘 "
            f"({elapsed:.1f}s, {fps_rate:.0f}fps)"
        )

        layer["data"] = FrameSequence(sub_dir, paths, 30, w, h)

    gc.collect()


def _composite_disk_mode(
    layers: list[dict],
    cw: int, ch: int,
    total_frames: int,
    transparent: bool,
    device: torch.device,
    positions: list[tuple[int, int]],
    audio_input: dict | None,
    preview_width: int,
    crop_box: tuple[int, int, int, int] | None = None,
) -> dict:
    """磁盘渲染模式：FFmpeg 管道直出视频 + VideoFrameSequence。

    优化链路（对比旧版）：
      旧: tensor→PNG编码→写盘→PIL读→合成→JPEG编码→写盘→ffmpeg读→预览
      新: tensor直接索引→合成→raw RGB pipe→ffmpeg一次编码→视频文件→缩放预览
    消除了全部中间编解码，速度提升 10-30x。
    """
    temp_dir = tempfile.mkdtemp(prefix=_DISK_TEMP_PREFIX)
    print(f"{_tag} 渲染临时目录: {temp_dir}")

    fps = 30
    for layer in layers:
        data = layer["data"]
        if _is_frame_sequence(data) and hasattr(data, "fps"):
            fps = data.fps
            break

    out_w = (crop_box[2] - crop_box[0]) if crop_box else cw
    out_h = (crop_box[3] - crop_box[1]) if crop_box else ch

    t0 = time.perf_counter()

    if transparent:
        # VP9 Alpha (.webm) 无法通过 cv2.VideoCapture 读回 alpha 通道，
        # 透明模式必须走 PNG 帧文件以保留完整 RGBA
        result_path = None
        first_frame_img = None
        first_frame_alpha = None
    else:
        ext = ".mp4"
        video_path = os.path.join(temp_dir, f"composite{ext}")
        result_path, first_frame_img, first_frame_alpha = _render_to_video_pipe(
            layers, cw, ch, total_frames, transparent, device, positions,
            video_path, fps, crop_box,
        )

    if result_path is not None:
        elapsed = time.perf_counter() - t0
        fps_rate = total_frames / max(elapsed, 1e-6)
        print(
            f"{_tag} 管道渲染完成: {total_frames}帧 @ {elapsed:.1f}s "
            f"({fps_rate:.0f}fps)"
        )

        frame_seq = VideoFrameSequence(
            video_path, fps, out_w, out_h, total_frames, temp_dir,
        )
        print(f"{_tag} VideoFrameSequence 已构建: {frame_seq}")

        preview_info = _generate_preview_from_video(video_path, preview_width, fps)
    else:
        if transparent:
            print(f"{_tag} 透明模式: 使用 PNG 帧文件保留 alpha 通道")
        else:
            print(f"{_tag} ⚠ FFmpeg 管道失败，回退到帧文件模式")
        frame_paths, first_frame_img, first_frame_alpha = _render_to_disk(
            layers, cw, ch, total_frames, transparent, device, positions,
            temp_dir, crop_box,
        )
        elapsed = time.perf_counter() - t0
        fps_rate = total_frames / max(elapsed, 1e-6)
        print(
            f"{_tag} 帧文件渲染完成: {total_frames}帧 @ {elapsed:.1f}s "
            f"({fps_rate:.0f}fps), {len(frame_paths)} 文件"
        )

        frame_seq = FrameSequence(temp_dir, frame_paths, fps, out_w, out_h)
        preview_info = _generate_compositor_preview(frame_paths, fps, preview_width)

    ui_data: dict = {"videos": [preview_info]} if preview_info else {}
    audio_out = _sync_audio(audio_input, total_frames, float(fps))

    if first_frame_img is None:
        out_ch = 4 if transparent else 3
        first_frame_img = torch.zeros(1, out_h, out_w, out_ch)
    if first_frame_alpha is None:
        first_frame_alpha = torch.zeros(1, out_h, out_w)

    seq_type = "VideoFrameSequence" if isinstance(frame_seq, VideoFrameSequence) else "FrameSequence"
    print(
        f"{_tag} 磁盘模式完成: {seq_type} {frame_seq.frame_count}帧, "
        f"MASK(首帧) {tuple(first_frame_alpha.shape)}"
    )
    return {
        "ui": ui_data,
        "result": (
            frame_seq,
            first_frame_alpha,
            audio_out,
        ),
    }
