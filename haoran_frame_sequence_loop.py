"""节点：Haoran序列帧循环 — 将序列帧循环复制到目标时长，最后一个循环自动变速匹配。"""
from __future__ import annotations

import math

from .frame_sequence import FrameSequence

_tag = "[Haoran序列帧循环]"
_SPEED_MIN = 0.5
_SPEED_MAX = 2.0


class HaoranFrameSequenceLoop:

    DESCRIPTION = (
        "将输入序列帧循环复制以匹配目标时长，最后一个循环周期自动变速（加速/减速），"
        "实现视频元素的精确循环播放。适用于需要将短动画素材循环填充到指定时长的场景。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "序列帧": ("FRAME_SEQUENCE", {
                    "tooltip": "来自 Haoran加载序列帧 的序列帧输出",
                }),
                "目标时长": ("FLOAT", {
                    "default": 10.0,
                    "min": 0.1,
                    "max": 3600.0,
                    "step": 0.1,
                    "tooltip": "目标总时长（秒），序列帧将循环复制并自动变速以精确匹配此时长",
                }),
            },
        }

    RETURN_TYPES = ("FRAME_SEQUENCE",)
    RETURN_NAMES = ("序列帧",)
    FUNCTION = "loop_sequence"
    CATEGORY = "昊然"

    def loop_sequence(self, 序列帧, 目标时长: float):
        # ── Schema 校验 ──
        if not (
            hasattr(序列帧, "get_frame") and callable(序列帧.get_frame)
            and hasattr(序列帧, "frame_count") and isinstance(序列帧.frame_count, int)
            and hasattr(序列帧, "get_size") and callable(序列帧.get_size)
        ):
            print(f"{_tag} 输入的序列帧格式不符，期望 FrameSequence 对象")
            return (序列帧,)

        seq = 序列帧
        src_count = seq.frame_count
        src_fps = seq.fps
        src_duration = seq.duration

        if src_count == 0:
            print(f"{_tag} Warning: 输入序列帧为空（0 帧），原样返回")
            return (seq,)

        target = max(0.1, float(目标时长))

        print(f"{_tag} 源序列: {src_count}帧, {src_fps}fps, {src_duration:.2f}s")
        print(f"{_tag} 目标时长: {target:.2f}s")

        # ── 计算循环结构 ──
        n_loops = max(1, math.ceil(target / src_duration))
        normal_loops = n_loops - 1
        last_target = target - normal_loops * src_duration

        if last_target <= 0.001:
            normal_loops = max(0, normal_loops - 1)
            last_target = target - normal_loops * src_duration

        speed = src_duration / last_target

        # 若速度超过上限，从完整循环中借出以增大最后循环时长
        while speed > _SPEED_MAX and normal_loops > 0:
            normal_loops -= 1
            last_target = target - normal_loops * src_duration
            speed = src_duration / last_target

        # 钳制到安全范围
        clamped = False
        if speed < _SPEED_MIN:
            print(
                f"{_tag} Warning: 最后循环速率 {speed:.2f}x "
                f"低于下限 {_SPEED_MIN}x，已钳制"
            )
            speed = _SPEED_MIN
            last_target = src_duration / _SPEED_MIN
            clamped = True
        elif speed > _SPEED_MAX:
            print(
                f"{_tag} Warning: 最后循环速率 {speed:.2f}x "
                f"超过上限 {_SPEED_MAX}x，已钳制"
            )
            speed = _SPEED_MAX
            last_target = src_duration / _SPEED_MAX
            clamped = True

        # ── 构建帧路径列表 ──
        src_files = seq.frame_files
        result_files: list[str] = []

        for _ in range(normal_loops):
            result_files.extend(src_files)

        last_loop_frames = max(1, round(last_target * src_fps))
        for j in range(last_loop_frames):
            src_idx = min(int(j * src_count / last_loop_frames), src_count - 1)
            result_files.append(src_files[src_idx])

        total_frames = len(result_files)
        actual_duration = total_frames / src_fps

        speed_str = "1.0x" if abs(speed - 1.0) < 0.01 else f"{speed:.2f}x"
        print(
            f"{_tag} 循环结构: {normal_loops} 个完整循环 + "
            f"1 个变速循环({speed_str}, {last_loop_frames}帧)"
        )
        if clamped:
            print(
                f"{_tag} 注意: 因速率钳制，实际时长 {actual_duration:.2f}s "
                f"可能与目标 {target:.2f}s 存在偏差"
            )
        print(f"{_tag} 总帧数: {total_frames}, 实际时长: {actual_duration:.2f}s")

        # ── 构建输出 FrameSequence ──
        result_seq = FrameSequence(
            folder_path=seq.folder_path,
            frame_files=result_files,
            fps=src_fps,
            width=seq.width,
            height=seq.height,
        )

        print(f"{_tag} 完成: {result_seq}")
        return (result_seq,)
