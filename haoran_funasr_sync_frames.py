"""节点：Haoran FunASR帧同步 — 将ASR时间戳转换为视频帧索引/字幕。纯数学计算，不涉及AI推理。"""
from __future__ import annotations

import json
import math

_tag = "[Haoran FunASR帧同步]"

_OUTPUT_FORMATS = ["frame_list", "frame_ranges", "prompt_travel", "boolean_mask"]


class HaoranFunasrSyncFrames:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "时间戳": ("ASR_TIMESTAMPS", {
                    "tooltip": "来自FunASR识别的结构化时间戳",
                }),
                "目标帧率": ("INT", {
                    "default": 24, "min": 1, "max": 120,
                    "tooltip": "目标视频帧率",
                }),
                "帧偏移": ("INT", {
                    "default": 0, "min": 0, "max": 999999,
                    "tooltip": "帧偏移量。局部音频识别后，对齐回原视频主时间轴",
                }),
                "延展帧数": ("INT", {
                    "default": 2, "min": 0, "max": 10,
                    "tooltip": "说话停止后延伸帧数，使唇形动画更自然",
                }),
                "输出格式": (_OUTPUT_FORMATS, {
                    "default": "frame_list",
                    "tooltip": "frame_list:[12,13]; frame_ranges:12-15,28-30; prompt_travel:AnimateDiff格式; boolean_mask:逐帧01掩码",
                }),
                "合并间隔": ("INT", {
                    "default": 200, "min": 0, "max": 2000, "step": 50,
                    "tooltip": "两段语音间隔小于此毫秒数时合并为一段，避免帧索引碎片化",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("帧索引", "帧列表JSON", "SRT字幕", "语音占比")
    FUNCTION = "sync"
    CATEGORY = "昊然"

    def sync(self, 时间戳, 目标帧率, 帧偏移, 延展帧数, 输出格式, 合并间隔):
        segments = 时间戳["segments"]
        has_words = 时间戳["has_word_timestamps"]
        total_ms = 时间戳["total_duration_ms"]

        if not segments:
            print(f"{_tag} 无语音段，输出空结果")
            return ("", "[]", "", 0.0)

        intervals_ms = self._collect_intervals(segments, has_words)
        intervals_ms = self._merge_intervals(intervals_ms, 合并间隔)

        frame_intervals = []
        for start_ms, end_ms in intervals_ms:
            start_f = math.floor(start_ms * 目标帧率 / 1000)
            end_f = math.floor(end_ms * 目标帧率 / 1000)
            end_f = max(end_f, start_f)
            end_f += 延展帧数
            start_f += 帧偏移
            end_f += 帧偏移
            frame_intervals.append((start_f, end_f))

        frame_intervals = self._merge_frame_intervals(frame_intervals)

        frame_set: set[int] = set()
        for s, e in frame_intervals:
            frame_set.update(range(s, e + 1))
        frame_list = sorted(frame_set)

        total_frames = max(1, math.ceil(total_ms * 目标帧率 / 1000))
        speech_ratio = min(len(frame_list) / total_frames, 1.0) if total_frames > 0 else 0.0

        frame_indexes = self._format_output(
            frame_intervals, frame_list, total_frames, 输出格式,
        )

        srt_content = self._generate_srt(segments)
        frame_list_json = json.dumps(frame_list)

        srt_entries = srt_content.count("\n-->") if srt_content else 0
        print(f"{_tag} {len(frame_list)} frames | {speech_ratio * 100:.1f}% speech | "
              f"{srt_entries} SRT entries | 格式={输出格式}")

        return (frame_indexes, frame_list_json, srt_content, speech_ratio)

    # ------------------------------------------------------------------

    @staticmethod
    def _collect_intervals(segments: list, has_words: bool) -> list:
        """从时间戳中提取语音区间(ms)，有字级时间戳用字级，否则用段级。"""
        intervals: list[tuple[float, float]] = []

        if has_words:
            for seg in segments:
                for w in seg.get("words", []):
                    s, e = w["start_ms"], w["end_ms"]
                    if s < e:
                        intervals.append((s, e))

        if not intervals:
            for seg in segments:
                s, e = seg["start_ms"], seg["end_ms"]
                if s < e:
                    intervals.append((s, e))

        intervals.sort(key=lambda x: x[0])
        return intervals

    @staticmethod
    def _merge_intervals(intervals: list, gap_ms: int) -> list:
        """合并间距小于 gap_ms 的相邻区间。"""
        if not intervals:
            return []
        merged = [intervals[0]]
        for s, e in intervals[1:]:
            prev_s, prev_e = merged[-1]
            if s - prev_e <= gap_ms:
                merged[-1] = (prev_s, max(prev_e, e))
            else:
                merged.append((s, e))
        return merged

    @staticmethod
    def _merge_frame_intervals(intervals: list) -> list:
        """合并重叠或相邻的帧区间。"""
        if not intervals:
            return []
        intervals = sorted(intervals)
        merged = [intervals[0]]
        for s, e in intervals[1:]:
            _, prev_e = merged[-1]
            if s <= prev_e + 1:
                merged[-1] = (merged[-1][0], max(prev_e, e))
            else:
                merged.append((s, e))
        return merged

    @staticmethod
    def _format_output(intervals: list, frame_list: list,
                       total_frames: int, fmt: str) -> str:
        if fmt == "frame_list":
            return str(frame_list)

        if fmt == "frame_ranges":
            ranges = [f"{s}-{e}" if s != e else str(s) for s, e in intervals]
            return ", ".join(ranges)

        if fmt == "prompt_travel":
            parts: list[str] = []
            prev_end = -1
            for s, e in intervals:
                if prev_end >= 0 and prev_end + 1 < s:
                    parts.append(f"{prev_end + 1}:(silent)")
                parts.append(f"{s}:(speaking)")
                prev_end = e
            if intervals and prev_end < total_frames - 1:
                parts.append(f"{prev_end + 1}:(silent)")
            return ", ".join(parts)

        if fmt == "boolean_mask":
            mask = [0] * total_frames
            for f in frame_list:
                if 0 <= f < total_frames:
                    mask[f] = 1
            return str(mask)

        return str(frame_list)

    @staticmethod
    def _generate_srt(segments: list) -> str:
        """从 segments 生成标准 SRT 字幕文本。"""
        if not segments:
            return ""
        lines: list[str] = []
        idx = 1
        for seg in segments:
            text = seg["text"].strip()
            if not text:
                continue
            start_str = _ms_to_srt_time(seg["start_ms"])
            end_str = _ms_to_srt_time(seg["end_ms"])
            lines.append(str(idx))
            lines.append(f"{start_str} --> {end_str}")
            lines.append(text)
            lines.append("")
            idx += 1
        return "\n".join(lines)


def _ms_to_srt_time(ms: float) -> str:
    """毫秒 → SRT时间格式 HH:MM:SS,mmm。"""
    ms = max(0, int(ms))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    millis = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"
