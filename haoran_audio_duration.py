"""节点：Haoran音频时长 — 非破坏性读取音频元数据，输出精确时长。"""
from __future__ import annotations

import math


class HaoranAudioDuration:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "音频": ("AUDIO",),
            },
            "optional": {
                "舍入模式": (["四舍五入", "向下取整", "向上取整"], {"default": "四舍五入"}),
            },
        }

    RETURN_TYPES = ("FLOAT", "INT", "STRING")
    RETURN_NAMES = ("秒", "毫秒", "摘要")
    FUNCTION = "measure"
    CATEGORY = "昊然"

    def measure(self, 音频: dict, 舍入模式: str = "四舍五入"):
        waveform = 音频.get("waveform")
        sr = 音频.get("sample_rate")

        if waveform is None or sr is None or sr <= 0:
            print("[Haoran音频时长] Warning: 无效音频输入，输出 0")
            return (0.0, 0, "无效音频")

        if waveform.dim() == 3:
            channels = waveform.shape[1]
            total_samples = waveform.shape[2]
        elif waveform.dim() == 2:
            channels = waveform.shape[0]
            total_samples = waveform.shape[1]
        else:
            print(f"[Haoran音频时长] Warning: 异常 waveform 维度 {waveform.dim()}，输出 0")
            return (0.0, 0, "异常维度")

        seconds = total_samples / sr
        seconds = round(seconds, 3)

        ms_raw = seconds * 1000
        if 舍入模式 == "向下取整":
            ms = int(math.floor(ms_raw))
        elif 舍入模式 == "向上取整":
            ms = int(math.ceil(ms_raw))
        else:
            ms = int(round(ms_raw))

        mins = int(seconds // 60)
        secs = seconds - mins * 60
        sr_k = sr / 1000

        summary = f"{sr_k:.1f}kHz | {channels}声道 | {mins}分{secs:.1f}秒 ({seconds:.3f}s)"

        print(f"[Haoran音频时长] {summary}")
        return (seconds, ms, summary)
