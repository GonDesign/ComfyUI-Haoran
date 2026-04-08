"""节点：Haoran音频分割 — 将长音频按固定时长自动分割，配合 OUTPUT_IS_LIST 驱动下游逐段执行。"""
from __future__ import annotations

import torch


class HaoranAudioSplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "音频": ("AUDIO",),
                "分段时长": ("INT", {"default": 3, "min": 1, "max": 600, "step": 1}),
                "时间单位": (["分钟", "秒"], {"default": "分钟"}),
            },
        }

    RETURN_TYPES = ("AUDIO", "FLOAT")
    RETURN_NAMES = ("音频段", "段时长")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "split"
    CATEGORY = "昊然"

    def split(self, 音频: dict, 分段时长: int, 时间单位: str):
        waveform = 音频["waveform"]
        sr: int = 音频["sample_rate"]

        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)

        duration_sec = 分段时长 * 60 if 时间单位 == "分钟" else 分段时长
        total_samples = waveform.shape[-1]
        chunk_samples = duration_sec * sr
        total_dur = total_samples / sr

        print(f"[Haoran音频分割] 音频总时长 {total_dur:.1f}s, "
              f"分段 {分段时长}{时间单位} ({duration_sec}s), 采样率 {sr}")

        if chunk_samples >= total_samples:
            print(f"[Haoran音频分割] 无需分割（总时长 <= 分段时长）")
            return ([音频], [total_dur])

        audio_chunks: list[dict] = []
        durations: list[float] = []

        pos = 0
        seg_idx = 0
        while pos < total_samples:
            remaining = total_samples - pos
            if remaining < chunk_samples and remaining < chunk_samples * 0.5 and audio_chunks:
                prev_wave = audio_chunks[-1]["waveform"]
                tail = waveform[:, :, pos:]
                merged = torch.cat([prev_wave, tail], dim=-1)
                audio_chunks[-1] = {"waveform": merged, "sample_rate": sr}
                durations[-1] = merged.shape[-1] / sr
                print(f"[Haoran音频分割] 段{seg_idx}: 剩余 {remaining/sr:.1f}s 过短, "
                      f"并入段{seg_idx-1} → {durations[-1]:.1f}s")
                break

            end_pos = min(pos + chunk_samples, total_samples)
            chunk_wave = waveform[:, :, pos:end_pos]
            chunk_dur = (end_pos - pos) / sr

            audio_chunks.append({"waveform": chunk_wave, "sample_rate": sr})
            durations.append(chunk_dur)
            print(f"[Haoran音频分割] 段{seg_idx}: {chunk_dur:.2f}s")

            pos = end_pos
            seg_idx += 1

        print(f"[Haoran音频分割] 共 {len(audio_chunks)} 段")
        return (audio_chunks, durations)
