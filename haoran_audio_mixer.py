"""节点：Haoran音频合并 — 智能混合人声与背景音乐，自动对齐采样率/时长/响度。"""
from __future__ import annotations

import math

import torch
import numpy as np


def _rms_db(wav: torch.Tensor) -> float:
    """计算 waveform 的 RMS 响度 (dB)。"""
    rms = wav.float().pow(2).mean().sqrt().item()
    if rms < 1e-10:
        return -100.0
    return 20.0 * math.log10(rms)


def _resample_simple(wav: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
    """简单线性重采样 (C, S) → (C, S')。优先用 torchaudio，回退到线性插值。"""
    if src_sr == dst_sr:
        return wav
    try:
        import torchaudio.functional as F
        return F.resample(wav, src_sr, dst_sr)
    except (ImportError, Exception):
        ratio = dst_sr / src_sr
        new_len = int(round(wav.shape[-1] * ratio))
        return torch.nn.functional.interpolate(
            wav.unsqueeze(0), size=new_len, mode="linear", align_corners=False
        ).squeeze(0)


def _to_stereo(wav: torch.Tensor) -> torch.Tensor:
    """确保 (C, S) 至少为 2 声道。"""
    if wav.shape[0] >= 2:
        return wav[:2]
    return wav.repeat(2, 1)


def _match_channels(wav_a: torch.Tensor, wav_b: torch.Tensor):
    """对齐声道数，取两者最大值。"""
    ca, cb = wav_a.shape[0], wav_b.shape[0]
    if ca == cb:
        return wav_a, wav_b
    target = max(ca, cb)
    if ca < target:
        wav_a = wav_a.repeat(math.ceil(target / ca), 1)[:target]
    if cb < target:
        wav_b = wav_b.repeat(math.ceil(target / cb), 1)[:target]
    return wav_a, wav_b


def _match_length(vocal: torch.Tensor, bgm: torch.Tensor,
                  mode: str, fade_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    """对齐时长。"""
    v_len = vocal.shape[-1]
    b_len = bgm.shape[-1]

    if mode == "人声优先":
        target = v_len
    elif mode == "背景优先":
        target = b_len
    elif mode == "取最长":
        target = max(v_len, b_len)
    else:
        target = min(v_len, b_len)

    vocal = _pad_or_trim(vocal, target, fade_samples, loop=False)
    bgm = _pad_or_trim(bgm, target, fade_samples, loop=True)
    return vocal, bgm


def _pad_or_trim(wav: torch.Tensor, target: int, fade_samples: int,
                 loop: bool) -> torch.Tensor:
    """调整波形长度到 target。不足时 loop=True 循环填充，否则补零；过长时裁剪并淡出。"""
    cur = wav.shape[-1]
    if cur == target:
        return wav

    if cur < target:
        if loop and cur > 0:
            repeats = math.ceil(target / cur)
            wav = wav.repeat(1, repeats)[:, :target]
        else:
            wav = torch.nn.functional.pad(wav, (0, target - cur))
        return wav

    wav = wav[:, :target]
    if fade_samples > 0 and target > fade_samples:
        fade = torch.linspace(1.0, 0.0, fade_samples, device=wav.device, dtype=wav.dtype)
        wav[:, -fade_samples:] = wav[:, -fade_samples:] * fade
    return wav


def _peak_limit(wav: torch.Tensor, ceiling_db: float = -1.0) -> torch.Tensor:
    """砖墙限幅器，将峰值锁定在 ceiling_db。"""
    ceiling = 10.0 ** (ceiling_db / 20.0)
    peak = wav.abs().max().item()
    if peak > ceiling and peak > 1e-10:
        wav = wav * (ceiling / peak)
    return wav


class HaoranAudioMixer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "人声音频": ("AUDIO",),
            },
            "optional": {
                "背景音乐": ("AUDIO",),
                "模式": (["自动", "手动"], {"default": "自动"}),
                "人声增强": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "背景压低": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.05}),
                "目标响度": ("INT", {"default": -14, "min": -70, "max": -5}),
                "时长对齐": (["人声优先", "背景优先", "取最长", "取最短"], {"default": "人声优先"}),
            },
        }

    RETURN_TYPES = ("AUDIO", "FLOAT", "FLOAT")
    RETURN_NAMES = ("合并音频", "人声音量", "背景音量")
    FUNCTION = "mix"
    CATEGORY = "昊然"

    def mix(self, 人声音频: dict, 背景音乐: dict | None = None,
            模式: str = "自动", 人声增强: float = 1.0, 背景压低: float = 0.4,
            目标响度: int = -14, 时长对齐: str = "人声优先"):

        _tag = "[Haoran音频合并]"

        v_wave = 人声音频["waveform"].cpu()
        v_sr = 人声音频["sample_rate"]
        if v_wave.dim() == 3:
            v_wave = v_wave[0]

        if 背景音乐 is None:
            print(f"{_tag} 无背景音乐，仅处理人声")
            v_wave = v_wave.float() * 人声增强
            v_wave = _normalize_loudness(v_wave, v_sr, 目标响度)
            v_wave = _peak_limit(v_wave)
            return ({"waveform": v_wave.unsqueeze(0), "sample_rate": v_sr}, 人声增强, 0.0)

        b_wave = 背景音乐["waveform"].cpu()
        b_sr = 背景音乐["sample_rate"]
        if b_wave.dim() == 3:
            b_wave = b_wave[0]

        out_sr = max(v_sr, b_sr)
        v_wave = _resample_simple(v_wave, v_sr, out_sr)
        b_wave = _resample_simple(b_wave, b_sr, out_sr)

        v_wave, b_wave = _match_channels(v_wave, b_wave)

        fade_sec = 2.0
        fade_samples = int(fade_sec * out_sr)
        v_wave, b_wave = _match_length(v_wave, b_wave, 时长对齐, fade_samples)

        v_wave = v_wave.float()
        b_wave = b_wave.float()

        if 模式 == "自动":
            v_db = _rms_db(v_wave)
            b_db = _rms_db(b_wave)
            target_gap = 12.0
            actual_gap = v_db - b_db

            if actual_gap < target_gap and b_db > -80:
                reduction_db = target_gap - actual_gap
                bgm_factor = 10.0 ** (-reduction_db / 20.0)
            else:
                bgm_factor = 1.0

            vocal_factor = 人声增强
            bgm_factor = bgm_factor * 背景压低
        else:
            vocal_factor = 人声增强
            bgm_factor = 背景压低

        v_wave = v_wave * vocal_factor
        b_wave = b_wave * bgm_factor

        mixed = v_wave + b_wave

        mixed = _normalize_loudness(mixed, out_sr, 目标响度)
        mixed = _peak_limit(mixed, ceiling_db=-1.0)

        print(f"{_tag} 人声增强={vocal_factor:.3f}, 背景={bgm_factor:.3f}, "
              f"采样率={out_sr}, 时长={mixed.shape[-1]/out_sr:.2f}s")

        return ({"waveform": mixed.unsqueeze(0), "sample_rate": out_sr},
                vocal_factor, bgm_factor)


def _normalize_loudness(wav: torch.Tensor, sr: int, target_db: int) -> torch.Tensor:
    """将波形 RMS 响度归一化到目标 dB。"""
    current_db = _rms_db(wav)
    if current_db < -80:
        return wav
    gain_db = target_db - current_db
    gain = 10.0 ** (gain_db / 20.0)
    return wav * gain
