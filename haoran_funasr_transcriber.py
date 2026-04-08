"""节点：Haoran FunASR识别 — 核心推理节点，接收音频输出文本+结构化时间戳。内置隐式音频预处理层。"""
from __future__ import annotations

import time
import numpy as np
import torch

_tag = "[Haoran FunASR识别]"


# ------------------------------------------------------------------
# 文本清洗
# ------------------------------------------------------------------

def _is_cjk(char: str) -> bool:
    cp = ord(char)
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or
            0x3000 <= cp <= 0x303F or 0xFF00 <= cp <= 0xFFEF)


def _clean_text(text: str) -> str:
    """去除 CJK 字符之间的空格，保留英文单词间空格。
    '就 在 昨 晚' → '就在昨晚'
    '叫 tony 影 的' → '叫tony影的'
    'hello world' → 'hello world'
    """
    if not text:
        return ""
    tokens = [t for t in text.split() if t]
    if not tokens:
        return ""
    parts = [tokens[0]]
    for i in range(1, len(tokens)):
        prev_end = tokens[i - 1][-1]
        curr_start = tokens[i][0]
        if not _is_cjk(prev_end) and not _is_cjk(curr_start):
            parts.append(" ")
        parts.append(tokens[i])
    return "".join(parts)


# ------------------------------------------------------------------
# 时间格式化
# ------------------------------------------------------------------

def _ms_to_display(ms: float) -> str:
    """毫秒 → MM:SS.cc"""
    ms = max(0, int(ms))
    total_sec = ms / 1000
    m = int(total_sec // 60)
    s = total_sec % 60
    return f"{m:02d}:{s:05.2f}"


def _sec_to_display(total_sec: int) -> str:
    """整数秒 → MM:SS"""
    m = total_sec // 60
    s = total_sec % 60
    return f"{m:02d}:{s:02d}"


# ------------------------------------------------------------------
# 空结果
# ------------------------------------------------------------------

def _empty_ts(total_ms: float) -> dict:
    return {"segments": [], "has_word_timestamps": False, "total_duration_ms": total_ms}


# ------------------------------------------------------------------
# 自动断句
# ------------------------------------------------------------------

def _split_words_into_segments(words: list, gap_ms: int) -> list:
    """按字间间隔拆分 words 列表为多个 segment。"""
    if not words:
        return []
    segments = []
    cur = [words[0]]
    for i in range(1, len(words)):
        gap = words[i]["start_ms"] - words[i - 1]["end_ms"]
        if gap > gap_ms:
            segments.append(_build_segment(cur))
            cur = [words[i]]
        else:
            cur.append(words[i])
    if cur:
        segments.append(_build_segment(cur))
    return segments


def _build_segment(words: list) -> dict:
    text = _clean_text(" ".join(w["char"] for w in words))
    return {
        "text": text,
        "start_ms": words[0]["start_ms"],
        "end_ms": words[-1]["end_ms"],
        "words": list(words),
    }


# ------------------------------------------------------------------
# 格式化输出
# ------------------------------------------------------------------

def _format_sentence_ts(timestamps: dict) -> str:
    """句级时间戳：每行一句 [MM:SS.cc - MM:SS.cc] 文本"""
    lines = []
    for seg in timestamps["segments"]:
        s = _ms_to_display(seg["start_ms"])
        e = _ms_to_display(seg["end_ms"])
        lines.append(f"[{s} - {e}] {seg['text']}")
    return "\n".join(lines)


def _format_word_ts(timestamps: dict) -> str:
    """词级时间戳：每行一句，句内每词带毫秒 [MM:SS.cc - MM:SS.cc] 字[start-end] ..."""
    if not timestamps["has_word_timestamps"]:
        return _format_sentence_ts(timestamps)
    lines = []
    for seg in timestamps["segments"]:
        s = _ms_to_display(seg["start_ms"])
        e = _ms_to_display(seg["end_ms"])
        wp = " ".join(f"{w['char']}[{w['start_ms']}-{w['end_ms']}]" for w in seg["words"])
        lines.append(f"[{s} - {e}] {wp}")
    return "\n".join(lines)


def _format_interval_ts(timestamps: dict, interval_sec: int) -> str:
    """秒级时间戳：按固定间隔分桶 [MM:SS - MM:SS] 文本"""
    if not timestamps["has_word_timestamps"]:
        return _format_sentence_ts(timestamps)

    all_words = []
    for seg in timestamps["segments"]:
        all_words.extend(seg["words"])
    if not all_words:
        return ""

    interval_ms = interval_sec * 1000
    buckets: dict[int, list[str]] = {}
    for w in all_words:
        idx = int(w["start_ms"] // interval_ms)
        buckets.setdefault(idx, []).append(w["char"])

    lines = []
    for idx in sorted(buckets.keys()):
        s = _sec_to_display(idx * interval_sec)
        e = _sec_to_display((idx + 1) * interval_sec)
        text = _clean_text(" ".join(buckets[idx]))
        lines.append(f"[{s} - {e}] {text}")
    return "\n".join(lines)


# ==================================================================
# 节点类
# ==================================================================

class HaoranFunasrTranscriber:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ASR_PIPELINE": ("FUNASR_PIPELINE", {
                    "tooltip": "来自FunASR加载器的ASR Pipeline",
                }),
                "音频": ("AUDIO", {
                    "tooltip": "ComfyUI标准音频，兼容VHS Load Video输出",
                }),
            },
            "optional": {
                "热词": ("STRING", {
                    "default": "", "multiline": False,
                    "tooltip": "热词列表，空格分隔，提升专有名词识别率，如 '优酷 ComfyUI 达摩院'",
                }),
                "批处理时长": ("INT", {
                    "default": 300, "min": 10, "max": 3600, "step": 10,
                    "tooltip": "动态batch的音频总时长（秒），FunASR内置参数",
                }),
                "语言": (["auto", "zh", "en", "ja", "ko"], {
                    "default": "auto",
                    "tooltip": "语言选择，仅部分模型（SenseVoice/Whisper）生效",
                }),
                "断句间隔": ("INT", {
                    "default": 500, "min": 200, "max": 3000, "step": 50,
                    "tooltip": "自动断句的静音阈值（毫秒），字间间隔超过此值时断为新句",
                }),
                "秒级间隔": ("INT", {
                    "default": 5, "min": 1, "max": 60, "step": 1,
                    "tooltip": "秒级时间戳的切分间隔（秒），按固定时间窗口输出对应文字",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "ASR_TIMESTAMPS", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("原始文本", "时间戳", "句级时间戳", "词级时间戳", "秒级时间戳")
    FUNCTION = "transcribe"
    CATEGORY = "昊然"

    def transcribe(self, ASR_PIPELINE, 音频, 热词="", 批处理时长=300,
                   语言="auto", 断句间隔=500, 秒级间隔=5):
        t0 = time.time()
        _empty5 = ("", _empty_ts(0), "", "", "")

        print(f"{_tag} 预处理音频...")
        audio_np, sr, total_duration_ms = self._preprocess_audio(音频)

        if audio_np.size == 0 or np.max(np.abs(audio_np)) < 1e-7:
            print(f"{_tag} 检测到静音音频，跳过推理")
            return ("", _empty_ts(total_duration_ms), "", "", "")

        print(f"{_tag} 开始识别 (时长 {total_duration_ms / 1000:.1f}s)...")

        gen_kwargs = dict(input=audio_np, batch_size_s=批处理时长)
        if 热词 and 热词.strip():
            gen_kwargs["hotword"] = 热词.strip()
        if 语言 != "auto":
            gen_kwargs["language"] = 语言

        try:
            res = ASR_PIPELINE.generate(**gen_kwargs)
        except Exception as e:
            print(f"{_tag} Warning: 推理异常: {e}")
            return ("", _empty_ts(total_duration_ms), "", "", "")

        raw_text, timestamps = self._parse_results(res, total_duration_ms, 断句间隔)

        sentence_ts = _format_sentence_ts(timestamps)
        word_ts = _format_word_ts(timestamps)
        interval_ts = _format_interval_ts(timestamps, 秒级间隔)

        elapsed = time.time() - t0
        seg_count = len(timestamps["segments"])
        print(f"{_tag} 完成 ✓ ({elapsed:.1f}s) | {seg_count}段 | "
              f"字级时间戳: {timestamps['has_word_timestamps']}")

        return (raw_text, timestamps, sentence_ts, word_ts, interval_ts)

    # ------------------------------------------------------------------
    # 音频预处理
    # ------------------------------------------------------------------

    @staticmethod
    def _preprocess_audio(audio: dict) -> tuple:
        """多声道→单声道、重采样→16kHz、Tensor→numpy。"""
        waveform = audio["waveform"]
        sr = audio["sample_rate"]

        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)
        waveform = waveform[0].cpu().float()  # (C, S) — 统一到 CPU float32

        if waveform.shape[0] > 1:
            print(f"{_tag} 多声道({waveform.shape[0]}ch) → 单声道")
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != 16000:
            print(f"{_tag} 重采样 {sr}Hz → 16000Hz")
            import torchaudio
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)
            sr = 16000

        total_duration_ms = waveform.shape[-1] / sr * 1000
        audio_np = waveform.squeeze().numpy()
        return audio_np, sr, total_duration_ms

    # ------------------------------------------------------------------
    # FunASR 结果解析
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_results(res: list, total_duration_ms: float,
                       gap_threshold_ms: int = 500) -> tuple:
        """解析 FunASR 输出为 (raw_text, timestamps_dict)，含自动断句。"""
        if not res or not res[0].get("text", "").strip():
            return "", _empty_ts(total_duration_ms)

        result = res[0]
        print(f"{_tag} FunASR 返回 keys: {list(result.keys())}")

        raw_text_original = result.get("text", "")
        raw_text = _clean_text(raw_text_original)

        segments = []
        has_word_timestamps = False

        # ------ 优先使用 sentence_info（VAD 分段结果）------
        sentence_info = result.get("sentence_info", None)

        if sentence_info:
            print(f"{_tag} 使用 sentence_info 断句 ({len(sentence_info)}段)")
            for sent in sentence_info:
                text_raw = sent.get("text", "")
                text = _clean_text(text_raw)
                start_ms = sent.get("start", 0)
                end_ms = sent.get("end", 0)
                words = []
                ts_pairs = sent.get("timestamp", [])
                if ts_pairs:
                    has_word_timestamps = True
                    tokens = text_raw.split()
                    for i, pair in enumerate(ts_pairs):
                        tok = tokens[i] if i < len(tokens) else ""
                        words.append({"char": tok, "start_ms": pair[0], "end_ms": pair[1]})
                segments.append({
                    "text": text,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "words": words,
                })
        else:
            # ------ Fallback：从字级时间戳自动断句 ------
            ts_pairs = result.get("timestamp", [])
            if ts_pairs:
                has_word_timestamps = True
                tokens = raw_text_original.split()
                all_words = []
                for i, pair in enumerate(ts_pairs):
                    tok = tokens[i] if i < len(tokens) else ""
                    all_words.append({"char": tok, "start_ms": pair[0], "end_ms": pair[1]})

                print(f"{_tag} 无 sentence_info，从 {len(all_words)} 个词自动断句 "
                      f"(阈值={gap_threshold_ms}ms)")
                segments = _split_words_into_segments(all_words, gap_threshold_ms)
            else:
                print(f"{_tag} Warning: 无时间戳数据，输出单段")
                segments.append({
                    "text": raw_text,
                    "start_ms": 0,
                    "end_ms": int(total_duration_ms),
                    "words": [],
                })

        print(f"{_tag} 最终分段: {len(segments)}段")

        return raw_text, {
            "segments": segments,
            "has_word_timestamps": has_word_timestamps,
            "total_duration_ms": total_duration_ms,
        }
