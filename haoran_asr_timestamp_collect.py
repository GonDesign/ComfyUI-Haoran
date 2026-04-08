"""节点：Haoran ASR时间戳收集合并 — 自动收集多段 ASR 时间戳，转换格式 + 偏移 + 合并。

利用 INPUT_IS_LIST 机制，配合上游 HaoranAudioSplit 的 OUTPUT_IS_LIST，
在 ComfyUI 迭代执行完所有 ASR 段后，一次性收集全部结果并合并。

输出格式: [[start, end, "text"], ...] — 同时保留时间戳和文字。
下游 HaoranImageToVideo 等节点只读取 item[0] 和 item[1]，第三个元素不影响兼容性。
"""
from __future__ import annotations

import json
import re

_TS_PATTERN = re.compile(r"([\d.]+)\s*-\s*([\d.]+)\s*:\s*(.*)")


def _parse_asr_timestamps(text: str) -> list[list]:
    """将 ASR 文本格式时间戳解析为 [[start, end, text], ...] 列表。

    支持两种输入格式：
    1. ASR 文本格式: "0.00-32.08: 文字内容"  → [0.0, 32.08, "文字内容"]
    2. 已有 JSON 格式: "[[0.0, 32.08, \"文字\"], ...]" 或 "[[0.0, 32.08], ...]"
    """
    text = text.strip()
    if not text:
        return []

    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                result = []
                for item in parsed:
                    if not isinstance(item, (list, tuple)) or len(item) < 2:
                        continue
                    entry = [float(item[0]), float(item[1])]
                    if len(item) >= 3:
                        entry.append(str(item[2]))
                    else:
                        entry.append("")
                    result.append(entry)
                return result
        except (json.JSONDecodeError, ValueError, IndexError):
            pass

    result: list[list] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _TS_PATTERN.search(line)
        if m:
            result.append([float(m.group(1)), float(m.group(2)), m.group(3).strip()])
    return result


class HaoranASRTimestampCollect:
    """收集多段 ASR 时间戳输出，自动转换格式、按段时长偏移、合并为完整时间轴。

    工作流连线:
        [Haoran音频分割] ─ 音频段 → [Subtitle QwenASR] → SUBTITLES ─→ 本节点(ASR时间戳)
                         └ 段时长 ───────────────────────────────────→ 本节点(段时长)

    输出 合并时间戳 格式: [[start, end, "text"], [start, end, "text"], ...]
    输出 合并文本: 所有段的文字按顺序拼接
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ASR时间戳": ("STRING", {"default": "", "multiline": True, "forceInput": True}),
                "段时长": ("FLOAT", {"default": 0.0, "forceInput": True}),
            },
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("STRING", "STRING", "FLOAT", "INT")
    RETURN_NAMES = ("合并时间戳", "合并文本", "总时长", "总条目数")
    FUNCTION = "collect"
    CATEGORY = "昊然"

    def collect(self, ASR时间戳: list, 段时长: list):
        _tag = "[Haoran ASR时间戳收集]"

        ts_list = ASR时间戳 if isinstance(ASR时间戳, list) else [ASR时间戳]
        dur_list = 段时长 if isinstance(段时长, list) else [段时长]

        n_ts = len(ts_list)
        n_dur = len(dur_list)
        if n_ts != n_dur:
            print(f"{_tag} Warning: 时间戳段数({n_ts}) != 段时长数({n_dur})，取较短者")
        n = min(n_ts, n_dur)

        print(f"{_tag} 收到 {n} 段")

        result: list[list] = []
        all_texts: list[str] = []
        cumulative_offset = 0.0

        for i in range(n):
            dur = float(dur_list[i])
            raw_text = ts_list[i] if isinstance(ts_list[i], str) else str(ts_list[i])

            entries = _parse_asr_timestamps(raw_text)

            seg_count = 0
            for entry in entries:
                start, end = entry[0], entry[1]
                txt = entry[2] if len(entry) >= 3 else ""
                result.append([
                    round(start + cumulative_offset, 4),
                    round(end + cumulative_offset, 4),
                    txt,
                ])
                if txt:
                    all_texts.append(txt)
                seg_count += 1

            print(f"{_tag} 段{i+1}: offset={cumulative_offset:.2f}s, "
                  f"{seg_count}条, 段时长={dur:.2f}s")
            cumulative_offset += dur

        total_dur = cumulative_offset
        total_count = len(result)
        json_str = json.dumps(result, ensure_ascii=False, indent=2)
        merged_text = "\n".join(all_texts)

        print(f"{_tag} 合并完成: {total_count}条, 总时长={total_dur:.2f}s, "
              f"文字共{len(merged_text)}字")
        return (json_str, merged_text, total_dur, total_count)
