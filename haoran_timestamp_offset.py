"""节点：Haoran时间戳偏移 — 对多段 ASR 时间戳做自动偏移拼接。"""
from __future__ import annotations

import json


class HaoranTimestampOffset:
    @classmethod
    def INPUT_TYPES(cls):
        inputs = {
            "required": {
                "时间戳段1": ("STRING", {"default": "[]", "multiline": True}),
            },
            "optional": {},
        }
        for i in range(2, 11):
            inputs["optional"][f"时间戳段{i}"] = (
                "STRING",
                {"default": "", "multiline": True, "forceInput": True},
            )
        return inputs

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("合并时间戳",)
    FUNCTION = "merge"
    CATEGORY = "昊然"

    def merge(self, 时间戳段1: str, **kwargs):
        segments = [时间戳段1]
        for i in range(2, 11):
            val = kwargs.get(f"时间戳段{i}")
            if val is not None and val.strip():
                segments.append(val)

        result = []
        cumulative_offset = 0.0

        for idx, seg_json in enumerate(segments, start=1):
            try:
                segment = json.loads(seg_json)
            except json.JSONDecodeError as e:
                print(f"[Haoran时间戳偏移] 第{idx}段 JSON 解析失败: {e}")
                continue

            if not isinstance(segment, list) or not segment:
                continue

            for item in segment:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    print(f"[Haoran时间戳偏移] Warning: 第{idx}段中存在格式异常的条目，跳过")
                    continue
                start, end = float(item[0]), float(item[1])
                result.append([
                    round(start + cumulative_offset, 4),
                    round(end + cumulative_offset, 4),
                ])

            if result:
                cumulative_offset = result[-1][1]

        return (json.dumps(result, ensure_ascii=False),)
