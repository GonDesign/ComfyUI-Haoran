"""节点：Haoran FunASR标点恢复 — 给无标点文本添加标点符号，用于字幕/阅读场景。"""
from __future__ import annotations

from .haoran_funasr_transcriber import _clean_text

_tag = "[Haoran FunASR标点]"


class HaoranFunasrPunctuation:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "原始文本": ("STRING", {
                    "forceInput": True,
                    "tooltip": "来自FunASR识别的无标点文本",
                }),
            },
            "optional": {
                "标点模型": ("FUNASR_PUNC", {
                    "tooltip": "来自FunASR加载器的标点模型，未启用时为None则直接透传文本",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("标点文本",)
    FUNCTION = "punctuate"
    CATEGORY = "昊然"

    def punctuate(self, 原始文本, 标点模型=None):
        if not 原始文本 or not 原始文本.strip():
            print(f"{_tag} 输入文本为空，直接输出")
            return (原始文本,)

        if 标点模型 is None:
            print(f"{_tag} 标点模型未加载，透传原始文本")
            return (原始文本,)

        cleaned = _clean_text(原始文本)
        print(f"{_tag} 恢复标点中 ({len(cleaned)}字符)...")
        try:
            res = 标点模型.generate(input=cleaned)
            punctuated = res[0]["text"]
            print(f"{_tag} 完成 ✓ ({len(punctuated)}字符)")
            return (punctuated,)
        except Exception as e:
            print(f"{_tag} Warning: 标点恢复失败: {e}，透传原始文本")
            return (原始文本,)
