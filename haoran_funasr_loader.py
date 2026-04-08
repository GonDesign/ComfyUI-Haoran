"""节点：Haoran FunASR加载器 — 构建 FunASR AutoModel Pipeline，含 ASR + VAD + 可选标点模型。"""
from __future__ import annotations

import time

_tag = "[Haoran FunASR加载器]"

_ASR_MODELS = [
    "paraformer-zh",
    "paraformer-zh-streaming",
    "paraformer-en",
    "SenseVoiceSmall",
    "Fun-ASR-Nano-2512",
    "Whisper-large-v3-turbo",
]


class HaoranFunasrLoader:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ASR模型": (_ASR_MODELS, {
                    "default": "paraformer-zh",
                    "tooltip": "选择ASR模型。paraformer-zh(220M)支持字级时间戳，推荐视频帧同步；SenseVoiceSmall(234M)多语种+情感检测",
                }),
                "启用VAD": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "开启VAD语音活动检测，强烈建议保持开启，没有VAD长音频识别质量会显著下降",
                }),
                "VAD最大分段": ("INT", {
                    "default": 30000, "min": 1000, "max": 120000, "step": 1000,
                    "tooltip": "VAD最大分段时长（毫秒），仅启用VAD时生效",
                }),
                "启用标点": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "是否同时加载标点恢复模型（ct-punc, 290M），下游接标点恢复节点时需开启",
                }),
                "设备": (["auto", "cuda:0", "cpu"], {
                    "default": "auto",
                    "tooltip": "auto时优先GPU，显存不足自动回退CPU",
                }),
                "Hub来源": (["Auto", "ModelScope", "HuggingFace"], {
                    "default": "Auto",
                    "tooltip": "模型下载源。Auto时尝试访问HuggingFace，超时2秒自动切换ModelScope",
                }),
            },
        }

    RETURN_TYPES = ("FUNASR_PIPELINE", "FUNASR_PUNC")
    RETURN_NAMES = ("ASR_PIPELINE", "标点模型")
    FUNCTION = "load"
    CATEGORY = "昊然"

    def load(self, ASR模型, 启用VAD, VAD最大分段, 启用标点, 设备, Hub来源):
        from funasr import AutoModel
        import torch

        hub = self._resolve_hub(Hub来源)
        print(f"{_tag} Hub: {Hub来源} → {hub}")

        device = self._resolve_device(设备)
        print(f"{_tag} 设备: {设备} → {device}")

        print(f"{_tag} 加载ASR: {ASR模型}, VAD={'开' if 启用VAD else '关'}")
        t0 = time.time()

        kwargs = dict(
            model=ASR模型,
            vad_model="fsmn-vad" if 启用VAD else None,
            vad_kwargs={"max_single_segment_time": VAD最大分段} if 启用VAD else {},
            device=device,
            hub=hub,
        )

        try:
            pipeline = AutoModel(**kwargs)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and device != "cpu":
                print(f"{_tag} Warning: GPU显存不足，自动回退CPU")
                kwargs["device"] = "cpu"
                pipeline = AutoModel(**kwargs)
            else:
                raise

        print(f"{_tag} ASR Pipeline就绪 ({time.time() - t0:.1f}s)")

        punc_model = None
        if 启用标点:
            print(f"{_tag} 加载标点模型: ct-punc")
            t1 = time.time()
            try:
                punc_model = AutoModel(model="ct-punc", device=device, hub=hub)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and device != "cpu":
                    print(f"{_tag} Warning: 标点模型GPU显存不足，回退CPU")
                    punc_model = AutoModel(model="ct-punc", device="cpu", hub=hub)
                else:
                    raise
            print(f"{_tag} 标点模型就绪 ({time.time() - t1:.1f}s)")

        return (pipeline, punc_model)

    @staticmethod
    def _resolve_hub(hub_source: str) -> str:
        if hub_source == "ModelScope":
            return "ms"
        if hub_source == "HuggingFace":
            return "hf"
        try:
            import urllib.request
            urllib.request.urlopen("https://huggingface.co", timeout=2)
            return "hf"
        except Exception:
            return "ms"

    @staticmethod
    def _resolve_device(device_str: str) -> str:
        if device_str != "auto":
            return device_str
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
