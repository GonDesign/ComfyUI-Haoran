"""
wanx 子包：万相图像编辑 + 火山引擎 + Google Cloud + Gemini 节点
从 ComfyUI-HaoranWanxImageEdit 合并而来
"""
from .wanx_image_edit import (
    HaoranWanxAPILoader,
    HaoranWanxImageEdit,
    HaoranWanxPromptHelper,
    HaoranQwenImageEdit,
    HaoranQwenMultiImageEdit,
    HaoranOutPainting,
    HaoranTextMutualExclusion,
    HaoranOSSConfig,
    HaoranImageErase,
    HaoranInpainting,
    HaoranVolcAPIConfig,
    HaoranVolcInpaintErase,
    HaoranVolcInpaintEdit,
    HaoranVolcOutpainting,
    HaoranGCPAPIConfig,
    HaoranImagenInsertObject,
    HaoranImagenRemoveObject,
    HaoranImagenOutpaint,
    HaoranImagenReplaceBackground,
    HaoranGeminiAPIConfig,
    HaoranAIStudioConfig,
    HaoranGeminiImageGenerate,
    HaoranGeminiImageEdit,
    HaoranGeminiMultiRefEdit,
)
from .mask_stroke import HaoranMaskToStroke
from .alpha_crop import HaoranAlphaCrop, HaoranAlphaRestore
from .pure_color_detector import PureColorDetector

__all__ = [
    "HaoranWanxAPILoader", "HaoranOSSConfig",
    "HaoranWanxImageEdit", "HaoranWanxPromptHelper",
    "HaoranQwenImageEdit", "HaoranQwenMultiImageEdit",
    "HaoranOutPainting", "HaoranImageErase", "HaoranInpainting",
    "HaoranTextMutualExclusion",
    "HaoranVolcAPIConfig", "HaoranVolcInpaintErase",
    "HaoranVolcInpaintEdit", "HaoranVolcOutpainting",
    "HaoranGCPAPIConfig",
    "HaoranImagenInsertObject", "HaoranImagenRemoveObject",
    "HaoranImagenOutpaint", "HaoranImagenReplaceBackground",
    "HaoranGeminiAPIConfig", "HaoranAIStudioConfig",
    "HaoranGeminiImageGenerate", "HaoranGeminiImageEdit",
    "HaoranGeminiMultiRefEdit",
    "HaoranMaskToStroke",
    "HaoranAlphaCrop", "HaoranAlphaRestore",
    "PureColorDetector",
]
