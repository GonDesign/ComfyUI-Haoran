"""
兼容层：从各节点模块重新导出，便于「from .nodes import ...」的写法仍可用。
"""
from .image_fill_to_mask import ImageFillToMask
from .haoran_transparent_crop import HaoranTransparentCrop
from .haoran_text_image import HaoranTextImage
from .image_stitch import ImageStitch
from .multi_image_stitch import HaoranMultiStitch
from .haoran_rotate_pro import HaoranRotatePro
from .haoran_smart_resize import HaoranSmartResize
from .haoran_round_corner import HaoranRoundCorner
from .haoran_doubao_t2i import HaoranDoubaoT2I
from .haoran_json_value import HaoranJsonValue
from .haoran_python_runner import HaoranPythonRunner
from .haoran_image_to_video import HaoranImageToVideo
from .haoran_timestamp_offset import HaoranTimestampOffset
from .haoran_video_preview import HaoranVideoPreview
from .haoran_audio_split import HaoranAudioSplit
from .haoran_asr_timestamp_collect import HaoranASRTimestampCollect
from .haoran_audio_duration import HaoranAudioDuration
from .haoran_audio_mixer import HaoranAudioMixer
from .haoran_coding_plan import HaoranCodingPlan
from .haoran_bailian_chat import HaoranBailianChat
from .haoran_cat_podcast import HaoranCatPodcast
from .haoran_dynamic_layer_compositor import HaoranDynamicLayerCompositor
from .haoran_frame_sequence_loader import HaoranFrameSequenceLoader
from .haoran_frame_sequence_resize import HaoranFrameSequenceResize
from .haoran_frame_sequence_loop import HaoranFrameSequenceLoop
from .haoran_media_crop import HaoranMediaCrop

try:
    from .haoran_hex2oklch import HaoranHex2OKLCH
    from .haoran_oklch_adjust import HaoranOKLCHAdjust
    _HAS_COLORAIDE_NODES = True
except ImportError:
    _HAS_COLORAIDE_NODES = False

try:
    from .haoran_funasr_loader import HaoranFunasrLoader
    from .haoran_funasr_transcriber import HaoranFunasrTranscriber
    from .haoran_funasr_punctuation import HaoranFunasrPunctuation
    from .haoran_funasr_sync_frames import HaoranFunasrSyncFrames
    _HAS_FUNASR = True
except Exception:
    _HAS_FUNASR = False

# ---- 子包节点 re-export ----
try:
    from .aggregator import (
        Aggregator_APIConfig, Aggregator_TextChat,
        Aggregator_ImageGenerate, Aggregator_ImageEdit,
        Aggregator_AliyunOutpainting, Aggregator_SimpleConfig,
        Aggregator_ImageUnderstand, Aggregator_VideoGenerate,
    )
    _HAS_AGG = True
except Exception:
    _HAS_AGG = False

try:
    from .gemini_image import HaoranGeminiText2Image, HaoranGeminiImage2Image
    _HAS_GEMINI_IMG = True
except Exception:
    _HAS_GEMINI_IMG = False

try:
    from .wanx import (
        HaoranWanxAPILoader, HaoranOSSConfig,
        HaoranWanxImageEdit, HaoranWanxPromptHelper,
        HaoranQwenImageEdit, HaoranQwenMultiImageEdit,
        HaoranOutPainting, HaoranImageErase, HaoranInpainting,
        HaoranTextMutualExclusion,
        HaoranVolcAPIConfig, HaoranVolcInpaintErase,
        HaoranVolcInpaintEdit, HaoranVolcOutpainting,
        HaoranGCPAPIConfig,
        HaoranImagenInsertObject, HaoranImagenRemoveObject,
        HaoranImagenOutpaint, HaoranImagenReplaceBackground,
        HaoranGeminiAPIConfig, HaoranAIStudioConfig,
        HaoranGeminiImageGenerate, HaoranGeminiImageEdit,
        HaoranGeminiMultiRefEdit,
        HaoranMaskToStroke,
        HaoranAlphaCrop, HaoranAlphaRestore,
        PureColorDetector,
    )
    _HAS_WANX = True
except Exception:
    _HAS_WANX = False

__all__ = [
    "ImageFillToMask", "HaoranTransparentCrop", "HaoranTextImage", "ImageStitch",
    "HaoranMultiStitch", "HaoranRotatePro", "HaoranSmartResize", "HaoranRoundCorner",
    "HaoranDoubaoT2I", "HaoranJsonValue", "HaoranPythonRunner",
    "HaoranImageToVideo", "HaoranTimestampOffset", "HaoranVideoPreview",
    "HaoranAudioSplit", "HaoranASRTimestampCollect",
    "HaoranAudioDuration", "HaoranAudioMixer",
    "HaoranCodingPlan",
    "HaoranBailianChat",
    "HaoranCatPodcast",
    "HaoranDynamicLayerCompositor",
    "HaoranFrameSequenceLoader",
    "HaoranFrameSequenceResize",
    "HaoranFrameSequenceLoop",
    "HaoranMediaCrop",
]
if _HAS_COLORAIDE_NODES:
    __all__ += ["HaoranHex2OKLCH", "HaoranOKLCHAdjust"]
if _HAS_FUNASR:
    __all__ += [
        "HaoranFunasrLoader", "HaoranFunasrTranscriber",
        "HaoranFunasrPunctuation", "HaoranFunasrSyncFrames",
    ]
if _HAS_AGG:
    __all__ += [
        "Aggregator_APIConfig", "Aggregator_TextChat",
        "Aggregator_ImageGenerate", "Aggregator_ImageEdit",
        "Aggregator_AliyunOutpainting", "Aggregator_SimpleConfig",
        "Aggregator_ImageUnderstand", "Aggregator_VideoGenerate",
    ]
if _HAS_GEMINI_IMG:
    __all__ += ["HaoranGeminiText2Image", "HaoranGeminiImage2Image"]
if _HAS_WANX:
    __all__ += [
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
