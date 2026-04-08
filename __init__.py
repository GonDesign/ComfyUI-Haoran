# PyTorch 兼容性补丁：ComfyUI ≥0.16 的 is_oom() 会访问 torch.AcceleratorError，
# 但该属性在 PyTorch < 2.8 中不存在，导致任何节点异常都会引发 AttributeError
# 并崩溃 prompt_worker 线程（前端随之断连）。此处补上缺失的占位类即可。
import torch as _torch
if not hasattr(_torch, "AcceleratorError"):
    class _AcceleratorError(RuntimeError):
        pass
    _torch.AcceleratorError = _AcceleratorError

# 依赖兜底：确保 requirements.txt 中所有包可用（install.py 未执行时，如手动拷贝安装）
_COLORAIDE_OK = False
_need_install = False

try:
    import coloraide  # noqa: F401
    _COLORAIDE_OK = True
except ImportError:
    _need_install = True

try:
    import imageio_ffmpeg  # noqa: F401
except ImportError:
    _need_install = True

_FUNASR_OK = False
try:
    import funasr  # noqa: F401
    _FUNASR_OK = True
except ImportError:
    pass

if _need_install:
    import subprocess
    import sys
    from pathlib import Path
    _pkg_dir = Path(__file__).resolve().parent
    _req = _pkg_dir / "requirements.txt"
    if _req.is_file():
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-r", str(_req)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if not _COLORAIDE_OK:
                import coloraide  # noqa: F401
                _COLORAIDE_OK = True
            if not _FUNASR_OK:
                try:
                    import funasr  # noqa: F401
                    _FUNASR_OK = True
                except ImportError:
                    pass
        except Exception as e:
            print("[ComfyUI-Haoran] 自动安装依赖失败，请手动执行: pip install -r", _req)
            print("  错误:", e)
    else:
        print("[ComfyUI-Haoran] 缺少依赖，请手动执行: pip install coloraide imageio-ffmpeg")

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

if _COLORAIDE_OK:
    from .haoran_hex2oklch import HaoranHex2OKLCH
    from .haoran_oklch_adjust import HaoranOKLCHAdjust

if _FUNASR_OK:
    try:
        from .haoran_funasr_loader import HaoranFunasrLoader
        from .haoran_funasr_transcriber import HaoranFunasrTranscriber
        from .haoran_funasr_punctuation import HaoranFunasrPunctuation
        from .haoran_funasr_sync_frames import HaoranFunasrSyncFrames
    except Exception as e:
        _FUNASR_OK = False
        print(f"[ComfyUI-Haoran] FunASR节点加载失败: {e}")

# ---- 子包：Aggregator（API 聚合连接器）----
_AGG_OK = False
try:
    from .aggregator import (
        Aggregator_APIConfig,
        Aggregator_TextChat,
        Aggregator_ImageGenerate,
        Aggregator_ImageEdit,
        Aggregator_AliyunOutpainting,
        Aggregator_SimpleConfig,
        Aggregator_ImageUnderstand,
        Aggregator_VideoGenerate,
    )
    _AGG_OK = True
except Exception as e:
    print(f"[ComfyUI-Haoran] aggregator 子包加载失败（缺少 httpx？）: {e}")

# ---- 子包：GeminiImage（Gemini 文生图/图生图）----
_GEMINI_IMG_OK = False
try:
    from .gemini_image import (
        HaoranGeminiText2Image,
        HaoranGeminiImage2Image,
    )
    _GEMINI_IMG_OK = True
except Exception as e:
    print(f"[ComfyUI-Haoran] gemini_image 子包加载失败（缺少 requests？）: {e}")

# ---- 子包：Wanx（万相图像编辑 + 火山引擎 + GCP + Gemini）----
_WANX_OK = False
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
    _WANX_OK = True
except Exception as e:
    print(f"[ComfyUI-Haoran] wanx 子包加载失败（缺少 oss2/google-auth/google-genai？）: {e}")

# ============================================================
# NODE_CLASS_MAPPINGS
# ============================================================

NODE_CLASS_MAPPINGS = {
    "ImageFillToMask": ImageFillToMask,
    "HaoranTransparentCrop": HaoranTransparentCrop,
    "HaoranTextImage": HaoranTextImage,
    "ImageStitch": ImageStitch,
    "HaoranMultiStitch": HaoranMultiStitch,
    "HaoranRotatePro": HaoranRotatePro,
    "HaoranSmartResize": HaoranSmartResize,
    "HaoranRoundCorner": HaoranRoundCorner,
    "HaoranDoubaoT2I": HaoranDoubaoT2I,
    "HaoranJsonValue": HaoranJsonValue,
    "HaoranPythonRunner": HaoranPythonRunner,
    "HaoranImageToVideo": HaoranImageToVideo,
    "HaoranTimestampOffset": HaoranTimestampOffset,
    "HaoranVideoPreview": HaoranVideoPreview,
    "HaoranAudioSplit": HaoranAudioSplit,
    "HaoranASRTimestampCollect": HaoranASRTimestampCollect,
    "HaoranAudioDuration": HaoranAudioDuration,
    "HaoranAudioMixer": HaoranAudioMixer,
    "HaoranCodingPlan": HaoranCodingPlan,
    "HaoranBailianChat": HaoranBailianChat,
    "HaoranCatPodcast": HaoranCatPodcast,
    "HaoranDynamicLayerCompositor": HaoranDynamicLayerCompositor,
    "HaoranFrameSequenceLoader": HaoranFrameSequenceLoader,
    "HaoranFrameSequenceResize": HaoranFrameSequenceResize,
    "HaoranFrameSequenceLoop": HaoranFrameSequenceLoop,
    "HaoranMediaCrop": HaoranMediaCrop,
}
if _COLORAIDE_OK:
    NODE_CLASS_MAPPINGS["HaoranHex2OKLCH"] = HaoranHex2OKLCH
    NODE_CLASS_MAPPINGS["HaoranOKLCHAdjust"] = HaoranOKLCHAdjust

if _FUNASR_OK:
    NODE_CLASS_MAPPINGS.update({
        "HaoranFunasrLoader": HaoranFunasrLoader,
        "HaoranFunasrTranscriber": HaoranFunasrTranscriber,
        "HaoranFunasrPunctuation": HaoranFunasrPunctuation,
        "HaoranFunasrSyncFrames": HaoranFunasrSyncFrames,
    })

if _AGG_OK:
    NODE_CLASS_MAPPINGS.update({
        "Aggregator_APIConfig": Aggregator_APIConfig,
        "Aggregator_TextChat": Aggregator_TextChat,
        "Aggregator_ImageGenerate": Aggregator_ImageGenerate,
        "Aggregator_ImageEdit": Aggregator_ImageEdit,
        "Aggregator_AliyunOutpainting": Aggregator_AliyunOutpainting,
        "Aggregator_SimpleConfig": Aggregator_SimpleConfig,
        "Aggregator_ImageUnderstand": Aggregator_ImageUnderstand,
        "Aggregator_VideoGenerate": Aggregator_VideoGenerate,
    })

if _GEMINI_IMG_OK:
    NODE_CLASS_MAPPINGS.update({
        "HaoranGeminiText2Image": HaoranGeminiText2Image,
        "HaoranGeminiImage2Image": HaoranGeminiImage2Image,
    })

if _WANX_OK:
    NODE_CLASS_MAPPINGS.update({
        "HaoranWanxAPILoader": HaoranWanxAPILoader,
        "HaoranOSSConfig": HaoranOSSConfig,
        "HaoranWanxImageEdit": HaoranWanxImageEdit,
        "HaoranWanxPromptHelper": HaoranWanxPromptHelper,
        "HaoranQwenImageEdit": HaoranQwenImageEdit,
        "HaoranQwenMultiImageEdit": HaoranQwenMultiImageEdit,
        "HaoranOutPainting": HaoranOutPainting,
        "HaoranImageErase": HaoranImageErase,
        "HaoranInpainting": HaoranInpainting,
        "HaoranTextMutualExclusion": HaoranTextMutualExclusion,
        "HaoranVolcAPIConfig": HaoranVolcAPIConfig,
        "HaoranVolcInpaintErase": HaoranVolcInpaintErase,
        "HaoranVolcInpaintEdit": HaoranVolcInpaintEdit,
        "HaoranVolcOutpainting": HaoranVolcOutpainting,
        "HaoranGCPAPIConfig": HaoranGCPAPIConfig,
        "HaoranImagenInsertObject": HaoranImagenInsertObject,
        "HaoranImagenRemoveObject": HaoranImagenRemoveObject,
        "HaoranImagenOutpaint": HaoranImagenOutpaint,
        "HaoranImagenReplaceBackground": HaoranImagenReplaceBackground,
        "HaoranGeminiAPIConfig": HaoranGeminiAPIConfig,
        "HaoranAIStudioConfig": HaoranAIStudioConfig,
        "HaoranGeminiImageGenerate": HaoranGeminiImageGenerate,
        "HaoranGeminiImageEdit": HaoranGeminiImageEdit,
        "HaoranGeminiMultiRefEdit": HaoranGeminiMultiRefEdit,
        "HaoranMaskToStroke": HaoranMaskToStroke,
        "HaoranAlphaCrop": HaoranAlphaCrop,
        "HaoranAlphaRestore": HaoranAlphaRestore,
        "PureColorDetector": PureColorDetector,
    })

# ============================================================
# NODE_DISPLAY_NAME_MAPPINGS
# ============================================================

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageFillToMask": "图片填充到蒙版",
    "HaoranTransparentCrop": "Haoran图片透明裁剪",
    "HaoranTextImage": "Haoran文字图片",
    "ImageStitch": "Haoran 高级图片拼接",
    "HaoranMultiStitch": "Haoran多图拼接覆盖",
    "HaoranRotatePro": "Haoran 旋转 Pro",
    "HaoranSmartResize": "Haoran 智能缩放",
    "HaoranRoundCorner": "Haoran圆角处理",
    "HaoranDoubaoT2I": "Haoran豆包文生图",
    "HaoranJsonValue": "Haoran JSON 取值",
    "HaoranPythonRunner": "Haoran Python 执行",
    "HaoranImageToVideo": "Haoran图片转视频",
    "HaoranTimestampOffset": "Haoran时间戳偏移",
    "HaoranVideoPreview": "Haoran视频预览",
    "HaoranAudioSplit": "Haoran音频分割",
    "HaoranASRTimestampCollect": "Haoran ASR时间戳收集合并",
    "HaoranAudioDuration": "Haoran音频时长",
    "HaoranAudioMixer": "Haoran音频合并",
    "HaoranCodingPlan": "Haoran阿里云CodingPlan",
    "HaoranBailianChat": "Haoran百炼对话",
    "HaoranCatPodcast": "Haoran播客动画拼接",
    "HaoranDynamicLayerCompositor": "Haoran动态图层拼合",
    "HaoranFrameSequenceLoader": "Haoran加载序列帧",
    "HaoranFrameSequenceResize": "Haoran序列帧缩放",
    "HaoranFrameSequenceLoop": "Haoran序列帧循环",
    "HaoranMediaCrop": "Haoran视频裁剪",
}
if _COLORAIDE_OK:
    NODE_DISPLAY_NAME_MAPPINGS["HaoranHex2OKLCH"] = "Haoran Hex→OKLCH"
    NODE_DISPLAY_NAME_MAPPINGS["HaoranOKLCHAdjust"] = "Haoran OKLCH 调整"

if _FUNASR_OK:
    NODE_DISPLAY_NAME_MAPPINGS.update({
        "HaoranFunasrLoader": "Haoran FunASR加载器",
        "HaoranFunasrTranscriber": "Haoran FunASR识别",
        "HaoranFunasrPunctuation": "Haoran FunASR标点恢复",
        "HaoranFunasrSyncFrames": "Haoran FunASR帧同步",
    })

if _AGG_OK:
    NODE_DISPLAY_NAME_MAPPINGS.update({
        "Aggregator_APIConfig": "Aggregator API Config",
        "Aggregator_TextChat": "Aggregator Text Chat",
        "Aggregator_ImageGenerate": "Aggregator Image Generate",
        "Aggregator_ImageEdit": "Aggregator Image Edit",
        "Aggregator_AliyunOutpainting": "阿里云扩图",
        "Aggregator_SimpleConfig": "简易配置(模型/域名/AK)",
        "Aggregator_ImageUnderstand": "Aggregator Image Understand",
        "Aggregator_VideoGenerate": "Aggregator Video Generate",
    })

if _GEMINI_IMG_OK:
    NODE_DISPLAY_NAME_MAPPINGS.update({
        "HaoranGeminiText2Image": "Gemini 文生图 (Haoran)",
        "HaoranGeminiImage2Image": "Gemini 图生图 (Haoran)",
    })

if _WANX_OK:
    NODE_DISPLAY_NAME_MAPPINGS.update({
        "HaoranWanxAPILoader": "Haoran API配置（阿里云）",
        "HaoranOSSConfig": "Haoran OSS配置",
        "HaoranWanxImageEdit": "Haoran 万相图像编辑",
        "HaoranWanxPromptHelper": "Haoran 万相提示词助手",
        "HaoranQwenImageEdit": "Haoran Qwen图像编辑",
        "HaoranQwenMultiImageEdit": "Haoran Qwen多图融合",
        "HaoranOutPainting": "Haoran 画面扩展",
        "HaoranImageErase": "Haoran 图像擦除补全",
        "HaoranInpainting": "Haoran 图像局部重绘",
        "HaoranTextMutualExclusion": "Haoran 文本互斥判定器",
        "HaoranVolcAPIConfig": "Haoran 火山引擎API配置",
        "HaoranVolcInpaintErase": "Haoran 火山涂抹消除",
        "HaoranVolcInpaintEdit": "Haoran 火山涂抹编辑",
        "HaoranVolcOutpainting": "Haoran 火山智能扩图",
        "HaoranGCPAPIConfig": "Haoran GCP Imagen配置",
        "HaoranImagenInsertObject": "Haoran Imagen 插入对象",
        "HaoranImagenRemoveObject": "Haoran Imagen 移除对象",
        "HaoranImagenOutpaint": "Haoran Imagen 扩绘扩图",
        "HaoranImagenReplaceBackground": "Haoran Imagen 替换背景",
        "HaoranGeminiAPIConfig": "Haoran Gemini API配置",
        "HaoranAIStudioConfig": "Haoran AI Studio 配置",
        "HaoranGeminiImageGenerate": "Haoran Gemini 图像生成",
        "HaoranGeminiImageEdit": "Haoran Gemini 图像编辑",
        "HaoranGeminiMultiRefEdit": "Haoran Gemini 多图参考",
        "HaoranMaskToStroke": "Haoran SDF遮罩描边",
        "HaoranAlphaCrop": "haoran图片透明区域裁剪",
        "HaoranAlphaRestore": "haoran图片透明区域还原",
        "PureColorDetector": "haoran纯色检测器",
    })

WEB_DIRECTORY = "./web"

# 启动时后台清理播客动画拼接节点的残留临时目录（不阻塞加载）
import threading as _threading
from .haoran_cat_podcast import cleanup_stale_temp_dirs as _cleanup_catpodcast
_threading.Thread(target=_cleanup_catpodcast, daemon=True).start()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
