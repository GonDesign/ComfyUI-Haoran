# 爽看礼包节点补充包 — 设计逻辑与开发说明

> **版本**: v2.0 | **最后更新**: 2026-03-18

本文档供 AI 或开发者读取，用于在本包内**无缝扩展/修改节点**。遵循现有结构即可保持风格一致、避免破坏已有功能。

---

## 1. 目录与角色

```
爽看礼包节点补充包/
├── __init__.py              # 入口：注册节点到 ComfyUI（含依赖兜底逻辑）
├── install.py               # ComfyUI Manager 安装/更新时自动执行，安装 requirements.txt
├── requirements.txt        # Python 依赖列表（coloraide、imageio-ffmpeg、httpx、oss2、google-auth 等）
├── nodes.py                 # 兼容层：仅 re-export，便于 from .nodes import XXX
├── utils.py                 # 公共工具：图像/蒙版/裁剪/混合等，无节点逻辑
├── image_fill_to_mask.py    # 节点模块：图片填充到蒙版
├── haoran_transparent_crop.py  # 节点模块：Haoran图片透明裁剪
├── haoran_text_image.py     # 节点模块：Haoran文字图片
├── image_stitch.py          # 节点模块：Haoran 高级图片拼接
├── multi_image_stitch.py   # 节点模块：Haoran多图拼接覆盖
├── haoran_rotate_pro.py    # 节点模块：Haoran 旋转 Pro
├── haoran_smart_resize.py  # 节点模块：Haoran 智能缩放 (Smart Resize)
├── haoran_round_corner.py  # 节点模块：Haoran圆角处理
├── haoran_doubao_t2i.py    # 节点模块：Haoran豆包文生图（火山方舟 Seedream）
├── haoran_json_value.py    # 节点模块：Haoran JSON 取值
├── haoran_python_runner.py # 节点模块：Haoran Python 执行
├── haoran_hex2oklch.py     # 节点模块：Haoran Hex→OKLCH
├── haoran_oklch_adjust.py  # 节点模块：Haoran OKLCH 调整
├── haoran_image_to_video.py # 节点模块：Haoran图片转视频
├── haoran_timestamp_offset.py # 节点模块：Haoran时间戳偏移
├── haoran_video_preview.py # 节点模块：Haoran视频预览
├── haoran_audio_split.py  # 节点模块：Haoran音频分割
├── haoran_asr_timestamp_collect.py # 节点模块：Haoran ASR时间戳收集合并
├── haoran_audio_duration.py # 节点模块：Haoran音频时长
├── haoran_audio_mixer.py   # 节点模块：Haoran音频合并
├── haoran_coding_plan.py  # 节点模块：Haoran阿里云CodingPlan
├── haoran_bailian_chat.py # 节点模块：Haoran百炼对话（阿里云百炼 OpenAI Chat API）
├── haoran_funasr_loader.py      # 节点模块：Haoran FunASR加载器（Pipeline构建）
├── haoran_funasr_transcriber.py # 节点模块：Haoran FunASR识别（ASR推理+音频预处理）
├── haoran_funasr_punctuation.py # 节点模块：Haoran FunASR标点恢复
├── haoran_funasr_sync_frames.py # 节点模块：Haoran FunASR帧同步（时间戳→帧索引/字幕）
├── haoran_cat_podcast.py       # 节点模块：Haoran播客动画拼接（序列帧拼接+音频合成）
├── haoran_dynamic_layer_compositor.py # 节点模块：Haoran动态图层拼合（多图层/视频合成）
├── haoran_frame_sequence_loader.py    # 节点模块：Haoran加载序列帧（构建 FrameSequence + 预览）
├── haoran_frame_sequence_resize.py   # 节点模块：Haoran序列帧缩放（缩放 FrameSequence + 批次 IMAGE）
├── haoran_frame_sequence_loop.py    # 节点模块：Haoran序列帧循环（循环复制+末段变速匹配目标时长）
├── haoran_media_crop.py              # 节点模块：Haoran视频裁剪（物理级媒体裁剪，支持单图/序列帧/视频）
├── frame_sequence.py                  # 公共类型：FrameSequence 轻量序列帧描述对象
├── web/                     # 前端扩展（JS 视频播放器等）
│   └── js/
│       ├── haoran_video_preview.js
│       ├── haoran_dynamic_layer.js
│       └── haoran_frame_sequence_loader.js
├── aggregator/              # 子包：API 聚合连接器（8 节点，来自 ComfyUI-Aggregator-Connector）
│   ├── __init__.py          # 仅 re-export 节点类
│   ├── client/              # API 客户端（providers/common, grok, gemini, gpt）
│   ├── nodes/               # 8 个节点文件
│   └── utils/               # 工具函数（errors, logging, validators, image_io, video_io）
├── gemini_image/            # 子包：Gemini 文生图/图生图（2 节点，来自 ComfyUI-HaoranGeminiImage）
│   ├── __init__.py          # 仅 re-export 节点类
│   ├── gemini_nodes.py      # 节点类
│   └── gemini_client.py     # API 客户端
├── wanx/                    # 子包：万相编辑+火山引擎+GCP+Gemini（28 节点，来自 ComfyUI-HaoranWanxImageEdit）
│   ├── __init__.py          # 仅 re-export 节点类
│   ├── wanx_image_edit.py   # 主节点文件（含大部分节点类）
│   ├── mask_stroke.py       # HaoranMaskToStroke
│   ├── alpha_crop.py        # HaoranAlphaCrop, HaoranAlphaRestore
│   ├── pure_color_detector.py # PureColorDetector
│   ├── api_client.py, volc_client.py, gcp_client.py, gemini_client.py  # API 客户端
│   └── utils.py, text_image.py, image_stitch.py  # 工具模块
├── PACKAGE_DESIGN.md        # 本设计说明（给 AI 读）
└── 节点设计方案/             # 各节点功能设计（按设计实现/Review）
    ├── 1.图片填充到蒙版.txt
    ├── 2.图片透明裁剪.txt
    ├── 3.文字图像.txt
    ├── 4.图像拼接.txt
    ├── 5.多图拼接.txt
    ├── 6.haoran旋转pro.txt
    ├── 7.haoran图像缩放.txt
    ├── 8.haoran圆角处理.txt
    ├── 9.豆包文生图.txt
    ├── 10.Json取值.txt
    ├── 11.python执行.txt
    ├── 12.Hex2LCH.txt
    ├── 13.图片拼接为视频.txt
    ├── 14.音频分割与时间戳自动合并.txt
    ├── 15.音频时长计算.txt
    ├── 16.音频自动合并.txt
    ├── 17.阿里云CodingPlan.txt
    ├── 18.ComfyUI_百炼API节点产品文档_v1.txt
    ├── 19.FunAsr.txt
    ├── 20.播客动画拼接插件.txt
    ├── 21.动态图层拼合.txt
    └── 24.序列帧循环.txt
```

**各文件职责**：

- **`__init__.py`**：ComfyUI 只认这里的 `NODE_CLASS_MAPPINGS`、`NODE_DISPLAY_NAME_MAPPINGS` 和 `WEB_DIRECTORY`。文件**最顶部**为依赖兜底逻辑（见第 2 节）；从各节点模块导入类并写入这两个字典；`WEB_DIRECTORY = "./web"` 告诉 ComfyUI 加载前端 JS 扩展；**新增节点时必须在此注册**。
- **`install.py`**：ComfyUI Manager 在启动时检测到本包为新安装/有更新时执行。内部用 `sys.executable` 调用 `pip install -r requirements.txt`，确保依赖装到 ComfyUI 所在环境。执行失败时用 try-except 包裹，不抛异常避免启动崩溃。手动 git pull 更新后，需重启 ComfyUI 才会触发。
- **`requirements.txt`**：列出本包额外 Python 依赖。新增依赖时在此追加一行，并在 `__init__.py` 兜底逻辑中按需加入 import 检测与条件注册。
- **`nodes.py`**：薄兼容层，仅从各节点模块 re-export 类，不写业务逻辑。
- **子包（`aggregator/`、`gemini_image/`、`wanx/`）**：从独立插件合并而来的节点包。每个子包的 `__init__.py` 仅 re-export 节点类，主 `__init__.py` 用 try/except 条件导入，缺少依赖时跳过注册对应节点但不崩溃。子包内部文件**不做修改**，保持与原插件完全一致。
- **`utils.py`**：所有节点共用的纯函数（PIL/NumPy/Torch、bbox、混合等）。**新节点应优先复用这里的函数，避免重复实现。** 变更规则见第 7.5 节。
- **节点模块（如 `haoran_audio_split.py`）**：一个文件只负责一个节点类（或强关联的一组辅助函数）；通过 `from . import utils` 使用公共工具。**修改某节点时只改对应文件。**

---

## 2. 依赖自动安装机制

为保证用户无论以何种方式安装本包（Manager 安装、手动拷贝等），所需 Python 依赖都能被安装，采用**双机制互为备份**：

1. **install.py**  
   ComfyUI Manager 在启动时检测到本包为新安装/有更新时执行。职责：读取同目录 `requirements.txt`，用 **`sys.executable`**（当前 Python）执行 `pip install -r requirements.txt`。必须用 `sys.executable` 而非直接调用 `pip`，否则可能装到系统 Python。执行过程用 try-except 包裹，失败时仅打印提示，不抛异常，避免 ComfyUI 启动崩溃。

2. **__init__.py 兜底**  
   在 `__init__.py` **最顶部、所有节点 import 之前**：逐一尝试 import requirements.txt 中的**所有关键依赖**（如 `coloraide`、`imageio_ffmpeg`），**任一**缺失即用 `subprocess` + `sys.executable` 执行 `pip install -r requirements.txt`，再重试 import。若仍失败则打印清晰错误提示（请用户手动执行 `pip install -r requirements.txt`），**不抛异常**；同时不注册依赖该库的节点（如 HaoranHex2OKLCH、HaoranOKLCHAdjust），其余节点照常加载。

**规范**：  
- 新增依赖时在 `requirements.txt` 追加一行。  
- 若某节点强依赖该库，在 `__init__.py` 兜底逻辑中对该库做 import 检测，通过后再 `from .xxx import Xxx` 并加入 `NODE_CLASS_MAPPINGS` / `NODE_DISPLAY_NAME_MAPPINGS`。  
- 节点模块内**不再**做「依赖不可用则输出黑色/占位」分支，直接 `from coloraide import Color` 等；依赖由包入口保证。

---

## 3. 新增节点的标准流程

1. **阅读设计**：在 `节点设计方案/` 下找到或新建对应 txt（格式见第 20 节），明确 I/O、参数、核心逻辑与边界情况。
2. **新建节点模块**：在包根目录新建 `haoran_xxx.py`（小写+下划线），一个文件一个节点类。
3. **实现节点类**：
   - 使用 `from . import utils`，能用 utils 的都用，避免重复造轮子。
   - 类名用 PascalCase（如 `HaoranAudioSplit`）。
   - 端口名称、参数名、RETURN_NAMES **尽量使用中文**。
   - `CATEGORY = "昊然"`。
4. **注册**：在 `__init__.py` 中：
   - `from .haoran_xxx import HaoranXxx`
   - 在 `NODE_CLASS_MAPPINGS` 里加一项（key 通常与类名一致）。**key 一旦发布永不修改**（见第 12.1 节）。
   - 在 `NODE_DISPLAY_NAME_MAPPINGS` 里加中文显示名（`"Haoran xxx"`）。
5. **兼容层**：在 `nodes.py` 中增加 `from .haoran_xxx import HaoranXxx` 并加入 `__all__`。
6. **同步文档**：更新本文件（PACKAGE_DESIGN.md）的目录树、节点对应表。

---

## 4. 节点类约定（ComfyUI 规范）

### 4.1 必需类属性

| 属性 | 说明 | 示例 |
|------|------|------|
| `INPUT_TYPES(cls)` | 返回 `{"required": {...}, "optional": {...}}` | 见下方详解 |
| `RETURN_TYPES` | 输出类型元组 | `("IMAGE", "STRING")` |
| `RETURN_NAMES` | 输出显示名元组，**用中文** | `("图片", "文本")` |
| `FUNCTION` | 执行方法名字符串 | `"split"` |
| `CATEGORY` | 本包统一 `"昊然"` | `"昊然"` |

> **⚠️ 关键约束**：`NODE_CLASS_MAPPINGS` 中的 key（通常与类名一致）是 ComfyUI 工作流序列化的**唯一标识**。一旦发布，**永不修改**。详见第 12.1 节。

### 4.2 可选类属性

| 属性 | 说明 | 使用场景 |
|------|------|----------|
| `DESCRIPTION` | 字符串，节点整体功能的**中文描述**，在 ComfyUI 节点信息面板中显示 | 所有节点都应添加 |
| `OUTPUT_IS_LIST` | 元组，标记哪些输出是列表；ComfyUI 会对下游节点**逐项迭代执行** | 音频分割输出多段 |
| `INPUT_IS_LIST` | 布尔值 `True`；声明本节点**收集全部迭代结果**为列表后执行一次 | 时间戳收集合并 |
| `OUTPUT_NODE` | 布尔值 `True`；标记为终端节点（如预览、保存），即使无下游连线也会执行 | 视频预览 |

### 4.3 INPUT_TYPES 常用写法

```python
@classmethod
def INPUT_TYPES(cls):
    return {
        "required": {
            "图片": ("IMAGE", {"tooltip": "ComfyUI 标准图片输入"}),
            "数量": ("INT", {"default": 1, "min": 1, "max": 100, "tooltip": "处理数量"}),
            "比例": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "缩放比例"}),
            "启用": ("BOOLEAN", {"default": True, "tooltip": "是否启用此功能"}),
            "模式": (["选项A", "选项B"], {"default": "选项A", "tooltip": "选择处理模式"}),
        },
        "optional": {
            "外部值": ("FLOAT", {"default": 0.5, "forceInput": True, "tooltip": "从上游节点接收的值"}),
        },
    }
```

**常用参数字典属性**：

| 属性 | 说明 |
|------|------|
| `tooltip` | 鼠标悬浮时显示的提示文字（绿色浮窗），**所有端口和参数都应添加** |
| `forceInput: True` | optional 的 FLOAT/INT/STRING 渲染为连线端口而非 widget 滑块，需要从上游接线时必须加 |
| `multiline: True` | STRING 类型渲染为多行文本框 |
| `default` | 默认值 |
| `min` / `max` / `step` | INT/FLOAT 的范围和步进 |

### 4.4 执行方法

参数名与 `INPUT_TYPES` 的 key 一致（中文参数名完全支持）。返回值与 `RETURN_TYPES` 顺序一致。

```python
def split(self, 音频: dict, 分段时长: int):
    # ... 处理逻辑 ...
    return (audio_chunks, durations)
```

若需向前端 UI 传递额外信息（如预览）：
```python
return {"ui": {"videos": [video_info]}, "result": (out1, out2)}
```

---

## 5. 数据类型约定

### 5.1 ComfyUI 标准类型

| 类型 | Python 表示 | 说明 |
|------|------------|------|
| **IMAGE** | `torch.Tensor (B, H, W, 3)` | RGB，数值 0..1 float。Alpha 通道通过 MASK 端口单独传递；节点内部处理 RGBA 时自行合并/拆分，对外端口保持 IMAGE=RGB + MASK=Alpha |
| **MASK** | `torch.Tensor (B, H, W)` | 数值 0..1。若收到 `(B, H, W, 1)` 需 `squeeze(-1)` 后再处理 |
| **AUDIO** | `dict {"waveform": Tensor(1, C, S), "sample_rate": int}` | C=声道数，S=采样数 |
| **STRING** | `str` | 文本 |
| **INT** / **FLOAT** / **BOOLEAN** | `int` / `float` / `bool` | 标量 |

### 5.2 本包自定义类型

| 类型 | Python 表示 | 说明 | 使用节点 |
|------|------------|------|----------|
| **HAORAN_VIDEO** | `dict {"filename": str, "subfolder": str, "type": "output"}` | 视频文件引用，配合 `/view` 端点 | 图片转视频 → 视频预览 |
| **CROP_DATA** | `list of (x, y, w, h)` | 裁剪区域，兼容 Impact Pack | 透明裁剪 |
| **FUNASR_PIPELINE** | FunASR `AutoModel` 实例 | ASR + VAD 一体化推理 Pipeline | FunASR加载器 → FunASR识别 |
| **FUNASR_PUNC** | FunASR `AutoModel` 实例 | 标点恢复模型（ct-punc），可为 None | FunASR加载器 → FunASR标点恢复 |
| **ASR_TIMESTAMPS** | `dict {"segments": [...], "has_word_timestamps": bool, "total_duration_ms": float}` | 结构化时间戳，含字/段级信息 | FunASR识别 → FunASR帧同步 |
| **FRAME_SEQUENCE** | `FrameSequence` 实例（`frame_sequence.py`） | 轻量序列帧描述对象，仅存路径列表(~KB 级)，通过 `get_frame(i)` 按需读取像素 | 加载序列帧 → 动态图层拼合 |

> 接收自定义类型的节点必须在执行方法开头做 Schema 校验，详见第 15 节。

### 5.3 时间戳 JSON 格式

本包多个节点共用的时间戳传递格式（以 STRING 类型传输）：

```json
[
  [0.0, 32.08, "第一段文字"],
  [32.08, 59.12, "第二段文字"],
  [180.0, 195.5, "第三段文字"]
]
```

- `item[0]`: start 秒，`item[1]`: end 秒，`item[2]`: 文字（可选）
- 下游节点（如图片转视频）只读取 `item[0]` 和 `item[1]`，第三个元素向后兼容
- 由 ASR 时间戳收集合并节点生成，手动偏移节点也使用此格式

---

## 6. 列表迭代机制（OUTPUT_IS_LIST / INPUT_IS_LIST）

这是 ComfyUI 实现"分割 → 逐段处理 → 收集合并"工作流的核心机制，本包在音频分割流程中大量使用。

### 工作原理

```
[节点A: OUTPUT_IS_LIST]  →  [节点B: 普通]  →  [节点C: INPUT_IS_LIST]
     输出列表 [x1,x2,x3]     被调用3次          收集全部结果后调用1次
```

1. **OUTPUT_IS_LIST = (True, True)**：节点返回的 Python list 被 ComfyUI 视为多个数据项，驱动下游节点**逐项迭代执行**
2. **普通节点**（无特殊声明）：在迭代中被调用 N 次，每次收到列表中的一项
3. **INPUT_IS_LIST = True**：等所有迭代完成后，将全部结果**收集为列表**传入，只执行一次

### 本包实战示例

```
[Haoran音频分割]  ─音频段─→  [Subtitle QwenASR]  ─SUBTITLES─→  [Haoran ASR时间戳收集合并]
 OUTPUT_IS_LIST          被自动迭代N次              INPUT_IS_LIST，收集N段后合并
```

- 音频分割输出 N 段音频 → ComfyUI 自动对 ASR 节点迭代 N 次（每次只处理一段，不爆显存）
- 收集合并节点等全部迭代完成后，一次性收到 N 个时间戳字符串 + N 个段时长，合并输出

### 开发注意事项

- `INPUT_IS_LIST = True` 时，执行方法的**所有参数都变成 list**（包括标量 widget），需用 `val[0] if isinstance(val, list)` 取值
- `OUTPUT_IS_LIST` 的返回值必须是 Python list，不能是 tuple
- 普通显示节点（如 ShowText）在迭代中只显示最后一次的结果，完整数据需在 INPUT_IS_LIST 节点的输出端查看

---

## 7. utils.py 公共函数与 API 稳定性

以下为**公共 API**，新节点应通过 `from . import utils` 调用，避免复制粘贴实现。

### 7.1 张量 ↔ PIL / NumPy（0..1 float）

- **`utils.tensor_to_pil_image(tensor)`**：单张图 tensor `(H, W, C)` 0..1 → PIL Image
- **`utils.pil_to_numpy_float(pil_image)`**：PIL → NumPy float32 `(H, W, C)` 0..1
- **`utils.ensure_rgba(pil_image)`**：保证 PIL 为 RGBA
- **`utils.resize_pil(pil_image, width, height, interpolation="Lanczos")`**：缩放

### 7.2 色彩空间（NumPy 0..1）

- **`utils.srgb_to_linear(rgb)`** / **`utils.linear_to_srgb(rgb)`**：合成时先用线性空间再转回 sRGB

### 7.3 蒙版 / 区域

- **`utils.compute_bbox(mask)`**：返回 `(x, y, w, h)` 或 `None`
- **`utils.compute_largest_bbox(mask)`**：仅取最大连通区域
- **`utils.compute_mask_angle(mask)`**：PCA 估计主方向角度
- **`utils.compute_alpha_bbox(alpha, threshold)`**：返回 `(x_min, y_min, x_max, y_max)` 或 `None`
- **`utils.compute_alignment_offset(alignment, target_w, target_h, new_w, new_h)`**：对齐偏移
- **`utils.compute_weighted_centroid(image_rgba)`**：加权质心

### 7.4 合成与几何

- **`utils.blend_over(background_rgba, source_rgba, mask_alpha, alpha_blend)`**：Alpha 合成
- **`utils.expand_to_size(min_v, max_v, target_size, limit)`**：中心扩展区间
- **`utils.pad_to_size(image, target_h, target_w)`**：右下补零对齐尺寸

### 7.5 API 稳定性契约

`utils.py` 中上述已列出的函数视为**稳定公共 API**，所有顶层节点均依赖。变更时必须遵守以下规则：

| 变更类型 | 规则 |
|---------|------|
| **修改已有函数签名** | 禁止直接改参数名/参数顺序/返回值格式 |
| **扩展已有函数** | 新增参数必须带默认值（向后兼容） |
| **废弃函数** | 保留原函数体，内部代理到新函数，加 `print("[utils] Warning: xxx() 已废弃，请改用 yyy()")` |
| **新增函数** | 无限制，但需在本节（7.1–7.4）同步更新函数列表 |

---

## 8. 已实现节点与设计文档对应关系

| 节点类名 | 显示名 | 模块文件 | 设计文档 |
|---------|--------|----------|----------|
| ImageFillToMask | 图片填充到蒙版 | image_fill_to_mask.py | 节点设计方案/1.图片填充到蒙版.txt |
| HaoranTransparentCrop | Haoran图片透明裁剪 | haoran_transparent_crop.py | 节点设计方案/2.图片透明裁剪.txt |
| HaoranTextImage | Haoran文字图片 | haoran_text_image.py | 节点设计方案/3.文字图像.txt |
| ImageStitch | Haoran 高级图片拼接 | image_stitch.py | 节点设计方案/4.图像拼接.txt |
| HaoranMultiStitch | Haoran多图拼接覆盖 | multi_image_stitch.py | 节点设计方案/5.多图拼接.txt |
| HaoranRotatePro | Haoran 旋转 Pro | haoran_rotate_pro.py | 节点设计方案/6.haoran旋转pro.txt |
| HaoranSmartResize | Haoran 智能缩放 | haoran_smart_resize.py | 节点设计方案/7.haoran图像缩放.txt |
| HaoranRoundCorner | Haoran圆角处理 | haoran_round_corner.py | 节点设计方案/8.haoran圆角处理.txt |
| HaoranDoubaoT2I | Haoran豆包文生图 | haoran_doubao_t2i.py | 节点设计方案/9.豆包文生图.txt |
| HaoranJsonValue | Haoran JSON 取值 | haoran_json_value.py | 节点设计方案/10.Json取值.txt |
| HaoranPythonRunner | Haoran Python 执行 | haoran_python_runner.py | 节点设计方案/11.python执行.txt |
| HaoranHex2OKLCH | Haoran Hex→OKLCH | haoran_hex2oklch.py | 节点设计方案/12.Hex2LCH.txt |
| HaoranOKLCHAdjust | Haoran OKLCH 调整 | haoran_oklch_adjust.py | 节点设计方案/12.Hex2LCH.txt |
| HaoranImageToVideo | Haoran图片转视频 | haoran_image_to_video.py | 节点设计方案/13.图片拼接为视频.txt |
| HaoranTimestampOffset | Haoran时间戳偏移 | haoran_timestamp_offset.py | 节点设计方案/13.图片拼接为视频.txt |
| HaoranVideoPreview | Haoran视频预览 | haoran_video_preview.py + web/js/ | 节点设计方案/13.图片拼接为视频.txt |
| HaoranAudioSplit | Haoran音频分割 | haoran_audio_split.py | 节点设计方案/14.音频分割与时间戳自动合并.txt |
| HaoranASRTimestampCollect | Haoran ASR时间戳收集合并 | haoran_asr_timestamp_collect.py | 节点设计方案/14.音频分割与时间戳自动合并.txt |
| HaoranAudioDuration | Haoran音频时长 | haoran_audio_duration.py | 节点设计方案/15.音频时长计算.txt |
| HaoranAudioMixer | Haoran音频合并 | haoran_audio_mixer.py | 节点设计方案/16.音频自动合并.txt |
| HaoranCodingPlan | Haoran阿里云CodingPlan | haoran_coding_plan.py | 节点设计方案/17.阿里云CodingPlan.txt |
| HaoranBailianChat | Haoran百炼对话 | haoran_bailian_chat.py | 节点设计方案/18.ComfyUI_百炼API节点产品文档_v1.txt |
| HaoranFunasrLoader | Haoran FunASR加载器 | haoran_funasr_loader.py | 节点设计方案/19.FunAsr.txt |
| HaoranFunasrTranscriber | Haoran FunASR识别 | haoran_funasr_transcriber.py | 节点设计方案/19.FunAsr.txt |
| HaoranFunasrPunctuation | Haoran FunASR标点恢复 | haoran_funasr_punctuation.py | 节点设计方案/19.FunAsr.txt |
| HaoranFunasrSyncFrames | Haoran FunASR帧同步 | haoran_funasr_sync_frames.py | 节点设计方案/19.FunAsr.txt |
| HaoranCatPodcast | Haoran播客动画拼接 | haoran_cat_podcast.py | 节点设计方案/20.播客动画拼接插件.txt |
| HaoranDynamicLayerCompositor | Haoran动态图层拼合 | haoran_dynamic_layer_compositor.py + web/js/haoran_dynamic_layer.js | 节点设计方案/21.动态图层拼合.txt |
| HaoranFrameSequenceLoader | Haoran加载序列帧 | haoran_frame_sequence_loader.py + frame_sequence.py + web/js/haoran_frame_sequence_loader.js | 节点设计方案/22.加载序列帧.txt |
|| HaoranFrameSequenceResize | Haoran序列帧缩放 | haoran_frame_sequence_resize.py | — |
|| HaoranFrameSequenceLoop | Haoran序列帧循环 | haoran_frame_sequence_loop.py | 节点设计方案/24.序列帧循环.txt |
|| HaoranMediaCrop | Haoran视频裁剪 | haoran_media_crop.py | 节点设计方案/23.视频裁剪.txt |

### 子包：aggregator/（8 节点 — 来自 ComfyUI-Aggregator-Connector）

| 节点类名 | 显示名 | 模块文件 |
|---------|--------|----------|
| Aggregator_APIConfig | Aggregator API Config | aggregator/nodes/config_node.py |
| Aggregator_SimpleConfig | 简易配置(模型/域名/AK) | aggregator/nodes/simple_config_node.py |
| Aggregator_TextChat | Aggregator Text Chat | aggregator/nodes/chat_node.py |
| Aggregator_ImageGenerate | Aggregator Image Generate | aggregator/nodes/image_generate_node.py |
| Aggregator_ImageEdit | Aggregator Image Edit | aggregator/nodes/image_edit_node.py |
| Aggregator_AliyunOutpainting | 阿里云扩图 | aggregator/nodes/aliyun_outpaint_node.py |
| Aggregator_ImageUnderstand | Aggregator Image Understand | aggregator/nodes/image_understand_node.py |
| Aggregator_VideoGenerate | Aggregator Video Generate | aggregator/nodes/video_generate_node.py |

### 子包：gemini_image/（2 节点 — 来自 ComfyUI-HaoranGeminiImage）

| 节点类名 | 显示名 | 模块文件 |
|---------|--------|----------|
| HaoranGeminiText2Image | Gemini 文生图 (Haoran) | gemini_image/gemini_nodes.py |
| HaoranGeminiImage2Image | Gemini 图生图 (Haoran) | gemini_image/gemini_nodes.py |

### 子包：wanx/（28 节点 — 来自 ComfyUI-HaoranWanxImageEdit）

| 节点类名 | 显示名 | 模块文件 |
|---------|--------|----------|
| HaoranWanxAPILoader | Haoran API配置（阿里云） | wanx/wanx_image_edit.py |
| HaoranOSSConfig | Haoran OSS配置 | wanx/wanx_image_edit.py |
| HaoranWanxImageEdit | Haoran 万相图像编辑 | wanx/wanx_image_edit.py |
| HaoranWanxPromptHelper | Haoran 万相提示词助手 | wanx/wanx_image_edit.py |
| HaoranQwenImageEdit | Haoran Qwen图像编辑 | wanx/wanx_image_edit.py |
| HaoranQwenMultiImageEdit | Haoran Qwen多图融合 | wanx/wanx_image_edit.py |
| HaoranOutPainting | Haoran 画面扩展 | wanx/wanx_image_edit.py |
| HaoranImageErase | Haoran 图像擦除补全 | wanx/wanx_image_edit.py |
| HaoranInpainting | Haoran 图像局部重绘 | wanx/wanx_image_edit.py |
| HaoranTextMutualExclusion | Haoran 文本互斥判定器 | wanx/wanx_image_edit.py |
| HaoranVolcAPIConfig | Haoran 火山引擎API配置 | wanx/wanx_image_edit.py |
| HaoranVolcInpaintErase | Haoran 火山涂抹消除 | wanx/wanx_image_edit.py |
| HaoranVolcInpaintEdit | Haoran 火山涂抹编辑 | wanx/wanx_image_edit.py |
| HaoranVolcOutpainting | Haoran 火山智能扩图 | wanx/wanx_image_edit.py |
| HaoranGCPAPIConfig | Haoran GCP Imagen配置 | wanx/wanx_image_edit.py |
| HaoranImagenInsertObject | Haoran Imagen 插入对象 | wanx/wanx_image_edit.py |
| HaoranImagenRemoveObject | Haoran Imagen 移除对象 | wanx/wanx_image_edit.py |
| HaoranImagenOutpaint | Haoran Imagen 扩绘扩图 | wanx/wanx_image_edit.py |
| HaoranImagenReplaceBackground | Haoran Imagen 替换背景 | wanx/wanx_image_edit.py |
| HaoranGeminiAPIConfig | Haoran Gemini API配置 | wanx/wanx_image_edit.py |
| HaoranAIStudioConfig | Haoran AI Studio 配置 | wanx/wanx_image_edit.py |
| HaoranGeminiImageGenerate | Haoran Gemini 图像生成 | wanx/wanx_image_edit.py |
| HaoranGeminiImageEdit | Haoran Gemini 图像编辑 | wanx/wanx_image_edit.py |
| HaoranGeminiMultiRefEdit | Haoran Gemini 多图参考 | wanx/wanx_image_edit.py |
| HaoranMaskToStroke | Haoran SDF遮罩描边 | wanx/mask_stroke.py |
| HaoranAlphaCrop | haoran图片透明区域裁剪 | wanx/alpha_crop.py |
| HaoranAlphaRestore | haoran图片透明区域还原 | wanx/alpha_crop.py |
| PureColorDetector | haoran纯色检测器 | wanx/pure_color_detector.py |

合并后总节点数：32（顶层）+ 8（aggregator）+ 2（gemini_image）+ 28（wanx）= **70 个节点**

---

## 9. 命名规范

| 对象 | 格式 | 示例 |
|------|------|------|
| 模块文件名 | `haoran_功能描述.py`（小写下划线） | `haoran_audio_split.py` |
| 节点类名 | `Haoran功能描述`（PascalCase） | `HaoranAudioSplit` |
| NODE_CLASS_MAPPINGS key | 与类名一致，**一旦发布永不修改** | `"HaoranAudioSplit"` |
| 显示名 | `"Haoran中文描述"` | `"Haoran音频分割"` |
| INPUT_TYPES 端口名 | **中文** | `"音频"`, `"分段时长"`, `"时间单位"` |
| RETURN_NAMES | **中文** | `"音频段"`, `"段时长"` |
| 下拉菜单选项 | **中文** | `["分钟", "秒"]`, `["自动", "手动"]` |
| CATEGORY | 固定 `"昊然"` | — |

> 早期节点（ImageFillToMask、ImageStitch）未遵循 `Haoran` 前缀，属历史遗留，新增节点必须遵循。

**子包命名与分类策略**：

| 范围 | CATEGORY | 命名前缀 | 说明 |
|------|----------|---------|------|
| 顶层节点（新增） | `"昊然"` | `Haoran` 前缀必须 | 本包标准 |
| 顶层历史节点 | `"昊然"` | 部分无前缀（`ImageFillToMask` 等） | 保持不动，不做统一（见附录 A） |
| aggregator/ 子包 | 保持原包 CATEGORY | 保持原命名 | 子包内部文件不做修改 |
| gemini_image/ 子包 | 保持原包 CATEGORY | 保持原命名 | 子包内部文件不做修改 |
| wanx/ 子包 | 保持原包 CATEGORY | 保持原命名 | 子包内部文件不做修改 |

---

## 10. 日志与错误处理规范

### 日志格式

所有节点在控制台输出时使用统一前缀格式：

```python
_tag = "[Haoran音频分割]"
print(f"{_tag} 共 {n} 段, 总时长 {dur:.2f}s")
```

- 前缀为 `[节点显示名]`，方便用户在控制台中定位
- 关键步骤（输入诊断、处理结果、异常）都应打印
- Warning 级别加 `Warning:` 标记

### 错误处理原则

- **不让节点崩溃导致 ComfyUI 整体停止**：边界输入（空值、异常格式）用 try-except 或条件判断处理
- **降级优于报错**：如音频时长节点收到无效输入时输出 `0.0` 而非抛异常
- **清晰提示**：无法处理时 `print` 告诉用户具体原因，不要静默失败

---

## 11. UX 规范（用户体验）

### 11.1 中文描述全覆盖

| 位置 | 要求 | 示例 |
|------|------|------|
| `DESCRIPTION` 类属性 | **必填**，一句话描述节点功能 | `DESCRIPTION = "读取 JSON 匹配表，拼接序列帧动画并叠加音频，输出播客视频"` |
| `INPUT_TYPES` 每个端口 | **必须**添加 `"tooltip": "描述"` | `"帧率": ("INT", {"default": 30, "tooltip": "输出视频帧率，建议 24 或 30"})` |
| `RETURN_NAMES` | **必须**用中文 | `("视频路径", "预览图", "日志")` |
| 下拉菜单选项 | **必须**用中文 | `["覆盖", "自动编号"]` |

### 11.2 文件/文件夹路径输入

ComfyUI 原生 STRING 不提供文件选择器，但可通过以下方式优化体验：

1. **tooltip 中写明路径格式**：`"tooltip": "序列帧素材库根目录，内含 CAT-01~CAT-26 子文件夹（示例：D:/素材/cat_frames）"`
2. **前端 JS 扩展**（推荐迭代项）：为路径类 STRING 开发自定义 widget，点击按钮打开系统文件/文件夹选择器，需在 `web/js/` 下新增对应 JS 文件（规范见第 19 节）。
3. **支持拖拽**：在 tooltip 中提示「支持直接粘贴路径或从资源管理器拖入」。
4. **路径校验即时反馈**：在执行方法开头立即校验路径存在性，失败时给出**清晰的路径提示**（期望什么、实际收到什么）。

### 11.3 媒体输出预览

**规则**：凡是输出视频、图片、音频等媒体文件的节点，**必须**同时提供对应的预览端口。

| 输出类型 | 预览方案 | 实现方式 |
|---------|---------|---------|
| **视频文件** | 输出 `HAORAN_VIDEO` 端口 + 节点内联预览 | 使用 `folder_paths.get_save_image_path()` 保存到 output 目录，返回 `{"ui": {"videos": [video_info]}, "result": (...)}` 格式，同时输出 `HAORAN_VIDEO` 供下游 `Haoran视频预览` 节点连接 |
| **图片** | 输出 `IMAGE` 端口 | 可直接连 PreviewImage 等节点 |
| **音频** | 输出 `AUDIO` 端口 | 可连接音频播放节点 |

**HAORAN_VIDEO 输出格式**：
```python
video_info = {
    "filename": "podcast_output_00001.mp4",  # 文件名（相对 output 目录）
    "subfolder": "",                          # 子文件夹
    "type": "output",                         # 固定为 "output"
}
```

**节点内联预览**（同时通过 `ui` 返回让节点自身也能预览）：
```python
return {
    "ui": {"videos": [video_info]},
    "result": (video_path, video_info, preview_image, ...)
}
```

**不要让用户手动填输出目录**：统一使用 `folder_paths.get_output_directory()` 作为输出根目录；仅保留 `输出文件名` 和 `同名文件处理` 两个参数。

### 11.4 音视频时长智能对齐（变速匹配）

当节点需要将动画序列帧与音频合成时，视频总时长与音频时长可能不一致。采用**智能变速对齐策略**，通过调整最后一个片段的播放速度实现精确匹配。

#### 对齐算法

```
输入：
  cat_ids[]       — JSON 中的动作列表
  clip_duration   — 每个片段时长（帧数 / 帧率）
  audio_duration  — 音频总时长
  threshold       — 变速阈值（默认 3.0 秒）

计算：
  base_duration = len(cat_ids) × clip_duration
  diff = audio_duration - base_duration

分支：
  ① diff ≤ 0（视频 ≥ 音频）
     → 不增不减，FFmpeg -shortest 自动截断
     → 最终片段列表 = cat_ids，last_speed = 1.0

  ② 0 < diff ≤ threshold（小缺口，不加新片段）
     → 将最后一个片段减速，拉长 diff 秒
     → last_target_duration = clip_duration + diff
     → last_speed = clip_duration / last_target_duration （< 1，减速）
     → 最终片段列表 = cat_ids

  ③ diff > threshold（大缺口，加新片段 + 变速）
     → extra_count = round(diff / clip_duration)，至少 1
     → 追加 extra_count 个片段（复用最后一个 cat_id）
     → 重新计算 last_target_duration = audio_duration - (total_clips - 1) × clip_duration
     → last_speed = clip_duration / last_target_duration
     → 最终片段列表 = cat_ids + 追加片段
```

#### 变速安全限制

| 限制 | 值 | 说明 |
|------|------|------|
| 最低速率 | 0.5x（半速） | 低于此值动画过于缓慢，体验差 |
| 最高速率 | 2.0x（倍速） | 高于此值动画过于急促，看不清 |
| 超出范围 | 在日志中 Warning，但仍执行（clamp 到边界） | 极端情况不阻断 |

#### FFmpeg 实现

- **Track A（concat filter）**：对最后一个输入流使用 `setpts=PTS/{speed}` 过滤器
- **Track B（临时目录 image2）**：对最后一个片段做帧重采样（nearest-neighbor），计算目标帧数后按比例选取源帧

```python
# Track B 帧重采样示例
target_frames = round(last_target_duration * fps)
for j in range(target_frames):
    src_idx = min(int(j * original_frames / target_frames), original_frames - 1)
    # 链接/拷贝 source_frames[src_idx] → sequential frame
```

---

## 12. 版本兼容与废弃策略

### 12.1 核心不可变规则

- **`NODE_CLASS_MAPPINGS` 的 key 一旦发布，永不修改**。这是 ComfyUI 工作流序列化的唯一标识，修改意味着所有使用该节点的用户工作流失效且无法自动恢复。
- 类名可以在代码内部重构（通过别名映射），但对外的 Mapping key 必须保持不变。

### 12.2 端口变更规则

| 变更类型 | 处理方式 |
|---------|---------|
| 端口重命名 | 旧名保留为 optional hidden 输入，内部做映射转发，至少兼容一个大版本 |
| 端口类型变更 | 通过新增中间转换节点过渡，不直接改已有端口类型 |
| 新增 optional 端口 | 安全操作，无兼容风险，直接添加 |
| 删除端口 | 先降级为 hidden optional（兼容一个版本），再移除 |

### 12.3 节点废弃生命周期

当一个节点确实需要被废弃时，执行以下流程：

1. 旧节点类保留，`DESCRIPTION` 开头加 `"⚠️ 已废弃，请使用 [新节点名]"`
2. 旧节点 `CATEGORY` 改为 `"昊然/已废弃"`，从主菜单中隔离
3. 旧节点内部逻辑改为：打印迁移提示 → 调用新节点类的执行方法（代理模式）
4. 保留至少 2 个版本周期后，可移除旧类代码体（但 `NODE_CLASS_MAPPINGS` key 永久保留空壳映射）

---

## 13. 并发与线程安全

ComfyUI 在 queue 模式下可能并发执行多个工作流，且节点实例可能被复用。遵守以下规则：

- **节点类不应持有可变实例状态**（`self.xxx`）。所有中间数据使用执行方法的**局部变量**。
- **API 调用**：使用局部变量保存请求/响应，不在 `self` 上缓存中间结果。注意 API rate limit——并发场景下同一 API 节点可能被同时调用，应捕获 429/限流错误并给出清晰提示。
- **文件写入**：使用 `folder_paths.get_save_image_path()` 自带的计数器机制，或使用时间戳/UUID 生成唯一文件名，避免并发写入冲突。
- **GPU 资源**：长时间占用 GPU 的操作（如大模型推理）应尽快释放，不在 `self` 上持有 GPU tensor 引用。

---

## 14. API 密钥管理规范

### 14.1 顶层节点（新增节点必须遵循）

| 规则 | 说明 |
|------|------|
| 密钥通过 STRING 端口传入 | 使用 `forceInput: True`，不硬编码 |
| 支持环境变量回退 | 端口为 optional，tooltip 注明环境变量名（如 `HAORAN_DOUBAO_API_KEY`） |
| 环境变量命名 | 统一 `HAORAN_{服务名大写}_API_KEY` 格式 |
| 日志脱敏 | 禁止打印完整密钥，最多显示前 4 位 + `****` |
| 错误信息脱敏 | 异常消息中不得包含密钥值 |

### 14.2 子包节点

子包节点（aggregator/、gemini_image/、wanx/）保持原包的密钥管理方式不动（因为"子包内部文件不做修改"原则）。各子包现有的 API 配置节点（如 `HaoranWanxAPILoader`、`HaoranVolcAPIConfig`、`HaoranGCPAPIConfig`）按原设计运作。

---

## 15. 自定义类型 Schema 校验

本包定义了 5 种自定义类型（见第 5.2 节），它们以 `dict` 或 `list` 形式在节点间传递。为避免上游输出格式不符导致下游 `KeyError` 等无意义错误，遵守以下规则：

### 15.1 校验原则

- 接收自定义类型的节点，在执行方法**开头**做结构校验
- 校验失败时打印 `"[节点名] 输入的 XXX 格式不符：期望包含 key 'filename'，实际收到 {actual_keys}"`
- 校验失败后降级处理（输出空值/默认值），不抛异常

### 15.2 各类型必校验字段

| 自定义类型 | 必校验字段 |
|-----------|-----------|
| HAORAN_VIDEO | `filename`（str）、`type`（str，值为 `"output"`） |
| CROP_DATA | 是 list，每项为 `(x, y, w, h)` 四元组 |
| ASR_TIMESTAMPS | `segments`（list）、`has_word_timestamps`（bool） |
| FUNASR_PIPELINE | 非 None，且具有 `generate` 方法 |
| FUNASR_PUNC | 为 None 或具有 `generate` 方法 |
| FRAME_SEQUENCE | 具有 `get_frame`（callable）、`frame_count`（int）、`get_size`（callable）属性 |

### 15.3 建议实现

可在 `utils.py` 中新增校验辅助函数（如 `validate_haoran_video(data)`），节点调用时一行完成校验。新增函数需遵守第 7.5 节 API 稳定性契约。

---

## 16. 测试与验证规范

### 16.1 按输入类型的最小验证矩阵

新节点开发完成后，必须按以下矩阵逐项验证：

| 输入类型 | 必测用例 |
|---------|---------|
| **IMAGE** | B=1 单图；B>1 批量（至少 B=2）；不同分辨率混合输入 |
| **MASK** | 全黑（无区域）；全白（全区域）；不规则形状 |
| **AUDIO** | 单声道；双声道；极短音频（<0.1s）；空 waveform |
| **STRING** | 空字符串；超长文本（>10000 字符）；含特殊字符（引号/换行/Unicode） |
| **文件路径** | 路径不存在；路径含空格/中文；文件为 0 字节 |
| **INT/FLOAT** | min 边界值；max 边界值；默认值 |

### 16.2 列表迭代节点附加验证

- **OUTPUT_IS_LIST 节点**：验证返回的 Python list 长度与预期一致，下游节点被正确迭代 N 次
- **INPUT_IS_LIST 节点**：验证执行方法收到的每个参数都是 list，长度与上游迭代次数一致
- **空列表输入**：确认不崩溃，输出合理的空值或提示

### 16.3 API 节点附加验证

- 有效密钥 + 正常请求：确认返回预期结果
- 无效密钥：确认给出清晰错误提示，不泄露密钥
- 网络超时：确认在合理时间内返回错误，不无限阻塞

---

## 17. 性能规范

### 17.1 CPU/GPU 转换策略

| 操作类型 | 策略 | 说明 |
|---------|------|------|
| PIL 文字渲染、圆角绘图 | **允许 CPU**（不可避免） | Pillow 只支持 CPU，操作前一次性转换，操作后一次性转回 |
| FFmpeg 视频合成 | **允许 CPU**（不可避免） | FFmpeg 读写文件，不操作 tensor |
| 纯数学变换（色彩空间、混合） | **优先 GPU** | 使用 `torch` 原生函数，不走 PIL/NumPy |
| 图像缩放 | **优先 GPU** | 使用 `torch.nn.functional.interpolate` 替代 `resize_pil`（若下游还要转回 tensor） |

**核心原则**：避免在 GPU → CPU → GPU 之间来回转换。如果一系列操作都需要 CPU（如 PIL 渲染 + 圆角处理），在最开始一次性转 CPU，全部处理完后一次性转回 GPU tensor。

### 17.2 其他性能要求

- **大图处理**：超过 4096×4096 的图片应在 tooltip 中提示可能耗时较长
- **批量处理**：B>1 时确保所有操作支持 batch 维度，不要用 for 循环逐张处理（除非操作本身不支持 batch）
- **API 节点超时**：设置合理超时时间（默认 60s），超时后打印包含请求 ID 的错误信息

---

## 18. 安全规范

### 18.1 代码执行节点

`HaoranPythonRunner` 允许执行任意 Python 代码，存在**真实的安全风险**：

- `DESCRIPTION` 中**必须**包含安全警告文字
- `tooltip` 中**必须**注明"仅供本地开发使用，不要在共享服务器上启用"
- 日志中打印执行的代码摘要（前 200 字符），便于事后审计

### 18.2 密钥保护

- API 密钥不得出现在日志、错误信息、UI 返回值（`{"ui": {...}}`）中
- 详见第 14 节 API 密钥管理规范

### 18.3 文件路径安全

- 接收用户输入路径的节点，应防止路径穿越攻击（`../` 跳出预期目录）
- 输出文件统一写入 `folder_paths.get_output_directory()` 返回的目录，不允许用户指定任意输出路径
- 读取文件时，对路径做基本合法性检查（不含 `..` 连续跳转）

---

## 19. 前端扩展开发规范

`web/js/` 目录存放前端 JS 扩展，`WEB_DIRECTORY = "./web"` 已在 `__init__.py` 中声明。

### 19.1 文件规范

| 项目 | 规范 |
|------|------|
| 文件命名 | `haoran_{功能}.js`（小写下划线） |
| 注册方式 | 通过 `app.registerExtension({ name: "Haoran.xxx", ... })` |
| 新增文件 | 放入 `web/js/` 后无需额外注册，ComfyUI 自动加载 |

### 19.2 开发注意事项

- 与后端通信使用 `/api/xxx` 或 ComfyUI 内置 WebSocket
- 注意深色/浅色主题兼容（使用 CSS 变量而非硬编码颜色）
- widget 自定义时需处理节点 resize 事件

---

## 20. 设计文档模板

`节点设计方案/*.txt` 是每个节点的功能设计文档。一个设计文档可能覆盖多个强关联节点（如 `12.Hex2LCH.txt` 同时覆盖 HaoranHex2OKLCH 和 HaoranOKLCHAdjust）。

### 新建设计文档时，至少包含以下内容：

```
1. 节点功能（一句话描述）
2. 输入端口
   - 端口名（中文）| 类型 | 必选/可选 | 说明
3. 输出端口
   - 端口名（中文）| 类型 | 说明
4. 核心逻辑
   - 算法流程 / API 调用方式 / 数据变换步骤
5. 边界情况
   - 空输入、异常格式、超大数据等的处理策略
6. 依赖说明
   - 需要哪些第三方库（需同步到 requirements.txt）
```

---

## 21. 开发速查清单（索引式，给 AI 用）

以下为**精简索引**，每条指向详述章节。AI 开发新节点时按此清单逐项对照。

| # | 规则 | 详见 |
|---|------|------|
| 1 | 端口名/参数名/RETURN_NAMES/下拉选项**必须中文**；`DESCRIPTION` **必填**中文；所有端口**必须**带 `tooltip` | §4.1, §11.1 |
| 2 | `CATEGORY = "昊然"`，即使设计文档写了其他分类名 | §4.1, §9 |
| 3 | 路径输入在 tooltip 给出格式示例和拖入提示；执行方法开头立即校验路径 | §11.2 |
| 4 | 输出视频必须同时输出 `HAORAN_VIDEO` 端口 + 节点内联预览；输出图片必须提供 `IMAGE` 端口 | §11.3 |
| 5 | 不暴露输出目录，统一 `folder_paths.get_output_directory()`；仅保留文件名和同名处理选项 | §11.3 |
| 6 | 合成音画的节点必须实现智能变速对齐策略 | §11.4 |
| 7 | 新增/修改节点后必须同步更新本文件（目录树、节点对应表、相关章节） | §8, §7.5 |
| 8 | 改节点只改对应 `haoran_*.py`；在 `utils.py` 增加函数需遵守 API 稳定性契约 | §7.5 |
| 9 | 新增节点严格按「3. 新增节点的标准流程」六步执行 | §3 |
| 10 | 不在 `nodes.py` 里写业务逻辑；不在节点文件里重复实现已有 utils 能力 | §1, §7 |
| 11 | 实现或 Review 时以 `节点设计方案/*.txt` 为准；新建设计文档按模板编写 | §20 |
| 12 | 依赖在 `requirements.txt` 声明 → `__init__.py` 兜底检测 → 节点模块直接 import | §2 |
| 13 | optional FLOAT/INT/STRING 需从上游接线时，必须加 `"forceInput": True` | §4.3 |
| 14 | 使用 OUTPUT_IS_LIST/INPUT_IS_LIST 时参照列表迭代规范 | §6 |
| 15 | **`NODE_CLASS_MAPPINGS` key 一旦发布永不修改** | §12.1 |
| 16 | 接收自定义类型的节点，执行方法开头做 Schema 校验 | §15 |
| 17 | API 节点禁止在日志中打印完整密钥 | §14, §18.2 |
| 18 | 节点类不持有可变实例状态，中间数据用局部变量 | §13 |
| 19 | IMAGE 对外端口为 RGB `(B,H,W,3)`；RGBA 在节点内部处理，Alpha 通过 MASK 端口传递 | §5.1 |

按此文档与目录结构开发，即可与本包现有节点无缝衔接、便于后续维护与扩展。

---

## 附录 A. 排除项（明确不做）

以下事项经评估后**明确决定不执行**，以避免不必要的破坏性变更或低 ROI 投入：

| 排除项 | 原因 |
|--------|------|
| **历史节点命名统一**（如将 `ImageFillToMask` 改为 `HaoranImageFillToMask`） | 修改 `NODE_CLASS_MAPPINGS` key 会导致所有使用该节点的用户工作流失效，代价远大于收益 |
| **子包节点命名/分类统一** | 子包内部文件不做修改原则；子包节点已有各自的用户群体和 CATEGORY |
| **`__init__.py` 依赖检测加缓存标记文件** | 引入新的故障模式——用户卸载依赖或切换虚拟环境后标记文件仍在，导致静默失败。当前 import 检测成本极低（毫秒级），无需优化 |
| **节点对应表自动化生成脚本** | 当前 65 节点规模手动维护可控；自动化脚本本身也需要维护，ROI 不高 |
