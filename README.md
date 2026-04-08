# ComfyUI-Haoran

> **ComfyUI 高级多媒体处理插件包** — 70 个节点，涵盖图像编辑、视频合成、音频处理、AI API 集成等全链路工作流

[![ComfyUI](https://img.shields.io/badge/ComfyUI-0.3.14+-blue)](https://github.com/comfyanonymous/ComfyUI)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-AGPL--3.0-orange)](LICENSE)
[![Nodes](https://img.shields.io/badge/Nodes-70-purple)](#节点列表)

---

## 功能特性

ComfyUI-Haoran 是一个综合性多媒体处理插件包，将图像处理、视频合成、音频编辑、AI 模型调用等多种能力集成到 ComfyUI 工作流中。

### 核心能力

- **图像处理**: 蒙版填充、透明裁剪、智能缩放、圆角处理、旋转、文字渲染、色彩空间转换
- **图像拼接**: 高级图片拼接、多图拼接覆盖、自动对齐
- **AI 图像生成**: 豆包文生图、Gemini 文生图/图生图、万相图像编辑、火山引擎、Google Imagen
- **视频处理**: 图片转视频、序列帧管理、动态图层合成、视频裁剪、帧循环
- **音频处理**: 音频分割、时长计算、音频合并、时间戳管理
- **语音识别**: FunASR 本地 ASR、标点恢复、帧同步
- **API 集成**: 阿里云百炼、Aggregator 多模型连接器（GPT/Gemini/Grok）
- **工具节点**: JSON 取值、Python 执行、OKLCH 色彩调整

---

## 安装说明

### 方式一：通过 ComfyUI Manager 安装（推荐）

1. 打开 ComfyUI Manager
2. 搜索 **ComfyUI-Haoran**
3. 点击安装
4. 重启 ComfyUI

### 方式二：手动安装

```bash
cd ComfyUI/custom_nodes/
git clone https://github.com/GonDesign/ComfyUI-Haoran.git
cd ComfyUI-Haoran
pip install -r requirements.txt
```

### 依赖说明

本插件依赖以下 Python 库（首次启动时会自动安装）：

| 类别 | 依赖 | 用途 |
|------|------|------|
| 图像处理 | Pillow, numpy, scipy, opencv-python | 图像读写、变换、合成 |
| 色彩空间 | coloraide | OKLCH 色彩转换 |
| 视频处理 | imageio-ffmpeg, torchaudio | 视频编码、音频处理 |
| API 客户端 | httpx, requests, oss2, PyJWT | 各 AI 平台 API 调用 |
| Google | google-auth, google-genai | Gemini / Imagen 服务 |
| 语音识别 | funasr (可选) | 本地 ASR 推理 |

> **注意**: `torch` 和 `torchaudio` 通常由 ComfyUI 环境自带，无需手动安装。

---

## 节点列表

本插件共 **70 个节点**，分为 4 大模块：

### 顶层节点（34 个）- 分类: `昊然`

#### 图像处理

| 节点名 | 功能说明 |
|--------|---------|
| 图片填充到蒙版 | 将图片填充到蒙版区域，支持缩放/对齐/裁剪 |
| Haoran图片透明裁剪 | 根据透明边界裁剪图片，去除多余透明区域 |
| Haoran文字图片 | 在透明背景上渲染文字，支持字体/大小/颜色设置 |
| Haoran 高级图片拼接 | 多图片智能拼接，支持对齐/混合/边缘融合 |
| Haoran多图拼接覆盖 | 多图网格拼接，支持覆盖/自动编号模式 |
| Haoran 旋转 Pro | 图像旋转，支持角度/中心点/插值模式 |
| Haoran 智能缩放 | 智能图像缩放，保持比例/适配目标尺寸 |
| Haoran圆角处理 | 图像圆角裁切，支持半径/抗锯齿 |

#### AI 图像生成

| 节点名 | 功能说明 |
|--------|---------|
| Haoran豆包文生图 | 调用火山方舟 Seedream API 生成图像 |
| Haoran Hex→OKLCH | 将十六进制颜色转换为 OKLCH 色彩空间值 |
| Haoran OKLCH 调整 | 在 OKLCH 色彩空间调整图片的亮度/色度/色相 |

#### 工具节点

| 节点名 | 功能说明 |
|--------|---------|
| Haoran JSON 取值 | 从 JSON 数据中提取指定路径的值 |
| Haoran Python 执行 | 安全执行 Python 代码（仅限本地开发） |
| Haoran阿里云CodingPlan | 调用阿里云 API 获取编程计划 |
| Haoran百炼对话 | 调用阿里云百炼 OpenAI Chat API |

#### 视频处理

| 节点名 | 功能说明 |
|--------|---------|
| Haoran图片转视频 | 将序列图片合成为 MP4 视频 |
| Haoran时间戳偏移 | 对时间戳数据进行整体偏移调整 |
| Haoran视频预览 | 预览输出目录中的视频文件 |
| Haoran加载序列帧 | 从文件夹加载序列帧，构建 FrameSequence 对象 |
| Haoran序列帧缩放 | 对 FrameSequence 进行批量缩放 |
| Haoran序列帧循环 | 循环复制序列帧，支持末段变速匹配目标时长 |
| Haoran视频裁剪 | 物理级媒体裁剪，支持单图/序列帧/视频 |
| Haoran动态图层拼合 | 多图层/视频动态合成，支持时间轴对齐 |

#### 音频处理

| 节点名 | 功能说明 |
|--------|---------|
| Haoran音频分割 | 将音频按时间段分割为多段 |
| Haoran ASR时间戳收集合并 | 收集多段 ASR 时间戳并合并 |
| Haoran音频时长 | 计算音频文件的时长 |
| Haoran音频合并 | 将多段音频合并为一段 |
| Haoran播客动画拼接 | 读取 JSON 配置，拼接序列帧动画并叠加音频 |

#### FunASR 语音识别（需安装 funasr 依赖）

| 节点名 | 功能说明 |
|--------|---------|
| Haoran FunASR加载器 | 加载 FunASR 模型，构建 ASR Pipeline |
| Haoran FunASR识别 | 执行语音识别，输出带时间戳的文本 |
| Haoran FunASR标点恢复 | 为 ASR 输出恢复标点 |
| Haoran FunASR帧同步 | 将时间戳同步到视频帧索引/字幕 |

---

### 子包: aggregator/（8 个节点）- API 聚合连接器

| 节点名 | 功能说明 |
|--------|---------|
| Aggregator API Config | 多模型 API 统一配置 |
| 简易配置(模型/域名/AK) | 快速配置模型参数 |
| Aggregator Text Chat | 多模型文本对话（GPT/Gemini/Grok） |
| Aggregator Image Generate | 多模型图像生成 |
| Aggregator Image Edit | 多模型图像编辑 |
| 阿里云扩图 | 阿里云图像扩展服务 |
| Aggregator Image Understand | 多模型图像理解 |
| Aggregator Video Generate | 多模型视频生成 |

---

### 子包: gemini_image/（2 个节点）- Gemini 文生图/图生图

| 节点名 | 功能说明 |
|--------|---------|
| Gemini 文生图 (Haoran) | 调用 Google Gemini API 生成图像 |
| Gemini 图生图 (Haoran) | 基于输入图像生成新图像 |

---

### 子包: wanx/（28 个节点）- 万相/火山/GCP/Gemini

#### 万相图像编辑

| 节点名 | 功能说明 |
|--------|---------|
| Haoran API配置（阿里云） | 阿里云万相 API 配置 |
| Haoran OSS配置 | 阿里云 OSS 存储配置 |
| Haoran 万相图像编辑 | 万相单图编辑 |
| Haoran 万相提示词助手 | 万相提示词优化工具 |
| Haoran Qwen图像编辑 | Qwen 图像编辑 |
| Haoran Qwen多图融合 | Qwen 多图融合编辑 |
| Haoran 画面扩展 | 万相画面扩展 |
| Haoran 图像擦除补全 | 万相图像擦除与补全 |
| Haoran 图像局部重绘 | 万相局部重绘 |
| Haoran 文本互斥判定器 | 文本互斥判定 |

#### 火山引擎

| 节点名 | 功能说明 |
|--------|---------|
| Haoran 火山引擎API配置 | 火山引擎 API 配置 |
| Haoran 火山涂抹消除 | 火山引擎涂抹消除 |
| Haoran 火山涂抹编辑 | 火山引擎涂抹编辑 |
| Haoran 火山智能扩图 | 火山引擎智能扩图 |

#### Google Cloud Imagen

| 节点名 | 功能说明 |
|--------|---------|
| Haoran GCP Imagen配置 | Google Cloud 配置 |
| Haoran Imagen 插入对象 | Imagen 对象插入 |
| Haoran Imagen 移除对象 | Imagen 对象移除 |
| Haoran Imagen 扩绘扩图 | Imagen 扩绘 |
| Haoran Imagen 替换背景 | Imagen 背景替换 |

#### Gemini 图像

| 节点名 | 功能说明 |
|--------|---------|
| Haoran Gemini API配置 | Gemini API 配置 |
| Haoran AI Studio 配置 | AI Studio 配置 |
| Haoran Gemini 图像生成 | Gemini 图像生成 |
| Haoran Gemini 图像编辑 | Gemini 图像编辑 |
| Haoran Gemini 多图参考 | Gemini 多图参考编辑 |

#### 图像后期

| 节点名 | 功能说明 |
|--------|---------|
| Haoran SDF遮罩描边 | SDF 遮罩描边效果 |
| haoran图片透明区域裁剪 | 透明区域裁剪 |
| haoran图片透明区域还原 | 透明区域还原 |
| haoran纯色检测器 | 纯色区域检测 |

---

## 快速入门

### 示例 1：文字图片 + 旋转 + 圆角处理

```
[Haoran文字图片] → [Haoran 旋转 Pro] → [Haoran圆角处理] → [Save Image]
```

### 示例 2：序列帧 → 视频合成

```
[Haoran加载序列帧] → [Haoran序列帧缩放] → [Haoran图片转视频] → [Haoran视频预览]
```

### 示例 3：音频分割 → ASR → 时间戳合并

```
[Haoran音频分割] → [FunASR识别] → [Haoran ASR时间戳收集合并]
```

### 示例 4：播客动画工作流

```
[JSON配置] + [序列帧目录] + [音频] → [Haoran播客动画拼接] → [Haoran视频预览]
```

---

## 高级用法

### 列表迭代机制

本插件充分利用 ComfyUI 的 `OUTPUT_IS_LIST` / `INPUT_IS_LIST` 机制实现分割→处理→合并的工作流：

```
[Haoran音频分割]  ─音频段─→  [FunASR识别]  ─时间戳─→  [Haoran ASR时间戳收集合并]
 OUTPUT_IS_LIST          被自动迭代N次              INPUT_IS_LIST，收集N段后合并
```

### FrameSequence 轻量传递

通过 `FrameSequence` 对象（仅存路径，~KB 级内存）替代 IMAGE tensor（GB 级）在节点间传递序列帧数据：

```
[Haoran加载序列帧] → FrameSequence → [Haoran动态图层拼合] → 视频文件
```

### 智能变速对齐

播客动画拼接节点采用智能变速对齐策略，通过调整最后一个片段的播放速度实现音画精确匹配：

- 视频时长 ≥ 音频：FFmpeg 自动截断
- 小缺口（≤3秒）：最后一个片段减速
- 大缺口（>3秒）：追加片段 + 变速

---

## 自定义类型

本插件定义了以下自定义数据类型，可在节点间传递：

| 类型 | 说明 | 传递格式 |
|------|------|---------|
| `HAORAN_VIDEO` | 视频文件引用 | `{"filename": str, "subfolder": str, "type": "output"}` |
| `FRAME_SEQUENCE` | 轻量序列帧描述 | `FrameSequence` 对象（路径列表） |
| `CROP_DATA` | 裁剪区域数据 | `list of (x, y, w, h)` |
| `ASR_TIMESTAMPS` | 结构化时间戳 | `{"segments": [...], "has_word_timestamps": bool}` |
| `FUNASR_PIPELINE` | ASR Pipeline 实例 | FunASR `AutoModel` |

---

## 安全说明

### Haoran Python 执行节点

`Haoran Python 执行` 节点允许执行任意 Python 代码，**仅供本地开发使用**：

- 内置模块白名单：`json`, `re`, `math`, `string`, `random`, `datetime`
- 执行超时保护（5秒）
- 禁止访问文件系统、网络、系统调用
- **不要在共享服务器上启用**

### API 密钥管理

- 所有 API 密钥通过 STRING 端口传入，支持 `forceInput`
- 支持环境变量回退（格式：`HAORAN_{服务名大写}_API_KEY`）
- 日志中自动脱敏（最多显示前4位 + `****`）
- 错误信息中不泄露密钥

---

## 兼容性

| 项目 | 要求 |
|------|------|
| ComfyUI | ≥ 0.3.14 |
| Python | ≥ 3.10 |
| PyTorch | ≥ 1.9.0（由 ComfyUI 环境提供） |
| 操作系统 | Windows / Linux / macOS |

> **注意**: FunASR 相关节点为可选功能，需额外安装 `funasr` 依赖。未安装时相关节点不会加载，不影响其他功能。

---

## 项目结构

```
ComfyUI-Haoran/
├── __init__.py              # 入口：注册节点到 ComfyUI
├── install.py               # ComfyUI Manager 安装时自动执行
├── requirements.txt         # Python 依赖列表
├── nodes.py                 # 兼容层：re-export 节点类
├── utils.py                 # 公共工具函数（图像/蒙版/裁剪/混合）
├── frame_sequence.py        # FrameSequence 轻量序列帧类型
├── web/js/                  # 前端 JS 扩展
│   ├── haoran_video_preview.js
│   ├── haoran_dynamic_layer.js
│   ├── haoran_frame_sequence_loader.js
│   └── widget_safety_patch.js
├── aggregator/              # 子包：API 聚合连接器（8 节点）
├── gemini_image/            # 子包：Gemini 文生图/图生图（2 节点）
└── wanx/                    # 子包：万相/火山/GCP/Gemini（28 节点）
```

---

## 更新日志

### v1.0.0 (2026-03-27)

- 初始版本发布
- 包含 70 个节点（34 顶层 + 8 aggregator + 2 gemini_image + 28 wanx）
- 支持图像编辑、视频合成、音频处理、AI API 集成
- 集成 FunASR 本地语音识别
- 支持 ComfyUI Manager 安装

---

## 许可证

本项目采用 [GNU AGPL v3 许可证](LICENSE)。

---

## 反馈与支持

- 提交 Issue: https://github.com/GonDesign/ComfyUI-Haoran/issues
- 讨论区: https://github.com/GonDesign/ComfyUI-Haoran/discussions
