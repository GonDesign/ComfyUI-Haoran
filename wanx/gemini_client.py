"""
Google Gemini (Nano Banana) 图像生成/编辑 API 客户端

支持模型:
- gemini-2.5-flash-image: Nano Banana 标准版（速度快）
- gemini-3-pro-image-preview: Nano Banana Pro（画质高）

作者: Haoran
"""

import base64
import io
import time
from typing import Any, Dict, List, Optional, Union

try:
    from PIL import Image
except ImportError:
    Image = None

# ============================================================
# 模型信息
# ============================================================

GEMINI_MODEL_INFO = {
    "gemini-2.5-flash-image": {
        "name": "Nano Banana (标准版)",
        "description": "主打速度和高效率，适合快速迭代和实时编辑场景",
        "features": ["快速生成", "高效图像编辑", "文本渲染"],
        "preview": False,
    },
    "gemini-3-pro-image-preview": {
        "name": "Nano Banana Pro (专业版)",
        "description": "支持思维链推理，画质更高，文字渲染更强",
        "features": ["思维链推理", "高画质", "人物一致性", "多图参考"],
        "preview": True,
    },
}

GEMINI_MODEL_OPTIONS = list(GEMINI_MODEL_INFO.keys())


class GeminiImageClient:
    """
    Google Gemini 图像生成/编辑客户端
    
    使用 google-genai SDK 与 Vertex AI 交互
    """
    
    def __init__(
        self,
        project_id: Optional[str] = None,
        location: str = "us-central1",
        model: str = "gemini-2.5-flash-image",
        credentials_json: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 120,
    ):
        """
        初始化客户端
        
        Args:
            project_id: Google Cloud 项目 ID (Vertex AI 模式)
            location: 区域 (如 us-central1, Vertex AI 模式)
            model: 模型名称
            credentials_json: Service Account JSON 内容 (Vertex AI 模式)
            api_key: Google AI Studio API Key (简化模式)
            timeout: 请求超时时间（秒）
        """
        self.project_id = project_id
        self.location = location
        self.model = model
        self.timeout = timeout
        self.credentials_json = credentials_json
        self.api_key = api_key
        
        # 延迟初始化客户端
        self._client = None
        self._types = None
        # 临时凭证文件路径（需要在请求期间保持有效）
        self._creds_file = None
    
    def __del__(self):
        """析构函数：清理临时凭证文件"""
        import os
        try:
            if getattr(self, "_creds_file", None) and os.path.exists(self._creds_file):
                os.unlink(self._creds_file)
        except:
            pass
    
    def _get_client(self):
        """获取或创建 Gemini 客户端"""
        if self._client is not None:
            return self._client, self._types
        
        try:
            from google import genai
            from google.genai import types
            self._types = types
        except ImportError:
            raise ImportError(
                "Gemini 图像生成需要 google-genai 库！\n"
                "请安装: pip install google-genai"
            )
        
        try:
            if self.api_key:
                # AI Studio 模式 - 简单直接，只需 API Key
                self._client = genai.Client(api_key=self.api_key)
            elif self.credentials_json:
                # Vertex AI 模式 - 使用 Service Account JSON
                import json
                import tempfile
                import os
                
                creds_dict = json.loads(self.credentials_json)
                
                # 写入临时文件（google-genai SDK 需要文件路径）
                # 注意：不要在这里删除！SDK 会在后续请求时才读取凭证
                with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
                    json.dump(creds_dict, f)
                    self._creds_file = f.name
                
                # 设置环境变量
                os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = self._creds_file
                
                self._client = genai.Client(
                    vertexai=True,
                    project=self.project_id,
                    location=self.location,
                )
            else:
                # Vertex AI 模式 - 使用默认凭证
                self._client = genai.Client(
                    vertexai=True,
                    project=self.project_id,
                    location=self.location,
                )
        except Exception as e:
            raise Exception(f"初始化 Gemini 客户端失败: {str(e)}")
        
        return self._client, self._types
    
    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        aspect_ratio: str = "1:1",
        sample_count: int = 1,
        seed: Optional[int] = None,
    ) -> List[bytes]:
        """
        文本到图像生成
        
        Args:
            prompt: 描述要生成的图像
            negative_prompt: 不想出现的内容
            aspect_ratio: 宽高比 (1:1, 16:9, 9:16, 4:3, 3:4)
            sample_count: 生成数量 (1-4)
            seed: 随机种子（可选）
            
        Returns:
            生成的图像字节数据列表
        """
        client, types = self._get_client()
        
        # 构建完整提示词
        full_prompt = prompt
        if negative_prompt:
            full_prompt = f"{prompt}. Avoid: {negative_prompt}"
        
        # 配置生成参数
        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],  # 强制返回图片
        )
        
        # 生成图像
        images = []
        for i in range(min(sample_count, 4)):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=[full_prompt],
                    config=config,
                )
                
                # 提取图像数据
                for candidate in response.candidates:
                    for part in candidate.content.parts:
                        if hasattr(part, 'inline_data') and part.inline_data:
                            images.append(part.inline_data.data)
            except Exception as e:
                print(f"[Gemini] 生成第 {i+1} 张图像失败: {str(e)}")
                continue
        
        if not images:
            raise Exception("图像生成失败，未获取到任何图像")
        
        return images
    
    def edit_image(
        self,
        image_bytes: bytes,
        instruction: str,
        negative_prompt: str = "",
        sample_count: int = 1,
        seed: Optional[int] = None,
    ) -> List[bytes]:
        """
        图像编辑（自然语言指令）
        
        Args:
            image_bytes: 原始图像字节数据
            instruction: 编辑指令（自然语言）
            negative_prompt: 不想出现的内容
            sample_count: 生成数量 (1-4)
            seed: 随机种子（可选）
            
        Returns:
            编辑后的图像字节数据列表
        """
        client, types = self._get_client()
        
        # 构建完整指令
        full_instruction = instruction
        if negative_prompt:
            full_instruction = f"{instruction}. Avoid: {negative_prompt}"
        
        # 将图像转换为 PIL Image 或 Blob
        if Image:
            img = Image.open(io.BytesIO(image_bytes))
            image_input = img
        else:
            # 直接使用字节数据
            image_input = types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png"
            )
        
        # 配置生成参数
        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],  # 强制返回图片
        )
        
        # 编辑图像
        images = []
        for i in range(min(sample_count, 4)):
            try:
                # contents: [图片, 编辑指令]
                response = client.models.generate_content(
                    model=self.model,
                    contents=[image_input, full_instruction],
                    config=config,
                )
                
                # 提取图像数据
                for candidate in response.candidates:
                    for part in candidate.content.parts:
                        if hasattr(part, 'inline_data') and part.inline_data:
                            images.append(part.inline_data.data)
            except Exception as e:
                print(f"[Gemini] 编辑第 {i+1} 张图像失败: {str(e)}")
                continue
        
        if not images:
            raise Exception("图像编辑失败，未获取到任何图像")
        
        return images
    
    def edit_with_references(
        self,
        reference_images: List[bytes],
        instruction: str,
        negative_prompt: str = "",
        sample_count: int = 1,
        seed: Optional[int] = None,
    ) -> List[bytes]:
        """
        多图参考编辑（人物一致性等）
        
        Args:
            reference_images: 参考图像列表 (1-3张)
            instruction: 编辑/生成指令
            negative_prompt: 不想出现的内容
            sample_count: 生成数量 (1-4)
            seed: 随机种子（可选）
            
        Returns:
            生成的图像字节数据列表
        """
        client, types = self._get_client()
        
        if not reference_images:
            raise ValueError("至少需要提供一张参考图像")
        
        if len(reference_images) > 3:
            print("[Gemini] 警告：最多支持3张参考图像，将只使用前3张")
            reference_images = reference_images[:3]
        
        # 构建完整指令
        full_instruction = instruction
        if negative_prompt:
            full_instruction = f"{instruction}. Avoid: {negative_prompt}"
        
        # 构建 contents: [参考图1, 参考图2, ..., 指令]
        contents = []
        
        for idx, img_bytes in enumerate(reference_images):
            if Image:
                img = Image.open(io.BytesIO(img_bytes))
                contents.append(img)
            else:
                part = types.Part.from_bytes(
                    data=img_bytes,
                    mime_type="image/png"
                )
                contents.append(part)
        
        contents.append(full_instruction)
        
        # 配置生成参数
        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],  # 强制返回图片
        )
        
        # 生成图像
        images = []
        for i in range(min(sample_count, 4)):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                
                # 提取图像数据
                for candidate in response.candidates:
                    for part in candidate.content.parts:
                        if hasattr(part, 'inline_data') and part.inline_data:
                            images.append(part.inline_data.data)
            except Exception as e:
                print(f"[Gemini] 生成第 {i+1} 张图像失败: {str(e)}")
                continue
        
        if not images:
            raise Exception("多图参考生成失败，未获取到任何图像")
        
        return images


def get_model_description(model_id: str) -> str:
    """获取模型描述信息"""
    if model_id not in GEMINI_MODEL_INFO:
        return f"未知模型: {model_id}"
    
    info = GEMINI_MODEL_INFO[model_id]
    features = "、".join(info["features"])
    preview_tag = " [预览版]" if info.get("preview", False) else ""
    
    return f"{info['name']}{preview_tag}\n{info['description']}\n特性: {features}"
