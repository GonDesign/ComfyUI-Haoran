"""
Gemini API 客户端
通过 ideaLAB 平台调用 Gemini 图片生成模型
"""

import requests
import base64
import json
from typing import Tuple, Optional, List, Dict, Any
from io import BytesIO
from PIL import Image
import numpy as np


class GeminiClient:
    """Gemini API 客户端"""
    
    # ideaLAB API 基础 URL (使用 v1 路径，v1beta 路径会返回 404)
    BASE_URL = "https://idealab.alibaba-inc.com/api/vertex/v1/projects/idealab/locations/global/publishers/google/models"
    
    # 支持的模型
    MODELS = [
        "gemini-2.5-flash-image",
        "gemini-2.5-pro-06-17",
    ]
    
    def __init__(self, api_key: str, timeout: int = 120):
        """
        初始化客户端
        
        Args:
            api_key: ideaLAB API Key
            timeout: 请求超时时间（秒）
        """
        self.api_key = api_key
        self.timeout = timeout
    
    def _build_url(self, model: str) -> str:
        """构建 API URL"""
        return f"{self.BASE_URL}/{model}:generateContent"
    
    def _build_headers(self) -> Dict[str, str]:
        """构建请求头"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
    
    def _image_to_base64(self, image: np.ndarray) -> str:
        """
        将 numpy 图像数组转换为 base64 字符串
        
        Args:
            image: numpy 数组，形状为 (H, W, C)，值范围 0-1
            
        Returns:
            base64 编码的图片字符串
        """
        # 确保值在 0-255 范围内
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
        
        # 如果是 RGBA，转换为 RGB
        if image.shape[-1] == 4:
            image = image[:, :, :3]
        
        # 转换为 PIL Image
        pil_image = Image.fromarray(image)
        
        # 编码为 base64
        buffer = BytesIO()
        pil_image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
    
    def _base64_to_image(self, base64_str: str) -> np.ndarray:
        """
        将 base64 字符串转换为 numpy 图像数组
        
        Args:
            base64_str: base64 编码的图片字符串
            
        Returns:
            numpy 数组，形状为 (H, W, C)，值范围 0-1
        """
        # 解码 base64
        image_data = base64.b64decode(base64_str)
        
        # 转换为 PIL Image
        pil_image = Image.open(BytesIO(image_data))
        
        # 转换为 RGBA
        if pil_image.mode != "RGBA":
            pil_image = pil_image.convert("RGBA")
        
        # 转换为 numpy 数组，归一化到 0-1
        image = np.array(pil_image).astype(np.float32) / 255.0
        
        return image
    
    def _build_request_body(
        self,
        prompt: str,
        image: Optional[np.ndarray] = None,
        temperature: float = 1.0,
    ) -> Dict[str, Any]:
        """
        构建请求体
        
        Args:
            prompt: 文本提示
            image: 可选的参考图片
            temperature: 温度参数
            
        Returns:
            请求体字典
        """
        parts = []
        
        # 如果有参考图片，先添加图片
        if image is not None:
            base64_image = self._image_to_base64(image)
            parts.append({
                "inlineData": {
                    "mimeType": "image/png",
                    "data": base64_image
                }
            })
        
        # 添加文本提示
        parts.append({"text": prompt})
        
        return {
            "contents": [
                {
                    "role": "user",
                    "parts": parts
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "responseModalities": ["TEXT", "IMAGE"]
            }
        }
    
    def _parse_response(self, response_json: Dict[str, Any]) -> Tuple[Optional[np.ndarray], str]:
        """
        解析 API 响应
        
        Args:
            response_json: API 响应 JSON
            
        Returns:
            (图片数组, 文本描述) 元组
        """
        image = None
        text_parts = []
        
        try:
            candidates = response_json.get("candidates", [])
            if not candidates:
                raise ValueError("API 响应中没有 candidates")
            
            content = candidates[0].get("content", {})
            parts = content.get("parts", [])
            
            for part in parts:
                # 提取图片
                if "inlineData" in part and part["inlineData"]:
                    inline_data = part["inlineData"]
                    if "data" in inline_data and inline_data["data"]:
                        image = self._base64_to_image(inline_data["data"])
                
                # 提取文本
                if "text" in part and part["text"]:
                    text_parts.append(part["text"])
            
            text = " ".join(text_parts)
            return image, text
            
        except Exception as e:
            raise ValueError(f"解析响应失败: {str(e)}")
    
    def generate(
        self,
        model: str,
        prompt: str,
        image: Optional[np.ndarray] = None,
        temperature: float = 1.0,
    ) -> Tuple[np.ndarray, str]:
        """
        生成图片
        
        Args:
            model: 模型名称
            prompt: 文本提示
            image: 可选的参考图片（用于图生图）
            temperature: 温度参数
            
        Returns:
            (生成的图片数组, 文本描述) 元组
            
        Raises:
            ValueError: 参数错误或 API 响应错误
            requests.RequestException: 网络请求错误
        """
        if model not in self.MODELS:
            raise ValueError(f"不支持的模型: {model}，支持的模型: {self.MODELS}")
        
        if not prompt.strip():
            raise ValueError("提示词不能为空")
        
        url = self._build_url(model)
        headers = self._build_headers()
        body = self._build_request_body(prompt, image, temperature)
        
        try:
            response = requests.post(
                url,
                headers=headers,
                json=body,
                timeout=self.timeout
            )
            
            # 检查 HTTP 状态码
            if response.status_code != 200:
                error_msg = f"API 请求失败，状态码: {response.status_code}"
                try:
                    error_json = response.json()
                    if "error" in error_json:
                        error_msg += f"，错误信息: {error_json['error']}"
                except:
                    error_msg += f"，响应内容: {response.text[:500]}"
                raise ValueError(error_msg)
            
            response_json = response.json()
            
            # 检查是否有错误
            if "error" in response_json:
                raise ValueError(f"API 返回错误: {response_json['error']}")
            
            # 解析响应
            image_result, text = self._parse_response(response_json)
            
            if image_result is None:
                raise ValueError("API 没有返回图片，请检查提示词或稍后重试")
            
            return image_result, text
            
        except requests.Timeout:
            raise ValueError(f"API 请求超时（{self.timeout}秒），请稍后重试")
        except requests.RequestException as e:
            raise ValueError(f"网络请求错误: {str(e)}")
