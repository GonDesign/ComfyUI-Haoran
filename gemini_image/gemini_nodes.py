"""
Gemini 图片生成节点
提供文生图和图生图功能
"""

import torch
import numpy as np
from typing import Tuple, Optional

from .gemini_client import GeminiClient


class HaoranGeminiText2Image:
    """
    Gemini 文生图节点
    输入文本描述，生成图片
    """
    
    CATEGORY = "昊然/Gemini"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("图像", "文本描述")
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "输入 ideaLAB API Key"
                }),
                "model": (["gemini-2.5-flash-image", "gemini-2.5-pro-06-17"], {
                    "default": "gemini-2.5-flash-image"
                }),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述你想要生成的图片内容"
                }),
                "temperature": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1
                }),
            },
        }
    
    def generate(
        self,
        api_key: str,
        model: str,
        prompt: str,
        temperature: float,
    ) -> Tuple[torch.Tensor, str]:
        if not api_key.strip():
            raise ValueError("请输入 API Key")
        
        if not prompt.strip():
            raise ValueError("请输入提示词")
        
        client = GeminiClient(api_key)
        image_np, text = client.generate(
            model=model,
            prompt=prompt,
            temperature=temperature
        )
        
        image_tensor = torch.from_numpy(image_np).unsqueeze(0).float()
        
        return (image_tensor, text)


class HaoranGeminiImage2Image:
    """
    Gemini 图生图节点
    输入参考图片和文本描述，生成新图片
    """
    
    CATEGORY = "昊然/Gemini"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("图像", "文本描述")
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "输入 ideaLAB API Key"
                }),
                "model": (["gemini-2.5-flash-image", "gemini-2.5-pro-06-17"], {
                    "default": "gemini-2.5-flash-image"
                }),
                "image": ("IMAGE",),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述你想要对图片做的修改"
                }),
                "temperature": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1
                }),
            },
        }
    
    def generate(
        self,
        api_key: str,
        model: str,
        image: torch.Tensor,
        prompt: str,
        temperature: float,
    ) -> Tuple[torch.Tensor, str]:
        if not api_key.strip():
            raise ValueError("请输入 API Key")
        
        if not prompt.strip():
            raise ValueError("请输入提示词")
        
        input_image = image[0].cpu().numpy()
        
        client = GeminiClient(api_key)
        output_np, text = client.generate(
            model=model,
            prompt=prompt,
            image=input_image,
            temperature=temperature
        )
        
        output_tensor = torch.from_numpy(output_np).unsqueeze(0).float()
        
        return (output_tensor, text)
