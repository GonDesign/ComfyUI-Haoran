"""
通义万相2.1图像编辑 ComfyUI节点
支持10种图像编辑功能
"""

import torch
from typing import Tuple, Optional, List, Dict, Any

from .api_client import (
    WanxImageEditClient,
    WanxAPIError,
    WanxImageEditFunction,
    QwenImageEditClient,
    OutPaintingClient,
    OSSClient,
    ImageEraseClient,
    InpaintingClient,
)
from .utils import (
    tensor_to_base64,
    mask_tensor_to_base64,
    download_image_as_tensor,
    validate_image_size,
    resize_image_if_needed,
    batch_tensors,
)


# ============================================================
# API配置加载器节点
# ============================================================

class HaoranWanxAPILoader:
    """
    阿里云百炼API配置加载器
    
    用于配置API连接参数，输出可复用的API配置对象。
    支持 wanx2.1-imageedit 和 qwen-image-edit-plus 系列模型。
    """
    
    CATEGORY = "昊然"
    FUNCTION = "load_api"
    RETURN_TYPES = ("WANX_API",)
    RETURN_NAMES = ("api_config",)
    
    # 地域选项
    REGION_OPTIONS = ["北京", "新加坡"]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "sk-xxx...",
                    "dynamicPrompts": False,
                }),
                "model_name": ("STRING", {
                    "default": "qwen-image-edit-plus",
                    "multiline": False,
                    "placeholder": "模型名称",
                    "dynamicPrompts": False,
                }),
                "地域": (cls.REGION_OPTIONS, {"default": "北京"}),
            }
        }
    
    def load_api(self, api_key: str, model_name: str, 地域: str) -> Tuple[Dict]:
        """
        加载API配置
        
        Returns:
            包含API配置的字典
        """
        # 验证API Key
        if not api_key.strip():
            import os
            api_key = os.getenv("DASHSCOPE_API_KEY", "")
            if not api_key:
                print("[API配置] 警告: API Key为空，请配置api_key参数或设置环境变量DASHSCOPE_API_KEY")
        
        # 地域映射
        region = "singapore" if 地域 == "新加坡" else "beijing"
        
        config = {
            "model_name": model_name.strip(),
            "region": region,
            "api_key": api_key.strip(),
        }
        
        print(f"[API配置] 配置已加载")
        print(f"[API配置] 模型: {model_name}")
        print(f"[API配置] 地域: {地域} ({region})")
        print(f"[API配置] Key: {'*' * 20 + api_key[-6:] if len(api_key) > 6 else '未配置'}")
        
        return (config,)


# ============================================================
# 主图像编辑节点（支持API配置输入）
# ============================================================


class HaoranWanxImageEdit:
    """
    通义万相2.1图像编辑节点
    
    支持的功能：
    - 全局风格化：将整张图像迁移至指定艺术风格
    - 局部风格化：仅对图像局部区域进行风格迁移
    - 指令编辑：通过文本指令增加或修改图像内容
    - 局部重绘：通过mask对指定区域进行编辑
    - 去文字水印：去除图像中的中英文字符或水印
    - 扩图：沿四个方向扩展画布并智能填充
    - 图像超分：提升图像清晰度并支持放大
    - 图像上色：将黑白/灰度图像转为彩色
    - 线稿生图：基于线稿生成新图像
    - 卡通形象生图：基于卡通形象生成新图像
    """
    
    CATEGORY = "昊然"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    # 功能选项（中文显示名称 -> API参数）
    FUNCTION_OPTIONS = {
        "全局风格化": "stylization_all",
        "局部风格化": "stylization_local",
        "指令编辑": "description_edit",
        "局部重绘": "description_edit_with_mask",
        "去文字水印": "remove_watermark",
        "扩图": "expand",
        "图像超分": "super_resolution",
        "图像上色": "colorization",
        "线稿生图": "doodle",
        "卡通形象生图": "control_cartoon_feature",
    }
    
    # 全局风格选项
    GLOBAL_STYLE_OPTIONS = [
        "法国绘本风格",
        "金箔艺术风格",
    ]
    
    # 局部风格选项
    LOCAL_STYLE_OPTIONS = [
        "冰雕 (ice)",
        "云朵 (cloud)",
        "花灯 (chinese festive lantern)",
        "木板 (wooden)",
        "青花瓷 (blue and white porcelain)",
        "毛茸茸 (fluffy)",
        "毛线 (weaving)",
        "气球 (balloon)",
    ]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 图像输入
                "图像": ("IMAGE",),
                "功能": (list(cls.FUNCTION_OPTIONS.keys()), {"default": "指令编辑"}),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述您想要的编辑效果..."
                }),
                
                # 通用参数
                "生成数量": ("INT", {"default": 1, "min": 1, "max": 4}),
                "随机种子": ("INT", {"default": 0, "min": 0, "max": 2147483647}),
                "使用随机种子": ("BOOLEAN", {"default": False}),
                "添加AI水印": ("BOOLEAN", {"default": False}),
                
                # 修改强度（全局风格化/指令编辑）
                "修改强度": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                
                # 扩图参数（最大2倍）
                "上方扩展": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.1}),
                "下方扩展": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.1}),
                "左侧扩展": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.1}),
                "右侧扩展": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.1}),
                
                # 超分参数
                "超分倍数": ("INT", {"default": 2, "min": 1, "max": 4}),
                
                # 线稿参数
                "涂鸦模式": ("BOOLEAN", {"default": False}),
                
                # 超时设置
                "超时秒数": ("INT", {"default": 180, "min": 30, "max": 600}),
                
                # 自动调整尺寸
                "自动调整尺寸": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                # API配置（来自API加载器节点）
                "api_config": ("WANX_API",),
                # 直接输入API Key（如果不使用API加载器）
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "留空则使用api_config或环境变量"
                }),
                # 蒙版（局部重绘用）
                "蒙版": ("MASK",),
            }
        }
    
    def process(
        self,
        图像: torch.Tensor,
        功能: str,
        提示词: str,
        生成数量: int,
        随机种子: int,
        使用随机种子: bool,
        添加AI水印: bool,
        修改强度: float,
        上方扩展: float,
        下方扩展: float,
        左侧扩展: float,
        右侧扩展: float,
        超分倍数: int,
        涂鸦模式: bool,
        超时秒数: int,
        自动调整尺寸: bool,
        api_config: Optional[Dict] = None,
        api_key: Optional[str] = None,
        蒙版: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor]:
        """执行图像编辑"""
        
        # 获取API功能名称
        function_name = self.FUNCTION_OPTIONS.get(功能)
        if not function_name:
            raise ValueError(f"不支持的功能: {功能}")
        
        print(f"\n{'='*50}")
        print(f"[Wanx] 通义万相2.1图像编辑")
        print(f"[Wanx] 功能: {功能} ({function_name})")
        print(f"[Wanx] 提示词: {提示词[:50]}..." if len(提示词) > 50 else f"[Wanx] 提示词: {提示词}")
        print(f"{'='*50}")
        
        # 验证必需参数
        self._validate_params(功能, 提示词, 蒙版)
        
        # 处理图像尺寸
        if 自动调整尺寸:
            图像, resized = resize_image_if_needed(图像)
            if resized:
                print(f"[Wanx] 图像已自动调整尺寸")
        else:
            valid, error_msg = validate_image_size(图像)
            if not valid:
                raise ValueError(error_msg)
        
        # 转换图像为Base64
        base_image_url = tensor_to_base64(图像, format="PNG")
        print(f"[Wanx] 图像已转换为Base64")
        
        # 处理蒙版（如果有）
        mask_image_url = None
        if function_name == "description_edit_with_mask" and 蒙版 is not None:
            mask_image_url = mask_tensor_to_base64(蒙版, format="PNG")
            print(f"[Wanx] 蒙版已转换为Base64")
        
        # 获取API Key（优先级：api_key参数 > api_config > 环境变量）
        final_api_key = None
        if api_key and api_key.strip():
            final_api_key = api_key.strip()
            print(f"[Wanx] 使用直接输入的API Key")
        elif api_config and api_config.get("api_key"):
            final_api_key = api_config["api_key"]
            print(f"[Wanx] 使用API配置节点的API Key")
        
        # 创建API客户端
        try:
            client = WanxImageEditClient(api_key=final_api_key)
        except ValueError as e:
            raise ValueError(str(e))
        
        # 获取最终提示词（可能使用默认值）
        final_prompt = self._get_prompt(功能, 提示词)
        if final_prompt != 提示词:
            print(f"[Wanx] 使用默认提示词: {final_prompt}")
        
        # 构建API参数
        api_params = {
            "function": function_name,
            "prompt": final_prompt,
            "base_image_url": base_image_url,
            "n": 生成数量,
            "watermark": 添加AI水印,
            "timeout": 超时秒数,
        }
        
        # 添加蒙版
        if mask_image_url:
            api_params["mask_image_url"] = mask_image_url
        
        # 添加随机种子
        if 使用随机种子 and 随机种子 > 0:
            api_params["seed"] = 随机种子
        
        # 根据功能添加特定参数
        if function_name in ["stylization_all", "description_edit"]:
            api_params["strength"] = 修改强度
        
        if function_name == "expand":
            api_params["top_scale"] = 上方扩展
            api_params["bottom_scale"] = 下方扩展
            api_params["left_scale"] = 左侧扩展
            api_params["right_scale"] = 右侧扩展
        
        if function_name == "super_resolution":
            api_params["upscale_factor"] = 超分倍数
        
        if function_name == "doodle":
            api_params["is_sketch"] = 涂鸦模式
        
        # 调用API
        try:
            result = client.edit_image(**api_params)
        except WanxAPIError as e:
            error_msg = self._format_error_message(e)
            raise RuntimeError(error_msg)
        
        # 下载结果图像
        results = result.get("results", [])
        if not results:
            raise RuntimeError("API返回结果为空")
        
        print(f"[Wanx] 获取到 {len(results)} 张结果图像")
        
        # 下载所有结果图像
        output_tensors = []
        for i, item in enumerate(results):
            url = item.get("url")
            if not url:
                continue
            
            print(f"[Wanx] 下载图像 {i+1}/{len(results)}...")
            tensor = download_image_as_tensor(url)
            output_tensors.append(tensor)
        
        if not output_tensors:
            raise RuntimeError("无法下载任何结果图像")
        
        # 合并为批次tensor
        output = batch_tensors(output_tensors)
        
        # 打印使用统计
        usage = result.get("usage", {})
        if usage:
            print(f"[Wanx] 使用统计: {usage}")
        
        print(f"[Wanx] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)
    
    # 不需要提示词的功能（可留空，会使用默认值）
    OPTIONAL_PROMPT_FUNCTIONS = [
        "remove_watermark",    # 去文字水印：默认"去除图像中的文字"
        "super_resolution",    # 图像超分：默认"图像超分"
        "colorization",        # 图像上色：留空自动上色
    ]
    
    # 默认提示词
    DEFAULT_PROMPTS = {
        "remove_watermark": "去除图像中的文字",
        "super_resolution": "图像超分",
        "colorization": "",  # 上色可以留空
    }
    
    def _validate_params(self, 功能: str, 提示词: str, 蒙版: Optional[torch.Tensor]):
        """验证参数"""
        function_name = self.FUNCTION_OPTIONS.get(功能)
        
        # 某些功能必须提供提示词
        if function_name not in self.OPTIONAL_PROMPT_FUNCTIONS and not 提示词.strip():
            raise ValueError(f"功能「{功能}」需要提供提示词")
        
        # 局部重绘需要蒙版
        if function_name == "description_edit_with_mask" and 蒙版 is None:
            raise ValueError("功能「局部重绘」需要提供蒙版输入")
    
    def _get_prompt(self, 功能: str, 提示词: str) -> str:
        """获取提示词，如果为空则使用默认值"""
        function_name = self.FUNCTION_OPTIONS.get(功能)
        
        if 提示词.strip():
            return 提示词.strip()
        
        # 使用默认提示词
        return self.DEFAULT_PROMPTS.get(function_name, "")
    
    def _format_error_message(self, error: WanxAPIError) -> str:
        """格式化错误信息"""
        error_messages = {
            "InvalidApiKey": "API Key无效，请检查配置",
            "Arrearage": "账户欠费，请充值后重试",
            "DataInspectionFailed": "内容安全审核不通过，请修改输入内容",
            "TIMEOUT": "任务超时，请增加超时时间或稍后重试",
            "TASK_FAILED": "任务执行失败",
            "TASK_CANCELED": "任务已被取消",
            "NETWORK_ERROR": "网络请求失败，请检查网络连接",
        }
        
        friendly_msg = error_messages.get(error.code, error.message)
        
        return f"[Wanx错误] {friendly_msg}\n错误码: {error.code}\n详细信息: {error.message}"


# 提示词助手节点
class HaoranWanxPromptHelper:
    """
    通义万相提示词助手
    提供不同功能的提示词模板和建议
    """
    
    CATEGORY = "昊然"
    FUNCTION = "generate_prompt"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("提示词",)
    
    # 提示词模板
    PROMPT_TEMPLATES = {
        "全局风格化": {
            "法国绘本风格": "转换成法国绘本风格",
            "金箔艺术风格": "转换成金箔艺术风格",
        },
        "局部风格化": {
            "冰雕": "把{对象}变成冰雕风格",
            "云朵": "把{对象}变成云朵风格",
            "花灯": "把{对象}变成花灯风格",
            "木板": "把{对象}变成木板风格",
            "青花瓷": "把{对象}变成青花瓷风格",
            "毛茸茸": "把{对象}变成毛茸茸风格",
            "毛线": "把{对象}变成毛线风格",
            "气球": "把{对象}变成气球风格",
        },
        "指令编辑": {
            "添加配饰": "给{对象}添加{配饰}",
            "修改颜色": "把{对象}的颜色修改为{颜色}",
            "更换服装": "将{对象}的衣服修改为{服装}",
        },
        "去文字水印": {
            "去除所有文字": "去除图像中的文字",
            "去除英文": "去除英文文字",
            "去除水印": "去除图像中的水印",
        },
        "扩图": {
            "场景描述": "{描述扩展后期望看到的完整场景}",
        },
        "图像超分": {
            "默认": "图像超分",
        },
        "图像上色": {
            "自动上色": "",
            "指定颜色": "{颜色描述}，{颜色描述}",
        },
        "线稿生图": {
            "场景描述": "{详细描述期望生成的图像内容}",
        },
        "卡通形象生图": {
            "动作场景": "卡通形象{动作描述}，{场景描述}",
        },
    }
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "功能": (list(cls.PROMPT_TEMPLATES.keys()), {"default": "指令编辑"}),
                "模板": ("STRING", {"default": ""}),
                "自定义内容": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "输入要替换模板中{xxx}的内容，或完全自定义..."
                }),
            }
        }
    
    def generate_prompt(self, 功能: str, 模板: str, 自定义内容: str) -> Tuple[str]:
        """生成提示词"""
        templates = self.PROMPT_TEMPLATES.get(功能, {})
        
        if 自定义内容.strip():
            # 如果有自定义内容，直接返回
            return (自定义内容,)
        
        if 模板 and 模板 in templates:
            return (templates[模板],)
        
        # 返回第一个模板作为默认
        if templates:
            first_template = list(templates.values())[0]
            return (first_template,)
        
        return ("",)


# ============================================================
# Qwen 图像编辑节点（单图编辑）
# ============================================================

class HaoranQwenImageEdit:
    """
    通义千问图像编辑节点 (qwen-image-edit-plus)
    
    支持单图编辑功能：
    - 通过自然语言指令编辑图像
    - 支持输出1-6张结果图像
    - 支持反向提示词、智能改写等参数
    - 同步调用，直接返回结果
    """
    
    CATEGORY = "昊然"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 图像输入
                "图像": ("IMAGE",),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述您想要的编辑效果，例如：把天空变成晚霞"
                }),
                
                # 生成参数
                "生成数量": ("INT", {"default": 1, "min": 1, "max": 6}),
                "智能改写": ("BOOLEAN", {"default": True}),
                "添加水印": ("BOOLEAN", {"default": False}),
                
                # 超时
                "超时秒数": ("INT", {"default": 120, "min": 30, "max": 300}),
            },
            "optional": {
                # API配置（来自API加载器节点）
                "api_config": ("WANX_API",),
                # 直接输入API Key
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "留空则使用api_config或环境变量"
                }),
                # 反向提示词
                "反向提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述不希望出现的内容，如：低质量、模糊"
                }),
                # 输出尺寸（仅生成1张时有效）
                "输出宽度": ("INT", {
                    "default": 0, "min": 0, "max": 2048,
                    "tooltip": "输出图像宽度（512-2048），0表示自动"
                }),
                "输出高度": ("INT", {
                    "default": 0, "min": 0, "max": 2048,
                    "tooltip": "输出图像高度（512-2048），0表示自动"
                }),
                # 随机种子
                "随机种子": ("INT", {"default": 0, "min": 0, "max": 2147483647}),
                "使用随机种子": ("BOOLEAN", {"default": False}),
            }
        }
    
    def process(
        self,
        图像: torch.Tensor,
        提示词: str,
        生成数量: int,
        智能改写: bool,
        添加水印: bool,
        超时秒数: int,
        api_config: Optional[Dict] = None,
        api_key: Optional[str] = None,
        反向提示词: Optional[str] = None,
        输出宽度: int = 0,
        输出高度: int = 0,
        随机种子: int = 0,
        使用随机种子: bool = False,
    ) -> Tuple[torch.Tensor]:
        """执行图像编辑"""
        
        # 验证提示词
        if not 提示词.strip():
            raise ValueError("请输入编辑指令/提示词")
        
        # 从api_config获取配置
        模型 = "qwen-image-edit-plus"  # 默认值
        region = "beijing"  # 默认地域
        if api_config:
            if api_config.get("model_name"):
                模型 = api_config["model_name"]
            if api_config.get("region"):
                region = api_config["region"]
        
        # 转换图像为Base64
        base_image = tensor_to_base64(图像, format="PNG")
        print(f"[Qwen] 图像已转换为Base64")
        
        # 获取API Key（优先级：api_key参数 > api_config > 环境变量）
        final_api_key = None
        if api_key and api_key.strip():
            final_api_key = api_key.strip()
            print(f"[Qwen] 使用直接输入的API Key")
        elif api_config and api_config.get("api_key"):
            final_api_key = api_config["api_key"]
            print(f"[Qwen] 使用API配置节点的API Key")
        
        # 创建API客户端
        try:
            client = QwenImageEditClient(api_key=final_api_key, region=region)
        except ValueError as e:
            raise ValueError(str(e))
        
        # 构建API参数
        api_params = {
            "images": [base_image],
            "text": 提示词.strip(),
            "model": 模型,
            "n": 生成数量,
            "prompt_extend": 智能改写,
            "watermark": 添加水印,
            "timeout": 超时秒数,
        }
        
        # 添加可选参数
        if 反向提示词 and 反向提示词.strip():
            api_params["negative_prompt"] = 反向提示词.strip()
        
        # 输出尺寸仅在n=1时有效
        if 输出宽度 >= 512 and 输出高度 >= 512:
            if 生成数量 == 1:
                w = max(512, min(2048, 输出宽度))
                h = max(512, min(2048, 输出高度))
                api_params["size"] = f"{w}*{h}"
                print(f"[Qwen] 输出尺寸: {w}*{h}")
            else:
                print(f"[Qwen] 警告: 输出尺寸参数仅在生成1张图片时有效，当前生成{生成数量}张，已忽略尺寸设置")
        
        if 使用随机种子 and 随机种子 > 0:
            api_params["seed"] = 随机种子
        
        # 调用API
        try:
            result = client.edit_image(**api_params)
        except WanxAPIError as e:
            error_msg = self._format_error_message(e)
            raise RuntimeError(error_msg)
        
        # 下载结果图像
        result_images = result.get("images", [])
        if not result_images:
            raise RuntimeError("API返回结果为空")
        
        # 下载所有结果图像
        output_tensors = []
        for i, url in enumerate(result_images):
            print(f"[Qwen] 下载图像 {i+1}/{len(result_images)}...")
            tensor = download_image_as_tensor(url)
            output_tensors.append(tensor)
        
        if not output_tensors:
            raise RuntimeError("无法下载任何结果图像")
        
        # 合并为批次tensor
        output = batch_tensors(output_tensors)
        
        # 打印使用统计
        usage = result.get("usage", {})
        if usage:
            print(f"[Qwen] 使用统计: 图像数量={usage.get('image_count', 'N/A')}, "
                  f"尺寸={usage.get('width', 'N/A')}x{usage.get('height', 'N/A')}")
        
        print(f"[Qwen] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)
    
    def _format_error_message(self, error: WanxAPIError) -> str:
        """格式化错误信息"""
        error_messages = {
            "InvalidApiKey": "API Key无效，请检查配置",
            "Arrearage": "账户欠费，请充值后重试",
            "DataInspectionFailed": "内容安全审核不通过，请修改输入内容",
            "TIMEOUT": "请求超时，请稍后重试",
            "NETWORK_ERROR": "网络请求失败，请检查网络连接",
            "NO_RESULT": "API未返回结果",
            "NO_IMAGE": "API未返回图像",
        }
        
        friendly_msg = error_messages.get(error.code, error.message)
        
        return f"[Qwen错误] {friendly_msg}\n错误码: {error.code}\n详细信息: {error.message}"


# ============================================================
# Qwen 多图融合节点
# ============================================================

class HaoranQwenMultiImageEdit:
    """
    通义千问多图融合节点 (qwen-image-edit-plus)
    
    支持多图融合功能：
    - 输入1-3张图像进行融合编辑
    - 在提示词中使用"图1"、"图2"、"图3"指代对应图像
    - 例如：图1中的人物穿着图2中的衣服
    """
    
    CATEGORY = "昊然"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 第一张图像（必需）
                "图像1": ("IMAGE",),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "使用\"图1\"、\"图2\"、\"图3\"指代对应图像\n例如：图1中的人物穿着图2中的衣服"
                }),
                
                # 生成参数
                "生成数量": ("INT", {"default": 1, "min": 1, "max": 6}),
                "智能改写": ("BOOLEAN", {"default": True}),
                "添加水印": ("BOOLEAN", {"default": False}),
                
                # 超时
                "超时秒数": ("INT", {"default": 120, "min": 30, "max": 300}),
            },
            "optional": {
                # 第二张图像
                "图像2": ("IMAGE",),
                # 第三张图像
                "图像3": ("IMAGE",),
                # API配置
                "api_config": ("WANX_API",),
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "留空则使用api_config或环境变量"
                }),
                # 反向提示词
                "反向提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述不希望出现的内容"
                }),
                # 输出尺寸（仅生成1张时有效）
                "输出宽度": ("INT", {
                    "default": 0, "min": 0, "max": 2048,
                    "tooltip": "输出图像宽度（512-2048），0表示自动"
                }),
                "输出高度": ("INT", {
                    "default": 0, "min": 0, "max": 2048,
                    "tooltip": "输出图像高度（512-2048），0表示自动"
                }),
                # 随机种子
                "随机种子": ("INT", {"default": 0, "min": 0, "max": 2147483647}),
                "使用随机种子": ("BOOLEAN", {"default": False}),
            }
        }
    
    def process(
        self,
        图像1: torch.Tensor,
        提示词: str,
        生成数量: int,
        智能改写: bool,
        添加水印: bool,
        超时秒数: int,
        图像2: Optional[torch.Tensor] = None,
        图像3: Optional[torch.Tensor] = None,
        api_config: Optional[Dict] = None,
        api_key: Optional[str] = None,
        反向提示词: Optional[str] = None,
        输出宽度: int = 0,
        输出高度: int = 0,
        随机种子: int = 0,
        使用随机种子: bool = False,
    ) -> Tuple[torch.Tensor]:
        """执行多图融合"""
        
        # 验证提示词
        if not 提示词.strip():
            raise ValueError("请输入编辑指令/提示词")
        
        # 从api_config获取配置
        模型 = "qwen-image-edit-plus"  # 默认值
        region = "beijing"  # 默认地域
        if api_config:
            if api_config.get("model_name"):
                模型 = api_config["model_name"]
            if api_config.get("region"):
                region = api_config["region"]
        
        # 收集所有图像
        images_base64 = []
        image_count = 1
        
        # 图像1（必需）
        images_base64.append(tensor_to_base64(图像1, format="PNG"))
        
        # 图像2（可选）
        if 图像2 is not None:
            images_base64.append(tensor_to_base64(图像2, format="PNG"))
            image_count = 2
        
        # 图像3（可选）
        if 图像3 is not None:
            images_base64.append(tensor_to_base64(图像3, format="PNG"))
            image_count = 3
        
        print(f"[Qwen] 已准备 {image_count} 张输入图像")
        
        # 获取API Key
        final_api_key = None
        if api_key and api_key.strip():
            final_api_key = api_key.strip()
            print(f"[Qwen] 使用直接输入的API Key")
        elif api_config and api_config.get("api_key"):
            final_api_key = api_config["api_key"]
            print(f"[Qwen] 使用API配置节点的API Key")
        
        # 创建API客户端
        try:
            client = QwenImageEditClient(api_key=final_api_key, region=region)
        except ValueError as e:
            raise ValueError(str(e))
        
        # 构建API参数
        api_params = {
            "images": images_base64,
            "text": 提示词.strip(),
            "model": 模型,
            "n": 生成数量,
            "prompt_extend": 智能改写,
            "watermark": 添加水印,
            "timeout": 超时秒数,
        }
        
        # 添加可选参数
        if 反向提示词 and 反向提示词.strip():
            api_params["negative_prompt"] = 反向提示词.strip()
        
        # 输出尺寸仅在n=1时有效
        if 输出宽度 >= 512 and 输出高度 >= 512:
            if 生成数量 == 1:
                w = max(512, min(2048, 输出宽度))
                h = max(512, min(2048, 输出高度))
                api_params["size"] = f"{w}*{h}"
                print(f"[Qwen] 输出尺寸: {w}*{h}")
            else:
                print(f"[Qwen] 警告: 输出尺寸参数仅在生成1张图片时有效，当前生成{生成数量}张，已忽略尺寸设置")
        
        if 使用随机种子 and 随机种子 > 0:
            api_params["seed"] = 随机种子
        
        # 调用API
        try:
            result = client.edit_image(**api_params)
        except WanxAPIError as e:
            error_msg = self._format_error_message(e)
            raise RuntimeError(error_msg)
        
        # 下载结果图像
        result_images = result.get("images", [])
        if not result_images:
            raise RuntimeError("API返回结果为空")
        
        # 下载所有结果图像
        output_tensors = []
        for i, url in enumerate(result_images):
            print(f"[Qwen] 下载图像 {i+1}/{len(result_images)}...")
            tensor = download_image_as_tensor(url)
            output_tensors.append(tensor)
        
        if not output_tensors:
            raise RuntimeError("无法下载任何结果图像")
        
        # 合并为批次tensor
        output = batch_tensors(output_tensors)
        
        # 打印使用统计
        usage = result.get("usage", {})
        if usage:
            print(f"[Qwen] 使用统计: 图像数量={usage.get('image_count', 'N/A')}, "
                  f"尺寸={usage.get('width', 'N/A')}x{usage.get('height', 'N/A')}")
        
        print(f"[Qwen] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)
    
    def _format_error_message(self, error: WanxAPIError) -> str:
        """格式化错误信息"""
        error_messages = {
            "InvalidApiKey": "API Key无效，请检查配置",
            "Arrearage": "账户欠费，请充值后重试",
            "DataInspectionFailed": "内容安全审核不通过，请修改输入内容",
            "TIMEOUT": "请求超时，请稍后重试",
            "NETWORK_ERROR": "网络请求失败，请检查网络连接",
            "NO_RESULT": "API未返回结果",
            "NO_IMAGE": "API未返回图像",
        }
        
        friendly_msg = error_messages.get(error.code, error.message)
        
        return f"[Qwen错误] {friendly_msg}\n错误码: {error.code}\n详细信息: {error.message}"


# ============================================================
# 图像画面扩展节点 (OutPainting)
# ============================================================

class HaoranOutPainting:
    """
    图像画面扩展节点 (image-out-painting)
    
    三种扩图模式（互斥，优先级：宽高比 > 比例 > 像素）：
    1. 像素扩图（默认）：指定上下左右扩展的像素数
    2. 比例扩图：开启开关后，按水平/垂直比例扩展
    3. 宽高比扩图：开启开关后，按目标宽高比扩展
    
    可选旋转：先旋转图像再进行扩展
    
    注意：模型固定为 image-out-painting，无需手动配置
    """
    
    CATEGORY = "昊然"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    # 宽高比选项
    RATIO_OPTIONS = ["1:1", "3:4", "4:3", "9:16", "16:9"]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 图像输入
                "图像": ("IMAGE",),
                
                # ===== 像素扩图（默认模式）=====
                "上方像素": ("INT", {"default": 0, "min": 0, "max": 2048}),
                "下方像素": ("INT", {"default": 0, "min": 0, "max": 2048}),
                "左侧像素": ("INT", {"default": 0, "min": 0, "max": 2048}),
                "右侧像素": ("INT", {"default": 0, "min": 0, "max": 2048}),
                
                # ===== 比例扩图（开关控制）=====
                "启用比例扩图": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "开启后使用比例扩图，像素参数将被忽略"
                }),
                "水平比例": ("FLOAT", {
                    "default": 2.0, "min": 1.0, "max": 3.0, "step": 0.1,
                    "tooltip": "水平方向扩展比例，1.0=不扩展，2.0=宽度翻倍"
                }),
                "垂直比例": ("FLOAT", {
                    "default": 1.0, "min": 1.0, "max": 3.0, "step": 0.1,
                    "tooltip": "垂直方向扩展比例，1.0=不扩展，2.0=高度翻倍"
                }),
                
                # ===== 宽高比扩图（开关控制，最高优先级）=====
                "启用宽高比扩图": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "开启后使用宽高比扩图，其他扩图参数将被忽略"
                }),
                "目标宽高比": (cls.RATIO_OPTIONS, {"default": "16:9"}),
                
                # ===== 通用参数 =====
                "旋转角度": ("INT", {
                    "default": 0, "min": 0, "max": 359,
                    "tooltip": "旋转角度(0-359)，先旋转后扩图"
                }),
                "最佳质量": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "开启后生成质量更高，但耗时更长"
                }),
                "限制图像尺寸": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "是否限制输出图像尺寸"
                }),
                "添加水印": ("BOOLEAN", {"default": False}),
                "超时秒数": ("INT", {"default": 180, "min": 30, "max": 600}),
            },
            "optional": {
                "api_config": ("WANX_API",),
            }
        }
    
    def process(
        self,
        图像: torch.Tensor,
        上方像素: int,
        下方像素: int,
        左侧像素: int,
        右侧像素: int,
        启用比例扩图: bool,
        水平比例: float,
        垂直比例: float,
        启用宽高比扩图: bool,
        目标宽高比: str,
        旋转角度: int,
        最佳质量: bool,
        限制图像尺寸: bool,
        添加水印: bool,
        超时秒数: int,
        api_config: Optional[Dict] = None,
    ) -> Tuple[torch.Tensor]:
        """执行图像扩展"""
        
        # 确定扩图模式（优先级：宽高比 > 比例 > 像素）
        if 启用宽高比扩图:
            扩图模式 = "宽高比扩图"
        elif 启用比例扩图:
            扩图模式 = "比例扩图"
        else:
            扩图模式 = "像素扩图"
        
        print(f"\n{'='*50}")
        print(f"[OutPainting] 图像画面扩展")
        print(f"[OutPainting] 扩图模式: {扩图模式}")
        if 旋转角度 > 0:
            print(f"[OutPainting] 旋转角度: {旋转角度}°")
        print(f"{'='*50}")
        
        # 转换图像为Base64（使用JPEG压缩，限制尺寸768，带data:前缀）
        image_base64 = tensor_to_base64(图像, format="JPEG", with_prefix=True, max_size=768, quality=70)
        print(f"[OutPainting] 图像已转换为Base64")
        
        # 获取API Key和地域（从api_config或环境变量）
        final_api_key = None
        region = "beijing"  # 默认北京
        
        if api_config:
            if api_config.get("api_key"):
                final_api_key = api_config["api_key"]
                print(f"[OutPainting] 使用API配置节点的API Key")
            if api_config.get("region"):
                region = api_config["region"]
        
        # 创建API客户端（传入地域）
        try:
            client = OutPaintingClient(api_key=final_api_key, region=region)
        except ValueError as e:
            raise ValueError(str(e))
        
        # 构建基础参数
        api_params = {
            "image_url": image_base64,
            "best_quality": 最佳质量,
            "limit_image_size": 限制图像尺寸,
            "add_watermark": 添加水印,
            "timeout": 超时秒数,
        }
        
        # 旋转角度（仅在 > 0 时传参）
        if 旋转角度 > 0:
            api_params["angle"] = 旋转角度
        
        # 根据模式添加扩图参数（互斥逻辑）
        if 扩图模式 == "宽高比扩图":
            api_params["output_ratio"] = 目标宽高比
            print(f"[OutPainting] 目标宽高比: {目标宽高比}")
        
        elif 扩图模式 == "比例扩图":
            # 验证至少有一个方向需要扩展
            if 水平比例 <= 1.0 and 垂直比例 <= 1.0:
                raise ValueError("比例扩图模式下，至少需要一个方向的比例大于1.0\n提示：请将水平比例或垂直比例设置为大于1.0的值")
            
            if 水平比例 > 1.0:
                api_params["x_scale"] = 水平比例
            if 垂直比例 > 1.0:
                api_params["y_scale"] = 垂直比例
            print(f"[OutPainting] 水平比例: {水平比例}x, 垂直比例: {垂直比例}x")
        
        else:  # 像素扩图（默认）
            # 验证至少有一个方向需要扩展
            if 上方像素 == 0 and 下方像素 == 0 and 左侧像素 == 0 and 右侧像素 == 0:
                raise ValueError("像素扩图模式下，至少需要一个方向的像素大于0\n提示：请设置上方/下方/左侧/右侧像素中至少一项")
            
            if 上方像素 > 0:
                api_params["top_offset"] = 上方像素
            if 下方像素 > 0:
                api_params["bottom_offset"] = 下方像素
            if 左侧像素 > 0:
                api_params["left_offset"] = 左侧像素
            if 右侧像素 > 0:
                api_params["right_offset"] = 右侧像素
            print(f"[OutPainting] 像素扩展: 上{上方像素} 下{下方像素} 左{左侧像素} 右{右侧像素}")
        
        # 调用API
        try:
            result = client.expand_image(**api_params)
        except WanxAPIError as e:
            error_msg = self._format_error_message(e)
            raise RuntimeError(error_msg)
        
        # 获取结果图像URL
        output_url = result.get("output_image_url")
        if not output_url:
            raise RuntimeError("API返回结果为空")
        
        print(f"[OutPainting] 下载结果图像...")
        output_tensor = download_image_as_tensor(output_url)
        
        # 打印使用统计
        usage = result.get("usage", {})
        if usage:
            print(f"[OutPainting] 使用统计: {usage}")
        
        print(f"[OutPainting] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output_tensor,)
    
    def _format_error_message(self, error: WanxAPIError) -> str:
        """格式化错误信息"""
        error_messages = {
            "InvalidApiKey": "API Key无效，请检查配置",
            "Arrearage": "账户欠费，请充值后重试",
            "DataInspectionFailed": "内容安全审核不通过，请修改输入内容",
            "TIMEOUT": "任务超时，请增加超时时间或稍后重试",
            "TASK_FAILED": "任务执行失败",
            "TASK_CANCELED": "任务已被取消",
            "NETWORK_ERROR": "网络请求失败，请检查网络连接",
        }
        
        friendly_msg = error_messages.get(error.code, error.message)
        
        return f"[OutPainting错误] {friendly_msg}\n错误码: {error.code}\n详细信息: {error.message}"


# ============================================================
# 文本互斥判定器节点
# ============================================================

class HaoranTextMutualExclusion:
    """
    文本互斥判定器
    
    根据优先级模式选择输出文本A或文本B：
    - A优先：优先输出A，A为空时输出B
    - B优先：优先输出B，B为空时输出A
    - 两者都为空时输出默认占位符
    
    特点：
    - 自动处理空值、空格、None等情况
    - 强制类型转换，防止类型错误
    - 保证下游节点永远能接收到合法字符串
    """
    
    CATEGORY = "昊然"
    FUNCTION = "process"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("文本",)
    
    # 优先级模式
    MODE_OPTIONS = ["A优先", "B优先"]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "优先级模式": (cls.MODE_OPTIONS, {"default": "A优先"}),
                "默认占位符": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "当A和B都为空时的回退输出"
                }),
            },
            "optional": {
                "文本A": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "forceInput": True,
                }),
                "文本B": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "forceInput": True,
                }),
            }
        }
    
    def _is_valid_text(self, text) -> bool:
        """
        判断文本是否有效
        
        无效情况：None、空字符串、纯空格/换行符
        """
        if text is None:
            return False
        
        # 强制转换为字符串
        text_str = str(text)
        
        # 去除空格和换行后判断是否为空
        return len(text_str.strip()) > 0
    
    def _safe_str(self, text) -> str:
        """
        安全转换为字符串
        """
        if text is None:
            return ""
        return str(text)
    
    def process(
        self,
        优先级模式: str,
        默认占位符: str,
        文本A: Optional[str] = None,
        文本B: Optional[str] = None,
    ) -> Tuple[str]:
        """执行文本互斥判定"""
        
        # 预处理：安全转换
        text_a = self._safe_str(文本A)
        text_b = self._safe_str(文本B)
        placeholder = self._safe_str(默认占位符)
        
        # 判断有效性
        a_valid = self._is_valid_text(文本A)
        b_valid = self._is_valid_text(文本B)
        
        # 根据模式选择输出
        result = ""
        active_source = ""
        
        if 优先级模式 == "A优先":
            if a_valid:
                result = text_a
                active_source = "A"
            elif b_valid:
                result = text_b
                active_source = "B"
            else:
                result = placeholder
                active_source = "占位符"
        else:  # B优先
            if b_valid:
                result = text_b
                active_source = "B"
            elif a_valid:
                result = text_a
                active_source = "A"
            else:
                result = placeholder
                active_source = "占位符"
        
        # 打印状态信息
        print(f"[文本互斥] 模式: {优先级模式}")
        print(f"[文本互斥] A有效: {a_valid}, B有效: {b_valid}")
        print(f"[文本互斥] 激活: {active_source}")
        if result:
            preview = result[:50] + "..." if len(result) > 50 else result
            print(f"[文本互斥] 输出: {preview}")
        
        return (result,)


# ============================================================
# OSS 配置节点
# ============================================================

class HaoranOSSConfig:
    """
    阿里云 OSS 配置节点
    
    用于配置 OSS 连接参数，输出可复用的 OSS 配置对象。
    主要用于需要上传图片到 OSS 获取公网 URL 的 API（如图像局部重绘）。
    
    支持两种配置方式：
    1. 填写完整 OSS URL：如 oss://bucket-name/folder/path/
    2. 分别填写各项参数
    """
    
    CATEGORY = "昊然"
    FUNCTION = "load_config"
    RETURN_TYPES = ("OSS_CONFIG",)
    RETURN_NAMES = ("oss_config",)
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "access_key_id": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "阿里云 AccessKey ID"
                }),
                "access_key_secret": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "阿里云 AccessKey Secret"
                }),
                "oss_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "完整路径如: oss://bucket-name/folder/ 或只填bucket名"
                }),
                "endpoint": ("STRING", {
                    "default": "oss-cn-hangzhou.aliyuncs.com",
                    "multiline": False,
                    "placeholder": "OSS Endpoint（如 oss-cn-hangzhou.aliyuncs.com）"
                }),
            }
        }
    
    def load_config(
        self,
        access_key_id: str,
        access_key_secret: str,
        oss_path: str,
        endpoint: str,
    ) -> Tuple[Dict]:
        """加载 OSS 配置"""
        
        # 验证必填参数
        if not access_key_id.strip():
            raise ValueError("请输入 AccessKey ID")
        if not access_key_secret.strip():
            raise ValueError("请输入 AccessKey Secret")
        if not oss_path.strip():
            raise ValueError("请输入 OSS 路径")
        if not endpoint.strip():
            raise ValueError("请输入 Endpoint")
        
        oss_path = oss_path.strip()
        
        # 解析 OSS 路径
        # 支持格式：
        # - oss://bucket-name/folder/path/
        # - bucket-name/folder/path/
        # - bucket-name
        bucket_name = ""
        folder_prefix = "comfyui/"
        
        if oss_path.startswith("oss://"):
            # 格式: oss://bucket-name/folder/path/
            path_part = oss_path[6:]  # 去掉 "oss://"
        else:
            path_part = oss_path
        
        # 分离 bucket 和 folder
        if "/" in path_part:
            parts = path_part.split("/", 1)
            bucket_name = parts[0]
            folder_prefix = parts[1] if parts[1] else "comfyui/"
            # 确保 folder_prefix 以 / 结尾
            if folder_prefix and not folder_prefix.endswith("/"):
                folder_prefix += "/"
        else:
            bucket_name = path_part
            folder_prefix = "comfyui/"
        
        if not bucket_name:
            raise ValueError("无法解析 Bucket 名称，请检查 OSS 路径格式")
        
        config = {
            "access_key_id": access_key_id.strip(),
            "access_key_secret": access_key_secret.strip(),
            "bucket_name": bucket_name,
            "endpoint": endpoint.strip(),
            "folder_prefix": folder_prefix,
        }
        
        print(f"[OSS配置] 配置已加载")
        print(f"[OSS配置] Bucket: {bucket_name}")
        print(f"[OSS配置] Endpoint: {endpoint}")
        print(f"[OSS配置] 上传路径: {folder_prefix}")
        
        return (config,)


# ============================================================
# 图像擦除补全节点
# ============================================================

class HaoranImageErase:
    """
    图像擦除补全节点 (image-erase-completion)
    
    将指定区域的内容擦除并智能补全背景。
    
    功能说明：
    - 擦除掩码：指定要擦除的区域（白色区域会被擦除）
    - 保留掩码：指定要保留的区域（可选，用于保护特定内容）
    - 膨胀掩码：建议算法分割的掩码开启，涂抹掩码关闭
    - 快速模式：生成更快但细节较少
    
    注意：此 API 支持 Base64 输入，无需 OSS 配置。
    """
    
    CATEGORY = "昊然"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 图像输入
                "图像": ("IMAGE",),
                "擦除掩码": ("MASK",),
                
                # 处理参数
                "膨胀掩码": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "建议：算法分割的掩码开启，手动涂抹的掩码关闭"
                }),
                "快速模式": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "快速模式推理耗时约为四分之一，但细节较少"
                }),
                "添加水印": ("BOOLEAN", {"default": False}),
                "超时秒数": ("INT", {"default": 180, "min": 30, "max": 600}),
            },
            "optional": {
                # 保留区域掩码（可选）
                "保留掩码": ("MASK",),
                # API配置
                "api_config": ("WANX_API",),
            }
        }
    
    def process(
        self,
        图像: torch.Tensor,
        擦除掩码: torch.Tensor,
        膨胀掩码: bool,
        快速模式: bool,
        添加水印: bool,
        超时秒数: int,
        保留掩码: Optional[torch.Tensor] = None,
        api_config: Optional[Dict] = None,
    ) -> Tuple[torch.Tensor]:
        """执行图像擦除补全"""
        
        print(f"\n{'='*50}")
        print(f"[ImageErase] 图像擦除补全")
        print(f"[ImageErase] 膨胀掩码: {膨胀掩码}")
        print(f"[ImageErase] 快速模式: {快速模式}")
        print(f"{'='*50}")
        
        # 转换图像为 Base64（使用JPEG压缩，限制尺寸768，带data:前缀）
        image_base64 = tensor_to_base64(图像, format="JPEG", with_prefix=True, max_size=768, quality=70)
        print(f"[ImageErase] 图像已转换为 Base64")
        
        # 转换擦除掩码为 Base64（带前缀）
        mask_base64 = mask_tensor_to_base64(擦除掩码, format="PNG", max_size=768, with_prefix=True)
        print(f"[ImageErase] 擦除掩码已转换为 Base64")
        
        # 转换保留掩码（如果有）
        foreground_base64 = None
        if 保留掩码 is not None:
            foreground_base64 = mask_tensor_to_base64(保留掩码, format="PNG", max_size=768, with_prefix=True)
            print(f"[ImageErase] 保留掩码已转换为 Base64")
        
        # 获取 API Key 和地域
        final_api_key = None
        region = "beijing"
        
        if api_config:
            if api_config.get("api_key"):
                final_api_key = api_config["api_key"]
                print(f"[ImageErase] 使用 API 配置节点的 API Key")
            if api_config.get("region"):
                region = api_config["region"]
        
        # 创建 API 客户端
        try:
            client = ImageEraseClient(api_key=final_api_key, region=region)
        except ValueError as e:
            raise ValueError(str(e))
        
        # 调用 API
        try:
            result = client.erase_image(
                image_url=image_base64,
                mask_url=mask_base64,
                foreground_url=foreground_base64,
                dilate_flag=膨胀掩码,
                fast_mode=快速模式,
                add_watermark=添加水印,
                timeout=超时秒数,
            )
        except WanxAPIError as e:
            error_msg = self._format_error_message(e)
            raise RuntimeError(error_msg)
        
        # 获取结果图像 URL
        output_url = result.get("output_image_url")
        if not output_url:
            raise RuntimeError("API 返回结果为空")
        
        print(f"[ImageErase] 下载结果图像...")
        output_tensor = download_image_as_tensor(output_url)
        
        # 打印使用统计
        usage = result.get("usage", {})
        if usage:
            print(f"[ImageErase] 使用统计: {usage}")
        
        print(f"[ImageErase] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output_tensor,)
    
    def _format_error_message(self, error: WanxAPIError) -> str:
        """格式化错误信息"""
        error_messages = {
            "InvalidApiKey": "API Key 无效，请检查配置",
            "Arrearage": "账户欠费，请充值后重试",
            "DataInspectionFailed": "内容安全审核不通过，请修改输入内容",
            "TIMEOUT": "任务超时，请增加超时时间或稍后重试",
            "TASK_FAILED": "任务执行失败",
            "TASK_CANCELED": "任务已被取消",
            "NETWORK_ERROR": "网络请求失败，请检查网络连接",
        }
        
        friendly_msg = error_messages.get(error.code, error.message)
        
        return f"[ImageErase 错误] {friendly_msg}\n错误码: {error.code}\n详细信息: {error.message}"


# ============================================================
# 图像局部重绘节点
# ============================================================

class HaoranInpainting:
    """
    图像局部重绘节点 (wanx-x-painting)
    
    对图像的指定区域进行智能重绘，根据提示词生成新内容。
    
    功能说明：
    - 提示词：描述期望生成的内容
    - 掩码：指定重绘区域（白色区域会被重绘）
    - 风格：可选择输出风格（如3D卡通、动画等）
    - 输出尺寸：可选择输出分辨率
    
    重要：此 API 不支持 Base64 输入，需要配置 OSS 上传图片！
    """
    
    CATEGORY = "昊然"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    # 风格选项
    STYLE_OPTIONS = [
        "auto（默认）",
        "3d cartoon（3D卡通）",
        "anime（动画）",
        "oil painting（油画）",
        "watercolor（水彩）",
        "sketch（素描）",
        "chinese painting（中国画）",
        "flat illustration（扁平插画）",
    ]
    
    # 尺寸选项
    SIZE_OPTIONS = ["1024*1024", "720*1280", "1280*720"]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 图像输入
                "图像": ("IMAGE",),
                "掩码": ("MASK",),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述期望生成的内容，如：一只狗戴着红色眼镜"
                }),
                
                # 风格和尺寸
                "风格": (cls.STYLE_OPTIONS, {"default": "auto（默认）"}),
                "输出尺寸": (cls.SIZE_OPTIONS, {"default": "1024*1024"}),
                
                # 生成参数
                "生成数量": ("INT", {"default": 1, "min": 1, "max": 4}),
                "超时秒数": ("INT", {"default": 180, "min": 30, "max": 600}),
            },
            "optional": {
                # API 配置
                "api_config": ("WANX_API",),
                # OSS 配置（必需）
                "oss_config": ("OSS_CONFIG",),
            }
        }
    
    def process(
        self,
        图像: torch.Tensor,
        掩码: torch.Tensor,
        提示词: str,
        风格: str,
        输出尺寸: str,
        生成数量: int,
        超时秒数: int,
        api_config: Optional[Dict] = None,
        oss_config: Optional[Dict] = None,
    ) -> Tuple[torch.Tensor]:
        """执行图像局部重绘"""
        
        # 验证提示词
        if not 提示词.strip():
            raise ValueError("请输入提示词描述期望生成的内容")
        
        # 验证 OSS 配置
        if not oss_config:
            raise ValueError(
                "图像局部重绘需要 OSS 配置！\n"
                "请添加「Haoran OSS配置」节点并连接到 oss_config 输入。\n"
                "原因：此 API 不支持 Base64 输入，需要上传图片到 OSS 获取公网 URL。"
            )
        
        print(f"\n{'='*50}")
        print(f"[Inpainting] 图像局部重绘")
        print(f"[Inpainting] 提示词: {提示词[:50]}..." if len(提示词) > 50 else f"[Inpainting] 提示词: {提示词}")
        print(f"[Inpainting] 风格: {风格}")
        print(f"[Inpainting] 尺寸: {输出尺寸}")
        print(f"[Inpainting] 生成数量: {生成数量}")
        print(f"{'='*50}")
        
        # 创建 OSS 客户端
        try:
            oss_client = OSSClient(
                access_key_id=oss_config["access_key_id"],
                access_key_secret=oss_config["access_key_secret"],
                bucket_name=oss_config["bucket_name"],
                endpoint=oss_config["endpoint"],
                folder_prefix=oss_config.get("folder_prefix", "comfyui/"),
            )
        except Exception as e:
            raise ValueError(f"OSS 配置错误: {str(e)}")
        
        # 转换图像为 bytes 并上传到 OSS
        import io
        from PIL import Image
        import numpy as np
        
        # 图像 tensor -> PIL -> bytes
        image_np = 图像[0].cpu().numpy()
        image_np = (image_np * 255).astype(np.uint8)
        pil_image = Image.fromarray(image_np)
        
        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        
        print(f"[Inpainting] 上传图像到 OSS...")
        image_url = oss_client.upload_image(image_bytes, content_type="image/png")
        
        # 掩码 tensor -> PIL -> bytes
        mask_np = 掩码.cpu().numpy()
        if len(mask_np.shape) == 3:
            mask_np = mask_np[0]  # 取第一个通道
        mask_np = (mask_np * 255).astype(np.uint8)
        mask_pil = Image.fromarray(mask_np, mode="L")
        
        # 转换为 RGB（白色区域为重绘区域）
        mask_rgb = Image.new("RGB", mask_pil.size, (0, 0, 0))
        mask_rgb.paste((255, 255, 255), mask=mask_pil)
        
        buffer = io.BytesIO()
        mask_rgb.save(buffer, format="PNG")
        mask_bytes = buffer.getvalue()
        
        print(f"[Inpainting] 上传掩码到 OSS...")
        mask_url = oss_client.upload_image(mask_bytes, content_type="image/png")
        
        # 获取 API Key
        final_api_key = None
        if api_config and api_config.get("api_key"):
            final_api_key = api_config["api_key"]
            print(f"[Inpainting] 使用 API 配置节点的 API Key")
        
        # 创建 API 客户端
        try:
            client = InpaintingClient(api_key=final_api_key)
        except ValueError as e:
            raise ValueError(str(e))
        
        # 解析风格
        style_value = "<auto>"
        if 风格 and "（" in 风格:
            style_value = "<" + 风格.split("（")[0] + ">"
        elif 风格 == "auto（默认）":
            style_value = "<auto>"
        
        # 调用 API
        try:
            result = client.inpaint_image(
                prompt=提示词.strip(),
                base_image_url=image_url,
                mask_image_url=mask_url,
                style=style_value,
                size=输出尺寸,
                n=生成数量,
                timeout=超时秒数,
            )
        except WanxAPIError as e:
            error_msg = self._format_error_message(e)
            raise RuntimeError(error_msg)
        
        # 获取结果图像
        results = result.get("results", [])
        if not results:
            raise RuntimeError("API 返回结果为空")
        
        print(f"[Inpainting] 获取到 {len(results)} 张结果图像")
        
        # 下载所有结果图像
        output_tensors = []
        for i, item in enumerate(results):
            url = item.get("url")
            if not url:
                # 检查是否有错误
                if item.get("code"):
                    print(f"[Inpainting] 图像 {i+1} 生成失败: {item.get('message', '未知错误')}")
                continue
            
            print(f"[Inpainting] 下载图像 {i+1}/{len(results)}...")
            tensor = download_image_as_tensor(url)
            output_tensors.append(tensor)
        
        if not output_tensors:
            raise RuntimeError("无法下载任何结果图像")
        
        # 合并为批次 tensor
        output = batch_tensors(output_tensors)
        
        # 打印使用统计
        usage = result.get("usage", {})
        if usage:
            print(f"[Inpainting] 使用统计: {usage}")
        
        print(f"[Inpainting] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)
    
    def _format_error_message(self, error: WanxAPIError) -> str:
        """格式化错误信息"""
        error_messages = {
            "InvalidApiKey": "API Key 无效，请检查配置",
            "Arrearage": "账户欠费，请充值后重试",
            "DataInspectionFailed": "内容安全审核不通过，请修改输入内容",
            "TIMEOUT": "任务超时，请增加超时时间或稍后重试",
            "TASK_FAILED": "任务执行失败",
            "TASK_CANCELED": "任务已被取消",
            "NETWORK_ERROR": "网络请求失败，请检查网络连接",
            "InvalidParameter": "参数错误，请检查输入",
        }
        
        friendly_msg = error_messages.get(error.code, error.message)
        
        return f"[Inpainting 错误] {friendly_msg}\n错误码: {error.code}\n详细信息: {error.message}"


# ============================================================
# 火山引擎节点
# ============================================================

from .volc_client import VolcEngineClient, get_volc_client_from_env


class HaoranVolcAPIConfig:
    """
    火山引擎 API 配置节点
    
    用于配置火山引擎 Access Key ID 和 Secret Access Key。
    火山引擎使用签名 V4 鉴权，与阿里云百炼的 API Key 方式不同。
    """
    
    CATEGORY = "昊然/火山引擎"
    FUNCTION = "load_config"
    RETURN_TYPES = ("VOLC_API",)
    RETURN_NAMES = ("volc_config",)
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "access_key_id": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "AKLT...",
                    "dynamicPrompts": False,
                }),
                "secret_access_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Secret...",
                    "dynamicPrompts": False,
                }),
            }
        }
    
    def load_config(self, access_key_id: str, secret_access_key: str) -> Tuple[Dict]:
        """
        加载火山引擎 API 配置
        """
        import os
        
        # 如果未提供，尝试从环境变量获取
        ak = access_key_id.strip()
        sk = secret_access_key.strip()
        
        if not ak:
            ak = os.getenv("VOLC_ACCESSKEY", "")
        if not sk:
            sk = os.getenv("VOLC_SECRETKEY", "")
        
        if not ak or not sk:
            print("[火山引擎配置] 警告: 凭证为空")
            print("[火山引擎配置] 请配置 access_key_id 和 secret_access_key")
            print("[火山引擎配置] 或设置环境变量 VOLC_ACCESSKEY 和 VOLC_SECRETKEY")
        else:
            print(f"[火山引擎配置] 配置已加载")
            print(f"[火山引擎配置] Access Key: {'*' * 12 + ak[-4:] if len(ak) > 4 else '未配置'}")
        
        config = {
            "access_key_id": ak,
            "secret_access_key": sk,
        }
        
        return (config,)


class HaoranVolcInpaintErase:
    """
    火山引擎 涂抹消除节点
    
    消除图像指定区域，不支持 prompt，适合路人消除、杂物消除、水印消除。
    建议一次性给客户返回 3-4 个效果供挑选。
    """
    
    CATEGORY = "昊然/火山引擎"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    # 质量等级选项
    QUALITY_OPTIONS = ["H（最高质量，较慢）", "M（中等质量，一般）", "L（较低质量，最快）"]
    # 水印位置选项
    LOGO_POSITION_OPTIONS = ["右下角", "左下角", "左上角", "右上角"]
    # 水印语言选项
    LOGO_LANGUAGE_OPTIONS = ["中文", "英文"]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
                "掩码": ("MASK",),
            },
            "optional": {
                "采样步数": ("INT", {
                    "default": 30,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "display": "number"
                }),
                "强度": ("FLOAT", {
                    "default": 0.8,
                    "min": 0.1,
                    "max": 1.0,
                    "step": 0.05,
                    "display": "slider"
                }),
                "随机种子": ("INT", {
                    "default": 0,
                    "min": -1,
                    "max": 2147483647,
                    "step": 1,
                    "display": "number"
                }),
                "膨胀半径": ("INT", {
                    "default": 15,
                    "min": 0,
                    "max": 100,
                    "step": 1,
                    "display": "number"
                }),
                "质量等级": (cls.QUALITY_OPTIONS, {"default": "M（中等质量，一般）"}),
                "返回URL": ("BOOLEAN", {"default": True}),
                "添加水印": ("BOOLEAN", {"default": False}),
                "水印位置": (cls.LOGO_POSITION_OPTIONS, {"default": "右下角"}),
                "水印语言": (cls.LOGO_LANGUAGE_OPTIONS, {"default": "中文"}),
                "水印透明度": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "display": "slider"
                }),
                "自定义水印文字": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "volc_config": ("VOLC_API",),
            }
        }
    
    def process(
        self,
        图像,
        掩码,
        采样步数: int = 30,
        强度: float = 0.8,
        随机种子: int = 0,
        膨胀半径: int = 15,
        质量等级: str = "M（中等质量，一般）",
        返回URL: bool = True,
        添加水印: bool = False,
        水印位置: str = "右下角",
        水印语言: str = "中文",
        水印透明度: float = 1.0,
        自定义水印文字: str = "",
        volc_config: Optional[Dict] = None,
    ):
        """涂抹消除处理"""
        print(f"\n{'='*50}")
        print(f"[火山涂抹消除] 开始处理...")
        
        # 获取客户端
        client = self._get_client(volc_config)
        
        # 转换图像为 Base64（不含前缀）
        image_base64 = tensor_to_base64(图像, format="JPEG", with_prefix=False, max_size=4096, quality=90)
        mask_base64 = mask_tensor_to_base64(掩码, format="PNG", with_prefix=False, max_size=4096)
        
        print(f"[火山涂抹消除] 图像已转换")
        
        # 解析质量等级
        quality = 质量等级[0]  # 取 H/M/L
        
        # 构建水印信息
        logo_info = None
        if 添加水印:
            position_map = {"右下角": 0, "左下角": 1, "左上角": 2, "右上角": 3}
            language_map = {"中文": 0, "英文": 1}
            logo_info = {
                "add_logo": True,
                "position": position_map.get(水印位置, 0),
                "language": language_map.get(水印语言, 0),
                "opacity": 水印透明度,
            }
            if 自定义水印文字:
                logo_info["logo_text_content"] = 自定义水印文字
        
        # 调用 API
        try:
            result = client.inpainting_erase(
                image_base64=image_base64,
                mask_base64=mask_base64,
                steps=采样步数,
                strength=强度,
                seed=随机种子,
                dilate_size=膨胀半径,
                quality=quality,
                return_url=返回URL,
                logo_info=logo_info,
            )
        except Exception as e:
            raise RuntimeError(f"[火山涂抹消除] API 错误: {str(e)}")
        
        # 解析结果
        output_tensor = self._parse_result(result)
        
        print(f"[火山涂抹消除] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output_tensor,)
    
    def _get_client(self, volc_config: Optional[Dict]) -> VolcEngineClient:
        """获取火山引擎客户端"""
        if volc_config:
            ak = volc_config.get("access_key_id", "")
            sk = volc_config.get("secret_access_key", "")
            if ak and sk:
                return VolcEngineClient(ak, sk)
        
        # 尝试从环境变量获取
        client = get_volc_client_from_env()
        if client:
            return client
        
        raise ValueError(
            "请配置火山引擎凭证！\n"
            "方式一：添加「火山引擎 API 配置」节点\n"
            "方式二：设置环境变量 VOLC_ACCESSKEY 和 VOLC_SECRETKEY"
        )
    
    def _parse_result(self, result: Dict) -> torch.Tensor:
        """解析 API 返回结果"""
        data = result.get("data", {})
        
        # 优先使用 URL
        image_urls = data.get("image_urls", [])
        if image_urls:
            print(f"[火山涂抹消除] 下载结果图像...")
            return download_image_as_tensor(image_urls[0])
        
        # 使用 Base64
        base64_list = data.get("binary_data_base64", [])
        if base64_list:
            import base64
            import io
            from PIL import Image
            import numpy as np
            
            img_data = base64.b64decode(base64_list[0])
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            return torch.from_numpy(img_np).unsqueeze(0)
        
        raise RuntimeError("API 返回结果为空")


class HaoranVolcInpaintEdit:
    """
    火山引擎 涂抹编辑节点
    
    按照 prompt 重新绘制指定区域，支持生成新内容替换原区域。
    建议一次性给客户返回 3-4 个效果供挑选。
    """
    
    CATEGORY = "昊然/火山引擎"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    # 水印位置选项
    LOGO_POSITION_OPTIONS = ["右下角", "左下角", "左上角", "右上角"]
    # 水印语言选项
    LOGO_LANGUAGE_OPTIONS = ["中文", "英文"]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
                "掩码": ("MASK",),
            },
            "optional": {
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述要生成的内容，如：一只小狗"
                }),
                "采样步数": ("INT", {
                    "default": 25,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "display": "number"
                }),
                "文本影响度": ("FLOAT", {
                    "default": 5.0,
                    "min": 1.0,
                    "max": 20.0,
                    "step": 0.5,
                    "display": "slider"
                }),
                "随机种子": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                    "step": 1,
                    "display": "number"
                }),
                "返回URL": ("BOOLEAN", {"default": True}),
                "添加水印": ("BOOLEAN", {"default": False}),
                "水印位置": (cls.LOGO_POSITION_OPTIONS, {"default": "右下角"}),
                "水印语言": (cls.LOGO_LANGUAGE_OPTIONS, {"default": "中文"}),
                "水印透明度": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "display": "slider"
                }),
                "自定义水印文字": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "volc_config": ("VOLC_API",),
            }
        }
    
    def process(
        self,
        图像,
        掩码,
        提示词: str = "",
        采样步数: int = 25,
        文本影响度: float = 5.0,
        随机种子: int = -1,
        返回URL: bool = True,
        添加水印: bool = False,
        水印位置: str = "右下角",
        水印语言: str = "中文",
        水印透明度: float = 1.0,
        自定义水印文字: str = "",
        volc_config: Optional[Dict] = None,
    ):
        """涂抹编辑处理"""
        print(f"\n{'='*50}")
        print(f"[火山涂抹编辑] 开始处理...")
        if 提示词:
            print(f"[火山涂抹编辑] 提示词: {提示词[:50]}...")
        
        # 获取客户端
        client = self._get_client(volc_config)
        
        # 转换图像为 Base64（不含前缀）
        image_base64 = tensor_to_base64(图像, format="JPEG", with_prefix=False, max_size=4096, quality=90)
        mask_base64 = mask_tensor_to_base64(掩码, format="PNG", with_prefix=False, max_size=4096)
        
        print(f"[火山涂抹编辑] 图像已转换")
        
        # 构建水印信息
        logo_info = None
        if 添加水印:
            position_map = {"右下角": 0, "左下角": 1, "左上角": 2, "右上角": 3}
            language_map = {"中文": 0, "英文": 1}
            logo_info = {
                "add_logo": True,
                "position": position_map.get(水印位置, 0),
                "language": language_map.get(水印语言, 0),
                "opacity": 水印透明度,
            }
            if 自定义水印文字:
                logo_info["logo_text_content"] = 自定义水印文字
        
        # 调用 API
        try:
            result = client.inpainting_edit(
                image_base64=image_base64,
                mask_base64=mask_base64,
                custom_prompt=提示词.strip(),
                steps=采样步数,
                scale=文本影响度,
                seed=随机种子,
                return_url=返回URL,
                logo_info=logo_info,
            )
        except Exception as e:
            raise RuntimeError(f"[火山涂抹编辑] API 错误: {str(e)}")
        
        # 解析结果
        output_tensor = self._parse_result(result)
        
        print(f"[火山涂抹编辑] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output_tensor,)
    
    def _get_client(self, volc_config: Optional[Dict]) -> VolcEngineClient:
        """获取火山引擎客户端"""
        if volc_config:
            ak = volc_config.get("access_key_id", "")
            sk = volc_config.get("secret_access_key", "")
            if ak and sk:
                return VolcEngineClient(ak, sk)
        
        # 尝试从环境变量获取
        client = get_volc_client_from_env()
        if client:
            return client
        
        raise ValueError(
            "请配置火山引擎凭证！\n"
            "方式一：添加「火山引擎 API 配置」节点\n"
            "方式二：设置环境变量 VOLC_ACCESSKEY 和 VOLC_SECRETKEY"
        )
    
    def _parse_result(self, result: Dict) -> torch.Tensor:
        """解析 API 返回结果"""
        data = result.get("data", {})
        
        # 优先使用 URL
        image_urls = data.get("image_urls", [])
        if image_urls:
            print(f"[火山涂抹编辑] 下载结果图像...")
            return download_image_as_tensor(image_urls[0])
        
        # 使用 Base64
        base64_list = data.get("binary_data_base64", [])
        if base64_list:
            import base64
            import io
            from PIL import Image
            import numpy as np
            
            img_data = base64.b64decode(base64_list[0])
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            return torch.from_numpy(img_np).unsqueeze(0)
        
        raise RuntimeError("API 返回结果为空")


class HaoranVolcOutpainting:
    """
    火山引擎 智能扩图节点
    
    智能扩展图像边界，支持两种互斥模式（四边扩展优先）：
    - 四边扩展：自定义每边扩展比例（任意一边不为0时生效）
    - 等比扩展：四边同比例扩展（四边都为0时使用此模式）
    """
    
    CATEGORY = "昊然/火山引擎"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    # 水印位置选项
    LOGO_POSITION_OPTIONS = ["右下角", "左下角", "左上角", "右上角"]
    # 水印语言选项
    LOGO_LANGUAGE_OPTIONS = ["中文", "英文"]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
            },
            "optional": {
                # ===== 比例模式 =====
                "上扩比例": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "display": "slider"
                }),
                "下扩比例": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "display": "slider"
                }),
                "左扩比例": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "display": "slider"
                }),
                "右扩比例": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "display": "slider"
                }),
                
                # ===== 等比扩展（比例都为0时使用）=====
                "等比扩展比例": ("FLOAT", {
                    "default": 0.1,
                    "min": 0.01,
                    "max": 1.0,
                    "step": 0.05,
                    "display": "slider"
                }),
                
                # 通用参数
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述扩展区域的内容，如：蓝色的海洋"
                }),
                "采样步数": ("INT", {
                    "default": 30,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "display": "number"
                }),
                "强度": ("FLOAT", {
                    "default": 0.8,
                    "min": 0.1,
                    "max": 1.0,
                    "step": 0.05,
                    "display": "slider"
                }),
                "文本影响度": ("FLOAT", {
                    "default": 7.0,
                    "min": 1.0,
                    "max": 20.0,
                    "step": 0.5,
                    "display": "slider"
                }),
                "随机种子": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                    "step": 1,
                    "display": "number"
                }),
                "最大输出宽度": ("INT", {
                    "default": 1920,
                    "min": 64,
                    "max": 4096,
                    "step": 64,
                    "display": "number"
                }),
                "最大输出高度": ("INT", {
                    "default": 1920,
                    "min": 64,
                    "max": 4096,
                    "step": 64,
                    "display": "number"
                }),
                "返回URL": ("BOOLEAN", {"default": True}),
                "添加水印": ("BOOLEAN", {"default": False}),
                "水印位置": (cls.LOGO_POSITION_OPTIONS, {"default": "右下角"}),
                "水印语言": (cls.LOGO_LANGUAGE_OPTIONS, {"default": "中文"}),
                "水印透明度": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "display": "slider"
                }),
                "自定义水印文字": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "volc_config": ("VOLC_API",),
            }
        }
    
    def process(
        self,
        图像,
        上扩比例: float = 0.0,
        下扩比例: float = 0.0,
        左扩比例: float = 0.0,
        右扩比例: float = 0.0,
        等比扩展比例: float = 0.1,
        提示词: str = "",
        采样步数: int = 30,
        强度: float = 0.8,
        文本影响度: float = 7.0,
        随机种子: int = -1,
        最大输出宽度: int = 1920,
        最大输出高度: int = 1920,
        返回URL: bool = True,
        添加水印: bool = False,
        水印位置: str = "右下角",
        水印语言: str = "中文",
        水印透明度: float = 1.0,
        自定义水印文字: str = "",
        volc_config: Optional[Dict] = None,
    ):
        """智能扩图处理"""
        print(f"\n{'='*50}")
        print(f"[火山智能扩图] 开始处理...")
        
        # 获取客户端
        client = self._get_client(volc_config)
        
        # 互斥逻辑：四边扩展优先
        # 如果四边有任意一个不为0，使用四边扩展；否则使用等比扩展
        if 上扩比例 > 0 or 下扩比例 > 0 or 左扩比例 > 0 or 右扩比例 > 0:
            # 四边扩展模式
            top, bottom, left, right = 上扩比例, 下扩比例, 左扩比例, 右扩比例
            print(f"[火山智能扩图] 模式: 四边扩展")
            print(f"[火山智能扩图] 扩展比例 - 上:{top} 下:{bottom} 左:{left} 右:{right}")
        else:
            # 等比扩展模式
            ratio = 等比扩展比例 if 等比扩展比例 > 0 else 0.1
            top = bottom = left = right = ratio
            print(f"[火山智能扩图] 模式: 等比扩展")
            print(f"[火山智能扩图] 等比扩展比例: {ratio}")
        
        # 转换图像为 Base64
        image_base64 = tensor_to_base64(图像, format="JPEG", with_prefix=False, max_size=4096, quality=90)
        print(f"[火山智能扩图] 图像已转换")
        
        # 构建水印信息
        logo_info = None
        if 添加水印:
            position_map = {"右下角": 0, "左下角": 1, "左上角": 2, "右上角": 3}
            language_map = {"中文": 0, "英文": 1}
            logo_info = {
                "add_logo": True,
                "position": position_map.get(水印位置, 0),
                "language": language_map.get(水印语言, 0),
                "opacity": 水印透明度,
            }
            if 自定义水印文字:
                logo_info["logo_text_content"] = 自定义水印文字
        
        # 调用 API
        try:
            result = client.outpainting(
                image_base64=image_base64,
                mask_base64=None,  # 不使用画布模式
                custom_prompt=提示词.strip(),
                top=top,
                bottom=bottom,
                left=left,
                right=right,
                steps=采样步数,
                strength=强度,
                scale=文本影响度,
                seed=随机种子,
                max_width=最大输出宽度,
                max_height=最大输出高度,
                return_url=返回URL,
                logo_info=logo_info,
            )
        except Exception as e:
            raise RuntimeError(f"[火山智能扩图] API 错误: {str(e)}")
        
        # 解析结果
        output_tensor = self._parse_result(result)
        
        print(f"[火山智能扩图] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output_tensor,)
    
    def _get_client(self, volc_config: Optional[Dict]) -> VolcEngineClient:
        """获取火山引擎客户端"""
        if volc_config:
            ak = volc_config.get("access_key_id", "")
            sk = volc_config.get("secret_access_key", "")
            if ak and sk:
                return VolcEngineClient(ak, sk)
        
        # 尝试从环境变量获取
        client = get_volc_client_from_env()
        if client:
            return client
        
        raise ValueError(
            "请配置火山引擎凭证！\n"
            "方式一：添加「火山引擎 API 配置」节点\n"
            "方式二：设置环境变量 VOLC_ACCESSKEY 和 VOLC_SECRETKEY"
        )
    
    def _parse_result(self, result: Dict) -> torch.Tensor:
        """解析 API 返回结果"""
        data = result.get("data", {})
        
        # 优先使用 URL
        image_urls = data.get("image_urls", [])
        if image_urls:
            print(f"[火山智能扩图] 下载结果图像...")
            return download_image_as_tensor(image_urls[0])
        
        # 使用 Base64
        base64_list = data.get("binary_data_base64", [])
        if base64_list:
            import base64
            import io
            from PIL import Image
            import numpy as np
            
            img_data = base64.b64decode(base64_list[0])
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            return torch.from_numpy(img_np).unsqueeze(0)
        
        raise RuntimeError("API 返回结果为空")


# ============================================================
# Google Cloud Vertex AI Imagen 节点
# ============================================================

from .gcp_client import (
    GoogleCloudAuth,
    GoogleCloudAuthWIF,
    GoogleImagenClient,
    MODEL_OPTIONS as GCP_MODEL_OPTIONS,
    LOCATION_OPTIONS as GCP_LOCATION_OPTIONS,
    extract_model_id,
    parse_imagen_response,
)

# 认证方式选项
GCP_AUTH_OPTIONS = [
    "Service Account JSON",
    "WIF 工作负载身份联合",
]


class HaoranGCPAPIConfig:
    """
    Google Cloud Vertex AI Imagen API 配置节点
    
    支持两种认证方式：Service Account JSON 和 WIF 工作负载身份联合
    """
    
    CATEGORY = "昊然/Google Cloud"
    FUNCTION = "load_config"
    RETURN_TYPES = ("GCP_API",)
    RETURN_NAMES = ("gcp_config",)
    
    DESCRIPTION = """Google Cloud Vertex AI Imagen API 配置节点

【认证方式说明】

◆ Service Account JSON（传统方式）
  适用：个人/测试环境
  步骤：
  1. GCP Console > IAM > 服务账号
  2. 创建密钥 > JSON
  3. 将下载的 JSON 内容粘贴到输入框

◆ WIF 工作负载身份联合（推荐）
  适用：企业/生产环境（零密钥方案）
  优势：无长期密钥，更安全；令牌自动刷新
  步骤：
  1. 访问 https://console.cloud.google.com/iam-admin/workload-identity-pools
  2. 创建工作负载身份池
  3. 添加身份提供方（GitHub/GitLab/OIDC/AWS/Azure）
  4. 关联服务账号并授权
  5. 下载「客户端库配置」
  6. 将配置 JSON 内容粘贴到输入框

【可用模型列表】（仅正式版）

◆ imagen-3.0-capability-001 (Imagen 3 编辑版) ★推荐
  功能：插入对象、移除对象、扩绘扩图、替换背景

◆ imagen-4.0-generate-001 (Imagen 4 生成版)
  功能：文生图，质量最高

◆ imagen-3.0-generate-002 (Imagen 3 生成版)
  功能：文生图

◆ imagen-3.0-fast-generate-001 (Imagen 3 快速版)
  功能：文生图，低延迟
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "认证方式": (GCP_AUTH_OPTIONS, {"default": GCP_AUTH_OPTIONS[0]}),
                "project_id": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "your-project-id",
                    "dynamicPrompts": False,
                }),
                "location": (GCP_LOCATION_OPTIONS, {"default": "us-central1"}),
                "模型": (GCP_MODEL_OPTIONS, {"default": GCP_MODEL_OPTIONS[0]}),
            },
            "optional": {
                "service_account_json": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "【Service Account JSON 认证】粘贴 JSON 密钥内容..."
                }),
                "wif_config_json": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "【WIF 认证】粘贴工作负载身份联合配置 JSON..."
                }),
                "模型_手动输入": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "优先使用手动输入的模型名称",
                    "dynamicPrompts": False,
                }),
            }
        }
    
    def load_config(
        self,
        认证方式: str,
        project_id: str,
        location: str,
        模型: str,
        service_account_json: str = "",
        wif_config_json: str = "",
        模型_手动输入: str = "",
    ) -> Tuple[Dict]:
        """加载 Google Cloud API 配置"""
        
        # 验证项目 ID
        if not project_id.strip():
            raise ValueError("请提供项目 ID")
        
        # 确定使用的模型
        if 模型_手动输入 and 模型_手动输入.strip():
            model = 模型_手动输入.strip()
            print(f"[GCP配置] 使用手动输入的模型: {model}")
        else:
            model = extract_model_id(模型)
            print(f"[GCP配置] 使用下拉选择的模型: {model}")
        
        # 根据认证方式创建认证对象
        auth = None
        
        if 认证方式 == "Service Account JSON":
            if not service_account_json or not service_account_json.strip():
                raise ValueError(
                    "请粘贴 Service Account JSON 内容！\n"
                    "获取方式：GCP Console > IAM > 服务账号 > 创建密钥 > JSON"
                )
            try:
                auth = GoogleCloudAuth(service_account_json)
                print(f"[GCP配置] 使用 Service Account JSON 认证")
            except Exception as e:
                raise ValueError(f"Service Account JSON 认证失败: {str(e)}")
                
        elif 认证方式 == "WIF 工作负载身份联合":
            if not wif_config_json or not wif_config_json.strip():
                raise ValueError(
                    "请粘贴 WIF 配置 JSON 内容！\n"
                    "获取方式：GCP Console > IAM > Workload Identity Federation > 下载客户端库配置"
                )
            try:
                auth = GoogleCloudAuthWIF(wif_config_json)
                print(f"[GCP配置] 使用 WIF 工作负载身份联合认证")
            except Exception as e:
                raise ValueError(f"WIF 认证失败: {str(e)}")
        else:
            raise ValueError(f"未知的认证方式: {认证方式}")
        
        # 测试获取 token
        try:
            token = auth.get_access_token()
            print(f"[GCP配置] 认证成功，Token: {'*' * 20}...{token[-10:]}")
        except Exception as e:
            raise ValueError(f"获取访问令牌失败: {str(e)}")
        
        config = {
            "auth": auth,
            "project_id": project_id.strip(),
            "location": location,
            "model": model,
        }
        
        print(f"[GCP配置] 配置已加载")
        print(f"[GCP配置] 认证方式: {认证方式}")
        print(f"[GCP配置] 项目: {project_id}")
        print(f"[GCP配置] 区域: {location}")
        print(f"[GCP配置] 模型: {model}")
        
        return (config,)


class HaoranImagenInsertObject:
    """
    Google Imagen 插入对象节点
    
    在指定蒙版区域生成新对象。
    """
    
    CATEGORY = "昊然/Google Cloud"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    DESCRIPTION = """Imagen 插入对象

【功能说明】
在图像的蒙版区域内生成新对象。蒙版的白色区域将被替换为根据提示词生成的新内容。

【参数说明】
- 图像：输入的基础图像
- 掩码：白色区域为要插入对象的位置
- 提示词：描述要插入的对象，如"一只可爱的小猫"
- 负面提示词：描述不想生成的内容
- 生成数量：一次生成多张供选择，最多4张

【高级参数】
- 蒙版膨胀：扩大蒙版区域的比例，建议0.01可弥补不完美的蒙版
- 采样步数：越大效果越好但耗时增加，建议35-75
- 随机种子：-1表示随机，固定值可复现结果
- 超时时间：API 请求超时秒数

【使用技巧】
1. 蒙版边缘要尽量贴合想要替换的区域
2. 提示词要具体描述要插入的对象
3. 如果效果不好，可以增加采样步数
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gcp_config": ("GCP_API",),
                "图像": ("IMAGE",),
                "掩码": ("MASK",),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述要插入的对象，如：一只可爱的小猫"
                }),
            },
            "optional": {
                "负面提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述不想生成的内容"
                }),
                "生成数量": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                }),
                "蒙版膨胀": ("FLOAT", {
                    "default": 0.01,
                    "min": 0.0,
                    "max": 0.1,
                    "step": 0.005,
                    "display": "slider"
                }),
                "采样步数": ("INT", {
                    "default": 35,
                    "min": 10,
                    "max": 75,
                    "step": 5,
                }),
                "随机种子": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                }),
                "超时秒数": ("INT", {
                    "default": 120,
                    "min": 30,
                    "max": 600,
                }),
            }
        }
    
    def process(
        self,
        gcp_config: Dict,
        图像,
        掩码,
        提示词: str,
        负面提示词: str = "",
        生成数量: int = 1,
        蒙版膨胀: float = 0.01,
        采样步数: int = 35,
        随机种子: int = -1,
        超时秒数: int = 120,
    ):
        """插入对象处理"""
        print(f"\n{'='*50}")
        print(f"[Imagen 插入对象] 开始处理...")
        print(f"[Imagen 插入对象] 提示词: {提示词[:50]}...")
        
        if not 提示词.strip():
            raise ValueError("请输入提示词描述要插入的对象")
        
        # 转换图像为 Base64
        image_base64 = tensor_to_base64(图像, format="PNG", with_prefix=False, max_size=4096)
        mask_base64 = mask_tensor_to_base64(掩码, format="PNG", with_prefix=False, max_size=4096)
        
        print(f"[Imagen 插入对象] 图像已转换")
        
        # 创建客户端
        client = GoogleImagenClient(
            auth=gcp_config["auth"],
            project_id=gcp_config["project_id"],
            location=gcp_config["location"],
            model=gcp_config["model"],
            timeout=超时秒数,
        )
        
        # 调用 API
        try:
            result = client.insert_object(
                image_base64=image_base64,
                mask_base64=mask_base64,
                prompt=提示词.strip(),
                negative_prompt=负面提示词.strip(),
                dilation=蒙版膨胀,
                base_steps=采样步数,
                sample_count=生成数量,
                seed=随机种子,
            )
        except Exception as e:
            raise RuntimeError(f"[Imagen 插入对象] API 错误: {str(e)}")
        
        # 解析结果
        images = parse_imagen_response(result)
        if not images:
            raise RuntimeError("API 返回结果为空")
        
        print(f"[Imagen 插入对象] 获取到 {len(images)} 张结果图像")
        
        # 转换为 tensor
        output_tensors = []
        for i, img_data in enumerate(images):
            import io
            from PIL import Image
            import numpy as np
            
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            output_tensors.append(torch.from_numpy(img_np).unsqueeze(0))
        
        output = batch_tensors(output_tensors)
        
        print(f"[Imagen 插入对象] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)


class HaoranImagenRemoveObject:
    """
    Google Imagen 移除对象节点
    
    移除蒙版区域内的对象并智能修复。
    """
    
    CATEGORY = "昊然/Google Cloud"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    DESCRIPTION = """Imagen 移除对象

【功能说明】
移除图像中蒙版区域内的对象，并智能修复背景。适合消除路人、杂物、水印等。

【参数说明】
- 图像：输入的基础图像
- 掩码：白色区域为要移除的对象
- 提示词：可选，描述修复后的背景内容
- 负面提示词：描述不想生成的内容
- 生成数量：一次生成多张供选择

【高级参数】
- 蒙版膨胀：扩大蒙版区域的比例，建议0.01
- 采样步数：越大效果越好但耗时增加
- 随机种子：-1表示随机，固定值可复现结果

【使用技巧】
1. 蒙版要完全覆盖要移除的对象
2. 可以稍微扩大蒙版边缘以获得更好的融合效果
3. 提示词可以描述期望的背景，如"干净的草地"
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gcp_config": ("GCP_API",),
                "图像": ("IMAGE",),
                "掩码": ("MASK",),
            },
            "optional": {
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "可选，描述修复后的背景"
                }),
                "负面提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述不想生成的内容"
                }),
                "生成数量": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                }),
                "蒙版膨胀": ("FLOAT", {
                    "default": 0.01,
                    "min": 0.0,
                    "max": 0.1,
                    "step": 0.005,
                    "display": "slider"
                }),
                "采样步数": ("INT", {
                    "default": 35,
                    "min": 10,
                    "max": 75,
                    "step": 5,
                }),
                "随机种子": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                }),
                "超时秒数": ("INT", {
                    "default": 120,
                    "min": 30,
                    "max": 600,
                }),
            }
        }
    
    def process(
        self,
        gcp_config: Dict,
        图像,
        掩码,
        提示词: str = "",
        负面提示词: str = "",
        生成数量: int = 1,
        蒙版膨胀: float = 0.01,
        采样步数: int = 35,
        随机种子: int = -1,
        超时秒数: int = 120,
    ):
        """移除对象处理"""
        print(f"\n{'='*50}")
        print(f"[Imagen 移除对象] 开始处理...")
        
        # 转换图像为 Base64
        image_base64 = tensor_to_base64(图像, format="PNG", with_prefix=False, max_size=4096)
        mask_base64 = mask_tensor_to_base64(掩码, format="PNG", with_prefix=False, max_size=4096)
        
        print(f"[Imagen 移除对象] 图像已转换")
        
        # 创建客户端
        client = GoogleImagenClient(
            auth=gcp_config["auth"],
            project_id=gcp_config["project_id"],
            location=gcp_config["location"],
            model=gcp_config["model"],
            timeout=超时秒数,
        )
        
        # 调用 API
        try:
            result = client.remove_object(
                image_base64=image_base64,
                mask_base64=mask_base64,
                prompt=提示词.strip(),
                negative_prompt=负面提示词.strip(),
                dilation=蒙版膨胀,
                base_steps=采样步数,
                sample_count=生成数量,
                seed=随机种子,
            )
        except Exception as e:
            raise RuntimeError(f"[Imagen 移除对象] API 错误: {str(e)}")
        
        # 解析结果
        images = parse_imagen_response(result)
        if not images:
            raise RuntimeError("API 返回结果为空")
        
        print(f"[Imagen 移除对象] 获取到 {len(images)} 张结果图像")
        
        # 转换为 tensor
        output_tensors = []
        for img_data in images:
            import io
            from PIL import Image
            import numpy as np
            
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            output_tensors.append(torch.from_numpy(img_np).unsqueeze(0))
        
        output = batch_tensors(output_tensors)
        
        print(f"[Imagen 移除对象] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)


class HaoranImagenOutpaint:
    """
    Google Imagen 扩绘扩图节点
    
    扩展图片边界到更大画布，支持简易模式和高级模式。
    """
    
    CATEGORY = "昊然/Google Cloud"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    DESCRIPTION = """Imagen 扩绘扩图

【功能说明】
将图片内容扩展到更大的画布上，智能生成扩展区域的内容。

【两种使用模式】

模式1 - 简易扩图（推荐）：
- 只需设置上/下/左/右扩展像素
- 节点自动创建画布和蒙版
- 无需提供掩码输入

模式2 - 自定义扩图：
- 提供已放置在画布上的图像
- 提供对应的蒙版（白色=扩展区域）

【参数说明】
- 图像：原始图像
- 掩码：可选，自定义蒙版（白色=扩展区域）
- 上/下/左/右扩展像素：简易模式的扩展量
- 提示词：可选，描述扩展区域的内容
- 负面提示词：描述不想生成的内容

【使用技巧】
1. 简易模式：直接设置扩展像素即可
2. 如果提供了掩码，将使用自定义模式
3. 提示词可以帮助生成更符合预期的内容
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gcp_config": ("GCP_API",),
                "图像": ("IMAGE",),
            },
            "optional": {
                "掩码": ("MASK",),
                "上扩展像素": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 1024,
                    "step": 64,
                }),
                "下扩展像素": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 1024,
                    "step": 64,
                }),
                "左扩展像素": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 1024,
                    "step": 64,
                }),
                "右扩展像素": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 1024,
                    "step": 64,
                }),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "可选，描述扩展区域的内容"
                }),
                "负面提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述不想生成的内容"
                }),
                "生成数量": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                }),
                "采样步数": ("INT", {
                    "default": 35,
                    "min": 10,
                    "max": 75,
                    "step": 5,
                }),
                "随机种子": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                }),
                "超时秒数": ("INT", {
                    "default": 120,
                    "min": 30,
                    "max": 600,
                }),
            }
        }
    
    def _create_outpaint_canvas(
        self,
        image_tensor,
        top: int,
        bottom: int,
        left: int,
        right: int,
    ):
        """
        创建扩图画布和蒙版
        
        Args:
            image_tensor: 原始图像 tensor
            top/bottom/left/right: 扩展像素
            
        Returns:
            (canvas_tensor, mask_tensor)
        """
        import numpy as np
        from PIL import Image
        
        # 转换为 PIL
        if image_tensor.device.type != "cpu":
            image_tensor = image_tensor.cpu()
        
        if len(image_tensor.shape) == 4:
            img_np = image_tensor[0].numpy()
        else:
            img_np = image_tensor.numpy()
        
        img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
        original_img = Image.fromarray(img_np, mode="RGB")
        
        orig_w, orig_h = original_img.size
        new_w = orig_w + left + right
        new_h = orig_h + top + bottom
        
        # 创建画布（用原图边缘像素填充）
        canvas = Image.new("RGB", (new_w, new_h), (128, 128, 128))
        canvas.paste(original_img, (left, top))
        
        # 创建蒙版（白色=扩展区域，黑色=原图）
        mask = Image.new("L", (new_w, new_h), 255)  # 全白
        mask.paste(Image.new("L", (orig_w, orig_h), 0), (left, top))  # 原图位置黑色
        
        # 转换回 tensor
        canvas_np = np.array(canvas).astype(np.float32) / 255.0
        canvas_tensor = torch.from_numpy(canvas_np).unsqueeze(0)
        
        mask_np = np.array(mask).astype(np.float32) / 255.0
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)
        
        return canvas_tensor, mask_tensor
    
    def process(
        self,
        gcp_config: Dict,
        图像,
        掩码=None,
        上扩展像素: int = 0,
        下扩展像素: int = 0,
        左扩展像素: int = 0,
        右扩展像素: int = 0,
        提示词: str = "",
        负面提示词: str = "",
        生成数量: int = 1,
        采样步数: int = 35,
        随机种子: int = -1,
        超时秒数: int = 120,
    ):
        """扩绘扩图处理"""
        print(f"\n{'='*50}")
        print(f"[Imagen 扩绘扩图] 开始处理...")
        
        # 判断使用模式
        use_simple_mode = (掩码 is None) and (上扩展像素 > 0 or 下扩展像素 > 0 or 左扩展像素 > 0 or 右扩展像素 > 0)
        
        if use_simple_mode:
            print(f"[Imagen 扩绘扩图] 使用简易扩图模式")
            print(f"[Imagen 扩绘扩图] 扩展: 上{上扩展像素} 下{下扩展像素} 左{左扩展像素} 右{右扩展像素}")
            
            # 创建画布和蒙版
            canvas_tensor, mask_tensor = self._create_outpaint_canvas(
                图像, 上扩展像素, 下扩展像素, 左扩展像素, 右扩展像素
            )
            
            image_base64 = tensor_to_base64(canvas_tensor, format="PNG", with_prefix=False, max_size=4096)
            mask_base64 = mask_tensor_to_base64(mask_tensor, format="PNG", with_prefix=False, max_size=4096)
        elif 掩码 is not None:
            print(f"[Imagen 扩绘扩图] 使用自定义蒙版模式")
            image_base64 = tensor_to_base64(图像, format="PNG", with_prefix=False, max_size=4096)
            mask_base64 = mask_tensor_to_base64(掩码, format="PNG", with_prefix=False, max_size=4096)
        else:
            raise ValueError("请设置扩展像素（简易模式）或提供掩码（自定义模式）")
        
        print(f"[Imagen 扩绘扩图] 图像已转换")
        
        # 创建客户端
        client = GoogleImagenClient(
            auth=gcp_config["auth"],
            project_id=gcp_config["project_id"],
            location=gcp_config["location"],
            model=gcp_config["model"],
            timeout=超时秒数,
        )
        
        # 调用 API
        try:
            result = client.outpaint(
                image_base64=image_base64,
                mask_base64=mask_base64,
                prompt=提示词.strip(),
                negative_prompt=负面提示词.strip(),
                base_steps=采样步数,
                sample_count=生成数量,
                seed=随机种子,
            )
        except Exception as e:
            raise RuntimeError(f"[Imagen 扩绘扩图] API 错误: {str(e)}")
        
        # 解析结果
        images = parse_imagen_response(result)
        if not images:
            raise RuntimeError("API 返回结果为空")
        
        print(f"[Imagen 扩绘扩图] 获取到 {len(images)} 张结果图像")
        
        # 转换为 tensor
        output_tensors = []
        for img_data in images:
            import io
            from PIL import Image
            import numpy as np
            
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            output_tensors.append(torch.from_numpy(img_np).unsqueeze(0))
        
        output = batch_tensors(output_tensors)
        
        print(f"[Imagen 扩绘扩图] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)


class HaoranImagenReplaceBackground:
    """
    Google Imagen 替换背景节点
    
    自动识别主体并替换背景。
    """
    
    CATEGORY = "昊然/Google Cloud"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    DESCRIPTION = """Imagen 替换背景

【功能说明】
自动识别图像中的主体，并根据提示词替换背景。无需手动创建蒙版。

【参数说明】
- 图像：输入图像
- 背景提示词：描述新背景，如"沙滩和大海"
- 负面提示词：描述不想生成的内容
- 主体提示词：可选，描述要保留的主体，如"人物"
- 生成数量：一次生成多张供选择

【高级参数】
- 采样步数：越大效果越好但耗时增加
- 随机种子：-1表示随机，固定值可复现结果

【使用技巧】
1. 背景提示词要详细描述期望的新背景
2. 如果主体识别不准确，可以提供主体提示词
3. 适合产品照片、人像照片的背景替换
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gcp_config": ("GCP_API",),
                "图像": ("IMAGE",),
                "背景提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述新背景，如：沙滩和蓝色的大海"
                }),
            },
            "optional": {
                "负面提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述不想生成的内容"
                }),
                "主体提示词": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "可选，描述要保留的主体，如：人物"
                }),
                "生成数量": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                }),
                "采样步数": ("INT", {
                    "default": 35,
                    "min": 10,
                    "max": 75,
                    "step": 5,
                }),
                "随机种子": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                }),
                "超时秒数": ("INT", {
                    "default": 120,
                    "min": 30,
                    "max": 600,
                }),
            }
        }
    
    def process(
        self,
        gcp_config: Dict,
        图像,
        背景提示词: str,
        负面提示词: str = "",
        主体提示词: str = "",
        生成数量: int = 1,
        采样步数: int = 35,
        随机种子: int = -1,
        超时秒数: int = 120,
    ):
        """替换背景处理"""
        print(f"\n{'='*50}")
        print(f"[Imagen 替换背景] 开始处理...")
        print(f"[Imagen 替换背景] 背景提示词: {背景提示词[:50]}...")
        
        if not 背景提示词.strip():
            raise ValueError("请输入背景提示词描述新背景")
        
        # 转换图像为 Base64
        image_base64 = tensor_to_base64(图像, format="PNG", with_prefix=False, max_size=4096)
        
        print(f"[Imagen 替换背景] 图像已转换")
        
        # 创建客户端
        client = GoogleImagenClient(
            auth=gcp_config["auth"],
            project_id=gcp_config["project_id"],
            location=gcp_config["location"],
            model=gcp_config["model"],
            timeout=超时秒数,
        )
        
        # 调用 API
        try:
            result = client.replace_background(
                image_base64=image_base64,
                prompt=背景提示词.strip(),
                negative_prompt=负面提示词.strip(),
                subject_prompt=主体提示词.strip(),
                base_steps=采样步数,
                sample_count=生成数量,
                seed=随机种子,
            )
        except Exception as e:
            raise RuntimeError(f"[Imagen 替换背景] API 错误: {str(e)}")
        
        # 解析结果
        images = parse_imagen_response(result)
        if not images:
            raise RuntimeError("API 返回结果为空")
        
        print(f"[Imagen 替换背景] 获取到 {len(images)} 张结果图像")
        
        # 转换为 tensor
        output_tensors = []
        for img_data in images:
            import io
            from PIL import Image
            import numpy as np
            
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            output_tensors.append(torch.from_numpy(img_np).unsqueeze(0))
        
        output = batch_tensors(output_tensors)
        
        print(f"[Imagen 替换背景] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)


# ============================================================
# Google Gemini (Nano Banana) 图像生成/编辑节点
# ============================================================

from .gemini_client import (
    GeminiImageClient,
    GEMINI_MODEL_INFO,
    GEMINI_MODEL_OPTIONS,
    get_model_description,
)


class HaoranGeminiAPIConfig:
    """
    Google Gemini (Nano Banana) API 配置节点
    
    配置 Gemini 图像生成/编辑 API 的认证信息。
    支持 Service Account JSON 认证。
    """
    
    CATEGORY = "昊然/Gemini"
    FUNCTION = "load_config"
    RETURN_TYPES = ("GEMINI_API",)
    RETURN_NAMES = ("gemini_config",)
    
    # 模型选项
    MODEL_OPTIONS = GEMINI_MODEL_OPTIONS + ["自定义"]
    
    # 区域选项
    LOCATION_OPTIONS = [
        "us-central1",
        "us-east4",
        "us-west1",
        "europe-west4",
        "asia-northeast1",
    ]
    
    # 模型介绍
    MODEL_DESCRIPTIONS = "\n".join([
        f"• {mid}: {GEMINI_MODEL_INFO[mid]['name']}"
        for mid in GEMINI_MODEL_OPTIONS
    ])
    
    DESCRIPTION = f"""
Google Gemini (Nano Banana) 图像生成/编辑 API 配置

【支持模型】
{MODEL_DESCRIPTIONS}

【模型特点】
• Nano Banana 标准版: 速度快，适合实时编辑
• Nano Banana Pro: 画质高，支持思维链推理，人物一致性更强

【认证方式】
需要提供 Service Account JSON（从 Google Cloud Console 获取）

【使用说明】
1. 在 Google Cloud Console 创建服务账号
2. 下载 JSON 密钥文件
3. 将 JSON 内容粘贴到下方输入框
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "项目ID": ("STRING", {
                    "default": "",
                    "placeholder": "your-project-id",
                    "dynamicPrompts": False,
                }),
                "区域": (cls.LOCATION_OPTIONS, {"default": "us-central1"}),
                "模型": (cls.MODEL_OPTIONS, {"default": "gemini-2.5-flash-image"}),
                "credentials_json": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "粘贴 Service Account JSON 内容...",
                    "dynamicPrompts": False,
                }),
            },
            "optional": {
                "自定义模型名": ("STRING", {
                    "default": "",
                    "placeholder": "仅当模型选择'自定义'时使用",
                    "dynamicPrompts": False,
                }),
            }
        }
    
    def load_config(
        self,
        项目ID: str,
        区域: str,
        模型: str,
        credentials_json: str,
        自定义模型名: str = "",
    ) -> Tuple[Dict]:
        """加载 Gemini API 配置"""
        
        if not 项目ID.strip():
            raise ValueError("请输入 Google Cloud 项目 ID")
        
        if not credentials_json.strip():
            raise ValueError("请提供 Service Account JSON 认证信息")
        
        # 确定实际使用的模型
        actual_model = 自定义模型名.strip() if 模型 == "自定义" and 自定义模型名.strip() else 模型
        
        # 验证 JSON 格式
        import json
        try:
            creds_dict = json.loads(credentials_json)
            if "type" not in creds_dict:
                raise ValueError("JSON 格式不正确：缺少 'type' 字段")
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON 解析失败: {str(e)}")
        
        config = {
            "project_id": 项目ID.strip(),
            "location": 区域,
            "model": actual_model,
            "credentials_json": credentials_json.strip(),
        }
        
        # 打印配置信息
        print(f"\n[Gemini API配置] 配置已加载")
        print(f"[Gemini API配置] 项目: {项目ID}")
        print(f"[Gemini API配置] 区域: {区域}")
        print(f"[Gemini API配置] 模型: {actual_model}")
        
        # 显示模型信息
        if actual_model in GEMINI_MODEL_INFO:
            info = GEMINI_MODEL_INFO[actual_model]
            print(f"[Gemini API配置] 模型名称: {info['name']}")
            print(f"[Gemini API配置] 模型特性: {', '.join(info['features'])}")
        
        return (config,)


class HaoranAIStudioConfig:
    """
    Google AI Studio 简化配置节点
    
    只需输入 API Key 即可使用 Gemini 图像功能。
    API Key 从 https://aistudio.google.com/api-keys 获取。
    """
    
    CATEGORY = "昊然/Gemini"
    FUNCTION = "load_config"
    RETURN_TYPES = ("GEMINI_API",)
    RETURN_NAMES = ("gemini_config",)
    
    # 模型选项
    MODEL_OPTIONS = GEMINI_MODEL_OPTIONS + ["自定义"]
    
    DESCRIPTION = """
【Google AI Studio 简化配置】

只需 API Key，无需 Google Cloud 项目！

📌 获取 API Key:
1. 访问 aistudio.google.com/api-keys
2. 登录 Google 账号
3. 创建或复制 API Key

🎯 支持模型:
• gemini-2.5-flash-image: Nano Banana 标准版（速度快）
• gemini-3-pro-image-preview: Nano Banana Pro（画质高）

💡 提示:
这是最简单的认证方式，适合个人使用和快速测试。
企业用户建议使用 Vertex AI 配置节点。
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "placeholder": "从 aistudio.google.com/api-keys 获取",
                    "dynamicPrompts": False,
                }),
                "模型": (cls.MODEL_OPTIONS, {"default": "gemini-2.5-flash-image"}),
            },
            "optional": {
                "自定义模型名": ("STRING", {
                    "default": "",
                    "placeholder": "仅当模型选择'自定义'时使用",
                    "dynamicPrompts": False,
                }),
            }
        }
    
    def load_config(
        self,
        api_key: str,
        模型: str,
        自定义模型名: str = "",
    ) -> Tuple[Dict]:
        """加载 AI Studio API 配置"""
        
        if not api_key.strip():
            raise ValueError("请输入 API Key（从 aistudio.google.com/api-keys 获取）")
        
        # 确定实际使用的模型
        actual_model = 自定义模型名.strip() if 模型 == "自定义" and 自定义模型名.strip() else 模型
        
        config = {
            "auth_mode": "ai_studio",  # 标识使用 AI Studio 模式
            "api_key": api_key.strip(),
            "model": actual_model,
            # 以下字段为兼容性保留（Vertex AI 模式需要）
            "project_id": None,
            "location": None,
            "credentials_json": None,
        }
        
        # 打印配置信息
        print(f"\n[AI Studio配置] 配置已加载")
        print(f"[AI Studio配置] 模型: {actual_model}")
        print(f"[AI Studio配置] Key: ***{api_key[-6:]}")
        
        # 显示模型信息
        if actual_model in GEMINI_MODEL_INFO:
            info = GEMINI_MODEL_INFO[actual_model]
            print(f"[AI Studio配置] 模型名称: {info['name']}")
            print(f"[AI Studio配置] 模型特性: {', '.join(info['features'])}")
        
        return (config,)


class HaoranGeminiImageGenerate:
    """
    Gemini 图像生成节点 (Nano Banana)
    
    使用自然语言描述生成图像。
    无需原图，纯文本到图像。
    """
    
    CATEGORY = "昊然/Gemini"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    DESCRIPTION = """
Gemini 图像生成 (Nano Banana)

【功能】
使用自然语言描述生成全新图像

【提示】
- 描述越详细，生成效果越好
- 支持中英文混合描述
- Pro 版本支持更复杂的场景和文字渲染
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gemini_config": ("GEMINI_API",),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述你想生成的图像...",
                    "dynamicPrompts": False,
                }),
            },
            "optional": {
                "负面提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述不想出现的内容...",
                    "dynamicPrompts": False,
                }),
                "生成数量": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                }),
                "随机种子": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                }),
                "超时秒数": ("INT", {
                    "default": 120,
                    "min": 30,
                    "max": 600,
                }),
            }
        }
    
    def generate(
        self,
        gemini_config: Dict,
        提示词: str,
        负面提示词: str = "",
        生成数量: int = 1,
        随机种子: int = -1,
        超时秒数: int = 120,
    ):
        """生成图像"""
        import io
        from PIL import Image
        import numpy as np
        
        print(f"\n{'='*50}")
        print(f"[Gemini 图像生成] 开始生成...")
        print(f"[Gemini 图像生成] 模型: {gemini_config['model']}")
        print(f"[Gemini 图像生成] 提示词: {提示词[:80]}...")
        
        if not 提示词.strip():
            raise ValueError("请输入提示词描述要生成的图像")
        
        # 创建客户端（支持 AI Studio 和 Vertex AI 两种模式）
        client = GeminiImageClient(
            project_id=gemini_config.get("project_id"),
            location=gemini_config.get("location", "us-central1"),
            model=gemini_config["model"],
            credentials_json=gemini_config.get("credentials_json"),
            api_key=gemini_config.get("api_key"),
            timeout=超时秒数,
        )
        
        # 生成图像
        try:
            images = client.generate_image(
                prompt=提示词.strip(),
                negative_prompt=负面提示词.strip(),
                sample_count=生成数量,
                seed=随机种子 if 随机种子 >= 0 else None,
            )
        except Exception as e:
            raise RuntimeError(f"[Gemini 图像生成] API 错误: {str(e)}")
        
        print(f"[Gemini 图像生成] 获取到 {len(images)} 张结果图像")
        
        # 转换为 tensor
        output_tensors = []
        for img_data in images:
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            output_tensors.append(torch.from_numpy(img_np).unsqueeze(0))
        
        output = batch_tensors(output_tensors)
        
        print(f"[Gemini 图像生成] 生成完成！")
        print(f"{'='*50}\n")
        
        return (output,)


class HaoranGeminiImageEdit:
    """
    Gemini 图像编辑节点 (Nano Banana)
    
    使用自然语言指令编辑图像。
    无需手动创建蒙版，AI 自动理解编辑意图。
    """
    
    CATEGORY = "昊然/Gemini"
    FUNCTION = "edit"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    DESCRIPTION = """
Gemini 图像编辑 (Nano Banana)

【功能】
使用自然语言指令编辑图像，无需手动创建蒙版

【示例指令】
- "把背景换成赛博朋克风格"
- "在图片右侧扩展一个咖啡馆场景"
- "让灯光更暗一点"
- "把图中的人物头发改成金色"

【提示】
- 支持语义扩图：描述扩展区域内容即可
- 支持多轮对话：可以连续调整
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gemini_config": ("GEMINI_API",),
                "图像": ("IMAGE",),
                "编辑指令": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述你想对图像进行的编辑...",
                    "dynamicPrompts": False,
                }),
            },
            "optional": {
                "负面提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述不想出现的内容...",
                    "dynamicPrompts": False,
                }),
                "生成数量": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                }),
                "随机种子": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                }),
                "超时秒数": ("INT", {
                    "default": 120,
                    "min": 30,
                    "max": 600,
                }),
            }
        }
    
    def edit(
        self,
        gemini_config: Dict,
        图像,
        编辑指令: str,
        负面提示词: str = "",
        生成数量: int = 1,
        随机种子: int = -1,
        超时秒数: int = 120,
    ):
        """编辑图像"""
        import io
        from PIL import Image
        import numpy as np
        
        print(f"\n{'='*50}")
        print(f"[Gemini 图像编辑] 开始处理...")
        print(f"[Gemini 图像编辑] 模型: {gemini_config['model']}")
        print(f"[Gemini 图像编辑] 指令: {编辑指令[:80]}...")
        
        if not 编辑指令.strip():
            raise ValueError("请输入编辑指令")
        
        # 将输入图像转换为 bytes
        # 处理 tensor: [B, H, W, C]
        if len(图像.shape) == 4:
            img_tensor = 图像[0]  # 取第一张
        else:
            img_tensor = 图像
        
        img_np = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_np)
        
        # 转换为 bytes
        buffer = io.BytesIO()
        img_pil.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        
        print(f"[Gemini 图像编辑] 图像尺寸: {img_pil.size}")
        
        # 创建客户端（支持 AI Studio 和 Vertex AI 两种模式）
        client = GeminiImageClient(
            project_id=gemini_config.get("project_id"),
            location=gemini_config.get("location", "us-central1"),
            model=gemini_config["model"],
            credentials_json=gemini_config.get("credentials_json"),
            api_key=gemini_config.get("api_key"),
            timeout=超时秒数,
        )
        
        # 编辑图像
        try:
            images = client.edit_image(
                image_bytes=image_bytes,
                instruction=编辑指令.strip(),
                negative_prompt=负面提示词.strip(),
                sample_count=生成数量,
                seed=随机种子 if 随机种子 >= 0 else None,
            )
        except Exception as e:
            raise RuntimeError(f"[Gemini 图像编辑] API 错误: {str(e)}")
        
        print(f"[Gemini 图像编辑] 获取到 {len(images)} 张结果图像")
        
        # 转换为 tensor
        output_tensors = []
        for img_data in images:
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            output_tensors.append(torch.from_numpy(img_np).unsqueeze(0))
        
        output = batch_tensors(output_tensors)
        
        print(f"[Gemini 图像编辑] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)


class HaoranGeminiMultiRefEdit:
    """
    Gemini 多图参考编辑节点 (Nano Banana Pro)
    
    支持 1-3 张参考图像，保持人物/风格一致性。
    适合角色一致性生成、风格迁移等场景。
    """
    
    CATEGORY = "昊然/Gemini"
    FUNCTION = "edit_with_refs"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    
    DESCRIPTION = """
Gemini 多图参考编辑 (Nano Banana Pro)

【功能】
基于多张参考图生成保持一致性的新图像

【适用场景】
- 人物一致性：提供同一角色多个角度，生成新姿态/场景
- 风格迁移：提供风格参考图，应用到新内容
- 角色扮演：让参考人物出现在指定场景

【提示】
- 最多支持 3 张参考图
- Pro 版本一致性效果更好
- 描述越详细，生成越准确
"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gemini_config": ("GEMINI_API",),
                "参考图像1": ("IMAGE",),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述要生成的图像，AI会参考提供的图像...",
                    "dynamicPrompts": False,
                }),
            },
            "optional": {
                "参考图像2": ("IMAGE",),
                "参考图像3": ("IMAGE",),
                "负面提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述不想出现的内容...",
                    "dynamicPrompts": False,
                }),
                "生成数量": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                }),
                "随机种子": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                }),
                "超时秒数": ("INT", {
                    "default": 120,
                    "min": 30,
                    "max": 600,
                }),
            }
        }
    
    def edit_with_refs(
        self,
        gemini_config: Dict,
        参考图像1,
        提示词: str,
        参考图像2=None,
        参考图像3=None,
        负面提示词: str = "",
        生成数量: int = 1,
        随机种子: int = -1,
        超时秒数: int = 120,
    ):
        """多图参考编辑"""
        import io
        from PIL import Image
        import numpy as np
        
        print(f"\n{'='*50}")
        print(f"[Gemini 多图参考] 开始处理...")
        print(f"[Gemini 多图参考] 模型: {gemini_config['model']}")
        print(f"[Gemini 多图参考] 指令: {提示词[:80]}...")
        
        if not 提示词.strip():
            raise ValueError("请输入提示词描述要生成的图像")
        
        # 收集参考图像
        ref_images = [参考图像1]
        if 参考图像2 is not None:
            ref_images.append(参考图像2)
        if 参考图像3 is not None:
            ref_images.append(参考图像3)
        
        print(f"[Gemini 多图参考] 参考图像数量: {len(ref_images)}")
        
        # 转换所有参考图像为 bytes
        ref_bytes_list = []
        for idx, ref_img in enumerate(ref_images):
            if len(ref_img.shape) == 4:
                img_tensor = ref_img[0]
            else:
                img_tensor = ref_img
            
            img_np = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
            img_pil = Image.fromarray(img_np)
            
            buffer = io.BytesIO()
            img_pil.save(buffer, format="PNG")
            ref_bytes_list.append(buffer.getvalue())
            
            print(f"[Gemini 多图参考] 参考图像{idx+1}尺寸: {img_pil.size}")
        
        # 创建客户端（支持 AI Studio 和 Vertex AI 两种模式）
        client = GeminiImageClient(
            project_id=gemini_config.get("project_id"),
            location=gemini_config.get("location", "us-central1"),
            model=gemini_config["model"],
            credentials_json=gemini_config.get("credentials_json"),
            api_key=gemini_config.get("api_key"),
            timeout=超时秒数,
        )
        
        # 多图参考生成
        try:
            images = client.edit_with_references(
                reference_images=ref_bytes_list,
                instruction=提示词.strip(),
                negative_prompt=负面提示词.strip(),
                sample_count=生成数量,
                seed=随机种子 if 随机种子 >= 0 else None,
            )
        except Exception as e:
            raise RuntimeError(f"[Gemini 多图参考] API 错误: {str(e)}")
        
        print(f"[Gemini 多图参考] 获取到 {len(images)} 张结果图像")
        
        # 转换为 tensor
        output_tensors = []
        for img_data in images:
            img = Image.open(io.BytesIO(img_data))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            output_tensors.append(torch.from_numpy(img_np).unsqueeze(0))
        
        output = batch_tensors(output_tensors)
        
        print(f"[Gemini 多图参考] 处理完成！")
        print(f"{'='*50}\n")
        
        return (output,)
