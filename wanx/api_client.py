"""
阿里云百炼图像编辑 API 客户端
- WanxImageEditClient: wanx2.1-imageedit 异步任务模式
- QwenImageEditClient: qwen-image-edit-plus 同步调用模式
- ImageEraseClient: image-erase-completion 图像擦除补全
- InpaintingClient: wanx-x-painting 图像局部重绘
- OSSClient: 阿里云OSS上传（用于不支持Base64的API）
"""

import os
import time
import uuid
import requests
from typing import Dict, Any, Optional, Tuple, List
from enum import Enum
from datetime import datetime


class TaskStatus(Enum):
    """任务状态枚举"""
    PENDING = "PENDING"      # 任务排队中
    RUNNING = "RUNNING"      # 任务处理中
    SUCCEEDED = "SUCCEEDED"  # 任务执行成功
    FAILED = "FAILED"        # 任务执行失败
    CANCELED = "CANCELED"    # 任务已取消
    UNKNOWN = "UNKNOWN"      # 任务不存在或状态未知


class WanxImageEditFunction(Enum):
    """图像编辑功能枚举"""
    STYLIZATION_ALL = "stylization_all"                    # 全局风格化
    STYLIZATION_LOCAL = "stylization_local"                # 局部风格化
    DESCRIPTION_EDIT = "description_edit"                  # 指令编辑
    DESCRIPTION_EDIT_WITH_MASK = "description_edit_with_mask"  # 局部重绘
    REMOVE_WATERMARK = "remove_watermark"                  # 去文字水印
    EXPAND = "expand"                                      # 扩图
    SUPER_RESOLUTION = "super_resolution"                  # 图像超分
    COLORIZATION = "colorization"                          # 图像上色
    DOODLE = "doodle"                                      # 线稿生图
    CONTROL_CARTOON_FEATURE = "control_cartoon_feature"    # 参考卡通形象生图


class WanxAPIError(Exception):
    """API调用错误"""
    def __init__(self, code: str, message: str, request_id: str = None):
        self.code = code
        self.message = message
        self.request_id = request_id
        super().__init__(f"[{code}] {message}" + (f" (request_id: {request_id})" if request_id else ""))


class WanxImageEditClient:
    """
    通义万相2.1图像编辑API客户端
    
    使用示例:
        client = WanxImageEditClient(api_key="sk-xxx")
        result = client.edit_image(
            function="description_edit",
            prompt="给她戴上一副墨镜",
            base_image_url="https://example.com/image.jpg"
        )
    """
    
    # API端点
    BASE_URL = "https://dashscope.aliyuncs.com/api/v1"
    SUBMIT_ENDPOINT = "/services/aigc/image2image/image-synthesis"
    TASK_ENDPOINT = "/tasks/{task_id}"
    
    # 默认配置
    DEFAULT_TIMEOUT = 180  # 默认超时时间（秒）
    DEFAULT_POLL_INTERVAL_FAST = 3  # 前30秒的轮询间隔
    DEFAULT_POLL_INTERVAL_SLOW = 5  # 30秒后的轮询间隔
    DEFAULT_FAST_POLL_DURATION = 30  # 快速轮询持续时间
    MAX_RETRIES = 3  # 最大重试次数
    
    def __init__(self, api_key: str = None):
        """
        初始化客户端
        
        Args:
            api_key: 阿里云百炼API Key，如果不提供则从环境变量DASHSCOPE_API_KEY获取
        """
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API Key未配置！请通过参数传入或设置环境变量DASHSCOPE_API_KEY。\n"
                "获取API Key: https://bailian.console.aliyun.com/?tab=model#/api-key"
            )
        
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })
    
    def submit_task(
        self,
        function: str,
        prompt: str,
        base_image_url: str,
        mask_image_url: str = None,
        n: int = 1,
        seed: int = None,
        watermark: bool = False,
        strength: float = None,
        top_scale: float = None,
        bottom_scale: float = None,
        left_scale: float = None,
        right_scale: float = None,
        upscale_factor: int = None,
        is_sketch: bool = None,
    ) -> str:
        """
        提交图像编辑任务
        
        Args:
            function: 编辑功能
            prompt: 提示词
            base_image_url: 输入图像URL或Base64
            mask_image_url: 涂抹区域图像（局部重绘时需要）
            n: 生成图片数量 (1-4)
            seed: 随机种子
            watermark: 是否添加水印
            strength: 修改幅度 (0.0-1.0)
            top_scale/bottom_scale/left_scale/right_scale: 扩图比例
            upscale_factor: 超分倍数 (1-4)
            is_sketch: 是否为涂鸦模式
            
        Returns:
            task_id: 任务ID
        """
        # 构建请求体
        input_data = {
            "function": function,
            "prompt": prompt,
            "base_image_url": base_image_url,
        }
        
        # 局部重绘需要mask
        if mask_image_url:
            input_data["mask_image_url"] = mask_image_url
        
        # 构建parameters
        parameters = {"n": n}
        if seed is not None:
            parameters["seed"] = seed
        if watermark:
            parameters["watermark"] = True
        if strength is not None:
            parameters["strength"] = strength
        if top_scale is not None:
            parameters["top_scale"] = top_scale
        if bottom_scale is not None:
            parameters["bottom_scale"] = bottom_scale
        if left_scale is not None:
            parameters["left_scale"] = left_scale
        if right_scale is not None:
            parameters["right_scale"] = right_scale
        if upscale_factor is not None:
            parameters["upscale_factor"] = upscale_factor
        if is_sketch is not None:
            parameters["is_sketch"] = is_sketch
        
        request_body = {
            "model": "wanx2.1-imageedit",
            "input": input_data,
            "parameters": parameters,
        }
        
        # 发送请求
        url = f"{self.BASE_URL}{self.SUBMIT_ENDPOINT}"
        headers = {"X-DashScope-Async": "enable"}
        
        response = self._request_with_retry("POST", url, json=request_body, headers=headers)
        
        # 解析响应
        data = response.json()
        
        if "code" in data:
            raise WanxAPIError(
                code=data.get("code", "UNKNOWN"),
                message=data.get("message", "未知错误"),
                request_id=data.get("request_id")
            )
        
        task_id = data.get("output", {}).get("task_id")
        if not task_id:
            raise WanxAPIError(
                code="NO_TASK_ID",
                message="响应中未包含task_id",
                request_id=data.get("request_id")
            )
        
        print(f"[Wanx] 任务已提交: {task_id}")
        return task_id
    
    def query_task(self, task_id: str) -> Dict[str, Any]:
        """
        查询任务状态和结果
        
        Args:
            task_id: 任务ID
            
        Returns:
            任务信息字典，包含status, results等
        """
        url = f"{self.BASE_URL}{self.TASK_ENDPOINT.format(task_id=task_id)}"
        response = self._request_with_retry("GET", url)
        
        data = response.json()
        
        if "code" in data and data["code"]:
            raise WanxAPIError(
                code=data.get("code", "UNKNOWN"),
                message=data.get("message", "未知错误"),
                request_id=data.get("request_id")
            )
        
        output = data.get("output", {})
        return {
            "task_id": output.get("task_id"),
            "task_status": output.get("task_status"),
            "results": output.get("results", []),
            "code": output.get("code"),
            "message": output.get("message"),
            "submit_time": output.get("submit_time"),
            "scheduled_time": output.get("scheduled_time"),
            "end_time": output.get("end_time"),
            "task_metrics": output.get("task_metrics", {}),
            "usage": data.get("usage", {}),
            "request_id": data.get("request_id"),
        }
    
    def wait_for_result(
        self,
        task_id: str,
        timeout: int = None,
        poll_interval_fast: float = None,
        poll_interval_slow: float = None,
    ) -> Dict[str, Any]:
        """
        等待任务完成并返回结果
        
        Args:
            task_id: 任务ID
            timeout: 超时时间（秒）
            poll_interval_fast: 前30秒的轮询间隔
            poll_interval_slow: 30秒后的轮询间隔
            
        Returns:
            任务结果
        """
        timeout = timeout or self.DEFAULT_TIMEOUT
        poll_interval_fast = poll_interval_fast or self.DEFAULT_POLL_INTERVAL_FAST
        poll_interval_slow = poll_interval_slow or self.DEFAULT_POLL_INTERVAL_SLOW
        
        start_time = time.time()
        poll_count = 0
        
        while True:
            elapsed = time.time() - start_time
            
            if elapsed > timeout:
                raise WanxAPIError(
                    code="TIMEOUT",
                    message=f"任务超时（已等待{timeout}秒）"
                )
            
            # 查询任务状态
            result = self.query_task(task_id)
            status = result.get("task_status")
            poll_count += 1
            
            print(f"[Wanx] 轮询 #{poll_count}: 状态={status}, 耗时={elapsed:.1f}秒")
            
            if status == TaskStatus.SUCCEEDED.value:
                print(f"[Wanx] 任务完成！总耗时: {elapsed:.1f}秒")
                return result
            
            elif status == TaskStatus.FAILED.value:
                error_code = result.get("code", "TASK_FAILED")
                error_msg = result.get("message", "任务执行失败")
                raise WanxAPIError(
                    code=error_code,
                    message=error_msg,
                    request_id=result.get("request_id")
                )
            
            elif status == TaskStatus.CANCELED.value:
                raise WanxAPIError(
                    code="TASK_CANCELED",
                    message="任务已被取消"
                )
            
            elif status in [TaskStatus.PENDING.value, TaskStatus.RUNNING.value]:
                # 根据已等待时间选择轮询间隔
                if elapsed < self.DEFAULT_FAST_POLL_DURATION:
                    interval = poll_interval_fast
                else:
                    interval = poll_interval_slow
                time.sleep(interval)
            
            else:
                # 未知状态，继续等待
                time.sleep(poll_interval_slow)
    
    def edit_image(
        self,
        function: str,
        prompt: str,
        base_image_url: str,
        mask_image_url: str = None,
        n: int = 1,
        seed: int = None,
        watermark: bool = False,
        strength: float = None,
        top_scale: float = None,
        bottom_scale: float = None,
        left_scale: float = None,
        right_scale: float = None,
        upscale_factor: int = None,
        is_sketch: bool = None,
        timeout: int = None,
    ) -> Dict[str, Any]:
        """
        完整的图像编辑流程：提交任务 -> 等待完成 -> 返回结果
        
        返回结果包含:
            - results: 结果图像URL列表
            - usage: 使用量信息
            - task_metrics: 任务统计信息
        """
        # 提交任务
        task_id = self.submit_task(
            function=function,
            prompt=prompt,
            base_image_url=base_image_url,
            mask_image_url=mask_image_url,
            n=n,
            seed=seed,
            watermark=watermark,
            strength=strength,
            top_scale=top_scale,
            bottom_scale=bottom_scale,
            left_scale=left_scale,
            right_scale=right_scale,
            upscale_factor=upscale_factor,
            is_sketch=is_sketch,
        )
        
        # 等待结果
        result = self.wait_for_result(task_id, timeout=timeout)
        
        return result
    
    def _request_with_retry(
        self,
        method: str,
        url: str,
        max_retries: int = None,
        **kwargs
    ) -> requests.Response:
        """
        带重试的HTTP请求
        """
        max_retries = max_retries or self.MAX_RETRIES
        last_error = None
        
        # 合并headers
        if "headers" in kwargs:
            merged_headers = dict(self.session.headers)
            merged_headers.update(kwargs["headers"])
            kwargs["headers"] = merged_headers
        
        for attempt in range(max_retries):
            try:
                response = self.session.request(method, url, timeout=30, **kwargs)
                
                # 检查HTTP状态码
                if response.status_code == 200:
                    return response
                
                # 处理错误响应
                try:
                    error_data = response.json()
                    error_code = error_data.get("code", f"HTTP_{response.status_code}")
                    error_msg = error_data.get("message", response.text)
                except:
                    error_code = f"HTTP_{response.status_code}"
                    error_msg = response.text
                
                # 某些错误不重试
                if response.status_code in [400, 401, 403, 404]:
                    raise WanxAPIError(code=error_code, message=error_msg)
                
                last_error = WanxAPIError(code=error_code, message=error_msg)
                
            except requests.exceptions.RequestException as e:
                last_error = WanxAPIError(
                    code="NETWORK_ERROR",
                    message=f"网络请求失败: {str(e)}"
                )
            
            # 重试前等待
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # 指数退避
                print(f"[Wanx] 请求失败，{wait_time}秒后重试... (尝试 {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
        
        raise last_error


# ============================================================
# Qwen 图像编辑客户端（同步调用）
# ============================================================

class QwenImageEditClient:
    """
    通义千问图像编辑 API 客户端 (qwen-image-edit-plus)
    
    与 WanxImageEditClient 的主要区别:
    - 同步调用，直接返回结果（无需轮询）
    - 使用 messages 对话格式
    - 支持多图输入（1-3张）
    - 输出数量 1-6 张
    - 支持 negative_prompt、prompt_extend、size 参数
    
    使用示例:
        client = QwenImageEditClient(api_key="sk-xxx")
        result = client.edit_image(
            model="qwen-image-edit-plus",
            images=["data:image/png;base64,..."],
            text="把天空变成晚霞",
            n=2
        )
    """
    
    # API端点
    BASE_URL_BEIJING = "https://dashscope.aliyuncs.com/api/v1"
    BASE_URL_SINGAPORE = "https://dashscope-intl.aliyuncs.com/api/v1"
    ENDPOINT = "/services/aigc/multimodal-generation/generation"
    
    # 支持的模型
    SUPPORTED_MODELS = [
        "qwen-image-edit-plus",
        "qwen-image-edit-plus-2025-12-15",
        "qwen-image-edit-plus-2025-10-30",
        "qwen-image-edit",
    ]
    
    # 默认配置
    DEFAULT_TIMEOUT = 120  # 同步调用的HTTP超时时间（秒）
    MAX_RETRIES = 3
    
    def __init__(self, api_key: str = None, region: str = "beijing"):
        """
        初始化客户端
        
        Args:
            api_key: 阿里云百炼API Key，如果不提供则从环境变量DASHSCOPE_API_KEY获取
            region: 地域，"beijing" 或 "singapore"
        """
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API Key未配置！请通过参数传入或设置环境变量DASHSCOPE_API_KEY。\n"
                "获取API Key: https://bailian.console.aliyun.com/?tab=model#/api-key"
            )
        
        # 设置地域
        if region.lower() == "singapore":
            self.base_url = self.BASE_URL_SINGAPORE
        else:
            self.base_url = self.BASE_URL_BEIJING
        
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })
    
    def edit_image(
        self,
        images: List[str],
        text: str,
        model: str = "qwen-image-edit-plus",
        n: int = 1,
        negative_prompt: str = None,
        prompt_extend: bool = True,
        watermark: bool = False,
        size: str = None,
        seed: int = None,
        timeout: int = None,
    ) -> Dict[str, Any]:
        """
        执行图像编辑（同步调用）
        
        Args:
            images: 输入图像列表（1-3张），每个元素为URL或Base64编码
            text: 编辑指令/提示词
            model: 模型名称
            n: 输出图像数量 (1-6, qwen-image-edit仅支持1)
            negative_prompt: 反向提示词
            prompt_extend: 是否开启提示词智能改写
            watermark: 是否添加水印
            size: 输出图像尺寸，格式 "宽*高"（仅n=1时支持）
            seed: 随机种子
            timeout: HTTP请求超时时间（秒）
            
        Returns:
            包含结果的字典:
            {
                "images": ["url1", "url2", ...],  # 结果图像URL列表
                "usage": {...},  # 使用量信息
                "request_id": "..."
            }
        """
        # 验证参数
        if not images:
            raise ValueError("至少需要提供一张输入图像")
        if len(images) > 3:
            raise ValueError("最多支持3张输入图像")
        if not text or not text.strip():
            raise ValueError("编辑指令不能为空")
        if model not in self.SUPPORTED_MODELS:
            print(f"[Qwen] 警告: 模型 {model} 不在已知列表中，将尝试调用")
        
        # qwen-image-edit 仅支持输出1张
        if model == "qwen-image-edit" and n > 1:
            print(f"[Qwen] 警告: qwen-image-edit 仅支持输出1张图片，已自动调整")
            n = 1
        
        # size 仅在 n=1 时有效
        if size and n > 1:
            print(f"[Qwen] 警告: size参数仅在n=1时有效，已忽略size设置")
            size = None
        
        print(f"\n{'='*50}")
        print(f"[Qwen] 通义千问图像编辑")
        print(f"[Qwen] 模型: {model}")
        print(f"[Qwen] 输入图像: {len(images)}张")
        print(f"[Qwen] 指令: {text[:50]}..." if len(text) > 50 else f"[Qwen] 指令: {text}")
        print(f"[Qwen] 输出数量: {n}张")
        print(f"{'='*50}")
        
        # 构建 content 数组
        content = []
        for img in images:
            content.append({"image": img})
        content.append({"text": text})
        
        # 构建请求体
        request_body = {
            "model": model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": content
                    }
                ]
            },
            "parameters": {
                "n": n,
                "prompt_extend": prompt_extend,
                "watermark": watermark,
            }
        }
        
        # 添加可选参数
        if negative_prompt:
            request_body["parameters"]["negative_prompt"] = negative_prompt
        if size:
            request_body["parameters"]["size"] = size
        if seed is not None:
            request_body["parameters"]["seed"] = seed
        
        # 发送请求
        url = f"{self.base_url}{self.ENDPOINT}"
        timeout = timeout or self.DEFAULT_TIMEOUT
        
        print(f"[Qwen] 正在调用API...")
        start_time = time.time()
        
        response = self._request_with_retry("POST", url, json=request_body, timeout=timeout)
        
        elapsed = time.time() - start_time
        print(f"[Qwen] API调用完成，耗时: {elapsed:.1f}秒")
        
        # 解析响应
        data = response.json()
        
        # 检查错误
        if "code" in data and data["code"]:
            raise WanxAPIError(
                code=data.get("code", "UNKNOWN"),
                message=data.get("message", "未知错误"),
                request_id=data.get("request_id")
            )
        
        # 提取结果图像
        output = data.get("output", {})
        choices = output.get("choices", [])
        
        if not choices:
            raise WanxAPIError(
                code="NO_RESULT",
                message="API返回结果为空",
                request_id=data.get("request_id")
            )
        
        # 从 choices[0].message.content 中提取图像URL
        message = choices[0].get("message", {})
        content_list = message.get("content", [])
        
        result_images = []
        for item in content_list:
            if "image" in item:
                result_images.append(item["image"])
        
        if not result_images:
            raise WanxAPIError(
                code="NO_IMAGE",
                message="响应中未包含图像",
                request_id=data.get("request_id")
            )
        
        print(f"[Qwen] 获取到 {len(result_images)} 张结果图像")
        
        return {
            "images": result_images,
            "usage": data.get("usage", {}),
            "request_id": data.get("request_id"),
        }
    
    def _request_with_retry(
        self,
        method: str,
        url: str,
        max_retries: int = None,
        timeout: int = None,
        **kwargs
    ) -> requests.Response:
        """
        带重试的HTTP请求
        """
        max_retries = max_retries or self.MAX_RETRIES
        timeout = timeout or self.DEFAULT_TIMEOUT
        last_error = None
        
        for attempt in range(max_retries):
            try:
                response = self.session.request(method, url, timeout=timeout, **kwargs)
                
                # 检查HTTP状态码
                if response.status_code == 200:
                    return response
                
                # 处理错误响应
                try:
                    error_data = response.json()
                    error_code = error_data.get("code", f"HTTP_{response.status_code}")
                    error_msg = error_data.get("message", response.text)
                except:
                    error_code = f"HTTP_{response.status_code}"
                    error_msg = response.text
                
                # 某些错误不重试
                if response.status_code in [400, 401, 403, 404]:
                    raise WanxAPIError(code=error_code, message=error_msg)
                
                last_error = WanxAPIError(code=error_code, message=error_msg)
                
            except requests.exceptions.Timeout:
                last_error = WanxAPIError(
                    code="TIMEOUT",
                    message=f"请求超时（{timeout}秒）"
                )
            except requests.exceptions.RequestException as e:
                last_error = WanxAPIError(
                    code="NETWORK_ERROR",
                    message=f"网络请求失败: {str(e)}"
                )
            
            # 重试前等待
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # 指数退避
                print(f"[Qwen] 请求失败，{wait_time}秒后重试... (尝试 {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
        
        raise last_error


# ============================================================
# 图像画面扩展客户端（异步任务模式）
# ============================================================

class OutPaintingClient:
    """
    图像画面扩展 API 客户端 (image-out-painting)
    
    支持三种扩图模式：
    1. 宽高比扩图：output_ratio
    2. 比例扩图：x_scale, y_scale
    3. 像素扩图：top_offset, bottom_offset, left_offset, right_offset
    
    可选旋转：angle (先旋转后扩图)
    
    模型名称固定为 image-out-painting，无需手动配置。
    
    使用示例:
        client = OutPaintingClient(api_key="sk-xxx", region="beijing")
        result = client.expand_image(
            image_url="data:image/png;base64,...",
            x_scale=2.0,
            y_scale=1.5
        )
    """
    
    # API端点（支持两个地域）
    BASE_URL_BEIJING = "https://dashscope.aliyuncs.com/api/v1"
    BASE_URL_SINGAPORE = "https://dashscope-intl.aliyuncs.com/api/v1"
    SUBMIT_ENDPOINT = "/services/aigc/image2image/out-painting"
    TASK_ENDPOINT = "/tasks/{task_id}"
    
    # 模型名称（固定，无需用户指定）
    MODEL_NAME = "image-out-painting"
    
    # 支持的宽高比选项
    RATIO_OPTIONS = ["1:1", "3:4", "4:3", "9:16", "16:9"]
    
    # 默认配置
    DEFAULT_TIMEOUT = 180
    DEFAULT_POLL_INTERVAL_FAST = 3
    DEFAULT_POLL_INTERVAL_SLOW = 5
    DEFAULT_FAST_POLL_DURATION = 30
    MAX_RETRIES = 3
    
    def __init__(self, api_key: str = None, region: str = "beijing"):
        """
        初始化客户端
        
        Args:
            api_key: 阿里云百炼API Key
            region: 地域，"beijing" 或 "singapore"
        """
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API Key未配置！请通过参数传入或设置环境变量DASHSCOPE_API_KEY。\n"
                "获取API Key: https://bailian.console.aliyun.com/?tab=model#/api-key"
            )
        
        # 根据地域设置 API 端点
        if region.lower() == "singapore":
            self.base_url = self.BASE_URL_SINGAPORE
        else:
            self.base_url = self.BASE_URL_BEIJING
        
        print(f"[OutPainting] 使用地域: {region} ({self.base_url})")
        
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })
    
    def submit_task(
        self,
        image_url: str,
        angle: int = 0,
        output_ratio: str = None,
        x_scale: float = None,
        y_scale: float = None,
        top_offset: int = None,
        bottom_offset: int = None,
        left_offset: int = None,
        right_offset: int = None,
        best_quality: bool = False,
        limit_image_size: bool = True,
        add_watermark: bool = False,
    ) -> str:
        """
        提交图像扩展任务
        
        Returns:
            task_id: 任务ID
        """
        # 构建请求体
        input_data = {
            "image_url": image_url,
        }
        
        # 构建parameters
        parameters = {}
        
        # 旋转参数（先旋转后扩图）
        if angle and angle > 0:
            parameters["angle"] = angle
        
        # 扩展参数（按优先级：宽高比 > 比例 > 像素）
        if output_ratio and output_ratio.strip():
            parameters["output_ratio"] = output_ratio
        elif (x_scale and x_scale > 1.0) or (y_scale and y_scale > 1.0):
            if x_scale and x_scale > 1.0:
                parameters["x_scale"] = x_scale
            if y_scale and y_scale > 1.0:
                parameters["y_scale"] = y_scale
        else:
            # 像素扩展
            if top_offset and top_offset > 0:
                parameters["top_offset"] = top_offset
            if bottom_offset and bottom_offset > 0:
                parameters["bottom_offset"] = bottom_offset
            if left_offset and left_offset > 0:
                parameters["left_offset"] = left_offset
            if right_offset and right_offset > 0:
                parameters["right_offset"] = right_offset
        
        # 其他参数
        parameters["best_quality"] = best_quality
        parameters["limit_image_size"] = limit_image_size
        parameters["add_watermark"] = add_watermark
        
        request_body = {
            "model": self.MODEL_NAME,
            "input": input_data,
            "parameters": parameters,
        }
        
        # 发送请求
        url = f"{self.base_url}{self.SUBMIT_ENDPOINT}"
        headers = {"X-DashScope-Async": "enable"}
        
        response = self._request_with_retry("POST", url, json=request_body, headers=headers)
        
        # 解析响应
        data = response.json()
        
        if "code" in data:
            raise WanxAPIError(
                code=data.get("code", "UNKNOWN"),
                message=data.get("message", "未知错误"),
                request_id=data.get("request_id")
            )
        
        task_id = data.get("output", {}).get("task_id")
        if not task_id:
            raise WanxAPIError(
                code="NO_TASK_ID",
                message="响应中未包含task_id",
                request_id=data.get("request_id")
            )
        
        print(f"[OutPainting] 任务已提交: {task_id}")
        return task_id
    
    def query_task(self, task_id: str) -> Dict[str, Any]:
        """
        查询任务状态和结果
        """
        url = f"{self.base_url}{self.TASK_ENDPOINT.format(task_id=task_id)}"
        response = self._request_with_retry("GET", url)
        
        data = response.json()
        
        if "code" in data and data["code"]:
            raise WanxAPIError(
                code=data.get("code", "UNKNOWN"),
                message=data.get("message", "未知错误"),
                request_id=data.get("request_id")
            )
        
        output = data.get("output", {})
        return {
            "task_id": output.get("task_id"),
            "task_status": output.get("task_status"),
            "output_image_url": output.get("output_image_url"),  # 注意：这里是单个URL
            "code": output.get("code"),
            "message": output.get("message"),
            "submit_time": output.get("submit_time"),
            "scheduled_time": output.get("scheduled_time"),
            "end_time": output.get("end_time"),
            "usage": data.get("usage", {}),
            "request_id": data.get("request_id"),
        }
    
    def wait_for_result(
        self,
        task_id: str,
        timeout: int = None,
    ) -> Dict[str, Any]:
        """
        等待任务完成并返回结果
        """
        timeout = timeout or self.DEFAULT_TIMEOUT
        
        start_time = time.time()
        poll_count = 0
        
        while True:
            elapsed = time.time() - start_time
            
            if elapsed > timeout:
                raise WanxAPIError(
                    code="TIMEOUT",
                    message=f"任务超时（已等待{timeout}秒）"
                )
            
            result = self.query_task(task_id)
            status = result.get("task_status")
            poll_count += 1
            
            print(f"[OutPainting] 轮询 #{poll_count}: 状态={status}, 耗时={elapsed:.1f}秒")
            
            if status == TaskStatus.SUCCEEDED.value:
                print(f"[OutPainting] 任务完成！总耗时: {elapsed:.1f}秒")
                return result
            
            elif status == TaskStatus.FAILED.value:
                error_code = result.get("code", "TASK_FAILED")
                error_msg = result.get("message", "任务执行失败")
                raise WanxAPIError(
                    code=error_code,
                    message=error_msg,
                    request_id=result.get("request_id")
                )
            
            elif status == TaskStatus.CANCELED.value:
                raise WanxAPIError(
                    code="TASK_CANCELED",
                    message="任务已被取消"
                )
            
            elif status in [TaskStatus.PENDING.value, TaskStatus.RUNNING.value]:
                if elapsed < self.DEFAULT_FAST_POLL_DURATION:
                    interval = self.DEFAULT_POLL_INTERVAL_FAST
                else:
                    interval = self.DEFAULT_POLL_INTERVAL_SLOW
                time.sleep(interval)
            
            else:
                time.sleep(self.DEFAULT_POLL_INTERVAL_SLOW)
    
    def expand_image(
        self,
        image_url: str,
        angle: int = 0,
        output_ratio: str = None,
        x_scale: float = None,
        y_scale: float = None,
        top_offset: int = None,
        bottom_offset: int = None,
        left_offset: int = None,
        right_offset: int = None,
        best_quality: bool = False,
        limit_image_size: bool = True,
        add_watermark: bool = False,
        timeout: int = None,
    ) -> Dict[str, Any]:
        """
        完整的图像扩展流程：提交任务 -> 等待完成 -> 返回结果
        
        Returns:
            包含 output_image_url 的字典
        """
        task_id = self.submit_task(
            image_url=image_url,
            angle=angle,
            output_ratio=output_ratio,
            x_scale=x_scale,
            y_scale=y_scale,
            top_offset=top_offset,
            bottom_offset=bottom_offset,
            left_offset=left_offset,
            right_offset=right_offset,
            best_quality=best_quality,
            limit_image_size=limit_image_size,
            add_watermark=add_watermark,
        )
        
        result = self.wait_for_result(task_id, timeout=timeout)
        return result
    
    def _request_with_retry(
        self,
        method: str,
        url: str,
        max_retries: int = None,
        **kwargs
    ) -> requests.Response:
        """
        带重试的HTTP请求
        """
        max_retries = max_retries or self.MAX_RETRIES
        last_error = None
        
        if "headers" in kwargs:
            merged_headers = dict(self.session.headers)
            merged_headers.update(kwargs["headers"])
            kwargs["headers"] = merged_headers
        
        for attempt in range(max_retries):
            try:
                response = self.session.request(method, url, timeout=30, **kwargs)
                
                if response.status_code == 200:
                    return response
                
                try:
                    error_data = response.json()
                    error_code = error_data.get("code", f"HTTP_{response.status_code}")
                    error_msg = error_data.get("message", response.text)
                except:
                    error_code = f"HTTP_{response.status_code}"
                    error_msg = response.text
                
                if response.status_code in [400, 401, 403, 404]:
                    raise WanxAPIError(code=error_code, message=error_msg)
                
                last_error = WanxAPIError(code=error_code, message=error_msg)
                
            except requests.exceptions.RequestException as e:
                last_error = WanxAPIError(
                    code="NETWORK_ERROR",
                    message=f"网络请求失败: {str(e)}"
                )
            
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"[OutPainting] 请求失败，{wait_time}秒后重试... (尝试 {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
        
        raise last_error


# ============================================================
# 阿里云 OSS 客户端（用于上传图片获取公网URL）
# ============================================================

class OSSClient:
    """
    阿里云 OSS 客户端
    
    用于将图片上传到 OSS 并获取公网可访问的 URL。
    主要用于 wanx-x-painting 等不支持 Base64 的 API。
    
    使用示例:
        client = OSSClient(
            access_key_id="xxx",
            access_key_secret="xxx",
            bucket_name="my-bucket",
            endpoint="oss-cn-hangzhou.aliyuncs.com"
        )
        url = client.upload_image(image_bytes, "test.png")
    """
    
    def __init__(
        self,
        access_key_id: str,
        access_key_secret: str,
        bucket_name: str,
        endpoint: str,
        folder_prefix: str = "comfyui/"
    ):
        """
        初始化 OSS 客户端
        
        Args:
            access_key_id: 阿里云 AccessKey ID
            access_key_secret: 阿里云 AccessKey Secret
            bucket_name: OSS Bucket 名称
            endpoint: OSS Endpoint，如 oss-cn-hangzhou.aliyuncs.com
            folder_prefix: 上传文件夹前缀，默认 "comfyui/"
        """
        try:
            import oss2
        except ImportError:
            raise ImportError(
                "OSS功能需要安装 oss2 库！\n"
                "请执行: pip install oss2"
            )
        
        self.bucket_name = bucket_name
        self.endpoint = endpoint
        self.folder_prefix = folder_prefix.rstrip("/") + "/" if folder_prefix else ""
        
        # 创建认证对象和 Bucket 对象
        auth = oss2.Auth(access_key_id, access_key_secret)
        self.bucket = oss2.Bucket(auth, endpoint, bucket_name)
        
        # 构建公网访问 URL 前缀
        # endpoint 格式: oss-cn-hangzhou.aliyuncs.com
        # URL 格式: https://bucket-name.oss-cn-hangzhou.aliyuncs.com/
        if endpoint.startswith("http://") or endpoint.startswith("https://"):
            # 已经是完整 URL
            base_url = endpoint.rstrip("/")
            self.public_url_prefix = f"{base_url}/{bucket_name}/"
        else:
            # 只是域名
            self.public_url_prefix = f"https://{bucket_name}.{endpoint}/"
        
        print(f"[OSS] 已连接到 Bucket: {bucket_name}")
        print(f"[OSS] 公网 URL 前缀: {self.public_url_prefix}")
    
    def upload_image(
        self,
        image_data: bytes,
        filename: str = None,
        content_type: str = "image/png"
    ) -> str:
        """
        上传图片到 OSS
        
        Args:
            image_data: 图片二进制数据
            filename: 文件名（可选，自动生成）
            content_type: MIME 类型
            
        Returns:
            公网可访问的 URL
        """
        # 生成唯一文件名
        if not filename:
            ext = "png" if "png" in content_type else "jpg"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_id = uuid.uuid4().hex[:8]
            filename = f"{timestamp}_{unique_id}.{ext}"
        
        # 完整的 OSS 路径
        object_key = f"{self.folder_prefix}{filename}"
        
        # 上传
        import oss2
        headers = {"Content-Type": content_type}
        result = self.bucket.put_object(object_key, image_data, headers=headers)
        
        if result.status != 200:
            raise Exception(f"OSS上传失败，状态码: {result.status}")
        
        # 返回公网 URL
        public_url = f"{self.public_url_prefix}{object_key}"
        print(f"[OSS] 图片已上传: {public_url}")
        
        return public_url
    
    def upload_image_from_base64(self, base64_data: str, filename: str = None) -> str:
        """
        从 Base64 字符串上传图片
        
        Args:
            base64_data: Base64 编码的图片数据（可带或不带 data:image/xxx;base64, 前缀）
            filename: 文件名（可选）
            
        Returns:
            公网可访问的 URL
        """
        import base64
        
        # 处理带前缀的 Base64
        content_type = "image/png"
        if base64_data.startswith("data:"):
            # 格式: data:image/png;base64,xxxxx
            header, base64_data = base64_data.split(",", 1)
            if "image/jpeg" in header or "image/jpg" in header:
                content_type = "image/jpeg"
            elif "image/png" in header:
                content_type = "image/png"
        
        # 解码 Base64
        image_bytes = base64.b64decode(base64_data)
        
        return self.upload_image(image_bytes, filename, content_type)
    
    def delete_object(self, object_key: str) -> bool:
        """
        删除 OSS 对象
        
        Args:
            object_key: 对象键（相对路径）
            
        Returns:
            是否删除成功
        """
        try:
            self.bucket.delete_object(object_key)
            print(f"[OSS] 已删除: {object_key}")
            return True
        except Exception as e:
            print(f"[OSS] 删除失败: {e}")
            return False


# ============================================================
# 图像擦除补全客户端（异步任务模式）
# ============================================================

class ImageEraseClient:
    """
    图像擦除补全 API 客户端 (image-erase-completion)
    
    将指定区域的内容擦除并智能补全背景。
    支持同时指定擦除区域和保留区域。
    
    使用示例:
        client = ImageEraseClient(api_key="sk-xxx")
        result = client.erase_image(
            image_url="data:image/png;base64,...",
            mask_url="data:image/png;base64,...",  # 擦除区域
            foreground_url="data:image/png;base64,...",  # 保留区域（可选）
        )
    """
    
    # API端点
    BASE_URL_BEIJING = "https://dashscope.aliyuncs.com/api/v1"
    BASE_URL_SINGAPORE = "https://dashscope-intl.aliyuncs.com/api/v1"
    SUBMIT_ENDPOINT = "/services/aigc/image2image/image-synthesis"
    TASK_ENDPOINT = "/tasks/{task_id}"
    
    # 模型名称
    MODEL_NAME = "image-erase-completion"
    
    # 默认配置
    DEFAULT_TIMEOUT = 180
    DEFAULT_POLL_INTERVAL_FAST = 3
    DEFAULT_POLL_INTERVAL_SLOW = 5
    DEFAULT_FAST_POLL_DURATION = 30
    MAX_RETRIES = 3
    
    def __init__(self, api_key: str = None, region: str = "beijing"):
        """
        初始化客户端
        
        Args:
            api_key: 阿里云百炼API Key
            region: 地域，"beijing" 或 "singapore"
        """
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API Key未配置！请通过参数传入或设置环境变量DASHSCOPE_API_KEY。\n"
                "获取API Key: https://bailian.console.aliyun.com/?tab=model#/api-key"
            )
        
        if region.lower() == "singapore":
            self.base_url = self.BASE_URL_SINGAPORE
        else:
            self.base_url = self.BASE_URL_BEIJING
        
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })
    
    def submit_task(
        self,
        image_url: str,
        mask_url: str,
        foreground_url: str = None,
        dilate_flag: bool = True,
        fast_mode: bool = False,
        add_watermark: bool = False,
    ) -> str:
        """
        提交图像擦除任务
        
        Args:
            image_url: 输入图像 URL 或 Base64
            mask_url: 擦除区域掩码（非零值区域为擦除区域）
            foreground_url: 保留区域掩码（非零值区域为保留区域，可选）
            dilate_flag: 是否膨胀掩码区域（当掩码是算法分割结果时建议True）
            fast_mode: 快速模式（推理耗时约为四分之一，但细节较少）
            add_watermark: 是否添加水印
            
        Returns:
            task_id: 任务ID
        """
        # 构建请求体
        input_data = {
            "image_url": image_url,
            "mask_url": mask_url,
        }
        
        if foreground_url:
            input_data["foreground_url"] = foreground_url
        
        parameters = {
            "dilate_flag": dilate_flag,
            "fast_mode": fast_mode,
            "add_watermark": add_watermark,
        }
        
        request_body = {
            "model": self.MODEL_NAME,
            "input": input_data,
            "parameters": parameters,
        }
        
        # 发送请求
        url = f"{self.base_url}{self.SUBMIT_ENDPOINT}"
        headers = {"X-DashScope-Async": "enable"}
        
        response = self._request_with_retry("POST", url, json=request_body, headers=headers)
        
        # 解析响应
        data = response.json()
        
        if "code" in data:
            raise WanxAPIError(
                code=data.get("code", "UNKNOWN"),
                message=data.get("message", "未知错误"),
                request_id=data.get("request_id")
            )
        
        task_id = data.get("output", {}).get("task_id")
        if not task_id:
            raise WanxAPIError(
                code="NO_TASK_ID",
                message="响应中未包含task_id",
                request_id=data.get("request_id")
            )
        
        print(f"[ImageErase] 任务已提交: {task_id}")
        return task_id
    
    def query_task(self, task_id: str) -> Dict[str, Any]:
        """查询任务状态和结果"""
        url = f"{self.base_url}{self.TASK_ENDPOINT.format(task_id=task_id)}"
        response = self._request_with_retry("GET", url)
        
        data = response.json()
        
        if "code" in data and data["code"]:
            raise WanxAPIError(
                code=data.get("code", "UNKNOWN"),
                message=data.get("message", "未知错误"),
                request_id=data.get("request_id")
            )
        
        output = data.get("output", {})
        return {
            "task_id": output.get("task_id"),
            "task_status": output.get("task_status"),
            "output_image_url": output.get("output_image_url"),
            "code": output.get("code"),
            "message": output.get("message"),
            "submit_time": output.get("submit_time"),
            "scheduled_time": output.get("scheduled_time"),
            "end_time": output.get("end_time"),
            "usage": data.get("usage", {}),
            "request_id": data.get("request_id"),
        }
    
    def wait_for_result(self, task_id: str, timeout: int = None) -> Dict[str, Any]:
        """等待任务完成并返回结果"""
        timeout = timeout or self.DEFAULT_TIMEOUT
        start_time = time.time()
        poll_count = 0
        
        while True:
            elapsed = time.time() - start_time
            
            if elapsed > timeout:
                raise WanxAPIError(
                    code="TIMEOUT",
                    message=f"任务超时（已等待{timeout}秒）"
                )
            
            result = self.query_task(task_id)
            status = result.get("task_status")
            poll_count += 1
            
            print(f"[ImageErase] 轮询 #{poll_count}: 状态={status}, 耗时={elapsed:.1f}秒")
            
            if status == TaskStatus.SUCCEEDED.value:
                print(f"[ImageErase] 任务完成！总耗时: {elapsed:.1f}秒")
                return result
            
            elif status == TaskStatus.FAILED.value:
                error_code = result.get("code", "TASK_FAILED")
                error_msg = result.get("message", "任务执行失败")
                raise WanxAPIError(code=error_code, message=error_msg, request_id=result.get("request_id"))
            
            elif status == TaskStatus.CANCELED.value:
                raise WanxAPIError(code="TASK_CANCELED", message="任务已被取消")
            
            elif status in [TaskStatus.PENDING.value, TaskStatus.RUNNING.value]:
                if elapsed < self.DEFAULT_FAST_POLL_DURATION:
                    interval = self.DEFAULT_POLL_INTERVAL_FAST
                else:
                    interval = self.DEFAULT_POLL_INTERVAL_SLOW
                time.sleep(interval)
            else:
                time.sleep(self.DEFAULT_POLL_INTERVAL_SLOW)
    
    def erase_image(
        self,
        image_url: str,
        mask_url: str,
        foreground_url: str = None,
        dilate_flag: bool = True,
        fast_mode: bool = False,
        add_watermark: bool = False,
        timeout: int = None,
    ) -> Dict[str, Any]:
        """
        完整的图像擦除流程：提交任务 -> 等待完成 -> 返回结果
        
        Returns:
            包含 output_image_url 的字典
        """
        task_id = self.submit_task(
            image_url=image_url,
            mask_url=mask_url,
            foreground_url=foreground_url,
            dilate_flag=dilate_flag,
            fast_mode=fast_mode,
            add_watermark=add_watermark,
        )
        
        result = self.wait_for_result(task_id, timeout=timeout)
        return result
    
    def _request_with_retry(self, method: str, url: str, max_retries: int = None, **kwargs) -> requests.Response:
        """带重试的HTTP请求"""
        max_retries = max_retries or self.MAX_RETRIES
        last_error = None
        
        if "headers" in kwargs:
            merged_headers = dict(self.session.headers)
            merged_headers.update(kwargs["headers"])
            kwargs["headers"] = merged_headers
        
        for attempt in range(max_retries):
            try:
                response = self.session.request(method, url, timeout=30, **kwargs)
                
                if response.status_code == 200:
                    return response
                
                try:
                    error_data = response.json()
                    error_code = error_data.get("code", f"HTTP_{response.status_code}")
                    error_msg = error_data.get("message", response.text)
                except:
                    error_code = f"HTTP_{response.status_code}"
                    error_msg = response.text
                
                if response.status_code in [400, 401, 403, 404]:
                    raise WanxAPIError(code=error_code, message=error_msg)
                
                last_error = WanxAPIError(code=error_code, message=error_msg)
                
            except requests.exceptions.RequestException as e:
                last_error = WanxAPIError(code="NETWORK_ERROR", message=f"网络请求失败: {str(e)}")
            
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"[ImageErase] 请求失败，{wait_time}秒后重试... (尝试 {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
        
        raise last_error


# ============================================================
# 图像局部重绘客户端（异步任务模式）
# ============================================================

class InpaintingClient:
    """
    图像局部重绘 API 客户端 (wanx-x-painting)
    
    对图像的指定区域进行智能重绘，根据提示词生成新内容。
    
    注意：此 API 不支持 Base64 输入，必须使用公网可访问的 URL！
    需要配合 OSSClient 使用，先上传图片到 OSS 获取 URL。
    
    使用示例:
        oss_client = OSSClient(...)
        image_url = oss_client.upload_image(image_bytes, "input.png")
        mask_url = oss_client.upload_image(mask_bytes, "mask.png")
        
        client = InpaintingClient(api_key="sk-xxx")
        result = client.inpaint_image(
            prompt="一只狗戴着红色眼镜",
            base_image_url=image_url,
            mask_image_url=mask_url,
        )
    """
    
    # API端点（仅北京，因为此模型可能不支持新加坡）
    BASE_URL = "https://dashscope.aliyuncs.com/api/v1"
    SUBMIT_ENDPOINT = "/services/aigc/image2image/image-synthesis"
    TASK_ENDPOINT = "/tasks/{task_id}"
    
    # 模型名称
    MODEL_NAME = "wanx-x-painting"
    
    # 支持的风格
    STYLE_OPTIONS = [
        "<auto>",           # 默认
        "<3d cartoon>",     # 3D卡通
        "<anime>",          # 动画
        "<oil painting>",   # 油画
        "<watercolor>",     # 水彩
        "<sketch>",         # 素描
        "<chinese painting>",  # 中国画
        "<flat illustration>", # 扁平插画
    ]
    
    # 支持的输出尺寸
    SIZE_OPTIONS = ["1024*1024", "720*1280", "1280*720"]
    
    # 默认配置
    DEFAULT_TIMEOUT = 180
    DEFAULT_POLL_INTERVAL_FAST = 3
    DEFAULT_POLL_INTERVAL_SLOW = 5
    DEFAULT_FAST_POLL_DURATION = 30
    MAX_RETRIES = 3
    
    def __init__(self, api_key: str = None):
        """
        初始化客户端
        
        Args:
            api_key: 阿里云百炼API Key
        """
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API Key未配置！请通过参数传入或设置环境变量DASHSCOPE_API_KEY。\n"
                "获取API Key: https://bailian.console.aliyun.com/?tab=model#/api-key"
            )
        
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })
    
    def submit_task(
        self,
        prompt: str,
        base_image_url: str,
        mask_image_url: str,
        style: str = "<auto>",
        size: str = "1024*1024",
        n: int = 1,
        mask_color: List[List[int]] = None,
    ) -> str:
        """
        提交图像局部重绘任务
        
        Args:
            prompt: 正向提示词（描述期望生成的内容）
            base_image_url: 输入图像 URL（必须是公网可访问的URL，不支持Base64！）
            mask_image_url: 掩码图像 URL（必须是公网可访问的URL，不支持Base64！）
            style: 输出风格
            size: 输出尺寸
            n: 生成数量 (1-4)
            mask_color: 掩码颜色列表，如 [[0,0,0], [134,134,134]]
            
        Returns:
            task_id: 任务ID
        """
        # 验证参数
        if not prompt or not prompt.strip():
            raise ValueError("提示词不能为空")
        if not base_image_url.startswith("http"):
            raise ValueError("base_image_url 必须是公网可访问的 URL（不支持 Base64）")
        if not mask_image_url.startswith("http"):
            raise ValueError("mask_image_url 必须是公网可访问的 URL（不支持 Base64）")
        
        # 构建请求体
        input_data = {
            "prompt": prompt,
            "base_image_url": base_image_url,
            "mask_image_url": mask_image_url,
        }
        
        parameters = {
            "size": size,
            "n": n,
        }
        
        if style and style != "<auto>":
            parameters["style"] = style
        
        if mask_color:
            parameters["mask_color"] = mask_color
        
        request_body = {
            "model": self.MODEL_NAME,
            "input": input_data,
            "parameters": parameters,
        }
        
        # 发送请求
        url = f"{self.BASE_URL}{self.SUBMIT_ENDPOINT}"
        headers = {"X-DashScope-Async": "enable"}
        
        response = self._request_with_retry("POST", url, json=request_body, headers=headers)
        
        # 解析响应
        data = response.json()
        
        if "code" in data:
            raise WanxAPIError(
                code=data.get("code", "UNKNOWN"),
                message=data.get("message", "未知错误"),
                request_id=data.get("request_id")
            )
        
        task_id = data.get("output", {}).get("task_id")
        if not task_id:
            raise WanxAPIError(
                code="NO_TASK_ID",
                message="响应中未包含task_id",
                request_id=data.get("request_id")
            )
        
        print(f"[Inpainting] 任务已提交: {task_id}")
        return task_id
    
    def query_task(self, task_id: str) -> Dict[str, Any]:
        """查询任务状态和结果"""
        url = f"{self.BASE_URL}{self.TASK_ENDPOINT.format(task_id=task_id)}"
        response = self._request_with_retry("GET", url)
        
        data = response.json()
        
        if "code" in data and data["code"]:
            raise WanxAPIError(
                code=data.get("code", "UNKNOWN"),
                message=data.get("message", "未知错误"),
                request_id=data.get("request_id")
            )
        
        output = data.get("output", {})
        return {
            "task_id": output.get("task_id"),
            "task_status": output.get("task_status"),
            "results": output.get("results", []),  # 可能返回多张图
            "code": output.get("code"),
            "message": output.get("message"),
            "submit_time": output.get("submit_time"),
            "scheduled_time": output.get("scheduled_time"),
            "end_time": output.get("end_time"),
            "task_metrics": output.get("task_metrics", {}),
            "usage": data.get("usage", {}),
            "request_id": data.get("request_id"),
        }
    
    def wait_for_result(self, task_id: str, timeout: int = None) -> Dict[str, Any]:
        """等待任务完成并返回结果"""
        timeout = timeout or self.DEFAULT_TIMEOUT
        start_time = time.time()
        poll_count = 0
        
        while True:
            elapsed = time.time() - start_time
            
            if elapsed > timeout:
                raise WanxAPIError(
                    code="TIMEOUT",
                    message=f"任务超时（已等待{timeout}秒）"
                )
            
            result = self.query_task(task_id)
            status = result.get("task_status")
            poll_count += 1
            
            print(f"[Inpainting] 轮询 #{poll_count}: 状态={status}, 耗时={elapsed:.1f}秒")
            
            if status == TaskStatus.SUCCEEDED.value:
                print(f"[Inpainting] 任务完成！总耗时: {elapsed:.1f}秒")
                return result
            
            elif status == TaskStatus.FAILED.value:
                error_code = result.get("code", "TASK_FAILED")
                error_msg = result.get("message", "任务执行失败")
                raise WanxAPIError(code=error_code, message=error_msg, request_id=result.get("request_id"))
            
            elif status == TaskStatus.CANCELED.value:
                raise WanxAPIError(code="TASK_CANCELED", message="任务已被取消")
            
            elif status in [TaskStatus.PENDING.value, TaskStatus.RUNNING.value]:
                if elapsed < self.DEFAULT_FAST_POLL_DURATION:
                    interval = self.DEFAULT_POLL_INTERVAL_FAST
                else:
                    interval = self.DEFAULT_POLL_INTERVAL_SLOW
                time.sleep(interval)
            else:
                time.sleep(self.DEFAULT_POLL_INTERVAL_SLOW)
    
    def inpaint_image(
        self,
        prompt: str,
        base_image_url: str,
        mask_image_url: str,
        style: str = "<auto>",
        size: str = "1024*1024",
        n: int = 1,
        mask_color: List[List[int]] = None,
        timeout: int = None,
    ) -> Dict[str, Any]:
        """
        完整的图像重绘流程：提交任务 -> 等待完成 -> 返回结果
        
        Returns:
            包含 results 列表的字典
        """
        task_id = self.submit_task(
            prompt=prompt,
            base_image_url=base_image_url,
            mask_image_url=mask_image_url,
            style=style,
            size=size,
            n=n,
            mask_color=mask_color,
        )
        
        result = self.wait_for_result(task_id, timeout=timeout)
        return result
    
    def _request_with_retry(self, method: str, url: str, max_retries: int = None, **kwargs) -> requests.Response:
        """带重试的HTTP请求"""
        max_retries = max_retries or self.MAX_RETRIES
        last_error = None
        
        if "headers" in kwargs:
            merged_headers = dict(self.session.headers)
            merged_headers.update(kwargs["headers"])
            kwargs["headers"] = merged_headers
        
        for attempt in range(max_retries):
            try:
                response = self.session.request(method, url, timeout=30, **kwargs)
                
                if response.status_code == 200:
                    return response
                
                try:
                    error_data = response.json()
                    error_code = error_data.get("code", f"HTTP_{response.status_code}")
                    error_msg = error_data.get("message", response.text)
                except:
                    error_code = f"HTTP_{response.status_code}"
                    error_msg = response.text
                
                if response.status_code in [400, 401, 403, 404]:
                    raise WanxAPIError(code=error_code, message=error_msg)
                
                last_error = WanxAPIError(code=error_code, message=error_msg)
                
            except requests.exceptions.RequestException as e:
                last_error = WanxAPIError(code="NETWORK_ERROR", message=f"网络请求失败: {str(e)}")
            
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"[Inpainting] 请求失败，{wait_time}秒后重试... (尝试 {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
        
        raise last_error
