"""
Google Cloud Vertex AI Imagen API 客户端
实现 OAuth2 认证和 Imagen 图像编辑 API 调用

参考文档:
- 插入对象: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/image/edit-insert-objects
- 移除对象: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/image/edit-remove-objects
- 扩绘扩图: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/image/edit-outpainting
- 替换背景: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/image/replace-image-background
"""

import json
import base64
import time
from typing import Dict, Optional, Any, List
import requests


# ============================================================
# Imagen 模型信息
# ============================================================

MODEL_INFO = {
    "imagen-3.0-capability-001": {
        "name": "Imagen 3 for Editing and Customization",
        "short_name": "Imagen 3 编辑版",
        "description": "根据文本提示和提供的上下文信息修改现有图片或生成新图片。支持插入对象、移除对象、扩绘扩图、替换背景等编辑功能。",
        "features": ["插入对象", "移除对象", "扩绘扩图", "替换背景"],
        "recommended": True
    },
    "imagen-4.0-generate-001": {
        "name": "Imagen 4 for Generation",
        "short_name": "Imagen 4 生成版",
        "description": "使用文本提示生成新颖的图片，质量比之前的图片生成模型更高。",
        "features": ["文生图", "高质量"],
        "recommended": False
    },
    "imagen-3.0-generate-002": {
        "name": "Imagen 3 for Generation 002",
        "short_name": "Imagen 3 生成版",
        "description": "使用文本提示生成新颖的图片。",
        "features": ["文生图"],
        "recommended": False
    },
    "imagen-3.0-fast-generate-001": {
        "name": "Imagen 3 for Fast Generation",
        "short_name": "Imagen 3 快速版",
        "description": "使用文本提示生成新颖的图片，延迟比其他图片生成模型更低。",
        "features": ["文生图", "低延迟"],
        "recommended": False
    }
}

# 下拉选项列表（仅正式版，不含预览版）
MODEL_OPTIONS = [
    "imagen-3.0-capability-001 (编辑版-插入/移除/扩图/换背景) ★推荐",
    "imagen-4.0-generate-001 (Imagen4-高质量文生图)",
    "imagen-3.0-generate-002 (Imagen3-文生图)",
    "imagen-3.0-fast-generate-001 (Imagen3-快速文生图)",
]

# 区域选项
LOCATION_OPTIONS = [
    "us-central1",
    "us-east4",
    "us-west1",
    "europe-west4",
    "asia-northeast1",
    "asia-southeast1",
]


def extract_model_id(model_option: str) -> str:
    """从下拉选项中提取模型 ID"""
    # "imagen-3.0-capability-001 (编辑版-插入/移除/扩图/换背景) ★推荐"
    # -> "imagen-3.0-capability-001"
    return model_option.split(" ")[0].strip()


class GoogleCloudAuth:
    """
    Google Cloud OAuth2 认证
    
    使用 Service Account JSON 获取 Access Token
    """
    
    def __init__(self, service_account_json: str):
        """
        初始化认证
        
        Args:
            service_account_json: Service Account JSON 内容（字符串）
        """
        self.credentials = None
        self.token = None
        self.token_expiry = None
        
        try:
            self.service_account_info = json.loads(service_account_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Service Account JSON 格式错误: {str(e)}")
        
        # 验证必要字段
        required_fields = ["client_email", "private_key", "token_uri"]
        for field in required_fields:
            if field not in self.service_account_info:
                raise ValueError(f"Service Account JSON 缺少必要字段: {field}")
    
    def get_access_token(self) -> str:
        """
        获取 Access Token
        
        如果 token 已过期或不存在，则重新获取
        """
        # 检查 token 是否有效
        if self.token and self.token_expiry:
            if time.time() < self.token_expiry - 60:  # 提前60秒刷新
                return self.token
        
        # 使用 google-auth 库获取 token
        try:
            from google.oauth2 import service_account
            from google.auth.transport.requests import Request
            
            credentials = service_account.Credentials.from_service_account_info(
                self.service_account_info,
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            credentials.refresh(Request())
            
            self.token = credentials.token
            self.token_expiry = credentials.expiry.timestamp() if credentials.expiry else time.time() + 3600
            
            return self.token
            
        except ImportError:
            # 如果没有安装 google-auth，使用手动 JWT 方式
            return self._get_token_manual()
    
    def _get_token_manual(self) -> str:
        """
        手动实现 JWT 认证获取 token
        
        当 google-auth 库不可用时使用
        """
        import jwt
        import time
        
        now = int(time.time())
        
        # 构建 JWT payload
        payload = {
            "iss": self.service_account_info["client_email"],
            "sub": self.service_account_info["client_email"],
            "aud": self.service_account_info["token_uri"],
            "iat": now,
            "exp": now + 3600,
            "scope": "https://www.googleapis.com/auth/cloud-platform"
        }
        
        # 签名 JWT
        private_key = self.service_account_info["private_key"]
        token = jwt.encode(payload, private_key, algorithm="RS256")
        
        # 交换 access token
        response = requests.post(
            self.service_account_info["token_uri"],
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": token
            },
            timeout=30
        )
        
        if response.status_code != 200:
            raise Exception(f"获取 Access Token 失败: {response.text}")
        
        result = response.json()
        self.token = result["access_token"]
        self.token_expiry = time.time() + result.get("expires_in", 3600)
        
        return self.token


class GoogleCloudAuthWIF:
    """
    Google Cloud 工作负载身份联合 (Workload Identity Federation) 认证
    
    通过 STS (Security Token Service) 交换临时访问令牌
    零密钥方案，更安全
    
    配置文件从 GCP Console > IAM > Workload Identity Federation 下载
    """
    
    def __init__(self, wif_config_json: str):
        """
        初始化 WIF 认证
        
        Args:
            wif_config_json: WIF 配置 JSON 内容（从 GCP 控制台下载）
        """
        self.credentials = None
        self.token = None
        self.token_expiry = None
        
        try:
            self.config = json.loads(wif_config_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"WIF 配置 JSON 格式错误: {str(e)}")
        
        # 验证配置类型
        config_type = self.config.get("type")
        if config_type != "external_account":
            raise ValueError(
                f"无效的 WIF 配置！\n"
                f"type 应为 'external_account'，当前为 '{config_type}'\n"
                f"请确保从 Workload Identity Federation 下载的是客户端库配置文件"
            )
        
        # 验证必要字段
        required_fields = ["audience", "token_url", "subject_token_type"]
        for field in required_fields:
            if field not in self.config:
                raise ValueError(f"WIF 配置缺少必要字段: {field}")
    
    def get_access_token(self) -> str:
        """
        获取 Access Token
        
        通过 google-auth 库的 identity_pool 模块获取临时令牌
        """
        # 检查 token 是否有效
        if self.token and self.token_expiry:
            if time.time() < self.token_expiry - 60:  # 提前60秒刷新
                return self.token
        
        try:
            from google.auth import identity_pool
            from google.auth.transport.requests import Request
            
            # 从配置创建凭据
            credentials = identity_pool.Credentials.from_info(
                self.config,
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            
            # 刷新获取 token
            credentials.refresh(Request())
            
            self.token = credentials.token
            self.token_expiry = credentials.expiry.timestamp() if credentials.expiry else time.time() + 3600
            
            return self.token
            
        except ImportError:
            raise ImportError(
                "WIF 认证需要 google-auth 库！\n"
                "请安装: pip install google-auth"
            )
        except Exception as e:
            raise Exception(f"WIF 认证失败: {str(e)}")


def _normalize_dilation(d) -> float:
    """
    规范化 dilation 值到 0-1 范围
    
    Args:
        d: 原始 dilation 值（可能是 0-1 浮点数，或 0-100 百分比）
        
    Returns:
        规范化后的 0-1 浮点数
    """
    if d is None:
        return 0.0
    d = float(d)
    if d > 1.0:
        # 如果 > 1，当作百分比处理
        if d <= 100.0:
            d = d / 100.0
        else:
            d = 1.0
    return max(0.0, min(1.0, d))


class GoogleImagenClient:
    """
    Google Cloud Vertex AI Imagen API 客户端
    """
    
    def __init__(
        self,
        auth: GoogleCloudAuth,
        project_id: str,
        location: str = "us-central1",
        model: str = "imagen-3.0-capability-001",
        timeout: int = 120
    ):
        """
        初始化客户端
        
        Args:
            auth: GoogleCloudAuth 认证对象
            project_id: Google Cloud 项目 ID
            location: 区域
            model: 模型名称
            timeout: 请求超时时间（秒）
        """
        self.auth = auth
        self.project_id = project_id
        self.location = location
        self.model = model
        self.timeout = timeout
        
        # 构建 API URL
        self.base_url = f"https://{location}-aiplatform.googleapis.com/v1"
        self.endpoint = f"{self.base_url}/projects/{project_id}/locations/{location}/publishers/google/models/{model}:predict"
    
    def _request(self, body: Dict[str, Any], retry_count: int = 3) -> Dict[str, Any]:
        """
        发送 API 请求
        
        Args:
            body: 请求体
            retry_count: 重试次数
            
        Returns:
            API 响应
        """
        headers = {
            "Authorization": f"Bearer {self.auth.get_access_token()}",
            "Content-Type": "application/json"
        }
        
        last_error = None
        for attempt in range(retry_count):
            try:
                response = requests.post(
                    self.endpoint,
                    headers=headers,
                    json=body,
                    timeout=self.timeout
                )
                
                if response.status_code == 200:
                    return response.json()
                
                # 处理错误
                error_msg = response.text
                try:
                    error_data = response.json()
                    if "error" in error_data:
                        error_msg = error_data["error"].get("message", error_msg)
                        # 打印详细错误信息（帮助定位字段问题）
                        details = error_data["error"].get("details", [])
                        if details:
                            print(f"[GCP] error.details = {details}")
                except:
                    pass
                
                if response.status_code == 401:
                    raise Exception(f"认证失败: {error_msg}")
                elif response.status_code == 403:
                    raise Exception(f"权限不足: {error_msg}")
                elif response.status_code == 429:
                    raise Exception(f"配额超限: {error_msg}")
                else:
                    raise Exception(f"API 错误 ({response.status_code}): {error_msg}")
                    
            except requests.exceptions.Timeout:
                last_error = Exception(f"请求超时（{self.timeout}秒）")
                if attempt < retry_count - 1:
                    time.sleep(2)
                    continue
                    
            except requests.exceptions.RequestException as e:
                last_error = Exception(f"网络错误: {str(e)}")
                if attempt < retry_count - 1:
                    time.sleep(2)
                    continue
                    
            except Exception as e:
                last_error = e
                # 认证/权限错误不重试
                if "认证失败" in str(e) or "权限不足" in str(e):
                    raise
                if attempt < retry_count - 1:
                    time.sleep(2)
                    continue
        
        raise last_error
    
    # ============================================================
    # 图像编辑 API
    # ============================================================
    
    def insert_object(
        self,
        image_base64: str,
        mask_base64: str,
        prompt: str,
        negative_prompt: str = "",
        dilation: float = 0.01,
        base_steps: int = 35,
        sample_count: int = 1,
        seed: int = -1,
        output_mime_type: str = "image/png",
    ) -> Dict[str, Any]:
        """
        插入对象 - 在蒙版区域生成新对象
        
        Args:
            image_base64: 基础图像 Base64（不含前缀）
            mask_base64: 蒙版图像 Base64（不含前缀），白色为插入区域
            prompt: 描述要插入的对象
            negative_prompt: 负面提示词，描述不想生成的内容
            dilation: 蒙版膨胀比例 (0-0.1)
            base_steps: 采样步数 (建议 35-75)
            sample_count: 生成图片数量 (1-4)
            seed: 随机种子 (-1 表示随机)
            output_mime_type: 输出格式 (image/png 或 image/jpeg)
            
        Returns:
            API 响应
        """
        # 构建参数 - imagen-3.0-capability-001 需要全大写常量
        # sampleCount 限制在 1-4
        parameters = {
            "sampleCount": max(1, min(4, sample_count)),
            "editMode": "EDIT_MODE_INPAINT_INSERTION",
        }
        
        # 添加负面提示词
        if negative_prompt:
            parameters["negativePrompt"] = negative_prompt
        
        # seed 只能在 addWatermark=false 时使用
        if seed is not None and int(seed) >= 0:
            parameters["seed"] = int(seed)
            parameters["addWatermark"] = False
        
        # 规范化 dilation 到 0-1 范围
        norm_dilation = _normalize_dilation(dilation)
        
        # 使用 referenceImages 结构（imagen-3.0-capability-001 专用格式）
        body = {
            "instances": [{
                "prompt": prompt,
                "referenceImages": [
                    {
                        "referenceId": 1,
                        "referenceType": "REFERENCE_TYPE_RAW",
                        "referenceImage": {
                            "bytesBase64Encoded": image_base64
                        }
                    },
                    {
                        "referenceId": 2,
                        "referenceType": "REFERENCE_TYPE_MASK",
                        "referenceImage": {
                            "bytesBase64Encoded": mask_base64
                        },
                        "maskImageConfig": {
                            "maskMode": "MASK_MODE_USER_PROVIDED",
                            "dilation": norm_dilation
                        }
                    }
                ]
            }],
            "parameters": parameters
        }
        
        return self._request(body)
    
    def remove_object(
        self,
        image_base64: str,
        mask_base64: str,
        prompt: str = "",
        negative_prompt: str = "",
        dilation: float = 0.01,
        base_steps: int = 35,
        sample_count: int = 1,
        seed: int = -1,
        output_mime_type: str = "image/png",
    ) -> Dict[str, Any]:
        """
        移除对象 - 移除蒙版区域内的对象并智能修复
        
        Args:
            image_base64: 基础图像 Base64（不含前缀）
            mask_base64: 蒙版图像 Base64（不含前缀），白色为移除区域
            prompt: 可选，描述修复后的内容
            negative_prompt: 负面提示词
            dilation: 蒙版膨胀比例 (0-0.1)
            base_steps: 采样步数
            sample_count: 生成图片数量 (1-4)
            seed: 随机种子 (-1 表示随机)
            output_mime_type: 输出格式
            
        Returns:
            API 响应
        """
        # 构建参数 - imagen-3.0-capability-001 需要全大写常量
        # sampleCount 限制在 1-4
        parameters = {
            "sampleCount": max(1, min(4, sample_count)),
            "editMode": "EDIT_MODE_INPAINT_REMOVAL",
        }
        
        if negative_prompt:
            parameters["negativePrompt"] = negative_prompt
        
        # seed 只能在 addWatermark=false 时使用
        if seed is not None and int(seed) >= 0:
            parameters["seed"] = int(seed)
            parameters["addWatermark"] = False
        
        # 规范化 dilation 到 0-1 范围
        norm_dilation = _normalize_dilation(dilation)
        
        # 使用 referenceImages 结构（imagen-3.0-capability-001 专用格式）
        body = {
            "instances": [{
                "prompt": prompt if prompt else "Remove the object and fill with background",
                "referenceImages": [
                    {
                        "referenceId": 1,
                        "referenceType": "REFERENCE_TYPE_RAW",
                        "referenceImage": {
                            "bytesBase64Encoded": image_base64
                        }
                    },
                    {
                        "referenceId": 2,
                        "referenceType": "REFERENCE_TYPE_MASK",
                        "referenceImage": {
                            "bytesBase64Encoded": mask_base64
                        },
                        "maskImageConfig": {
                            "maskMode": "MASK_MODE_USER_PROVIDED",
                            "dilation": norm_dilation
                        }
                    }
                ]
            }],
            "parameters": parameters
        }
        
        return self._request(body)
    
    def outpaint(
        self,
        image_base64: str,
        mask_base64: str,
        prompt: str = "",
        negative_prompt: str = "",
        base_steps: int = 35,
        sample_count: int = 1,
        seed: int = -1,
        output_mime_type: str = "image/png",
    ) -> Dict[str, Any]:
        """
        扩绘扩图 - 扩展图片边界到更大画布
        
        Args:
            image_base64: 基础图像 Base64（已放置在目标画布上）
            mask_base64: 蒙版图像 Base64，白色为扩展区域，黑色为原图位置
            prompt: 可选，描述扩展区域内容
            negative_prompt: 负面提示词
            base_steps: 采样步数
            sample_count: 生成图片数量 (1-4)
            seed: 随机种子 (-1 表示随机)
            output_mime_type: 输出格式
            
        Returns:
            API 响应
        """
        # 构建参数 - imagen-3.0-capability-001 需要全大写常量
        # sampleCount 限制在 1-4
        parameters = {
            "sampleCount": max(1, min(4, sample_count)),
            "editMode": "EDIT_MODE_OUTPAINT",
        }
        
        if negative_prompt:
            parameters["negativePrompt"] = negative_prompt
        
        # seed 只能在 addWatermark=false 时使用
        if seed is not None and int(seed) >= 0:
            parameters["seed"] = int(seed)
            parameters["addWatermark"] = False
        
        # 使用 referenceImages 结构（imagen-3.0-capability-001 专用格式）
        body = {
            "instances": [{
                "prompt": prompt if prompt else "Extend the image naturally",
                "referenceImages": [
                    {
                        "referenceId": 1,
                        "referenceType": "REFERENCE_TYPE_RAW",
                        "referenceImage": {
                            "bytesBase64Encoded": image_base64
                        }
                    },
                    {
                        "referenceId": 2,
                        "referenceType": "REFERENCE_TYPE_MASK",
                        "referenceImage": {
                            "bytesBase64Encoded": mask_base64
                        },
                        "maskImageConfig": {
                            "maskMode": "MASK_MODE_USER_PROVIDED"
                        }
                    }
                ]
            }],
            "parameters": parameters
        }
        
        return self._request(body)
    
    def replace_background(
        self,
        image_base64: str,
        prompt: str,
        negative_prompt: str = "",
        subject_prompt: str = "",
        base_steps: int = 35,
        sample_count: int = 1,
        seed: int = -1,
        output_mime_type: str = "image/png",
    ) -> Dict[str, Any]:
        """
        替换背景 - 自动识别主体并替换背景
        
        Args:
            image_base64: 基础图像 Base64（不含前缀）
            prompt: 描述新背景
            negative_prompt: 负面提示词
            subject_prompt: 可选，描述要保留的主体
            base_steps: 采样步数
            sample_count: 生成图片数量 (1-4)
            seed: 随机种子 (-1 表示随机)
            output_mime_type: 输出格式
            
        Returns:
            API 响应
        """
        # 构建参数 - imagen-3.0-capability-001 需要全大写常量
        # sampleCount 限制在 1-4
        parameters = {
            "sampleCount": max(1, min(4, sample_count)),
            "editMode": "EDIT_MODE_BGSWAP",
        }
        
        if negative_prompt:
            parameters["negativePrompt"] = negative_prompt
        
        # seed 只能在 addWatermark=false 时使用
        if seed is not None and int(seed) >= 0:
            parameters["seed"] = int(seed)
            parameters["addWatermark"] = False
        
        # 使用 referenceImages 结构
        # 背景替换也需要 MASK reference，但使用 MASK_MODE_BACKGROUND 让服务端自动识别
        body = {
            "instances": [{
                "prompt": prompt,
                "referenceImages": [
                    {
                        "referenceId": 1,
                        "referenceType": "REFERENCE_TYPE_RAW",
                        "referenceImage": {
                            "bytesBase64Encoded": image_base64
                        }
                    },
                    {
                        "referenceId": 2,
                        "referenceType": "REFERENCE_TYPE_MASK",
                        # 不提供 referenceImage，使用自动背景检测
                        "maskImageConfig": {
                            "maskMode": "MASK_MODE_BACKGROUND"
                        }
                    }
                ]
            }],
            "parameters": parameters
        }
        
        return self._request(body)


def parse_imagen_response(response: Dict[str, Any]) -> List[bytes]:
    """
    解析 Imagen API 响应，提取图像数据
    
    Args:
        response: API 响应
        
    Returns:
        图像字节数据列表
    """
    predictions = response.get("predictions", [])
    images = []
    
    for pred in predictions:
        if "bytesBase64Encoded" in pred:
            img_data = base64.b64decode(pred["bytesBase64Encoded"])
            images.append(img_data)
    
    return images
