"""
火山引擎 API 客户端
实现签名 V4 鉴权机制

参考文档:
- 公共参数: https://www.volcengine.com/docs/6369/67268
- 签名方法: https://www.volcengine.com/docs/6369/67269
"""

import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, Optional, Any, List
from urllib.parse import quote, urlencode
import requests


class VolcEngineClient:
    """
    火山引擎 API 客户端
    
    实现火山引擎签名 V4 鉴权
    """
    
    # API 配置
    HOST = "visual.volcengineapi.com"
    BASE_URL = "https://visual.volcengineapi.com"
    REGION = "cn-north-1"
    SERVICE = "cv"
    VERSION = "2022-08-31"
    
    # 算法
    ALGORITHM = "HMAC-SHA256"
    
    def __init__(
        self, 
        access_key_id: str, 
        secret_access_key: str,
        timeout: int = 60
    ):
        """
        初始化客户端
        
        Args:
            access_key_id: 火山引擎 Access Key ID
            secret_access_key: 火山引擎 Secret Access Key
            timeout: 请求超时时间（秒）
        """
        self.access_key_id = access_key_id
        self.secret_access_key = secret_access_key
        self.timeout = timeout
        
        # 验证凭证
        if not access_key_id or not secret_access_key:
            raise ValueError("Access Key ID 和 Secret Access Key 不能为空")
    
    def _get_current_time(self) -> datetime:
        """获取当前 UTC 时间"""
        return datetime.now(timezone.utc)
    
    def _get_date_stamp(self, dt: datetime) -> str:
        """获取日期戳 (YYYYMMDD)"""
        return dt.strftime("%Y%m%d")
    
    def _get_amz_date(self, dt: datetime) -> str:
        """获取 AMZ 日期格式 (YYYYMMDDTHHMMSSZ)"""
        return dt.strftime("%Y%m%dT%H%M%SZ")
    
    def _sha256_hash(self, data: str) -> str:
        """计算 SHA256 哈希"""
        return hashlib.sha256(data.encode("utf-8")).hexdigest()
    
    def _hmac_sha256(self, key: bytes, msg: str) -> bytes:
        """计算 HMAC-SHA256"""
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()
    
    def _get_signing_key(self, date_stamp: str) -> bytes:
        """
        计算签名密钥
        
        kSecret = SecretAccessKey
        kDate = HMAC(kSecret, Date)
        kRegion = HMAC(kDate, Region)
        kService = HMAC(kRegion, Service)
        kSigning = HMAC(kService, "request")
        """
        k_date = self._hmac_sha256(
            self.secret_access_key.encode("utf-8"), 
            date_stamp
        )
        k_region = self._hmac_sha256(k_date, self.REGION)
        k_service = self._hmac_sha256(k_region, self.SERVICE)
        k_signing = self._hmac_sha256(k_service, "request")
        return k_signing
    
    def _uri_encode(self, s: str, safe: str = "") -> str:
        """URI 编码"""
        return quote(str(s), safe=safe)
    
    def _create_canonical_request(
        self,
        method: str,
        uri: str,
        query_params: Dict[str, str],
        headers: Dict[str, str],
        signed_headers: str,
        payload_hash: str
    ) -> str:
        """
        创建规范请求
        
        CanonicalRequest =
            HTTPRequestMethod + '\n' +
            CanonicalURI + '\n' +
            CanonicalQueryString + '\n' +
            CanonicalHeaders + '\n' +
            SignedHeaders + '\n' +
            HexEncode(Hash(RequestPayload))
        """
        # 规范 URI
        canonical_uri = uri if uri else "/"
        
        # 规范查询字符串（按参数名排序）
        sorted_params = sorted(query_params.items())
        canonical_querystring = "&".join([
            f"{self._uri_encode(k)}={self._uri_encode(v)}" 
            for k, v in sorted_params
        ])
        
        # 规范头部（按头部名称排序，全小写）
        canonical_headers = ""
        for header in sorted(headers.keys()):
            canonical_headers += f"{header.lower()}:{headers[header].strip()}\n"
        
        # 构建规范请求
        canonical_request = "\n".join([
            method,
            canonical_uri,
            canonical_querystring,
            canonical_headers,
            signed_headers,
            payload_hash
        ])
        
        return canonical_request
    
    def _create_string_to_sign(
        self,
        amz_date: str,
        date_stamp: str,
        canonical_request: str
    ) -> str:
        """
        创建待签名字符串
        
        StringToSign =
            Algorithm + '\n' +
            RequestDateTime + '\n' +
            CredentialScope + '\n' +
            HexEncode(Hash(CanonicalRequest))
        """
        credential_scope = f"{date_stamp}/{self.REGION}/{self.SERVICE}/request"
        
        string_to_sign = "\n".join([
            self.ALGORITHM,
            amz_date,
            credential_scope,
            self._sha256_hash(canonical_request)
        ])
        
        return string_to_sign
    
    def _create_authorization_header(
        self,
        amz_date: str,
        date_stamp: str,
        signed_headers: str,
        signature: str
    ) -> str:
        """
        创建 Authorization 头部
        
        Authorization = Algorithm + ' ' +
            'Credential=' + AccessKeyId + '/' + CredentialScope + ', ' +
            'SignedHeaders=' + SignedHeaders + ', ' +
            'Signature=' + Signature
        """
        credential_scope = f"{date_stamp}/{self.REGION}/{self.SERVICE}/request"
        
        authorization = (
            f"{self.ALGORITHM} "
            f"Credential={self.access_key_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, "
            f"Signature={signature}"
        )
        
        return authorization
    
    def _sign_request(
        self,
        method: str,
        action: str,
        body: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        签名请求
        
        Args:
            method: HTTP 方法
            action: API Action
            body: 请求体
            
        Returns:
            签名后的请求头
        """
        # 获取当前时间
        now = self._get_current_time()
        amz_date = self._get_amz_date(now)
        date_stamp = self._get_date_stamp(now)
        
        # 请求体 JSON
        body_json = json.dumps(body, separators=(",", ":"))
        payload_hash = self._sha256_hash(body_json)
        
        # 查询参数
        query_params = {
            "Action": action,
            "Version": self.VERSION
        }
        
        # 请求头（需要签名的头部）
        headers = {
            "Content-Type": "application/json",
            "Host": self.HOST,
            "X-Date": amz_date,
            "X-Content-Sha256": payload_hash
        }
        
        # 签名头部列表（按字母排序，全小写）
        signed_headers = ";".join(sorted([h.lower() for h in headers.keys()]))
        
        # 创建规范请求
        canonical_request = self._create_canonical_request(
            method=method,
            uri="/",
            query_params=query_params,
            headers=headers,
            signed_headers=signed_headers,
            payload_hash=payload_hash
        )
        
        # 创建待签名字符串
        string_to_sign = self._create_string_to_sign(
            amz_date=amz_date,
            date_stamp=date_stamp,
            canonical_request=canonical_request
        )
        
        # 计算签名
        signing_key = self._get_signing_key(date_stamp)
        signature = hmac.new(
            signing_key, 
            string_to_sign.encode("utf-8"), 
            hashlib.sha256
        ).hexdigest()
        
        # 创建 Authorization 头部
        authorization = self._create_authorization_header(
            amz_date=amz_date,
            date_stamp=date_stamp,
            signed_headers=signed_headers,
            signature=signature
        )
        
        # 返回完整请求头
        return {
            "Content-Type": "application/json",
            "Host": self.HOST,
            "X-Date": amz_date,
            "X-Content-Sha256": payload_hash,
            "Authorization": authorization
        }
    
    def request(
        self,
        action: str,
        body: Dict[str, Any],
        retry_count: int = 3
    ) -> Dict[str, Any]:
        """
        发送 API 请求
        
        Args:
            action: API Action (如 "Img2ImgInpainting")
            body: 请求体
            retry_count: 重试次数
            
        Returns:
            API 响应
        """
        # 构建 URL
        query_params = {
            "Action": action,
            "Version": self.VERSION
        }
        url = f"{self.BASE_URL}?{urlencode(query_params)}"
        
        # 签名请求
        headers = self._sign_request("POST", action, body)
        
        # 请求体 JSON
        body_json = json.dumps(body, separators=(",", ":"))
        
        # 发送请求
        last_error = None
        for attempt in range(retry_count):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    data=body_json,
                    timeout=self.timeout
                )
                
                # 解析响应
                result = response.json()
                
                # 检查错误
                if response.status_code != 200:
                    error_msg = result.get("message", "未知错误")
                    error_code = result.get("code", response.status_code)
                    raise Exception(f"API 错误 ({error_code}): {error_msg}")
                
                # 检查业务错误码
                code = result.get("code", 0)
                if code != 10000:
                    error_msg = result.get("message", "未知错误")
                    raise Exception(f"业务错误 ({code}): {error_msg}")
                
                return result
                
            except requests.exceptions.Timeout:
                last_error = Exception(f"请求超时（{self.timeout}秒）")
                if attempt < retry_count - 1:
                    time.sleep(1)
                    continue
                    
            except requests.exceptions.RequestException as e:
                last_error = Exception(f"网络错误: {str(e)}")
                if attempt < retry_count - 1:
                    time.sleep(1)
                    continue
                    
            except Exception as e:
                last_error = e
                # 业务错误不重试
                if "业务错误" in str(e) or "API 错误" in str(e):
                    raise
                if attempt < retry_count - 1:
                    time.sleep(1)
                    continue
        
        raise last_error
    
    # ============= 业务方法 =============
    
    def inpainting_erase(
        self,
        image_base64: str,
        mask_base64: str,
        steps: int = 30,
        strength: float = 0.8,
        seed: int = 0,
        dilate_size: int = 15,
        quality: str = "M",
        return_url: bool = True,
        logo_info: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        涂抹消除 API
        
        Args:
            image_base64: 输入图片 Base64（不含前缀）
            mask_base64: 掩码 Base64（不含前缀），白色为消除区域
            steps: 采样步数，默认 30
            strength: 强度，默认 0.8
            seed: 随机种子，-1 为随机
            dilate_size: mask 膨胀半径，默认 15
            quality: 质量等级 H/M/L，默认 M
            return_url: 是否返回图片链接
            logo_info: 水印信息
            
        Returns:
            API 响应
        """
        body = {
            "req_key": "i2i_inpainting",
            "binary_data_base64": [image_base64, mask_base64],
            "steps": steps,
            "strength": strength,
            "seed": seed,
            "dilate_size": dilate_size,
            "quality": quality,
            "return_url": return_url
        }
        
        if logo_info:
            body["logo_info"] = logo_info
        
        return self.request("Img2ImgInpainting", body)
    
    def inpainting_edit(
        self,
        image_base64: str,
        mask_base64: str,
        custom_prompt: str = "",
        steps: int = 25,
        scale: float = 5.0,
        seed: int = -1,
        return_url: bool = True,
        logo_info: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        涂抹编辑 API
        
        Args:
            image_base64: 输入图片 Base64（不含前缀）
            mask_base64: 掩码 Base64（不含前缀），白色为编辑区域
            custom_prompt: 提示词
            steps: 采样步数，默认 25
            scale: 文本影响度，默认 5.0
            seed: 随机种子，-1 为随机
            return_url: 是否返回图片链接
            logo_info: 水印信息
            
        Returns:
            API 响应
        """
        body = {
            "req_key": "i2i_inpainting_edit",
            "binary_data_base64": [image_base64, mask_base64],
            "steps": steps,
            "scale": scale,
            "seed": seed,
            "return_url": return_url
        }
        
        if custom_prompt:
            body["custom_prompt"] = custom_prompt
        
        if logo_info:
            body["logo_info"] = logo_info
        
        return self.request("Img2ImgInpaintingEdit", body)
    
    def outpainting(
        self,
        image_base64: str,
        mask_base64: Optional[str] = None,
        custom_prompt: str = "",
        top: float = 0.1,
        bottom: float = 0.1,
        left: float = 0.1,
        right: float = 0.1,
        steps: int = 30,
        strength: float = 0.8,
        scale: float = 7.0,
        seed: int = -1,
        max_width: int = 1920,
        max_height: int = 1920,
        return_url: bool = True,
        logo_info: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        智能扩图 API
        
        Args:
            image_base64: 输入图片 Base64（不含前缀）
            mask_base64: 掩码 Base64（画布模式使用），白色为扩展区域
            custom_prompt: 提示词
            top: 上扩比例，0-1
            bottom: 下扩比例，0-1
            left: 左扩比例，0-1
            right: 右扩比例，0-1
            steps: 采样步数，默认 30
            strength: 强度，默认 0.8
            scale: 文本影响度，默认 7.0
            seed: 随机种子，-1 为随机
            max_width: 最大输出宽度
            max_height: 最大输出高度
            return_url: 是否返回图片链接
            logo_info: 水印信息
            
        Returns:
            API 响应
        """
        # 构建请求体
        if mask_base64:
            # 画布模式：传入扩展后的图和 mask
            body = {
                "req_key": "i2i_outpainting",
                "binary_data_base64": [image_base64, mask_base64],
            }
        else:
            # 比例模式：使用 top/bottom/left/right
            body = {
                "req_key": "i2i_outpainting",
                "binary_data_base64": [image_base64],
                "top": top,
                "bottom": bottom,
                "left": left,
                "right": right,
            }
        
        # 通用参数
        body.update({
            "steps": steps,
            "strength": strength,
            "scale": scale,
            "seed": seed,
            "max_width": max_width,
            "max_height": max_height,
            "return_url": return_url
        })
        
        if custom_prompt:
            body["custom_prompt"] = custom_prompt
        
        if logo_info:
            body["logo_info"] = logo_info
        
        return self.request("CVProcess", body)


def get_volc_client_from_env(timeout: int = 60) -> Optional[VolcEngineClient]:
    """
    从环境变量获取火山引擎客户端
    
    环境变量:
        VOLC_ACCESSKEY: Access Key ID
        VOLC_SECRETKEY: Secret Access Key
        
    Returns:
        VolcEngineClient 实例，如果环境变量未设置则返回 None
    """
    access_key = os.environ.get("VOLC_ACCESSKEY")
    secret_key = os.environ.get("VOLC_SECRETKEY")
    
    if access_key and secret_key:
        return VolcEngineClient(access_key, secret_key, timeout)
    
    return None
