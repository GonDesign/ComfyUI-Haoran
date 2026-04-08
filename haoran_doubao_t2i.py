"""节点：Haoran豆包文生图 — 调用火山引擎方舟 Seedream 4.0-4.5 文生图 API。"""
from __future__ import annotations

import base64
import os
from io import BytesIO
import numpy as np
import torch
from PIL import Image

# 可选：用 utils 做归一化等，本节点主要做 API 调用与解码
from . import utils

# 默认 Base URL（火山方舟）
DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com"
DEFAULT_MODEL = "doubao-seedream-4-5-251128"
ENV_API_KEY = "VOLC_ARK_API_KEY"

# 方舟 API 要求：图像总像素至少 3686400（约 1920×1920），否则报错
# 仅保留满足条件的尺寸
SIZE_CHOICES = [
    "1920x1920",
    "2560x1440",
    "1440x2560",
    "2048x2048",
    "2160x1440",
    "1440x2160",
    "2400x1440",
    "1440x2400",
]


def _get_api_key(api_key: str) -> str:
    """优先使用传入的 api_key，否则从环境变量读取。"""
    s = (api_key or "").strip()
    if s:
        return s
    return (os.environ.get(ENV_API_KEY) or "").strip()


def _call_doubao_t2i(
    prompt: str,
    api_key: str,
    model: str,
    size: str,
    n: int,
    base_url: str,
) -> tuple[list[Image.Image], str]:
    """
    调用方舟 images/generations 接口（OpenAI 兼容），返回 PIL 列表与状态信息。
    """
    try:
        import requests
    except ImportError:
        return [], "请安装 requests: pip install requests"

    key = _get_api_key(api_key)
    if not key:
        print("[Haoran豆包文生图] 未配置 API Key：请在节点填写或设置环境变量 VOLC_ARK_API_KEY")
        return [], "未配置 API Key：请在节点填写或设置环境变量 VOLC_ARK_API_KEY"

    url = base_url.rstrip("/") + "/api/v3/images/generations"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model or DEFAULT_MODEL,
        "prompt": (prompt or "").strip() or "a beautiful landscape",
        "n": max(1, min(4, int(n))),
        "size": size if size in SIZE_CHOICES else SIZE_CHOICES[0],
        "response_format": "b64_json",
    }

    raw_text = ""
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=120)
        raw_text = getattr(resp, "text", "") or ""
        try:
            data = resp.json()
        except Exception:
            data = {}
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        err_msg = f"请求失败: {e}"
        if hasattr(e, "response") and e.response is not None and e.response.text:
            try:
                err_body = e.response.json()
                err_msg = err_body.get("error", {}).get("message", err_msg) or err_msg
            except Exception:
                err_msg = err_msg + " | " + (e.response.text[:200] if len(e.response.text) > 200 else e.response.text)
        print("[Haoran豆包文生图] " + err_msg)
        return [], err_msg
    except Exception as e:
        print("[Haoran豆包文生图] 解析响应失败:", e)
        return [], f"解析响应失败: {e}"

    # OpenAI 兼容格式: { "data": [ { "b64_json": "..." } ] }；部分实现可能用 "result" 等
    items = data.get("data") or data.get("result") or []
    images: list[Image.Image] = []
    for item in items:
        b64 = item.get("b64_json")
        if not b64:
            continue
        try:
            raw = base64.b64decode(b64)
            img = Image.open(BytesIO(raw)).convert("RGB")
            images.append(img)
        except Exception as e:
            return images, f"解码某张图失败: {e}"

    if not images:
        err = (data.get("error") or {})
        if isinstance(err, dict):
            msg = err.get("message") or err.get("code") or "未返回图片数据"
        else:
            msg = str(err) if err else "未返回图片数据"
        msg = msg or "未返回图片数据"
        print("[Haoran豆包文生图] API 未返回图片:", msg)
        if not msg or msg == "未返回图片数据":
            print("[Haoran豆包文生图] 响应摘要:", raw_text[:500] if raw_text else "(空)")
        return [], msg
    return images, "成功"


class HaoranDoubaoT2I:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "一只可爱的猫咪，赛博朋克风格", "multiline": True}),
                "尺寸": (SIZE_CHOICES, {"default": "1920x1920"}),
                "生成数量_n": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
            },
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "模型": ("STRING", {"default": DEFAULT_MODEL}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("图像", "状态信息")
    FUNCTION = "generate"
    CATEGORY = "昊然"

    def generate(
        self,
        prompt: str,
        尺寸: str,
        生成数量_n: int,
        api_key: str = "",
        模型: str = "",
        base_url: str = "",
    ):
        model = (模型 or "").strip() or DEFAULT_MODEL
        base = (base_url or "").strip() or DEFAULT_BASE_URL
        images, msg = _call_doubao_t2i(
            prompt=prompt,
            api_key=api_key,
            model=model,
            size=尺寸,
            n=生成数量_n,
            base_url=base,
        )
        if not images:
            # 返回一张 1x1 黑图占位并附带错误信息，避免下游报错；同时打印到控制台便于排查
            print("[Haoran豆包文生图] 未生成图片，原因:", msg)
            placeholder = np.zeros((1, 1, 3), dtype=np.float32)
            out = torch.from_numpy(placeholder).float().unsqueeze(0)
            return (out, msg)

        # 多张图 -> (n, H, W, 3) 0..1
        arrs = [utils.pil_to_numpy_float(im) for im in images]
        stacked = np.stack(arrs, axis=0)
        out = torch.from_numpy(stacked).float()
        return (out, msg)
