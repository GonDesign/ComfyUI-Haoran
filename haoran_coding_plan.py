"""
Haoran阿里云CodingPlan —— 调用阿里云 Coding Plan (百炼) OpenAI 兼容 Chat API
"""

import json
import time

import httpx

_tag = "[Haoran阿里云CodingPlan]"

_BASE_URL = "https://coding.dashscope.aliyuncs.com/v1"

_MODELS = [
    "qwen3.5-plus",
    "kimi-k2.5",
    "glm-5",
    "MiniMax-M2.5",
    "qwen3-max-2026-01-23",
    "qwen3-coder-next",
    "qwen3-coder-plus",
    "glm-4.7",
]


def _build_messages(system_prompt: str, history: str, prompt: str) -> list:
    messages = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    if history and history.strip():
        try:
            hist = json.loads(history.strip())
            if isinstance(hist, list):
                for item in hist:
                    if isinstance(item, dict) and "role" in item and "content" in item:
                        messages.append(item)
        except json.JSONDecodeError:
            print(f"{_tag} Warning: 历史对话 JSON 解析失败，已忽略")
    messages.append({"role": "user", "content": prompt})
    return messages


def _request_chat(
    api_key: str,
    payload: dict,
    stream: bool,
    timeout_s: int = 120,
    max_retries: int = 2,
) -> dict:
    """发送 chat completions 请求，支持流式和非流式，带重试。"""
    url = f"{_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    if stream:
        return _stream_request(url, headers, payload, timeout_s)

    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_s)) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code >= 400:
                    error_body = resp.text
                    print(f"{_tag} API 错误 (HTTP {resp.status_code}): {error_body[:500]}")
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                        _sleep_backoff(attempt)
                        continue
                    raise RuntimeError(f"{_tag} API 请求失败 (HTTP {resp.status_code}): {error_body[:300]}")
                return resp.json()
        except httpx.HTTPError as exc:
            last_exc = exc
            print(f"{_tag} 网络错误 (第 {attempt + 1}/{max_retries + 1} 次): {exc}")
            if attempt < max_retries:
                _sleep_backoff(attempt)
                continue
            raise RuntimeError(f"{_tag} 网络请求失败: {exc}") from exc

    raise RuntimeError(f"{_tag} 重试耗尽: {last_exc}")


def _stream_request(url: str, headers: dict, payload: dict, timeout_s: int) -> dict:
    """流式读取 SSE，拼接完整回复。"""
    text_parts = []
    usage = None
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_s)) as client:
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    error_body = resp.text
                    raise RuntimeError(f"{_tag} API 错误 (HTTP {resp.status_code}): {error_body[:300]}")
                for line in resp.iter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        data = line[5:].strip()
                    else:
                        data = line.strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content")
                        if content:
                            text_parts.append(content)
                    if chunk.get("usage"):
                        usage = chunk["usage"]
    except httpx.HTTPError as exc:
        raise RuntimeError(f"{_tag} 流式请求失败: {exc}") from exc

    return {
        "choices": [{"message": {"content": "".join(text_parts)}}],
        "usage": usage,
    }


def _sleep_backoff(attempt: int) -> None:
    delay = min(8, 0.5 * (2 ** attempt))
    time.sleep(delay)


class HaoranCodingPlan:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "阿里云 Coding Plan 专属 API Key（格式 sk-sp-xxxxx）",
                }),
                "模型": (_MODELS, {
                    "default": _MODELS[0],
                    "tooltip": "选择要使用的模型（推荐: qwen3.5-plus / kimi-k2.5）",
                }),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "用户输入的提示词",
                }),
            },
            "optional": {
                "系统提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "系统角色设定提示词，用于定义模型行为",
                }),
                "历史对话": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "JSON 格式历史对话，如 [{\"role\":\"user\",\"content\":\"你好\"},{\"role\":\"assistant\",\"content\":\"你好！\"}]",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "生成随机性，越高越随机（0=确定性输出）",
                }),
                "max_tokens": ("INT", {
                    "default": 4096,
                    "min": 1,
                    "max": 200000,
                    "tooltip": "最大生成 token 数",
                }),
                "top_p": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "核采样概率，与 temperature 配合控制输出多样性",
                }),
                "流式输出": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "是否使用流式传输（推荐开启，减少超时风险）",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("回复文本", "用量信息")
    FUNCTION = "chat"
    CATEGORY = "昊然"

    def chat(
        self,
        api_key: str,
        模型: str,
        提示词: str,
        系统提示词: str = "",
        历史对话: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        流式输出: bool = True,
    ):
        if not api_key or not api_key.strip():
            print(f"{_tag} 错误: API Key 为空，请填入阿里云 Coding Plan 专属 API Key")
            return ("", "{}")

        if not 提示词 or not 提示词.strip():
            print(f"{_tag} 错误: 提示词为空")
            return ("", "{}")

        api_key = api_key.strip()
        messages = _build_messages(系统提示词, 历史对话, 提示词)

        payload = {
            "model": 模型,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "stream": bool(流式输出),
        }

        print(f"{_tag} 请求模型: {模型}, 消息数: {len(messages)}, stream={流式输出}")

        try:
            response = _request_chat(api_key, payload, stream=bool(流式输出))
        except RuntimeError as exc:
            print(f"{_tag} 请求失败: {exc}")
            return (str(exc), "{}")

        choice = (response.get("choices") or [{}])[0]
        text = choice.get("message", {}).get("content") or ""
        usage = response.get("usage") or {}
        usage_json = json.dumps(usage, ensure_ascii=False)

        print(f"{_tag} 回复长度: {len(text)} 字符, 用量: {usage_json}")
        return (text, usage_json)
