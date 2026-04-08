"""
Haoran百炼对话 —— 阿里云百炼 (Model Studio) OpenAI 兼容 Chat API 节点

支持联网搜索、混合思考、结构化 JSON 输出，
面向「自动搜选题 → 选题筛选 → 文案扩写」内容生产链路。

V1 仅做 Chat Completions 非流式；Responses 模式预留。

API 文档：https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions
联网搜索：https://help.aliyun.com/zh/model-studio/web-search
"""

import json
import time

import httpx

_tag = "[Haoran百炼对话]"

_REGION_ENDPOINTS = {
    "beijing": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "singapore": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
}

_PRESET_MODELS = [
    "qwen3.5-plus",
    "qwen3.5-flash",
    "qwen3-max-2026-01-23",
]

_MODES = ["chat", "responses"]

_SEARCH_STRATEGIES = ["turbo", "max", "agent", "agent_max"]

_RESPONSE_FORMATS = ["text", "json_object", "json_schema"]

_SEARCH_SUPPORTED_MODELS = {
    "qwen3.5-plus", "qwen3.5-flash", "qwen3-max-2026-01-23",
    "qwen-plus", "qwen-turbo", "qwen-max",
}


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------

def _build_messages(system_prompt: str, history: str, user_prompt: str) -> list:
    msgs = []
    if system_prompt and system_prompt.strip():
        msgs.append({"role": "system", "content": system_prompt.strip()})
    if history and history.strip():
        try:
            hist = json.loads(history.strip())
            if isinstance(hist, list):
                for item in hist:
                    if isinstance(item, dict) and "role" in item and "content" in item:
                        msgs.append(item)
        except json.JSONDecodeError:
            print(f"{_tag} Warning: 历史对话 JSON 解析失败，已忽略")
    msgs.append({"role": "user", "content": user_prompt.strip()})
    return msgs


def _build_payload(
    *,
    model: str,
    messages: list,
    temperature: float,
    top_p: float,
    max_tokens: int,
    enable_search: bool,
    search_strategy: str,
    forced_search: bool,
    freshness: int,
    site_list_str: str,
    prompt_intervene: str,
    enable_thinking: bool,
    thinking_budget: int,
    response_format: str,
    json_schema_str: str,
    seed: int,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }

    # ---- 百炼扩展：联网搜索 ----
    if enable_search:
        payload["enable_search"] = True
        search_opts: dict = {"search_strategy": search_strategy}
        if forced_search:
            search_opts["forced_search"] = True
        if freshness > 0:
            search_opts["freshness"] = freshness
        sites = [s.strip() for s in site_list_str.split(",") if s.strip()] if site_list_str else []
        if sites:
            search_opts["assigned_site_list"] = sites
        if prompt_intervene and prompt_intervene.strip():
            search_opts["prompt_intervene"] = prompt_intervene.strip()
        payload["search_options"] = search_opts

    # ---- 百炼扩展：混合思考 ----
    if enable_thinking:
        payload["enable_thinking"] = True
        if thinking_budget > 0:
            payload["thinking_budget"] = thinking_budget

    # ---- 结构化输出 ----
    if response_format == "json_object":
        payload["response_format"] = {"type": "json_object"}
    elif response_format == "json_schema":
        if not json_schema_str or not json_schema_str.strip():
            print(f"{_tag} Warning: 输出格式为 json_schema 但未提供 Schema，回退为 json_object")
            payload["response_format"] = {"type": "json_object"}
        else:
            schema_obj = json.loads(json_schema_str.strip())
            if "name" in schema_obj and "schema" in schema_obj:
                rf_schema = schema_obj
            else:
                rf_schema = {"name": "output_schema", "schema": schema_obj}
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": rf_schema,
            }

    # ---- 随机种子 ----
    if seed > 0:
        payload["seed"] = seed

    return payload


def _request(
    base_url: str,
    api_key: str,
    payload: dict,
    timeout_s: int = 120,
    max_retries: int = 2,
) -> dict:
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_s)) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code >= 400:
                    body = resp.text
                    print(f"{_tag} API 错误 (HTTP {resp.status_code}): {body[:500]}")
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                        _backoff(attempt)
                        continue
                    raise RuntimeError(
                        f"API 请求失败 (HTTP {resp.status_code}): {body[:300]}"
                    )
                return resp.json()
        except httpx.HTTPError as exc:
            last_exc = exc
            print(f"{_tag} 网络错误 (第 {attempt + 1}/{max_retries + 1} 次): {exc}")
            if attempt < max_retries:
                _backoff(attempt)
                continue
            raise RuntimeError(f"网络请求失败: {exc}") from exc

    raise RuntimeError(f"重试耗尽: {last_exc}")


def _backoff(attempt: int) -> None:
    time.sleep(min(8, 0.5 * (2 ** attempt)))


# ------------------------------------------------------------------
# Node
# ------------------------------------------------------------------

class HaoranBailianChat:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "阿里云百炼 API Key（在百炼控制台 → API-KEY 管理页面获取）",
                }),
                "接口模式": (_MODES, {
                    "default": "chat",
                    "tooltip": "chat=Chat Completions（V1 主接口），responses=Responses API（预留，暂未实现）",
                }),
                "地域": (["beijing", "singapore"], {
                    "default": "beijing",
                    "tooltip": "API 地域：beijing=国内站，singapore=国际站（国际站搜索支持模型范围更窄）",
                }),
                "模型": (_PRESET_MODELS, {
                    "default": _PRESET_MODELS[0],
                    "tooltip": "预置模型选择（推荐 qwen3.5-plus 综合最佳）",
                }),
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "用户输入的提示词（必填）",
                }),
            },
            "optional": {
                "自定义模型": ("STRING", {
                    "default": "",
                    "tooltip": "填写自定义模型名称，覆盖上方下拉选择（留空则使用下拉值）",
                }),
                "系统提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "系统角色设定提示词，用于定义模型行为",
                }),
                "历史对话": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "JSON 格式多轮对话历史，如 [{\"role\":\"user\",\"content\":\"你好\"},{\"role\":\"assistant\",\"content\":\"你好！\"}]",
                }),
                # ---- 搜索区 ----
                "联网搜索": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "是否启用联网搜索（搜选题/文案扩写补搜时建议开启）",
                }),
                "搜索策略": (_SEARCH_STRATEGIES, {
                    "default": "turbo",
                    "tooltip": "搜索量级策略：turbo=轻量快速，max=深度搜索，agent/agent_max=智能体模式（agent_max 非流式可能受限）",
                }),
                "强制搜索": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "强制模型联网搜索，避免模型自行判断不搜（仅 Chat 模式有效）",
                }),
                "搜索时效": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 365,
                    "tooltip": "限制搜索最近 N 天的内容（0=不限制时效）",
                }),
                "限制站点": ("STRING", {
                    "default": "",
                    "tooltip": "限制搜索域名，逗号分隔（如 zhihu.com,weibo.com），留空不限制",
                }),
                "检索范围约束": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "自然语言干预检索意图（如：只搜索中文财经来源）",
                }),
                # ---- 生成区 ----
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "生成随机性：越高越随机，0=确定性输出",
                }),
                "top_p": ("FLOAT", {
                    "default": 0.8,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "核采样概率，与 temperature 配合控制输出多样性",
                }),
                "最大输出长度": ("INT", {
                    "default": 4096,
                    "min": 1,
                    "max": 200000,
                    "tooltip": "最大生成 token 数",
                }),
                "随机种子": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2147483647,
                    "tooltip": "固定种子可提升输出可复现性（0=不固定）",
                }),
                # ---- 结构化输出区 ----
                "输出格式": (_RESPONSE_FORMATS, {
                    "default": "text",
                    "tooltip": "text=纯文本，json_object=JSON 对象，json_schema=按 Schema 约束结构化输出",
                }),
                "json_schema": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "输出格式为 json_schema 时填写。可直接填 JSON Schema 对象，也可填含 name+schema 的完整定义",
                }),
                # ---- 高级区 ----
                "思考模式": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "开启混合思考（适用于支持思考的模型，文案扩写场景建议开启）",
                }),
                "思考预算": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 100000,
                    "tooltip": "限制思考 token 数上限（0=不限制，由模型自行决定）",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("文本输出", "JSON输出", "思考内容", "用量信息", "原始响应")
    FUNCTION = "execute"
    CATEGORY = "昊然"

    def execute(
        self,
        api_key: str,
        接口模式: str,
        地域: str,
        模型: str,
        提示词: str,
        自定义模型: str = "",
        系统提示词: str = "",
        历史对话: str = "",
        联网搜索: bool = False,
        搜索策略: str = "turbo",
        强制搜索: bool = False,
        搜索时效: int = 0,
        限制站点: str = "",
        检索范围约束: str = "",
        temperature: float = 0.7,
        top_p: float = 0.8,
        最大输出长度: int = 4096,
        随机种子: int = 0,
        输出格式: str = "text",
        json_schema: str = "",
        思考模式: bool = False,
        思考预算: int = 0,
    ):
        empty = ("", "", "", "{}", "{}")

        # ---- 接口模式校验 ----
        if 接口模式 == "responses":
            err = f"{_tag} Responses 接口模式尚未实现（V1 仅支持 chat），请切换为 chat"
            print(err)
            return (err, "", "", "{}", "{}")

        if not api_key or not api_key.strip():
            print(f"{_tag} 错误: API Key 为空，请填入阿里云百炼 API Key")
            return empty
        if not 提示词 or not 提示词.strip():
            print(f"{_tag} 错误: 提示词为空")
            return empty

        api_key = api_key.strip()
        model = 自定义模型.strip() if 自定义模型 and 自定义模型.strip() else 模型
        base_url = _REGION_ENDPOINTS.get(地域, _REGION_ENDPOINTS["beijing"])

        # ---- 前置校验 ----
        if 输出格式 == "json_schema" and json_schema and json_schema.strip():
            try:
                json.loads(json_schema.strip())
            except json.JSONDecodeError as e:
                err = f"{_tag} JSON Schema 格式错误: {e}"
                print(err)
                return (err, "", "", "{}", "{}")

        if 联网搜索:
            if model not in _SEARCH_SUPPORTED_MODELS:
                print(f"{_tag} Warning: 模型 {model} 可能不在联网搜索支持范围内，若请求失败请更换为 qwen3.5-plus 等已知支持模型")
            if 地域 == "singapore":
                print(f"{_tag} Warning: 国际站 (singapore) 搜索支持的模型范围比北京更窄，若搜索不生效请切换至 beijing")
            if 搜索策略 == "agent_max":
                print(f"{_tag} Warning: agent_max 策略在非流式模式下可能受限或不支持，建议使用 max 或 turbo")

        # ---- 构建请求 ----
        messages = _build_messages(系统提示词, 历史对话, 提示词)

        try:
            payload = _build_payload(
                model=model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=最大输出长度,
                enable_search=联网搜索,
                search_strategy=搜索策略,
                forced_search=强制搜索,
                freshness=搜索时效,
                site_list_str=限制站点,
                prompt_intervene=检索范围约束,
                enable_thinking=思考模式,
                thinking_budget=思考预算,
                response_format=输出格式,
                json_schema_str=json_schema,
                seed=随机种子,
            )
        except (json.JSONDecodeError, ValueError) as e:
            err = f"{_tag} 参数构建失败: {e}"
            print(err)
            return (err, "", "", "{}", "{}")

        print(f"{_tag} 请求: 模型={model}, 地域={地域}, 搜索={联网搜索}, 策略={搜索策略}, 思考={思考模式}, 格式={输出格式}")

        # ---- 发送请求 ----
        try:
            raw = _request(base_url, api_key, payload)
        except RuntimeError as exc:
            err = f"{_tag} {exc}"
            print(err)
            err_detail = json.dumps(
                {"error": str(exc), "model": model, "region": 地域},
                ensure_ascii=False,
            )
            return (err, "", "", "{}", err_detail)

        raw_json = json.dumps(raw, ensure_ascii=False, indent=2)

        # ---- 提取输出 ----
        choice = (raw.get("choices") or [{}])[0]
        message = choice.get("message", {})
        text = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        usage = raw.get("usage") or {}
        usage_json = json.dumps(usage, ensure_ascii=False)

        # JSON 输出：当格式为 JSON 时尝试格式化
        json_output = ""
        if 输出格式 in ("json_object", "json_schema") and text:
            try:
                parsed = json.loads(text)
                json_output = json.dumps(parsed, ensure_ascii=False, indent=2)
            except json.JSONDecodeError:
                json_output = text

        print(f"{_tag} 完成: 文本={len(text)}字符, 思考={len(reasoning)}字符, 用量={usage_json}")
        return (text, json_output, reasoning, usage_json, raw_json)
