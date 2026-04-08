import json
from typing import Any, Dict, List

from .errors import AggregatorUserError


def parse_json(value: str, field_name: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise AggregatorUserError(f"{field_name} must be valid JSON: {exc}") from exc


def parse_history(history: str) -> List[Dict[str, Any]]:
    if not history:
        return []
    raw = history.strip()
    if raw.startswith("[") or raw.startswith("{"):
        parsed = parse_json(raw, "history")
        if isinstance(parsed, dict) and "messages" in parsed:
            parsed = parsed["messages"]
        if not isinstance(parsed, list):
            raise AggregatorUserError("history JSON must be a list of messages")
        messages = []
        for item in parsed:
            if not isinstance(item, dict) or "role" not in item or "content" not in item:
                raise AggregatorUserError("history messages must be objects with role/content")
            messages.append({"role": item["role"], "content": item["content"]})
        return messages
    return [{"role": "user", "content": raw}]


def build_messages(system_prompt: str, history: str, prompt: str) -> List[Dict[str, Any]]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(parse_history(history))
    messages.append({"role": "user", "content": prompt})
    return messages
