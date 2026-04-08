from typing import Dict, Type

from .gpt import GPTProvider
from .gemini import GeminiProvider
from .grok import GrokProvider
from .common import OpenAICompatProvider

_PROVIDER_MAP: Dict[str, Type[OpenAICompatProvider]] = {
    "gpt": GPTProvider,
    "gemini": GeminiProvider,
    "grok": GrokProvider,
}


def get_provider(name: str, client):
    key = (name or "").strip().lower()
    if key not in _PROVIDER_MAP:
        raise ValueError(f"Unsupported provider: {name}")
    return _PROVIDER_MAP[key](client)
