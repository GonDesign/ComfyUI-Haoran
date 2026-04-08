import logging
from typing import Any, Dict


_DEF_HANDLER = None


def get_logger(name: str) -> logging.Logger:
    global _DEF_HANDLER
    logger = logging.getLogger(name)
    if _DEF_HANDLER is None:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[Aggregator] %(levelname)s: %(message)s")
        handler.setFormatter(formatter)
        _DEF_HANDLER = handler
    if not logger.handlers:
        logger.addHandler(_DEF_HANDLER)
        logger.setLevel(logging.INFO)
    return logger


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 6:
        return "****"
    return f"{value[:3]}****{value[-2:]}"


def mask_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    masked = {}
    for key, val in data.items():
        lower = str(key).lower()
        if lower in ("ak", "api_key", "authorization", "token", "access_key"):
            masked[key] = mask_secret(str(val))
        else:
            masked[key] = val
    return masked
