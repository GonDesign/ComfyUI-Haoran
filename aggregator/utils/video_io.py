import hashlib
import time
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
import folder_paths


def get_output_dir() -> Path:
    return Path(folder_paths.get_output_directory()) / "aggregator_videos"


def make_video_path(url: str) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    return get_output_dir() / f"video_{ts}_{digest}.mp4"


def extract_video_url(resp: Dict[str, Any]) -> Optional[str]:
    if not isinstance(resp, dict):
        return None
    metadata = resp.get("metadata") or {}
    url = metadata.get("url")
    if url:
        return url
    output = resp.get("output") or {}
    if isinstance(output, dict) and output.get("url"):
        return output.get("url")
    data = resp.get("data") or []
    if isinstance(data, list) and data:
        item = data[0]
        if isinstance(item, dict) and item.get("url"):
            return item.get("url")
    return None


def save_video_from_url(url: str) -> str:
    out_dir = get_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = make_video_path(url)
    with httpx.stream("GET", url, timeout=120) as response:
        response.raise_for_status()
        with open(path, "wb") as handle:
            for chunk in response.iter_bytes():
                if chunk:
                    handle.write(chunk)
    return str(path)
