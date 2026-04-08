import base64
import io
import re
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np
import torch
from PIL import Image

_DATA_URL_RE = re.compile(r"data:image\/[^;]+;base64,([A-Za-z0-9+/=]+)")


def tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    if image_tensor.ndim == 4:
        image_tensor = image_tensor[0]
    array = (image_tensor.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(array)


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.array(image).astype(np.float32) / 255.0
    if array.ndim == 2:
        array = np.expand_dims(array, axis=-1)
    tensor = torch.from_numpy(array)
    return tensor.unsqueeze(0)


def encode_image_base64(image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_base64_image(data: str) -> Image.Image:
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw)).convert("RGBA")


def load_image_from_url(url: str, timeout_s: int = 60) -> Image.Image:
    response = httpx.get(url, timeout=timeout_s)
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content)).convert("RGBA")


def extract_images_from_response(resp: Dict[str, Any]) -> Tuple[List[Image.Image], Dict[str, Any]]:
    images: List[Image.Image] = []
    meta: Dict[str, Any] = {}

    data_list = resp.get("data") if isinstance(resp.get("data"), list) else []
    for item in data_list:
        b64 = item.get("b64_json")
        url = item.get("url")
        if b64:
            images.append(decode_base64_image(b64))
        elif url:
            images.append(load_image_from_url(url))

    if not images:
        choices = resp.get("choices") or []
        if choices:
            content = choices[0].get("message", {}).get("content", "")
            match = _DATA_URL_RE.search(content)
            if match:
                images.append(decode_base64_image(match.group(1)))

    extra = resp.get("extra") or {}
    if isinstance(extra, dict):
        meta.update(extra.get("usage") or {})
        output = extra.get("output") or {}
        if isinstance(output, dict):
            meta.update({"request_id": output.get("request_id")})
            choices = output.get("choices") or []
            for choice in choices:
                message = (choice or {}).get("message") or {}
                content = message.get("content") or []
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("image"):
                            images.append(load_image_from_url(item["image"]))

    # Aliyun out-painting style response: {"output":{"output_image_url": "..."}}
    output = resp.get("output")
    if isinstance(output, dict):
        for key in ("output_image_url", "image_url", "url"):
            url = output.get(key)
            if isinstance(url, str) and url:
                images.append(load_image_from_url(url))
                break

    return images, meta
