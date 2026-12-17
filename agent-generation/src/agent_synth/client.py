import base64
import io
import os
from pathlib import Path
from time import perf_counter

import httpx
from PIL import Image, ImageOps


def encode_image(path: Path, max_side: int) -> dict:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    data = base64.b64encode(buffer.getvalue()).decode()
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{data}"},
    }


class ModelClient:
    def __init__(self, config: dict) -> None:
        self.config = config
        key = os.environ.get(config["api_key_env"])
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = httpx.Client(
            base_url=config["base_url"].rstrip("/") + "/",
            headers=headers,
            timeout=config["timeout"],
        )

    def complete(
        self, messages: list[dict], settings: dict, seed: int
    ) -> dict:
        payload = {
            **self.config.get("extra_body", {}),
            "model": self.config["model"],
            "messages": messages,
            **settings,
            "seed": seed,
        }
        started = perf_counter()
        response = self.http.post("chat/completions", json=payload)
        response.raise_for_status()
        result = response.json()
        result["elapsed_seconds"] = perf_counter() - started
        return result

    def close(self) -> None:
        self.http.close()
