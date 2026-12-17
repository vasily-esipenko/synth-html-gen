import base64
import io
import random
from pathlib import Path

from bs4 import BeautifulSoup
from PIL import Image
from synth_common.assets import KINDS, select_assets


def insert_assets(html: str, config: dict, seed: int) -> tuple[str, dict]:
    soup = BeautifulSoup(html, "html.parser")
    slots = soup.select("img[data-asset]")
    kinds = {str(node["data-asset"]) for node in slots}
    if kinds - set(KINDS):
        raise ValueError(f"Unknown image slots: {kinds - set(KINDS)}")
    selected = select_assets(
        {k: v for k, v in config.items() if k in kinds},
        Path(),
        random.Random(seed),
    )
    urls = {}
    for kind, path in selected.items():
        with Image.open(path) as source:
            image = source.convert("RGBA")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        urls[kind] = (
            "data:image/png;base64,"
            + base64.b64encode(buffer.getvalue()).decode()
        )
    for node in slots:
        kind = str(node["data-asset"])
        if kind not in config:
            continue
        node.attrs.pop("src", None)
        node["alt"] = ""
        if kind in urls:
            node["src"] = urls[kind]
    return str(soup), {k: str(p) for k, p in selected.items()}
