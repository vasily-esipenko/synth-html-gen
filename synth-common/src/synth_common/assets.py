import random
from pathlib import Path

KINDS = ("logo", "stamp", "signature")


def asset_files(directory: Path) -> list[Path]:
    files = sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if not files:
        raise ValueError(f"No raster images in {directory}")
    return files


def select_assets(config: dict, root: Path, rng: random.Random) -> dict[str, Path]:
    selected = {}
    for kind, settings in config.items():
        if kind not in KINDS:
            raise ValueError(f"Unknown asset kind: {kind}")
        probability = settings.get("p", 1)
        if not 0 <= probability <= 1:
            raise ValueError("Asset p must be between 0 and 1")
        if rng.random() < probability:
            selected[kind] = rng.choice(asset_files(root / settings["directory"]))
    return selected
