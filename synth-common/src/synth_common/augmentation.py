import random
import tempfile
from contextlib import chdir

import numpy as np
from PIL import Image

EFFECTS = {
    "InkBleed": "Растекание чернил на краях символов",
    "InkMottling": "Неравномерная плотность печати",
    "NoiseTexturize": "Текстура и шум бумаги",
    "BrightnessTexturize": "Неравномерная яркость бумаги",
    "ColorPaper": "Цветной оттенок бумаги",
    "DirtyDrum": "Полосы и грязь от барабана сканера",
    "SubtleNoise": "Слабый пиксельный шум",
    "Jpeg": "Артефакты JPEG-сжатия",
    "Gamma": "Изменение тонов и контраста",
    "Brightness": "Изменение яркости",
}


def apply_effects(
    image: Image.Image, effects: list[dict], seed: int
) -> tuple[Image.Image, list[dict]]:
    if not effects:
        return image, []
    import augraphy

    rng = random.Random(seed)
    phases: dict[str, list] = {"ink": [], "paper": [], "post": []}
    selected = []
    for effect in effects:
        name = effect["type"]
        phase = effect.get("phase", "post")
        probability = effect.get("p", 1)
        if name not in EFFECTS or phase not in phases:
            raise ValueError(f"Unknown augmentation: {name}/{phase}")
        if not 0 <= probability <= 1:
            raise ValueError("Augmentation p must be between 0 and 1")
        params = {
            k: tuple(v) if isinstance(v, list) else v
            for k, v in effect.get("params", {}).items()
        }
        if "p" in params:
            raise ValueError("Set p on the effect, outside params")
        augmentation = getattr(augraphy, name)(**params, p=1)
        if rng.random() < probability:
            phases[phase].append(augmentation)
            selected.append(effect)
    if not selected:
        return image, []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        pipeline = augraphy.AugraphyPipeline(
            ink_phase=phases["ink"],
            paper_phase=phases["paper"],
            post_phase=phases["post"],
            random_seed=seed % (2**31 - 1) + 1,
        )
        source = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            result = pipeline(source)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    if result.shape != source.shape or result.dtype != np.uint8:
        raise ValueError("Augmentation must preserve RGB page dimensions")
    return Image.fromarray(result[:, :, ::-1]), selected
