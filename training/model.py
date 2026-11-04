from typing import Any


def load_model(config: dict) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        config["name"],
        revision=config["revision"],
        min_pixels=config["min_pixels"],
        max_pixels=config["max_pixels"],
    )
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(
        config["name"],
        revision=config["revision"],
        torch_dtype=getattr(torch, config["dtype"]),
        attn_implementation=config["attention"],
    )
    return model, processor
