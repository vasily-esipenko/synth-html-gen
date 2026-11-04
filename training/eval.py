import argparse
import hashlib
import json
from pathlib import Path

from data import DocumentDataset, build_messages, load_config, prepare_target
from metrics import calculate_metrics, parse_prediction
from model import load_model


def evaluate(config: dict, adapter: Path | None, output: Path) -> None:
    import torch
    from PIL import Image
    from transformers import set_seed

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    dataset = DocumentDataset(config["data"]["test"])
    prompt = Path(config["data"]["prompt"]).read_text()
    model, processor = load_model(config["model"])
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    pairs = []
    with (output / "predictions.jsonl").open("w") as stream:
        for row in dataset.rows:
            with Image.open(row["image"]) as source:
                image = source.convert("RGB")
            text = processor.apply_chat_template(
                build_messages(image, prompt),
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(
                device
            )
            with torch.inference_mode():
                generated = model.generate(**inputs, **config["generation"])
            text = processor.decode(
                generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            prediction = parse_prediction(text)
            if prediction is not None:
                prediction = prepare_target(prediction)
            pairs.append((row["target"], prediction))
            stream.write(
                json.dumps(
                    {
                        "file_name": row["file_name"],
                        "text": text,
                        "prediction": prediction,
                        "target": row["target"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    report = calculate_metrics(pairs)
    report["config"] = config
    report["adapter"] = str(adapter.resolve()) if adapter else None
    report["base_commit"] = getattr(model.config, "_commit_hash", None)
    report["dataset_sha256"] = hashlib.sha256(
        Path(config["data"]["test"]).read_bytes()
    ).hexdigest()
    report["prompt_text"] = prompt
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("per_field", "config", "prompt_text")
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(load_config(args.config), args.adapter, args.output)


if __name__ == "__main__":
    main()
