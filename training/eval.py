import argparse
import hashlib
import json
import time
from pathlib import Path

from data import DocumentDataset, build_messages, load_config, prepare_target
from metrics import calculate_metrics, parse_prediction
from model import load_model


def evaluate(config: dict, adapter: Path | None, output: Path, resume: bool = False) -> None:
    import torch
    import transformers
    from PIL import Image
    from transformers import set_seed

    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    dataset = DocumentDataset(config["data"]["test"], config["data"].get("target_schema"))
    prompt = config["data"].get("prompt_text") or Path(config["data"]["prompt"]).read_text()
    run_config = {
        "config": config,
        "adapter": str(adapter.resolve()) if adapter else None,
        "dataset_sha256": hashlib.sha256(Path(config["data"]["test"]).read_bytes()).hexdigest(),
        "prompt_text": prompt,
    }
    config_path = output / "run_config.json"
    if resume and config_path.exists() and json.loads(config_path.read_text()) != run_config:
        raise ValueError("Cannot resume with a different config, prompt, adapter or dataset")
    config_path.write_text(json.dumps(run_config, ensure_ascii=False, indent=2))
    records = []
    predictions_path = output / "predictions.jsonl"
    if resume and predictions_path.exists():
        lines = predictions_path.read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
        expected = [row["file_name"] for row in dataset.rows[:len(records)]]
        if [row["file_name"] for row in records] != expected:
            raise ValueError("Predictions do not match dataset order")
        predictions_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    model, processor = load_model(config["model"])
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    pairs = [(row["target"], row["prediction"]) for row in records]
    mapping_path = Path(config["data"]["test"]).parent / "aug_mapping.json"
    augmented = {entry["dst"] for entry in json.loads(mapping_path.read_text())} if mapping_path.exists() else None

    def save_report() -> dict:
        report = calculate_metrics(pairs)
        counts = {key: sum(field.get(key, 0) for field in report["per_field"].values())
                  for key in ("tp", "fp", "fn")}
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        report.update(run_config)
        report.update({
            "complete": len(pairs) == len(dataset),
            "total_samples": len(dataset),
            "micro_field_precision": tp / (tp + fp) if tp + fp else 0,
            "micro_field_recall": tp / (tp + fn) if tp + fn else 0,
            "micro_field_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            "truncated_samples": sum(row.get("truncated", False) for row in records),
            "generation_seconds": sum(row.get("seconds", 0) for row in records),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "base_commit": getattr(model.config, "_commit_hash", None),
        })
        if augmented is not None:
            report["subsets"] = {
                name: calculate_metrics([(row["target"], row["prediction"]) for row in records
                                         if (row["file_name"] in augmented) == is_augmented])
                for name, is_augmented in (("original", False), ("augmented", True))
            }
        temporary = output / "metrics.json.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temporary.replace(output / "metrics.json")
        return report

    print(f"Loaded model on {device}; evaluating {len(dataset)} samples, {len(records)} already saved", flush=True)
    with predictions_path.open("a") as stream:
        for row in dataset.rows[len(records):]:
            with Image.open(row["image"]) as source:
                image = source.convert("RGB")
            text = processor.apply_chat_template(
                build_messages(image, prompt), tokenize=False, add_generation_prompt=True,
            )
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(**inputs, **config["generation"])
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            new_tokens = generated.shape[1] - inputs["input_ids"].shape[1]
            eos = model.generation_config.eos_token_id
            eos_ids = eos if isinstance(eos, list) else [eos]
            text = processor.decode(
                generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
            )
            prediction = parse_prediction(text)
            if prediction is not None:
                prediction = prepare_target(prediction)
            pairs.append((row["target"], prediction))
            record = {
                "file_name": row["file_name"], "text": text,
                "prediction": prediction, "target": row["target"],
                "seconds": seconds, "generated_tokens": new_tokens,
                "input_tokens": inputs["input_ids"].shape[1],
                "image_grid_thw": inputs["image_grid_thw"].tolist(),
                "truncated": new_tokens >= config["generation"]["max_new_tokens"] and int(generated[0, -1]) not in eos_ids,
            }
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            report = save_report()
            print(f"[{len(records)}/{len(dataset)}] {row['file_name']}: {seconds:.1f}s, {new_tokens} tokens, JSON={prediction is not None}, macro F1={report['macro_field_f1']:.4f}", flush=True)
    report = save_report()
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("per_field", "config", "prompt_text", "subsets")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test-data", type=Path)
    parser.add_argument("--target-schema", choices=["invoice"])
    args = parser.parse_args()
    config = load_config(args.config)
    if args.test_data:
        config["data"]["test"] = str(args.test_data.resolve())
    if args.target_schema:
        config["data"]["target_schema"] = args.target_schema
    evaluate(config, args.adapter, args.output, args.resume)


if __name__ == "__main__":
    main()
