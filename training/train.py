import argparse
import hashlib
import json
from pathlib import Path

from data import DocumentCollator, DocumentDataset, load_config
from model import load_model


def train(config: dict) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(config["training"]["seed"])
    output = Path(config["training"]["output_dir"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    train_data = DocumentDataset(config["data"]["train"])
    validation = DocumentDataset(config["data"]["validation"])
    if {row["image"] for row in train_data.rows} & {
        row["image"] for row in validation.rows
    }:
        raise ValueError("Train and validation contain the same image paths")
    prompt = Path(config["data"]["prompt"]).read_text()
    model, processor = load_model(config["model"])
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **config["lora"]))
    model.config.use_cache = False
    model.print_trainable_parameters()
    arguments = TrainingArguments(**config["training"], remove_unused_columns=False)
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_data,
        eval_dataset=validation,
        processing_class=processor,
        data_collator=DocumentCollator(processor, prompt, config["max_length"]),
    )
    trainer.train()
    model.save_pretrained(output / "adapter")
    processor.save_pretrained(output / "processor")
    config["base_commit"] = getattr(model.config, "_commit_hash", None)
    config["manifest_hashes"] = {
        key: hashlib.sha256(Path(config["data"][key]).read_bytes()).hexdigest()
        for key in ("train", "validation")
    }
    config["prompt_text"] = prompt
    (output / "run.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.train_data:
        config["data"]["train"] = str(args.train_data.resolve())
    if args.output:
        config["training"]["output_dir"] = str(args.output.resolve())
    train(config)


if __name__ == "__main__":
    main()
