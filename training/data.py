import copy
import json
from pathlib import Path
from typing import Any

import yaml
from PIL import Image


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    root = path.resolve().parent
    for key in ("train", "validation", "test", "prompt"):
        if config["data"].get(key):
            config["data"][key] = str((root / config["data"][key]).resolve())
    if config["data"].get("prompt_config"):
        source = root / config["data"]["prompt_config"]
        config["data"]["prompt_text"] = yaml.safe_load(source.read_text())["data"]["prompt_text"]
    if "training" in config:
        config["training"]["output_dir"] = str(
            (root / config["training"]["output_dir"]).resolve()
        )
    return config


def prepare_target(target: dict, schema: str | None = None) -> dict:
    result = copy.deepcopy(target)
    if schema == "invoice" and "gt_parse" in result:
        fields = result["gt_parse"]["elements"][0]["fields"]
        supplier = fields["supplier"]
        return {
            "document_name": fields["document_name"],
            "document_date": fields["document_date"],
            "document_number": fields["document_number"],
            "top_part": {
                "bank_name": supplier["bank_name"], "bik": supplier["bik"],
                "account_number": supplier["recipient_account"],
                "correspondent_account": supplier["corr_account"],
                **{key: supplier[key] for key in ("name", "inn", "kpp")},
            },
            "supplier": {**{key: supplier[key] for key in ("name", "inn", "kpp", "address")},
                         "phone": supplier["contacts"]},
            "buyer": {**fields["buyer"], "phone": None},
            "contract_name": fields["basis"],
            "items": [
                {"product_name": item["name"], "quantity": str(item["quantity"]),
                 "uom_name": item["unit"], "price": item["price"], "amount": item["amount"],
                 "vat_rate": None, "vat": None, "sum_w_vat": None}
                for item in fields["items"]
            ],
            "totals": {"total": fields["total_amount"], "total_vat": fields["total_vat"],
                       "total_to_pay": fields["total_to_pay"]},
            "written_total": fields["amount_in_words"],
            "signatory_boss": fields["director_fio"],
            "signatory_accountant": fields["accountant_fio"],
        }
    for element in result.get("gt_parse", {}).get("elements", []):
        element.pop("bbox", None)
    return result


class DocumentDataset:
    def __init__(self, manifest: str, target_schema: str | None = None):
        path = Path(manifest)
        self.rows = []
        if path.suffix == ".json":
            records = [
                {"file_name": name, "ground_truth": target}
                for name, target in sorted(
                    json.loads(path.read_text()).items(),
                    key=lambda item: (len(item[0]), item[0]),
                )
            ]
        else:
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for row in records:
            row["image"] = str((path.parent / row["file_name"]).resolve())
            target = row["ground_truth"]
            row["target"] = prepare_target(
                json.loads(target) if isinstance(target, str) else target, target_schema
            )
            self.rows.append(row)
        if not self.rows:
            raise ValueError(f"Empty dataset: {path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def build_messages(
    image: Image.Image, prompt: str, target: dict | None = None
) -> list[dict]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if target is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": json.dumps(target, ensure_ascii=False)}
                ],
            }
        )
    return messages


class DocumentCollator:
    def __init__(self, processor: Any, prompt: str, max_length: int):
        self.processor = processor
        self.prompt = prompt
        self.max_length = max_length

    def __call__(self, rows: list[dict]) -> dict:
        images = []
        prompts, texts = [], []
        for row in rows:
            with Image.open(row["image"]) as source:
                image = source.convert("RGB")
            images.append(image)
            prompts.append(
                self.processor.apply_chat_template(
                    build_messages(image, self.prompt),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            texts.append(
                self.processor.apply_chat_template(
                    build_messages(image, self.prompt, row["target"]),
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        batch = self.processor(
            text=texts, images=images, padding=True, return_tensors="pt"
        )
        prefixes = self.processor(
            text=prompts, images=images, padding=True, return_tensors="pt"
        )
        if batch["input_ids"].shape[1] > self.max_length:
            raise ValueError(
                "Sample exceeds max_length; lower max_pixels or increase max_length"
            )
        labels = batch["input_ids"].clone()
        for index in range(len(rows)):
            length = int(prefixes["attention_mask"][index].sum())
            if not batch["input_ids"][index, :length].equal(
                prefixes["input_ids"][index, :length]
            ):
                raise ValueError(
                    "Chat template prompt is not a prefix of the training sequence"
                )
            labels[index, :length] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch
