import json
import re
from collections import Counter
from typing import Any


def parse_prediction(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def flatten_fields(value: Any, prefix: str = "") -> dict[str, str]:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result.update(flatten_fields(item, f"{prefix}.{key}" if prefix else key))
        return result
    if isinstance(value, list):
        result = {}
        for index, item in enumerate(value):
            result.update(flatten_fields(item, f"{prefix}[{index}]"))
        return result
    text = "" if value is None else str(value)
    return {prefix: " ".join(text.casefold().split())}


def calculate_metrics(pairs: list[tuple[dict, dict | None]]) -> dict:
    counts: dict[str, Counter] = {}
    valid, exact = 0, 0
    for target, prediction in pairs:
        truth = flatten_fields(target)
        guess = flatten_fields(prediction) if prediction is not None else {}
        valid += prediction is not None
        exact += prediction is not None and truth == guess
        if "gt_parse" in target:
            truth = {key: value for key, value in truth.items() if ".fields." in key}
            guess = {key: value for key, value in guess.items() if ".fields." in key}
        for key in truth.keys() | guess.keys():
            group = re.sub(r"\[\d+\]", "[]", key)
            counter = counts.setdefault(group, Counter())
            expected, actual = truth.get(key, ""), guess.get(key, "")
            if expected and actual == expected:
                counter["tp"] += 1
            else:
                counter["fn"] += bool(expected)
                counter["fp"] += bool(actual)
    fields = {}
    for key, counter in sorted(counts.items()):
        tp, fp, fn = counter["tp"], counter["fp"], counter["fn"]
        if tp + fp + fn:
            fields[key] = {
                "precision": tp / (tp + fp) if tp + fp else 0,
                "recall": tp / (tp + fn) if tp + fn else 0,
                "f1": 2 * tp / (2 * tp + fp + fn),
                **dict(counter),
            }
    size = len(pairs)
    return {
        "samples": size,
        "json_valid_rate": valid / size if size else 0,
        "document_exact_match": exact / size if size else 0,
        "macro_field_f1": sum(row["f1"] for row in fields.values()) / len(fields)
        if fields
        else 0,
        "per_field": fields,
    }
