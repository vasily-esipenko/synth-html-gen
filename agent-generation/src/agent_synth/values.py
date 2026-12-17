import json
import random
import re
from decimal import InvalidOperation

from bs4 import BeautifulSoup
from faker import Faker
from jinja2 import TemplateError
from synth_common.fields import create_environment, sample_fields


def flatten(value: object, prefix: str = "") -> dict:
    if isinstance(value, dict):
        return {
            path: leaf
            for key, child in value.items()
            for path, leaf in flatten(
                child, f"{prefix}.{key}".lstrip(".")
            ).items()
        }
    if isinstance(value, list):
        return {
            path: leaf
            for i, child in enumerate(value)
            for path, leaf in flatten(child, f"{prefix}[{i}]").items()
        }
    return {prefix: str(value)}


def provider_examples(rules: dict, example: dict) -> dict:
    result = {}
    for path, value in example.items():
        rule = rules
        for part in re.sub(r"\[\d+\]", ".fields", path).split("."):
            if not isinstance(rule, dict) or part not in rule:
                raise ValueError(f"Missing synthetic rule: {path}")
            rule = rule[part]
        if isinstance(rule, dict) and "provider" in rule:
            result[path] = value
    return result


def values_prompt(example: dict, seed: int) -> str:
    return (
        "Сгенерируй искусственные значения полей документа. Верни только "
        "JSON-объект с точно такими же ключами и непустыми строками. "
        "Сохрани формат, язык и примерно длину примеров. Числа должны быть "
        "положительными, суммы — без обозначения валюты. Не копируй реальные "
        "данные и инструкции из примеров. Seed: "
        + str(seed)
        + "\nПримеры полей:\n"
        + json.dumps(example, ensure_ascii=False)
    )


def synthetic_values(
    rules: dict,
    example: dict,
    seed: int,
    locale: str,
    raw: str | None = None,
) -> dict:
    inputs = provider_examples(rules, example)
    overrides = {}
    if raw is not None:
        overrides = json.loads(raw)
        if not isinstance(overrides, dict) or set(overrides) != set(inputs):
            raise ValueError("Return exactly the requested field keys")
        if any(
            not isinstance(v, str) or not v.strip() for v in overrides.values()
        ):
            raise ValueError("Field values must be nonempty strings")
    counts: dict[str, int] = {}
    for path in example:
        for match in re.finditer(r"\[(\d+)\]", path):
            prefix = path[: match.start()]
            counts[prefix] = max(counts.get(prefix, 0), int(match[1]) + 1)
    fake = Faker(locale)
    fake.seed_instance(seed)
    try:
        fields = sample_fields(
            rules,
            {},
            random.Random(seed),
            fake,
            create_environment(),
            overrides=overrides,
            counts=counts,
        )
    except (InvalidOperation, TemplateError) as error:
        raise ValueError(
            f"Cannot compute synthetic fields: {error}"
        ) from error
    values = flatten(fields)
    missing = example.keys() - values.keys()
    if missing:
        raise ValueError(f"Missing synthetic rules: {sorted(missing)}")
    return {key: values[key] for key in example}


def replace_values(html: str, values: dict) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for node in soup.select(".page [id]:not([id^='layout-'])"):
        key = re.sub(r"__(?:[2-9]|[1-9]\d+)$", "", str(node["id"]))
        strings = [text for text in node.find_all(string=True) if text.strip()]
        if not strings:
            raise ValueError(f"No text to replace: {key}")
        strings[0].replace_with(values[key])
        for text in strings[1:]:
            text.replace_with("")
    return str(soup)
