import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from faker import Faker
from jinja2 import Environment, StrictUndefined
from num2words import num2words


def parse_money(value: Any) -> Decimal:
    return Decimal(str(value).replace(" ", "").replace(",", "."))


def format_money(value: Any) -> str:
    amount = parse_money(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{amount:,.2f}".replace(",", " ").replace(".", ",")


def sum_money(rows: list[dict], key: str) -> Decimal:
    return sum((parse_money(row[key]) for row in rows), Decimal(0))


def create_environment() -> Environment:
    environment = Environment(undefined=StrictUndefined)
    environment.globals.update(
        money=format_money,
        decimal=parse_money,
        sum_money=sum_money,
        words=lambda value: num2words(
            parse_money(value), lang="ru", to="currency", currency="RUB"
        ),
    )
    return environment


def sample_fields(
    spec: Any,
    context: dict,
    rng: random.Random,
    fake: Faker,
    environment: Environment,
    overrides: dict | None = None,
    counts: dict | None = None,
    prefix: str = "",
) -> Any:
    overrides, counts = overrides or {}, counts or {}
    if prefix in overrides:
        return overrides[prefix]
    if isinstance(spec, str):
        return environment.from_string(spec).render(**context)
    if not isinstance(spec, dict):
        return spec
    if "provider" in spec:
        provider = spec["provider"]
        if provider == "choice":
            return rng.choice(spec["values"])
        if provider == "integer":
            return rng.randint(spec["min"], spec["max"])
        if provider == "money":
            return format_money(rng.randint(spec["min"], spec["max"]))
        if provider == "digits":
            return "".join(rng.choices("0123456789", k=spec["length"]))
        if provider == "date":
            start, end = (
                date.fromisoformat(spec["start"]),
                date.fromisoformat(spec["end"]),
            )
            return (
                start + timedelta(days=rng.randint(0, (end - start).days))
            ).strftime(spec["format"])
        if provider == "repeat":
            count = counts.get(prefix)
            if count is None:
                count = rng.randint(*spec["count"])
            return [
                sample_fields(
                    spec["fields"],
                    {**context, "index": i},
                    rng,
                    fake,
                    environment,
                    overrides,
                    counts,
                    f"{prefix}[{i}]",
                )
                for i in range(count)
            ]
        return getattr(fake, provider)(**spec.get("kwargs", {}))
    result: dict[str, Any] = {}
    for key, value in spec.items():
        result[key] = sample_fields(
            value,
            {**context, **result},
            rng,
            fake,
            environment,
            overrides,
            counts,
            f"{prefix}.{key}".lstrip("."),
        )
    return result
