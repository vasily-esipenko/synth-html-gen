import argparse
import hashlib
import json
import random
import shutil
import subprocess
import tempfile
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import pymupdf
import yaml
from docxtpl import DocxTemplate
from faker import Faker
from jinja2 import Environment, StrictUndefined
from num2words import num2words
from PIL import Image, ImageFilter, ImageOps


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
    spec: Any, context: dict, rng: random.Random, fake: Faker, environment: Environment
) -> Any:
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
            count = rng.randint(*spec["count"])
            return [
                sample_fields(
                    spec["fields"], {**context, "index": i}, rng, fake, environment
                )
                for i in range(count)
            ]
        return getattr(fake, provider)(**spec.get("kwargs", {}))
    result: dict[str, Any] = {}
    for key, value in spec.items():
        result[key] = sample_fields(
            value, {**context, **result}, rng, fake, environment
        )
    return result


def render_pdf(docx: Path, destination: Path) -> None:
    executable = shutil.which("soffice")
    if executable is None:
        raise RuntimeError("Install LibreOffice and add soffice to PATH")
    with tempfile.TemporaryDirectory() as directory:
        profile = (Path(directory) / "profile").as_uri()
        subprocess.run(
            [
                executable,
                f"-env:UserInstallation={profile}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(destination),
                str(docx),
            ],
            check=True,
            capture_output=True,
            timeout=90,
        )


def augment_image(image: Image.Image, config: dict, rng: random.Random) -> Image.Image:
    if rng.random() < config["grayscale_probability"]:
        image = ImageOps.grayscale(image).convert("RGB")
    if rng.random() < config["blur_probability"]:
        image = image.filter(ImageFilter.GaussianBlur(config["blur_radius"]))
    return image


def generate_dataset(config_path: Path, resume: bool = False, limit: int | None = None) -> None:
    config = yaml.safe_load(config_path.read_text())
    root = config_path.resolve().parent
    output = root / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "metadata.jsonl"
    if manifest.exists() and not resume:
        raise FileExistsError(manifest)
    provenance = {
        "config": config,
        "template_sha256": hashlib.sha256((root / config["template"]).read_bytes()).hexdigest(),
    }
    provenance_path = output / "generator.json"
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError("Generator config or template differs from the saved run")
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    rows = [json.loads(line) for line in manifest.read_text().splitlines()] if manifest.exists() else []
    if [row["document_id"] for row in rows] != [f"{i:06d}" for i in range(len(rows))]:
        raise ValueError("Manifest is not a complete ordered prefix")
    splits = config.get("splits", {})
    if splits and sum(splits.values()) != config["count"]:
        raise ValueError("Split sizes must sum to count")
    rng = random.Random(config["seed"])
    fake = Faker(config["locale"])
    fake.seed_instance(config["seed"])
    environment = create_environment()
    for index in range(min(config["count"], limit) if limit else config["count"]):
        name = f"{index:06d}"
        fields = sample_fields(config["fields"], {}, rng, fake, environment)
        if index < len(rows):
            for extension in ("jpg", "json", "pdf", "docx"):
                if not (output / f"{name}.{extension}").exists():
                    raise FileNotFoundError(output / f"{name}.{extension}")
            # Replay the two augmentation decisions to preserve the seeded RNG.
            rng.random()
            rng.random()
            continue
        docx = output / f"{name}.docx"
        template = DocxTemplate(root / config["template"])
        template.render(fields, autoescape=True)
        template.save(docx)
        render_pdf(docx.resolve(), output.resolve())
        with pymupdf.open(output / f"{name}.pdf") as pdf:
            if len(pdf) != 1:
                raise ValueError(f"{name}: expected one page, got {len(pdf)}")
            page = pdf[0].get_pixmap(dpi=config["dpi"], alpha=False)
            image = Image.frombytes("RGB", (page.width, page.height), page.samples)
        image = augment_image(image, config["augmentation"], rng)
        image.save(
            output / f"{name}.jpg", quality=config["augmentation"]["jpeg_quality"]
        )
        target = {
            "gt_parse": {
                "elements": [
                    {
                        "class": config["document_type"],
                        "bbox": [0, 0, image.width, image.height],
                        "fields": fields,
                    }
                ]
            }
        }
        (output / f"{name}.json").write_text(
            json.dumps(target, ensure_ascii=False, indent=2)
        )
        row = {
            "file_name": f"{name}.jpg",
            "document_id": name,
            "page_index": 0,
            "ground_truth": json.dumps(target, ensure_ascii=False),
        }
        with manifest.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        print(f"Generated {index + 1}/{config['count']}: {name}.jpg", flush=True)
    if len(rows) == config["count"]:
        shuffled = list(rows)
        random.Random(config["seed"]).shuffle(shuffled)
        offset = 0
        for split, size in splits.items():
            (output / f"metadata.{split}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in shuffled[offset:offset + size])
            )
            offset += size
        print(f"Dataset complete: {splits or len(rows)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml")
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, help="Generate only a prefix for a rendering smoke check")
    args = parser.parse_args()
    generate_dataset(args.config, args.resume, args.limit)


if __name__ == "__main__":
    main()
