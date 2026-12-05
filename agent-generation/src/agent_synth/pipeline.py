import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import httpx
import synth_common
import yaml
from PIL import Image, ImageOps
from playwright.sync_api import Error as BrowserError
from synth_common.assets import asset_files

from .assets import insert_assets
from .augmentation import augment_pages
from .client import ModelClient, encode_image
from .documents import build_fields, check_values, list_paths, parse_html
from .render import Renderer
from .values import (
    provider_examples,
    replace_values,
    synthetic_values,
    values_prompt,
)
from .workflow import GenerationState, build_graph


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    for key in ("sources", "output", "document"):
        config[key] = (path.resolve().parent / config[key]).resolve()
    if config.get("templates_from"):
        config["templates_from"] = str(
            (path.resolve().parent / config["templates_from"]).resolve()
        )
    document = config.pop("document")
    config["spec"] = yaml.safe_load(document.read_text())
    config["prompts"] = {
        key: (document.parent / value).read_text()
        for key, value in config["spec"].pop("prompts").items()
    }
    values_path = config["spec"].pop("synthetic_values", None)
    if values_path:
        config["value_rules"] = yaml.safe_load(
            (document.parent / values_path).read_text()
        )
    for settings in config.get("assets", {}).values():
        settings["directory"] = str(
            (path.resolve().parent / settings["directory"]).resolve()
        )
    mode = config.get("generation", {}).get("mode", "html")
    if mode not in {"html", "heuristic", "llm_values"}:
        raise ValueError(f"Unknown generation mode: {mode}")
    if mode != "html" and "value_rules" not in config:
        raise ValueError("Set synthetic_values in the document specification")
    if config.get("augmentation", {}).get("mode", "none") not in {
        "none",
        "fixed",
        "agent",
    }:
        raise ValueError("Unknown augmentation mode")
    if min(config["count"], config["max_attempts"]) < 1:
        raise ValueError("count and max_attempts must be positive")
    return config


def load_sources(manifest: Path) -> list[dict]:
    sources: dict[str, dict] = {}
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        name = row["document_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid document_id: {name}")
        source = sources.setdefault(
            name, {"document_id": name, "images": [], "provenance": []}
        )
        for filename in row.get("pages", [row.get("file_name")]):
            image = (manifest.parent / filename).resolve()
            with Image.open(image) as opened:
                width, height = ImageOps.exif_transpose(opened).size
            source["images"].append(
                {
                    "path": image,
                    "width": width,
                    "height": height,
                    "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                }
            )
        source["provenance"].append(row)
    if not sources:
        raise ValueError("Empty source manifest")
    hashes = [p["sha256"] for s in sources.values() for p in s["images"]]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Repeated source images")
    return list(sources.values())


def freeze_run(config: dict, sources: list[dict]) -> None:
    snapshot = {
        key: value
        for key, value in config.items()
        if key not in {"sources", "output", "count"}
    }
    snapshot["sources"] = [
        {
            **source,
            "images": [
                {k: v for k, v in page.items() if k != "path"}
                for page in source["images"]
            ],
        }
        for source in sources
    ]
    packages = [
        "langgraph", "httpx", "playwright", "beautifulsoup4", "synth-common", "Faker"
    ]

    if config.get("augmentation", {}).get("mode", "none") != "none":
        packages.append("augraphy")

    snapshot["versions"] = {
        name: version(name)
        for name in packages
    }

    snapshot["code_hash"] = digest(
        {
            str(p): p.read_text()
            for folder in (
                Path(__file__).parent,
                Path(synth_common.__file__).parent,
            )
            for p in folder.glob("*.py")
        }
    )
    snapshot["assets"] = {
        kind: {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in asset_files(Path(settings["directory"]))
        }
        for kind, settings in config.get("assets", {}).items()
    }
    if config.get("templates_from"):
        template_root = Path(config["templates_from"])
        snapshot["imported_templates"] = {
            source["document_id"]: {
                filename: hashlib.sha256(
                    (
                        template_root / source["document_id"] / filename
                    ).read_bytes()
                ).hexdigest()
                for filename in ("document.html", "record.json")
            }
            for source in sources
        }
    snapshot["fingerprint"] = digest(snapshot)
    path = config["output"] / "run.json"
    if path.exists():
        if (
            json.loads(path.read_text())["fingerprint"]
            != snapshot["fingerprint"]
        ):
            raise ValueError("Run configuration changed; choose a new output")
    else:
        if any(config["output"].iterdir()):
            raise ValueError("Output is not empty and has no run.json")
        write_json(path, snapshot)


def collect_values(pages: list[dict]) -> dict:
    return {
        key: value for page in pages for key, value in page["values"].items()
    }


def fill_prompt(text: str, values: dict[str, str]) -> str:
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], text)


class Pipeline:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.sources = load_sources(config["sources"])
        config["output"].mkdir(parents=True, exist_ok=True)
        freeze_run(config, self.sources)
        self.client = ModelClient(config["api"])
        self.fingerprints = {
            json.loads(path.read_text())["fields_hash"]
            for path in config["output"].glob("documents/*/record.json")
        }

    def generate(
        self, stage: str, name: str, source: dict, template: Path | None = None
    ) -> bool:
        config = self.config
        folder = "templates" if stage == "templates" else "documents"
        output = config["output"] / folder / name
        if (output / "record.json").exists():
            return True
        output.mkdir(parents=True, exist_ok=True)
        seed = int(digest([config["seed"], stage, name])[:8], 16) % (2**31)
        original = template.read_text() if template else ""
        mode = (
            config.get("generation", {}).get("mode", "html")
            if template
            else "html"
        )
        base_values = {}
        if template:
            accepted = json.loads(
                (template.parent / "record.json").read_text()
            )
            if (
                hashlib.sha256(original.encode()).hexdigest()
                != accepted["html_sha256"]
            ):
                raise ValueError("Accepted template HTML changed")
            _, base_pages = parse_html(
                original, config["spec"], config["render"]
            )
            base_values = collect_values(base_pages)
        dimensions = [
            {k: p[k] for k in ("width", "height")} for p in source["images"]
        ]
        contract = {
            "document_type": config["spec"]["document_type"],
            "field_ids": list_paths(config["spec"]["fields"]),
            "required": config["spec"]["required"],
        }
        prompt = fill_prompt(
            config["prompts"]["template" if template is None else "variant"],
            {
                "contract": json.dumps(contract, ensure_ascii=False),
                "pages": json.dumps(dimensions),
                "seed": str(seed),
                "html": original,
            },
        )
        content = [{"type": "text", "text": prompt}]
        if mode == "llm_values":
            content = [
                {
                    "type": "text",
                    "text": values_prompt(
                        provider_examples(config["value_rules"], base_values),
                        seed,
                    ),
                }
            ]
        if template is None:
            content += [
                encode_image(p["path"], config["api"]["image_max_side"])
                for p in source["images"]
            ]

        def validate(raw: str) -> dict:
            if mode != "html":
                values = synthetic_values(
                    config["value_rules"],
                    base_values,
                    seed + attempt_offset,
                    config.get("generation", {}).get("locale", "ru_RU"),
                    raw if mode == "llm_values" else None,
                )
                raw = replace_values(original, values)
            html, pages = parse_html(raw, config["spec"], config["render"])
            assets: dict = {}
            if template:
                html, assets = insert_assets(
                    html, config.get("assets", {}), seed
                )
                html, pages = parse_html(
                    html, config["spec"], config["render"]
                )
            values = collect_values(pages)
            fields_hash = digest(values)
            sizes = [{k: p[k] for k in ("width", "height")} for p in pages]
            if sizes != dimensions:
                raise ValueError("Keep the original page count and dimensions")
            if template:
                missing = {
                    k for k in base_values if "[" not in k
                } - values.keys()
                if missing:
                    raise ValueError(f"Removed fields: {sorted(missing)}")
                for key in config["spec"].get("mutation_required", []):
                    if (
                        key in base_values
                        and values.get(key) == base_values[key]
                    ):
                        raise ValueError(f"Change the original value: {key}")
                if fields_hash in self.fingerprints:
                    raise ValueError(
                        "Duplicate synthetic document; change values"
                    )
                check_values(
                    build_fields(config["spec"]["fields"], values),
                    config["spec"].get("checks", []),
                )
            renderer = Renderer(config["render"])
            try:
                rendered = renderer.render(html, pages, config["spec"], output)
            finally:
                renderer.close()
            (output / "document.html").write_text(html)
            return {**rendered, "fields_hash": fields_hash, "assets": assets}

        started = perf_counter()
        attempt_offset = 0
        try:
            input_state: GenerationState = {
                "messages": [{"role": "user", "content": content}]
            }
            if mode == "heuristic":
                state: dict = {"error": ""}
                for attempt_offset in range(config["max_attempts"]):
                    try:
                        state = {
                            "result": validate(""),
                            "error": "",
                            "attempt": attempt_offset + 1,
                        }
                        break
                    except (ValueError, KeyError, TypeError) as error:
                        state = {
                            "error": str(error),
                            "attempt": attempt_offset + 1,
                        }
            else:
                state = (
                    build_graph(
                        self.client,
                        config.get("generation", {}).get("llm", config[stage])
                        if mode == "llm_values"
                        else config[stage],
                        seed,
                        config["max_attempts"],
                        validate,
                        output,
                        response_format="JSON"
                        if mode == "llm_values"
                        else "HTML",
                    )
                    .compile()
                    .invoke(
                        input_state,
                        {"recursion_limit": config["max_attempts"] * 3 + 2},
                    )
                )
            if state["error"]:
                raise ValueError(state["error"])
            if template:
                state["result"]["augmentation"] = augment_pages(
                    self.client,
                    config,
                    source,
                    state["result"]["pages"],
                    output,
                    seed,
                )
        except (ValueError, httpx.HTTPError, BrowserError) as error:
            write_json(output / "error.json", {"error": str(error)})
            print(f"FAILED {folder}/{name}: {error}", flush=True)
            return False
        record = {
            **state["result"],
            "document_id": name,
            "source_document_id": source["document_id"],
            "source": source["provenance"],
            "seed": seed,
            "attempts": state["attempt"],
            "generation_mode": mode,
            "elapsed_seconds": perf_counter() - started,
            "html_sha256": hashlib.sha256(
                (output / "document.html").read_bytes()
            ).hexdigest(),
            "template_sha256": hashlib.sha256(original.encode()).hexdigest()
            if template
            else None,
        }
        write_json(output / "record.json", record)
        if (output / "error.json").exists():
            (output / "error.json").unlink()
        if template:
            self.fingerprints.add(record["fields_hash"])
        print(
            f"OK {folder}/{name}: {record['elapsed_seconds']:.1f}s, "
            f"{record['attempts']} attempt(s)",
            flush=True,
        )
        return True

    def run(self, stage: str, count: int, limit: int | None = None) -> bool:
        success = True
        imported = self.config.get("templates_from")
        if stage == "templates" and imported:
            raise ValueError("Unset templates_from to reconstruct templates")
        if stage in {"all", "templates"} and not imported:
            sources = self.sources[:limit] if limit else self.sources
            if stage == "all":
                sources = sources[:count]
            for source in sources:
                success &= self.generate(
                    "templates", source["document_id"], source
                )
        if stage in {"all", "variants"}:
            for index in range(count):
                source = self.sources[index % len(self.sources)]
                template = (
                    (
                        Path(imported)
                        if imported
                        else self.config["output"] / "templates"
                    )
                    / source["document_id"]
                    / "document.html"
                )
                if not (template.parent / "record.json").exists():
                    print(
                        f"Missing accepted template: {source['document_id']}"
                    )
                    success = False
                    continue
                success &= self.generate(
                    "variants", f"{index:06d}", source, template
                )
                export_manifest(self.config["output"])
        return success

    def close(self) -> None:
        self.client.close()


def export_manifest(output: Path) -> None:
    temporary = output / "metadata.tmp"
    with temporary.open("w") as stream:
        for path in sorted(output.glob("documents/*/record.json")):
            record = json.loads(path.read_text())
            for page in record["pages"]:
                row = {
                    **page,
                    "file_name": str(
                        path.parent.relative_to(output) / page["file_name"]
                    ),
                    "document_id": record["document_id"],
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output / "metadata.jsonl")
