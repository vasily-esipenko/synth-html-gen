import base64
import copy
import io
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from bs4 import BeautifulSoup
from PIL import Image
from synth_common.assets import KINDS


def list_paths(schema: Any, prefix: str = "") -> list[str]:
    if isinstance(schema, dict):
        return [
            path
            for key, value in schema.items()
            for path in list_paths(value, f"{prefix}.{key}".lstrip("."))
        ]
    if isinstance(schema, list):
        return list_paths(schema[0], prefix + "[]")
    return [prefix]


def build_fields(schema: Any, values: dict, prefix: str = "") -> Any:
    if isinstance(schema, dict):
        return {
            key: build_fields(value, values, f"{prefix}.{key}".lstrip("."))
            for key, value in schema.items()
        }
    if isinstance(schema, list):
        pattern = re.compile(re.escape(prefix) + r"\[(\d+)\]")
        indexes = sorted(
            {int(m[1]) for key in values if (m := pattern.match(key))}
        )
        return [
            build_fields(schema[0], values, f"{prefix}[{index}]")
            for index in indexes
        ]
    return values.get(prefix, copy.deepcopy(schema))


def parse_html(raw: str, spec: dict, limits: dict) -> tuple[str, list[dict]]:
    start = re.search(r"<!doctype\s+html|<html[\s>]", raw, re.I)
    end = raw.lower().rfind("</html>")
    if start is None or end < start.start():
        raise ValueError("Return a complete HTML document")
    soup = BeautifulSoup(raw[start.start() : end + 7], "html.parser")
    if soup.find(["script", "iframe", "canvas", "object", "embed", "form"]):
        raise ValueError("Scripts, frames, canvas and forms are forbidden")
    if soup.select("link, base, meta[http-equiv]"):
        raise ValueError("External styles and redirects are forbidden")
    for node in soup.find_all(True):
        for key, value in node.attrs.items():
            if (
                key == "src"
                and node.name == "img"
                and node.get("data-asset") in KINDS
            ):
                if not isinstance(value, str) or not value.startswith(
                    "data:image/png;base64,"
                ):
                    raise ValueError("Image slots accept embedded PNG only")
                try:
                    data = base64.b64decode(
                        value.split(",", 1)[1], validate=True
                    )
                    with Image.open(io.BytesIO(data)) as image:
                        if (
                            image.format != "PNG"
                            or image.width * image.height
                            > limits["max_page_pixels"]
                        ):
                            raise ValueError("Invalid embedded image")
                        image.verify()
                except (OSError, ValueError) as error:
                    raise ValueError("Invalid embedded PNG") from error
                continue
            if key.startswith("on") or key in {"src", "href", "srcset"}:
                raise ValueError("Use inline CSS/SVG without linked resources")
    css = " ".join(str(n) for n in soup.select("style, [style]"))

    if re.search(r"url\s*\(|@import|(?<![-\w])content\s*:", css, re.I):
        raise ValueError("CSS url/import/content are forbidden")

    pages = soup.select(".page")
    if not 1 <= len(pages) <= limits["max_pages"]:
        raise ValueError("Invalid number of .page containers")
    if any(p.find_parent(class_="page") for p in pages):
        raise ValueError("Page containers cannot be nested")
    allowed = set(list_paths(spec["fields"]))
    seen: set[str] = set()
    result = []
    global_values: dict[str, str] = {}
    for page in pages:
        width = int(str(page["data-width"]))
        height = int(str(page["data-height"]))
        if min(width, height) < 100 or (
            width * height > limits["max_page_pixels"]
        ):
            raise ValueError("Invalid page dimensions")
        values = {}
        ids = []
        for node in page.select("[id]"):
            raw_id = str(node["id"])
            if raw_id in seen:
                raise ValueError(f"Duplicate HTML id: {raw_id}")
            seen.add(raw_id)
            if raw_id.startswith("layout-"):
                continue
            path = re.sub(r"__[2-9]\d*$|__1\d+$", "", raw_id)
            canonical = re.sub(r"\[\d+\]", "[]", path)
            if canonical not in allowed:
                raise ValueError(f"Unknown field id: {raw_id}")
            if node.select("[id]:not([id^='layout-'])"):
                raise ValueError(f"Nested field id: {raw_id}")
            text = " ".join(node.get_text().split())
            if not text:
                raise ValueError(f"Empty field: {raw_id}")
            if path in global_values and global_values[path] != text:
                raise ValueError(f"Conflicting repeated field: {path}")
            values[path] = global_values[path] = text
            ids.append(raw_id)
        if not values:
            raise ValueError("Each page must contain annotated fields")
        result.append(
            {"width": width, "height": height, "values": values, "ids": ids}
        )
    for node in soup.select("[id]"):
        if node.find_parent(class_="page") is None and not str(
            node["id"]
        ).startswith("layout-"):
            raise ValueError("Field outside a .page container")
    present = {re.sub(r"\[\d+\]", "[]", k) for k in global_values}
    missing = set(spec["required"]) - present
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")
    for collection in {p.split("[]")[0] for p in allowed if "[]" in p}:
        pattern = re.compile(re.escape(collection) + r"\[(\d+)\]")
        indexes = {int(m[1]) for k in global_values if (m := pattern.match(k))}
        if indexes and indexes != set(range(max(indexes) + 1)):
            raise ValueError(f"Non-contiguous array indexes: {collection}")
    return str(soup), result


def parse_decimal(value: str) -> Decimal:
    text = re.sub(r"\s", "", value).replace(",", ".")
    number = Decimal(text)
    if not number.is_finite():
        raise ValueError("Non-finite number")
    return number


def check_values(fields: dict, checks: list[dict]) -> None:
    def compare(actual: Decimal, expected: Decimal) -> None:
        expected = expected.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if actual != expected:
            raise ValueError(f"Arithmetic mismatch: {actual} != {expected}")

    try:
        for check in checks:
            if check["type"] == "product":
                for row in fields[check["collection"]]:
                    keys = [*check["factors"], check["result"]]
                    if all(row.get(k) for k in keys):
                        product = Decimal(1)
                        for key in check["factors"]:
                            product *= parse_decimal(row[key])
                        compare(parse_decimal(row[check["result"]]), product)
            elif check["type"] == "sum":
                rows = fields[check["collection"]]
                if (
                    fields.get(check["result"])
                    and rows
                    and all(row.get(check["field"]) for row in rows)
                ):
                    total = sum(
                        (parse_decimal(r[check["field"]]) for r in rows),
                        Decimal(0),
                    )
                    compare(parse_decimal(fields[check["result"]]), total)
            elif check["type"] == "equal":
                left, right = fields[check["left"]], fields[check["right"]]
                if left and right:
                    compare(parse_decimal(left), parse_decimal(right))
            else:
                raise ValueError(f"Unknown check: {check['type']}")
    except InvalidOperation as error:
        raise ValueError("Invalid numeric field") from error


def make_target(spec: dict, page: dict) -> dict:
    return {
        "gt_parse": {
            "elements": [
                {
                    "class": spec["document_type"],
                    "bbox": [0, 0, page["width"], page["height"]],
                    "fields": build_fields(spec["fields"], page["values"]),
                }
            ]
        }
    }
