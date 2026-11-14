import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from .pipeline import Pipeline, load_config


def report_timings(output: Path, count: int) -> dict:
    result: dict[str, Any] = {}
    for stage in ("templates", "documents"):
        records = [
            json.loads(path.read_text())
            for path in output.glob(f"{stage}/*/record.json")
        ]
        times = sorted(r["elapsed_seconds"] for r in records)
        calls = [
            json.loads(line)
            for path in output.glob(f"{stage}/*/*attempts.jsonl")
            for line in path.read_text().splitlines()
        ]
        if not times:
            continue
        result[stage] = {
            "accepted_documents": len(records),
            "api_calls": len(calls),
            "mean_seconds": round(mean(times), 2),
            "p50_seconds": round(median(times), 2),
            "p95_seconds": round(
                times[min(len(times) - 1, int(len(times) * 0.95))], 2
            ),
            "prompt_tokens": sum(
                c.get("usage", {}).get("prompt_tokens", 0) for c in calls
            ),
            "completion_tokens": sum(
                c.get("usage", {}).get("completion_tokens", 0) for c in calls
            ),
        }
    if "documents" in result:
        result["estimated_variant_hours"] = round(
            count * result["documents"]["mean_seconds"] / 3600, 2
        )
        result["estimate_note"] = (
            "Sequential run, accepted-document mean; failed jobs, server "
            "warmup and template extraction are additional."
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["templates", "variants", "all", "stats"]
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--count", type=int)
    parser.add_argument(
        "--limit", type=int, help="Number of sources for templates stage"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    count = args.count if args.count is not None else config["count"]
    if count < 1 or (args.limit is not None and args.limit < 1):
        parser.error("count and limit must be positive")
    if args.limit is not None and args.stage != "templates":
        parser.error("--limit applies only to templates")
    if args.stage == "stats":
        print(json.dumps(report_timings(config["output"], count), indent=2))
        return
    pipeline = Pipeline(config)
    try:
        success = pipeline.run(args.stage, count, args.limit)
    finally:
        pipeline.close()
    print(json.dumps(report_timings(config["output"], count), indent=2))
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
