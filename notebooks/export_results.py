"""Export numeric test statistics from the local experiment archive."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from paired_analysis import CRITICAL, aggregate_metrics, document_stats


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(results: Path, output: Path) -> None:
    metrics_path = results / "metric-protocol-20261122/metrics.json"
    protocol_path = results / "paired-bootstrap-20261122/protocol.json"
    cost_path = results / "generation-cost-20261122/costs.json"
    metrics, protocol, cost = map(read_json, (metrics_path, protocol_path, cost_path))
    for key in ("dataset_sha256", "prompt_sha256"):
        assert metrics[key] == protocol[key], key

    fields = metrics["fixed_fields"]
    runs = list(metrics["runs"])
    names = [row["file_name"] for row in metrics["runs"]["base"]["documents"]]
    family_by_name = {
        name: i for i, family in enumerate(protocol["clusters"]) for name in family
    }
    assert sorted(names) == sorted(family_by_name)
    conflicts = {name for family in protocol["conflicting_clusters"] for name in family}

    stats, schema_valid, parsed, unknown = [], [], [], []
    for run in metrics["runs"].values():
        source = Path(run["source_directory"])
        archive_root = next(parent for parent in source.parents if parent.name == "results")
        path = results / source.relative_to(archive_root) / "predictions.jsonl"
        assert sha256(path) == run["predictions_sha256"], path
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert [row["file_name"] for row in rows] == names
        assert [row["file_name"] for row in run["documents"]] == names
        stats.append([document_stats(row["target"], row["prediction"], fields) for row in rows])
        docs = run["documents"]
        schema_valid.append([row["strict_schema_valid"] for row in docs])
        parsed.append([row["legacy_json_object_valid"] for row in docs])
        unknown.append([len(row["unknown_key_occurrences"]) for row in docs])

    keys = ("counts", "extra_fp", "all_exact", "critical_exact", "critical_eligible")
    arrays = {
        key: np.array([[row[key] for row in model] for model in stats], dtype=np.int16)
        for key in keys
    }
    args = [arrays[key] for key in keys]
    scores = aggregate_metrics(np.ones((1, len(names)), dtype=int), *args, {})
    for i, run in enumerate(metrics["runs"].values()):
        np.testing.assert_allclose(
            [scores[key][0, i] for key in ("fixed_macro_f1", "fixed_micro_f1", "micro_f1_with_extras")],
            [run["fixed_macro_f1"], run["fixed_micro"]["f1"], run["micro_with_extra_nonempty_fp"]["f1"]],
        )
        np.testing.assert_allclose(np.mean(schema_valid[i]), run["strict_schema_valid_rate"])

    methods = ["template", "heuristic", "llm_values", "agent_edits"]
    synthetic_dirs = {
        "base": "qwen3-vl-2b-base-same-prompt-20261120-synthetic",
        "template-500": "invoice-lora-20261106-synthetic",
        "heuristic-500": "invoice-lora-semi-agent-repaired-20261115-synthetic",
        "llm-values-500": "invoice-lora-semi-agent-llm-20261117-synthetic",
        "agent-edits-500": "invoice-lora-agent-edits-20261120-synthetic",
    }
    synthetic = []
    for name in runs:
        directory = synthetic_dirs.get(name, f"size-ablation-250-20261121/{name}-synthetic")
        row = read_json(results / directory / "metrics.json")
        assert row["samples"] == 50, name
        synthetic.append([row[k] for k in ("json_valid_rate", "macro_field_f1", "micro_field_f1")])

    np.savez_compressed(
        output,
        **arrays,
        runs=runs,
        fields=fields,
        critical_fields=CRITICAL,
        family=[family_by_name[name] for name in names],
        conflict=[name in conflicts for name in names],
        strict_schema_valid=schema_valid,
        legacy_json_valid=parsed,
        legacy_macro_f1=[row["legacy_macro_f1"] for row in metrics["runs"].values()],
        legacy_macro_field_count=[row["legacy_macro_field_count"] for row in metrics["runs"].values()],
        unknown_keys=unknown,
        synthetic=synthetic,
        field_groups=[next(group for group, keys in protocol["field_groups"].items()
                           if field in keys) for field in fields],
        generation_stage_calls=[cost["stages"][method]["api_calls"] for method in methods],
        generation_first_pass=[cost["stages"][method]["first_pass_rate"]
                               if cost["stages"][method]["first_pass_rate"] is not None else np.nan
                               for method in methods],
        generation_logged_seconds=[cost["stages"][method]["observed_operation_seconds"]
                                    if cost["stages"][method]["observed_operation_seconds"] is not None else np.nan
                                    for method in methods],
        bootstrap_seed=protocol["seed"],
        generation_pool_size=cost["accepted_pool_per_method"],
        generation_calls=[cost["cumulative"][method]["api_calls"] for method in methods],
        dataset_sha256=metrics["dataset_sha256"],
        prompt_sha256=metrics["prompt_sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "notebooks/real90.npz")
    args = parser.parse_args()
    export(args.results, args.output)
