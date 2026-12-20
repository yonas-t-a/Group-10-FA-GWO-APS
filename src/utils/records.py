"""Shared trial CSV schema for archived runs and independent reproductions."""

import csv
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs/main.json").read_text())
VARIANTS = json.loads((ROOT / "configs/ablation.json").read_text())["variants"]


def slug(name):
    return name.lower().replace("_", "-")


def result_path(root, dataset, classifier, method, condition, seed):
    folder = (
        "ablation"
        if method in VARIANTS
        else "main" if condition == "main" else f"supplementary/{condition}"
    )
    return (
        Path(root)
        / folder
        / f"{slug(dataset)}-{classifier}-{slug(method)}-seed-{seed:02d}.csv"
    )


def json_value(value):
    """Use JSON null for missing semantic values, as in the archived checkpoints."""
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def pack(value):
    return json.dumps(json_value(value), separators=(",", ":"), allow_nan=False)


def flatten(record, dataset, method):
    cfg = record.get("protocol", {})
    row = dict(
        dataset=dataset,
        classifier=record["model"],
        method=method,
        condition=record["condition"],
        instance_id=record["instance_id"],
        seed=record["seed"],
    )
    row.update(json_value(record["metrics"]))
    for field in (
        "configuration",
        "termination",
        "error",
        "original_probability",
        "requested",
        "returned",
        "distinct_actionable",
        "distinct_valid",
        "preparation_seconds",
        "evaluation_seconds",
        "first_delivered_actionable",
        "independent_audit_rows",
    ):
        if field in record:
            row[field] = record[field]
    for field in (
        "factual",
        "representative",
        "queries_by_phase",
        "feature_deletion",
        "optimizer",
    ):
        if field in record:
            row[field] = pack(record[field])
    if cfg:
        row["budget"] = cfg["budget"]
        row["within_budget"] = row[f"success_at_{cfg['budget']}"]
        outputs = record["outputs"]
        row["violating_outputs"] = sum(bool(o["violations"]) for o in outputs)
        checked = [
            o
            for o in outputs
            if o["valid"] and o["causal"] in ("consistent", "inconsistent")
        ]
        row["causal_checked"] = len(checked)
        row["causal_consistent"] = sum(o["causal"] == "consistent" for o in checked)
    return row


def write_rows(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    elif any(row.keys() != set(fields) for row in rows):
        raise ValueError(f"Trial columns differ from the reference header: {path}")
    with NamedTemporaryFile(
        mode="w",
        dir=path.parent,
        prefix=".reproduce-",
        suffix=".tmp",
        delete=False,
        newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(stream.name, path)
