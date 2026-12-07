"""Verify the portable snapshot and its model/data lineage without starting any trials."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments.report_data import METRICS, reserved
from experiments.run import inputs
from src.utils.records import CONFIG, ROOT, VARIANTS, result_path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(results=ROOT / "results"):
    inventory = pd.read_csv(results / "evidence/inventory.csv")
    assert inventory.file.is_unique
    assert set(inventory.file) == {
        str(p.relative_to(results))
        for folder in ("main", "ablation", "supplementary")
        for p in (results / folder).rglob("*.csv")
    }
    n = 0
    groups = {d: reserved(d) for d in CONFIG["datasets"]}
    frozen_hashes = json.loads((ROOT / "configs/frozen-inputs.json").read_text())
    for path, expected in frozen_hashes.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen input hash mismatch: {path}")
    for r in inventory.itertuples():
        path = results / r.file
        assert r.seed in CONFIG["planned_seeds"]
        assert path == result_path(
            results, r.dataset, r.classifier, r.method, r.condition, r.seed
        )
        assert digest(path) == r.sha256, path
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == r.rows and len({x["instance_id"] for x in rows}) == r.rows
        pool = groups[r.dataset][
            : 3 if r.method in VARIANTS else 10 if r.condition != "main" else None
        ]
        for x in rows:
            assert (
                x["dataset"],
                x["classifier"],
                x["method"],
                x["condition"],
                int(x["seed"]),
            ) == (r.dataset, r.classifier, r.method, r.condition, r.seed)
            assert x["instance_id"] in pool and (r.method != "NICE" or r.seed == 1)
            if r.condition != "stability":
                assert (
                    int(x["queries"])
                    <= int(x["budget"])
                    == CONFIG["generation_budget"][r.dataset]
                )
                assert int(x["actionable"]) <= int(x["validity"])
        n += r.rows
    assert (
        n
        == json.loads((results / "evidence/snapshot.json").read_text())["unique_trials"]
    )
    for d in CONFIG["datasets"]:
        split = pd.read_csv(ROOT / f"data/splits/{d}.csv").set_index(
            "instance_id", verify_integrity=True
        )
        assert split.loc[groups[d], "split"].eq("test").all()
        meta = json.loads((ROOT / f"data/metadata/{d}/preprocessing.json").read_text())
        for name, expected in meta["input_sha256"].items():
            assert digest(ROOT / "data/raw" / name) == expected
        for f in CONFIG["classifiers"]:
            inputs(d, f)
    for name in ("logistic-regression", "multilayer-perceptron"):
        df = pd.read_csv(results / f"tables/{name}.csv", keep_default_na=False)
        assert list(df.columns) == ["dataset", "method", *METRICS.values()]
        assert set(df[["dataset", "method"]].itertuples(index=False, name=None)) == {
            (d, m) for d in groups for m in CONFIG["methods"]
        }
        assert len(df) == 12
    print(
        f"Verified six frozen pipelines, {sum(map(len,groups.values()))} held-out factuals, {len(inventory)} per-seed CSVs and {n} trial records."
    )


if __name__ == "__main__":
    verify()
