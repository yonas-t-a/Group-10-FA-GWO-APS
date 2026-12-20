"""Export only training rows, development cases and the exact frozen pipelines."""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluation.prediction import Dataset, Geometry, Protocol, Reference
from src.preprocessing.benchmarks import DATASETS, REPORT, ROOT, sha
from src.utils.records import pack


def export(folder: Path):
    from src.preprocessing.phase3 import load_cohort, manifest

    checks = json.loads((REPORT / "checksums.json").read_text())
    if any(sha(ROOT / k) != v for k, v in checks.items()):
        raise ValueError("Task 1 inputs changed")
    evidence = []
    for name in DATASETS:
        ds, _, facts = load_cohort(name, "lr", "development")
        held = pd.read_csv(
            manifest(name, "experimental"), usecols=["instance_id"]
        ).instance_id
        split = pd.read_csv(
            ROOT / f"data/splits/{name}.csv", index_col="instance_id"
        ).split
        if (
            len(facts) != 10
            or not facts.index.intersection(held).empty
            or not split.loc[ds.train.index].eq("train").all()
            or not split.loc[held].eq("test").all()
        ):
            raise ValueError("Invalid split")
        p = folder / "inputs" / name
        p.mkdir(parents=True, exist_ok=True)
        ds.train.assign(target=ds.train_labels).to_csv(p / "training.csv")
        fields = [f"{f}_probability_favorable" for f in ("lr", "mlp")]
        original = pd.read_csv(
            manifest(name, "development"),
            index_col="instance_id",
            float_precision="round_trip",
        )
        facts.join(original[fields]).to_csv(p / "validation.csv")
        (p / "schema.json").write_text(
            pack(dict(specs=ds.g.specs, protected=ds.protected, config=ds.config))
        )
        if ds.config:
            ds.noise.loc[facts.index].to_csv(p / "noise.csv")
        for family in ("lr", "mlp"):
            model = Path("models") / name / family / "model.joblib"
            (folder / model).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / model, folder / model)
        evidence.append(
            dict(
                dataset=name,
                training=len(ds.train),
                validation=len(facts),
                held_excluded=len(held),
                overlap=0,
                development_hash=sha(manifest(name, "development")),
            )
        )
    return evidence


class TrainingDataset(Dataset):
    def __init__(self, folder, name, budget):
        self.name, self.cfg = name, Protocol(budget=budget, checkpoints=(budget,))
        path = folder / "inputs" / name
        schema = json.loads((path / "schema.json").read_text())
        self.protected, self.config = schema["protected"], schema["config"]
        self.train = pd.read_csv(
            path / "training.csv", index_col="instance_id", float_precision="round_trip"
        )
        self.train_labels = self.train.pop("target")
        self.g = Geometry(schema["specs"], self.train)
        self.ref = Reference(self.g, self.train, self.train_labels, self.cfg)
        self.declared_rules = True
        if self.config:
            self.noise = pd.read_csv(
                path / "noise.csv",
                index_col="instance_id",
                float_precision="round_trip",
            )
        self.dev = pd.read_csv(
            path / "validation.csv",
            index_col="instance_id",
            float_precision="round_trip",
        )
        if (
            len(self.dev) != 10
            or not self.dev.index.is_unique
            or not self.dev.index.intersection(self.train.index).empty
        ):
            raise ValueError("Expected the isolated development cohort")
        self.models = {}
        self.errors = {}
        for f in ("lr", "mlp"):
            model = joblib.load(folder / f"models/{name}/{f}/model.joblib")
            if list(model.feature_names_in_) != self.g.names or set(model.classes_) != {
                0,
                1,
            }:
                raise ValueError("Unexpected model schema")
            actual = model.predict_proba(self.dev[self.g.names])[
                :, list(model.classes_).index(1)
            ]
            expected = self.dev[f + "_probability_favorable"].to_numpy()
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
            if not np.all(actual < 0.5):
                raise ValueError("Unexpected positive development factual")
            self.errors[f] = float(abs(actual - expected).max())
            self.models[f] = model
        # Remove the float score columns before reading integer categorical records.
        self.dev = self.dev[self.g.names]
