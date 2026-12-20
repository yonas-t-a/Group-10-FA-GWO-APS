"""Bind Phase 3 semantic records to the shared geometry and frozen predictors."""

import json

import pandas as pd

from src.evaluation.prediction import Dataset, Protocol, frozen

from .benchmarks import (
    CATEGORIES,
    DATA,
    NEW,
    REPORT,
    ROOT,
    SETTINGS,
    UTILIZATION,
    memberships,
    records,
    sha,
)

COHORTS = {"development": "validation", "experimental": "test"}


def new_specs(train):
    specs = {}
    for field in train:
        ratio = field in (UTILIZATION, "DebtRatio")
        precision = 9 if ratio else 2 if field == "MonthlyIncome" else 0
        spec = dict(
            immutable=not ratio,
            protected=field in ("sex", "race", "age"),
            ordinal=False,
            precision=precision,
            tol=1e-9 if not ratio else 1e-10,
            direction="decrease_only" if ratio else "either",
        )
        if field in CATEGORIES:
            spec["levels"] = sorted(train[field].unique().tolist())
        else:
            spec["bounds"] = (float(train[field].min()), float(train[field].max()))
        specs[field] = spec
    return specs


def dataset(name, frame, split):
    if name in NEW:
        specs = new_specs(frame.loc[split.eq("train")].drop(columns="target"))
        meta = dict(
            specs=specs, protected=[k for k, v in specs.items() if v["protected"]]
        )
    else:
        meta = frame.attrs["legacy_rules"]
    ds = Dataset(
        name, frame.reset_index(), meta, Protocol(), check_reserved=name not in NEW
    )
    if name not in NEW:
        ds.enable_declared_rules()
    return ds


def checked_model(ds, family):
    path = ROOT / "models" / ds.name / family / "model.joblib"
    info = json.loads(path.with_name("configuration.json").read_text())
    if ds.name in NEW:
        expected = info["model_sha256"]
    else:
        expected = json.loads((ROOT / "configs/frozen-inputs.json").read_text())[
            str(path.relative_to(ROOT))
        ]
    if sha(path) != expected or info["threshold"] != SETTINGS["threshold"]:
        raise ValueError(f"Unexpected model or threshold for {path}")
    model = frozen(ds, family)
    if list(model.feature_names_in_) != ds.g.names or set(model.classes_) != {0, 1}:
        raise ValueError(f"Incompatible classifier {path}")
    return model, info


def manifest(name, cohort):
    return DATA / "factual_instances" / cohort / f"{name}.csv"


def load_cohort(name, family, cohort):
    frame = records(name)
    split = memberships(name, frame)
    ds = dataset(name, frame, split)
    path = manifest(name, cohort)
    hashes = json.loads((REPORT / "checksums.json").read_text())
    for source in (
        path,
        DATA / f"splits/{name}.csv",
        ROOT / "models" / name / family / "model.joblib",
        ROOT / "models" / name / family / "configuration.json",
        DATA / "metadata/phase3.json",
    ):
        if sha(source) != hashes[str(source.relative_to(ROOT))]:
            raise ValueError(f"Frozen input changed: {source}")
    model, _ = checked_model(ds, family)
    facts = pd.read_csv(path, index_col="instance_id", float_precision="round_trip")
    if (
        not facts.index.is_unique
        or not split.loc[facts.index].eq(COHORTS[cohort]).all()
        or not facts[["lr_probability_favorable", "mlp_probability_favorable"]]
        .lt(0.5)
        .all()
        .all()
    ):
        raise ValueError("Invalid cohort")
    return ds, model, facts[ds.g.names]
