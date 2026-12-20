"""Common semantic geometry, independent constraints and frozen prediction access."""

from dataclasses import dataclass
from itertools import combinations
import json
from numbers import Real
import re

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.neighbors import LocalOutlierFactor

from src.preprocessing.prepare_data import ROOT, active_dataset_inputs
from src.evaluation import loan_constraints as loan_interface
from src.evaluation.actionability import violations as declared_violations


@dataclass(frozen=True)
class Protocol:
    threshold: float = 0.5
    desired: int = 1
    knn: int = 5
    lof: int = 20
    reference_cap: int = 1024
    local_samples: int = 100
    alternatives: int = 5
    perturbations: int = 5
    radius: float = 0.1
    eps: float = 1e-8
    seed: int = 42
    budget: int = 10000
    checkpoints: tuple = (100, 500, 1000, 2000, 5000, 10000)
    min_group: int = 2


class Geometry:
    """L1 embedding of mixed Gower contributions; nominal mismatch costs one."""

    def __init__(self, specs, train):
        self.specs = specs
        self.names = list(specs)
        self.ranges = {
            n: train[n].max() - train[n].min()
            for n, s in specs.items()
            if not s.get("levels")
        }

    def changed(self, x, z):
        return [
            n
            for n, s in self.specs.items()
            if (x[n] != z[n] if s.get("levels") else abs(x[n] - z[n]) > s["tol"])
        ]

    def encode(self, frame):
        blocks = []
        for n, s in self.specs.items():
            col = frame[n]
            levels = s.get("levels")
            if levels:
                codes = pd.Categorical(col, categories=levels).codes
                if ((codes < 0) & col.notna()).any():
                    raise ValueError(f"Unknown or missing {n}")
                block = (
                    codes[:, None] / max(1, len(levels) - 1)
                    if s.get("ordinal")
                    else np.eye(len(levels) + 1)[codes] / 2
                )
            else:
                span = self.ranges[n]
                block = (
                    col.to_numpy(float)[:, None] / span
                    if span
                    else np.zeros((len(col), 1))
                )
            blocks.append(block)
        return np.column_stack(blocks)

    def distance(self, x, z):
        a, b = self.encode(pd.DataFrame([x, z]))
        return np.abs(a - b).sum() / len(self.names)


class Reference:
    def __init__(self, geometry, train, labels, cfg):
        self.g, self.cfg = geometry, cfg
        complete = train.dropna()

        def sample(frame):
            return frame.sample(
                min(cfg.reference_cap, len(frame)), random_state=cfg.seed
            )

        self.local = complete
        self.target = geometry.encode(
            sample(complete.loc[labels.loc[complete.index].eq(cfg.desired)])
        )
        ref = geometry.encode(sample(complete))
        self.lof = None
        if len(ref) > cfg.lof:
            self.lof = LocalOutlierFactor(
                n_neighbors=cfg.lof, novelty=True, metric="manhattan", algorithm="brute"
            ).fit(ref / len(geometry.names))

    def scores(self, z):
        point = self.g.encode(pd.DataFrame([z]))
        distances = cdist(point, self.target, "cityblock")[0] / len(self.g.names)
        k = self.cfg.knn
        return (
            np.partition(distances, k - 1)[:k].mean() if len(distances) >= k else None,
            -self.lof.score_samples(point / len(self.g.names))[0] if self.lof else None,
        )

    def neighborhood(self, x):
        # Empirical local draws are complete, observed feature combinations.
        distances = cdist(
            self.g.encode(pd.DataFrame([x])), self.g.encode(self.local), "cityblock"
        )[0]
        order = np.argsort(distances, kind="stable")
        pool = order[distances[order] > 0][: 5 * self.cfg.local_samples]
        rng = np.random.default_rng(self.cfg.seed)
        return self.local.iloc[
            rng.choice(pool, min(len(pool), self.cfg.local_samples), replace=False)
        ]


class Dataset:
    declared_rules = False
    coupled_checks = ()

    def __init__(self, name, raw, meta, cfg, *, check_reserved=True):
        self.name, self.cfg = name, cfg
        split = (
            pd.read_csv(ROOT / f"data/splits/{name}.csv").set_index("instance_id").split
        )
        train = raw.set_index("instance_id").loc[split[split == "train"].index]
        folder = ROOT / "models" / name / "lr"
        names = json.loads((folder / "configuration.json").read_text())[
            "input_features"
        ]
        self.train = train[names]
        self.train_labels = train.target
        self.protected = meta["protected"]
        if "specs" in meta:
            if list(meta["specs"]) != names:
                raise ValueError("Semantic and classifier feature orders differ")
            self.g = Geometry(meta["specs"], self.train)
            self.config = None
            self.ref = Reference(self.g, self.train, self.train_labels, cfg)
            self.declared_rules = True
            return
        if check_reserved:
            factfile = {
                "german_credit": "german_credit",
                "adult": "adult",
                "loan_scm": "loan_scm",
                "synthetic_causal": "synthetic",
            }[name]
            ids = pd.read_csv(
                ROOT / f"data/factual_instances/{factfile}_factual.csv",
                usecols=["instance_id"],
            ).instance_id
            if not ids.is_unique or not split.loc[ids].eq("test").all():
                raise ValueError("Reserved rows overlap model development or repeat")
        base = ROOT / "data/metadata" / name
        specs = {}
        self.config = None
        if name == "loan_scm":
            self.config = json.loads((base / "dataset_metadata.json").read_text())
            self.noise = pd.read_csv(
                ROOT / "data/raw/loan_scm_exogenous_variables.csv",
                float_precision="round_trip",
            ).set_index("instance_id", verify_integrity=True)
            self.g = Geometry(loan_interface.specifications(self.train), self.train)
            self.ref = Reference(self.g, self.train, train.target, cfg)
            return
        if name == "adult":
            levels = {
                n.replace("-", "_"): v.split(", ")
                for n, v in re.findall(
                    r"^([\w-]+): (.+)\.$", (base / "adult.names").read_text(), re.M
                )
            }
        else:
            levels = {
                n: list(map(int, re.findall(r"^\s*(\d+)\s*:", v, re.M)))
                for n, v in re.findall(
                    r"\$\x60(\w+) = [^\x60]+\x60(.*?)(?=\$\x60|\Z)",
                    (base / "codetable.txt").read_text(),
                    re.S,
                )
            }
        for n in names:
            ordinal = n in meta["ordinal"]
            spec = dict(
                immutable=n in meta["immutable"], ordinal=ordinal, precision=0, tol=1e-9
            )
            if ordinal or n not in meta["numeric"]:
                spec["levels"] = (
                    list(range(1, 17)) if n == "education_num" else levels[n]
                )
            else:
                spec["bounds"] = (train[n].min(), train[n].max())
            spec["protected"] = n in meta["protected"]
            if n in meta.get("directions", {}):
                spec["direction"] = meta["directions"][n]
            if n in meta.get("transitions", {}):
                spec["transitions"] = meta["transitions"][n]
            specs[n] = spec
        self.g = Geometry(specs, self.train)
        self.ref = Reference(self.g, self.train, train.target, cfg)

    def enable_declared_rules(self):
        """Fail closed if the search geometry drifts from the packaged data."""
        path = ROOT / "data/metadata" / self.name / "preprocessing.json"
        metadata = json.loads(path.read_text())
        specs = self.g.specs
        fixed = {n for n, s in specs.items() if s["immutable"]}
        if fixed != set(metadata["immutable_fields"]):
            raise ValueError(f"Immutable fields disagree for {self.name}")
        kinds = metadata["feature_types"]
        for name, spec in specs.items():
            kind = "numerical"
            if spec.get("levels"):
                kind = "ordinal" if spec["ordinal"] else "categorical"
                if not self.train[name].dropna().isin(spec["levels"]).all():
                    raise ValueError(f"Unknown training level for {name}")
            if name not in kinds[kind]:
                raise ValueError(f"Feature type mismatch for {name}")
        if self.name == "loan_scm":
            flags = ("immutable", "directly_actionable", "indirectly_changeable")
            for node in self.config["nodes"]:
                if any(node[k] != specs[node["name"]][k] for k in flags):
                    raise ValueError(f"Loan actionability mismatch for {node['name']}")
        self.declared_rules = True

    def constraints(self, x, z):
        if self.declared_rules:
            issues = declared_violations(self.g, x, z)
            if self.name == "loan_scm" and not issues:
                issues.extend(loan_interface.constraints(x, z))
            if not any(i["category"] in ("domain", "schema") for i in issues):
                for check in self.coupled_checks:
                    issues.extend(check(x, z))
            return issues
        if self.name == "loan_scm":
            return loan_interface.constraints(x, z)
        violations = []

        def add(n, category, reason):
            violations.append(dict(feature=n, category=category, reason=reason))

        if set(z) != set(self.g.names):
            add("*", "schema", "Missing or extra features")
            return violations
        for n, s in self.g.specs.items():
            value = z[n]
            if not np.isscalar(value) or pd.isna(value):
                add(n, "domain", "Missing or non-scalar value")
                continue
            if s.get("levels"):
                if value not in s["levels"]:
                    add(n, "domain", "Unknown category")
                    continue
            else:
                if (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, Real)
                    or not np.isfinite(value)
                ):
                    add(n, "domain", "Expected finite number")
                    continue
                lo, hi = s["bounds"]
                if (
                    not lo <= value <= hi
                    or round(float(value), s["precision"]) != value
                ):
                    add(n, "domain", "Outside bounds or precision")
                if not self.g.ranges[n] and value != x[n]:
                    add(n, "constant", "Changed constant training feature")
            if value == x[n]:
                continue
            if s["immutable"]:
                add(n, "immutable", "Fixed factual value")
            if s.get("transitions") and value not in s["transitions"].get(x[n], []):
                add(n, "transition", "Prohibited transition")
        return violations

    def causal(self, instance, x, z, actions=None):
        if self.name == "loan_scm":
            return loan_interface.causal(self, instance, x, z, actions)
        return "not_applicable", None


class BudgetExceeded(Exception):
    pass


class Predictor:
    """One phase of one attempt. No cache; oversized batches rejected atomically."""

    def __init__(self, model, geometry, cfg, budget=None, observe=None):
        self._model, self.g, self.cfg = model, geometry, cfg
        self.budget, self.observe = budget, observe
        self.rows = self.calls = 0

    def predict(self, records):
        frame = pd.DataFrame([records] if isinstance(records, dict) else records)
        if not frame.columns.is_unique or set(frame) != set(self.g.names):
            raise ValueError("Expected all semantic feature names exactly once")
        frame = frame[self.g.names]
        self.g.encode(frame)  # reject missing/unknown categorical inputs
        for n in self.g.ranges:
            if (
                not pd.api.types.is_numeric_dtype(frame[n])
                or not np.isfinite(frame[n]).all()
            ):
                raise ValueError(f"Expected finite numeric {n}")
        return self._predict_frame(frame)

    def predict_single(self, records):
        """Validate a single semantic row without constructing a Gower embedding."""
        if not isinstance(records, list) or len(records) != 1:
            return self.predict(records)
        record = records[0]
        if record.keys() != self.g.specs.keys():
            raise ValueError("Expected all semantic feature names exactly once")
        for name, spec in self.g.specs.items():
            value = record[name]
            if spec.get("levels"):
                if value not in spec["levels"]:
                    raise ValueError(f"Unknown category for {name}")
            elif not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"Expected finite numeric {name}")
        return self._predict_frame(pd.DataFrame(records, columns=self.g.names))

    def _predict_frame(self, frame):
        if self.budget is not None and self.rows + len(frame) > self.budget:
            raise BudgetExceeded("Batch exceeds remaining row budget")
        (col,) = np.flatnonzero(self._model.classes_ == self.cfg.desired)
        p = self._model.predict_proba(frame)[:, col]
        start = self.rows
        self.rows += len(p)
        self.calls += 1
        if self.observe:
            self.observe(start, frame, p)
        return p, (p >= self.cfg.threshold).astype(int)


def datasets(cfg=Protocol()):
    for name, raw, meta in active_dataset_inputs():
        yield Dataset(name, raw, meta, cfg), meta


def frozen(dataset, family):
    if family not in ("lr", "mlp"):
        raise ValueError(family)
    return joblib.load(ROOT / "models" / dataset.name / family / "model.joblib")
