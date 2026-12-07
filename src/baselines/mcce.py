"""Decision-conditioned MCCE using the original mccepy CART and sampling code."""

from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys
import subprocess

import numpy as np
import pandas as pd

from src.evaluation.metrics import run_attempt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".upstream/mccepy"))


REVISION = "63e4fa38b3fe2506710104b96d2a2f34c665e70e"
DECISION = "__desired_decision"
DEFAULT_K = 1000


def official_mcce():
    checkout = ROOT / ".upstream/mccepy"
    rev = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != REVISION:
        raise RuntimeError(
            "Run ./reproduce.sh setup to install the pinned MCCE checkout"
        )
    from mcce.mcce import MCCE

    return MCCE


class McceAdapter:
    def __init__(self, dataset, k=DEFAULT_K):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        self.ds, self.k = dataset, k
        self.names = dataset.g.names
        self.categories = {
            n: s["levels"] for n, s in dataset.g.specs.items() if s.get("levels")
        }
        self.numeric = [n for n in self.names if n not in self.categories]
        self.minimum = dataset.train[self.numeric].min()
        self.scale = (dataset.train[self.numeric].max() - self.minimum).replace(0, 1)
        fixed = [n for n in self.names if dataset.g.specs[n]["immutable"]] + [DECISION]
        # Native distance uses one mismatch per categorical column. Each column
        # is a complete semantic category even when it has more than two levels.
        self.schema = SimpleNamespace(
            continuous=self.numeric,
            categorical=list(self.categories),
            immutables=fixed,
            immutables_encoded=fixed,
            categorical_encoded=list(self.categories),
            target=DECISION,
            encoder=SimpleNamespace(get_feature_names=list),
        )
        self.times = dict(
            modeling_seconds=None, generation_seconds=None, postprocessing_seconds=None
        )
        self.positive_count = None

    def encode(self, frame):
        out = (frame[self.numeric] - self.minimum) / self.scale
        for n, levels in self.categories.items():
            codes = pd.Categorical(frame[n], categories=levels).codes
            if ((codes < 0) & frame[n].notna()).any():
                raise ValueError(f"Unknown category for {n}")
            out[n] = codes.astype(int)
        return out[self.names]

    def decode(self, frame):
        out = frame[self.numeric] * self.scale + self.minimum
        for n in self.numeric:
            out[n] = out[n].round(self.ds.g.specs[n]["precision"])
        for n, levels in self.categories.items():
            out[n] = frame[n].astype(int).map(dict(enumerate(levels)))
        return out[self.names]

    def prepare(self, predict):
        start = perf_counter()
        try:
            train = self.encode(self.ds.train)
            train[DECISION] = predict(self.ds.train)[1]
            types = {
                n: "category" if n in self.categories or n == DECISION else "float64"
                for n in train
            }
            engine = official_mcce()(
                self.schema, SimpleNamespace(predict=None), seed=self.ds.cfg.seed
            )
            engine.fit(train, types)
            if (
                not engine.predictor_matrix.loc[engine.mutable_features, DECISION]
                .eq(1)
                .all()
            ):
                raise RuntimeError(
                    "A mutable-feature tree omitted the decision predictor"
                )
            return engine
        finally:
            self.times["modeling_seconds"] = perf_counter() - start

    def generate(self, predict, state, factual, requested, seed):
        x = self.encode(pd.DataFrame([factual]))
        x[DECISION] = 1
        rng = np.random.get_state()
        start = perf_counter()
        try:
            np.random.seed(seed)
            candidates = state.generate(x, k=self.k)
        finally:
            self.times["generation_seconds"] = perf_counter() - start
            np.random.set_state(rng)
        if not candidates[DECISION].eq(1).all() or len(candidates) != self.k:
            raise RuntimeError("Invalid decision-conditioned Monte Carlo sample")
        start = perf_counter()
        try:
            state.model.predict = lambda rows: predict(self.decode(rows))[0]
            state.postprocess(
                candidates[self.names].copy(),
                x[self.names],
                cutoff=self.ds.cfg.threshold,
            )
            self.positive_count = len(state.cfs_positive)
            outputs = self.decode(state.results_sparse).to_dict("records")
        finally:
            self.times["postprocessing_seconds"] = perf_counter() - start
        for row in outputs:
            yield {"values": row}


def mcce_attempt(
    ds, family, model, instance, factual, *, seed, condition="main", k=DEFAULT_K
):
    adapter = McceAdapter(ds, k)
    result = run_attempt(
        ds,
        family,
        model,
        instance,
        factual,
        "MCCE",
        adapter.generate,
        seed=seed,
        condition=condition,
        configuration=f"mccepy-{REVISION[:12]}-conditioned-K{k}",
        prepare=adapter.prepare,
    )
    result["mcce"] = dict(k=k, unique_favorable=adapter.positive_count, **adapter.times)
    return result
