"""A single row ledger shared by every method, including its initialization."""

from collections import Counter
from numbers import Real

import numpy as np
import pandas as pd

from src.utils.query_budget import PhaseLimit, QueryLedger


def records(data, geometry):
    if isinstance(data, pd.DataFrame):
        if not data.columns.is_unique:
            raise ValueError("Duplicate features")
        data = data.to_dict("records")
    if isinstance(data, dict):
        data = [data]
    rows = []
    for row in data:
        if row.keys() != geometry.specs.keys():
            raise ValueError("Expected one value per semantic feature")
        for n, s in geometry.specs.items():
            v = row[n]
            if isinstance(v, (bool, np.bool_)):
                raise ValueError(n)
            if s.get("levels"):
                if v not in s["levels"]:
                    raise ValueError(f"Unknown level in {n}")
            elif (
                not isinstance(v, Real)
                or not np.isfinite(v)
                or (not s["precision"] and not float(v).is_integer())
            ):
                raise ValueError(f"Invalid numerical representation in {n}")
        rows.append({n: row[n] for n in geometry.names})
    if not rows:
        raise ValueError("Empty prediction batch")
    return rows


class Oracle:
    def __init__(self, ds, predict):
        self.ledger = QueryLedger(predict, ds.g.names, {"online": ds.cfg.budget})
        self.counts = Counter()
        self.calls = self.rejected = 0
        self.limit = ds.cfg.budget

        def request(data, stage=None):
            rows = records(data, ds.g)
            self.calls += 1
            if self.calls > 100 * self.limit:
                raise RuntimeError("Prediction request cap")
            before = self.rows
            try:
                p = self.ledger.probabilities(rows, "online")
            except PhaseLimit:
                self.rejected += len(rows)
                raise
            self.counts[stage or "search"] += self.rows - before
            return p, (p >= ds.cfg.threshold).astype(int)

        self.request = request

    @property
    def rows(self):
        return self.ledger.rows["online"]

    def report(self, actual, trace=None):
        requested = self.ledger.requested["online"]
        hits = self.ledger.hits["online"]
        calls = self.calls
        phases = self.counts
        if trace:
            if (
                sum(trace["rows"].values()) != actual
                or hits
                or sum(trace["calls"].values()) != self.ledger.calls["online"]
            ):
                raise RuntimeError("Inconsistent weighted ledger")
            requested = sum(trace["requested"].values())
            hits = sum(trace["hits"].values())
            # Weighted evaluations include singleton cache reads.
            calls = requested
            phases = Counter(trace["operator_queries"])
        if (
            actual != self.rows
            or actual > self.limit
            or actual != sum(phases.values())
            or requested != actual + hits + self.rejected
        ):
            raise RuntimeError("Prediction accounting mismatch")
        return dict(
            budget=self.limit,
            requested_rows=requested,
            queries=actual,
            api_calls=calls,
            model_calls=self.ledger.calls["online"],
            cache_hits=hits,
            refused_rows=self.rejected,
            remaining=self.limit - actual,
            exhausted=actual == self.limit,
            batch_refused=bool(self.rejected),
            initialization_rows=phases["initialization"],
            refinement_rows=sum(
                phases[k] for k in ("gradient", "refinement", "aps", "restoration")
            ),
            query_phases=dict(phases),
        )
