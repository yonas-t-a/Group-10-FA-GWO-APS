"""Exact mixed Gower components in semantic feature order."""

from time import perf_counter
from typing import NamedTuple

import numpy as np
import pandas as pd

from .config import Settings


class Score(NamedTuple):
    proximity: float
    manifold: float
    sparsity: int
    total: float


class References:
    """Model-independent training data. Columns are contiguous for coordinate updates."""

    def __init__(self, geometry, frame: pd.DataFrame):
        if frame.empty:
            raise ValueError("No complete target-class training references")
        self.training = frame
        self.names = tuple(geometry.names)
        self.codes = {}
        columns, nominal, spans, tolerances = [], [], [], []
        for j, name in enumerate(self.names):
            spec = geometry.specs[name]
            levels = spec.get("levels")
            column = frame[name]
            nominal.append(bool(levels) and not spec.get("ordinal"))
            if levels:
                mapping = {value: i for i, value in enumerate(levels)}
                self.codes[j] = mapping
                column = column.map(mapping)
                spans.append(max(1, len(levels) - 1))
                tolerances.append(0)
            else:
                spans.append(geometry.ranges[name] or np.inf)
                tolerances.append(spec["tol"])
            columns.append(column.to_numpy(dtype=float))
        self.matrix = np.stack(columns)
        if not np.isfinite(self.matrix).all():
            raise ValueError("Unknown or missing reference values")
        self.nominal = np.array(nominal, dtype=bool)
        self.spans = np.array(spans)
        self.tol = np.array(tolerances)

    @classmethod
    def observed(cls, ds):
        return cls(ds.g, ds.train.loc[ds.train_labels.eq(ds.cfg.desired)].dropna())

    def encode(self, record: dict) -> np.ndarray:
        return np.array(
            [
                self.codes[j][record[n]] if j in self.codes else record[n]
                for j, n in enumerate(self.names)
            ],
            dtype=float,
        )


class Objective:
    def __init__(
        self, refs: References, factual: dict, cfg: Settings, *, reference=False
    ):
        self.refs, self.cfg, self.reference = refs, cfg, reference
        self.x = refs.encode(factual)
        self.k = min(cfg.knn_k, refs.matrix.shape[1])
        self.anchor = self.base = None
        self.incremental = 0
        self.seconds = self.distance_seconds = self.knn_seconds = 0.0

    def column(self, j: int, value: float) -> np.ndarray:
        col = self.refs.matrix[j]
        if self.refs.nominal[j]:
            return (col != value).astype(float)
        return np.abs(col - value) / self.refs.spans[j]

    def full(self, z: np.ndarray) -> np.ndarray:
        result = np.zeros(self.refs.matrix.shape[1])
        for j, value in enumerate(z):
            result += self.column(j, value)
        return result

    def distances(self, z: np.ndarray, parent: dict | None) -> np.ndarray:
        if self.reference:
            # Direct feature-by-record formula, independent of the delta path.
            r = self.refs
            diff = np.abs(r.matrix - z[:, None])
            return np.where(r.nominal[:, None], diff != 0, diff / r.spans[:, None]).sum(
                axis=0
            )
        if parent is None:
            return self.full(z)
        old = self.refs.encode(parent)
        if self.anchor is None or not np.array_equal(old, self.anchor):
            self.base = self.full(old)
            self.anchor = old
        changes = np.flatnonzero(old != z)
        if len(changes) != 1:
            return self.full(z)
        self.incremental += 1
        j = changes[0]
        return np.maximum(
            0.0, self.base - self.column(j, old[j]) + self.column(j, z[j])
        )

    def __call__(self, record: dict, parent: dict | None = None) -> Score:
        start = perf_counter()
        z = self.refs.encode(record)
        diff = np.abs(z - self.x)
        proximity = float(
            np.where(self.refs.nominal, diff != 0, diff / self.refs.spans).mean()
        )
        sparsity = int(np.count_nonzero(diff > self.refs.tol))
        distances = self.distances(z, parent)
        middle = perf_counter()
        distances.partition(self.k - 1)
        manifold = float(distances[: self.k].mean() / len(z))
        end = perf_counter()
        self.distance_seconds += middle - start
        self.knn_seconds += end - middle
        total = (
            proximity + self.cfg.lambda_man * manifold + self.cfg.lambda_spar * sparsity
        )
        self.seconds += perf_counter() - start
        return Score(proximity, manifold, sparsity, total)
