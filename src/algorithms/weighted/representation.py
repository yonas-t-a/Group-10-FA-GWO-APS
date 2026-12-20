"""Gated semantic coordinates and normalized numerical keys."""

import numpy as np


class Domain:
    def __init__(self, geometry, factual: dict):
        self.g, self.x = geometry, factual
        self.fields = {}
        self.size = 0
        for n, s in geometry.specs.items():
            levels = s.get("levels")
            if s["immutable"] or (
                len(levels) < 2 if levels else not geometry.ranges[n]
            ):
                continue
            self.fields[n] = self.size
            self.size += 1 + (len(levels) if levels else 1)

    def encode(self, record: dict) -> np.ndarray:
        vector = np.zeros(self.size)
        for n, i in self.fields.items():
            spec = self.g.specs[n]
            vector[i] = record[n] != self.x[n]
            if spec.get("levels"):
                vector[i + 1 + spec["levels"].index(record[n])] = 1
            else:
                lo, hi = spec["bounds"]
                vector[i + 1] = (record[n] - lo) / (hi - lo)
        return vector.clip(0, 1)

    def decode(self, vector: np.ndarray) -> dict:
        z = self.x.copy()
        for n, i in self.fields.items():
            if vector[i] < 0.5:
                continue
            spec = self.g.specs[n]
            levels = spec.get("levels")
            if levels:
                z[n] = levels[vector[i + 1 : i + 1 + len(levels)].argmax()]
            else:
                lo, hi = spec["bounds"]
                z[n] = round(float(lo + vector[i + 1] * (hi - lo)), spec["precision"])
        return z
