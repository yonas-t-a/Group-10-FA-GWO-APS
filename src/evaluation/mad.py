"""Training-only scales shared by the independent audit and Wachter."""

import numpy as np


class MadDistance:
    def __init__(self, geometry, train):
        self.ranks = {}
        self.scales = {}
        for name, spec in geometry.specs.items():
            values = train[name].dropna()
            if spec.get("levels"):
                if not spec.get("ordinal"):
                    self.ranks[name] = None
                    continue
                ranks = {v: i for i, v in enumerate(spec["levels"])}
                self.ranks[name] = ranks
                values = values.map(ranks)
            a = values.to_numpy(float)
            mad = np.median(np.abs(a - np.median(a)))
            self.scales[name] = float(mad or np.ptp(a) or 1)

    def __call__(self, x: dict, z: dict) -> float:
        distance = 0.0
        for n, scale in self.scales.items():
            ranks = self.ranks.get(n)
            a, b = (ranks[x[n]], ranks[z[n]]) if ranks else (x[n], z[n])
            distance += abs(a - b) / scale
        return float(
            distance + sum(x[n] != z[n] for n, r in self.ranks.items() if r is None)
        )
