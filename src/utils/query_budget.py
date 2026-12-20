"""Per-search model-row accounts. Create a fresh ledger for each model and factual."""

from collections import Counter

import numpy as np


class PhaseLimit(Exception):
    """A whole predicate batch cannot fit in its phase."""


def allocations(method, scenario=False, generation_budget=7500):
    search = 4 * generation_budget // 5
    cleanup = generation_budget - search
    if method == "pareto":
        return {"search": generation_budget, "audit": 2500}
    if method == "robust":
        final = 5 * (32 if scenario else 1)
        return {
            "search": search,
            "refine": cleanup - final,
            "final": final,
            "audit": 2500,
        }
    if method in {"adaptive", "causal"}:
        return {"search": search, "refine": cleanup, "audit": 2500}
    raise ValueError(f"Unknown budget profile {method}")


class QueryLedger:
    def __init__(self, predict, features, limits, *, proposal_multiplier=100):
        self.predict = predict
        self.features = tuple(features)
        self.limits = dict(limits)
        self.cache = {}
        self.rows = Counter()
        self.requested = Counter()
        self.hits = Counter()
        self.calls = Counter()
        self.attempts = 0
        self.attempt_limit = proposal_multiplier * sum(
            v for k, v in limits.items() if k != "audit"
        )

    def proposal(self):
        if self.attempts >= self.attempt_limit:
            raise PhaseLimit("decoded-proposal cap")
        self.attempts += 1

    def cached(self, key: tuple, phase: str) -> float:
        """Charge a semantic cache request without invoking the model."""
        value = self.cache[key]
        self.requested[phase] += 1
        self.hits[phase] += 1
        return value

    def probabilities(self, records, phase):
        """Audit and final-check rows bypass search caches for independent rechecks."""
        keys = [tuple(record[n] for n in self.features) for record in records]
        self.requested[phase] += len(keys)
        fresh = phase in {"audit", "final"}
        missing = records if fresh else []
        unseen = {}
        if not fresh:
            for key, record in zip(keys, records):
                if key not in self.cache:
                    unseen[key] = record
            missing = list(unseen.values())
        if len(missing) > self.limits[phase] - self.rows[phase]:
            raise PhaseLimit(phase)
        if missing:
            prob, _ = self.predict(missing)
            self.rows[phase] += len(missing)
            self.calls[phase] += 1
            if fresh:
                return np.asarray(prob)
            self.cache.update(zip(unseen, prob, strict=True))
        self.hits[phase] += len(keys) - len(missing)
        return np.array([self.cache[key] for key in keys])
