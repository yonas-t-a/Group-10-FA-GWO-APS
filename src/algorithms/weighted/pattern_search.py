"""One direction per APS visit, with a persistent anchor until success or retirement."""

from collections import Counter
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from src.evaluation.actionability import allowed

from .config import Settings
from .evaluator import Candidate
from .representation import Domain


class Move(NamedTuple):
    values: dict
    kind: str


def poll(domain: Domain, anchor: dict, mesh: float, rng) -> Iterator[Move]:
    active = []
    for name in domain.fields:
        s = domain.g.specs[name]
        value = anchor[name]
        original = domain.x[name]
        levels = s.get("levels")
        if levels:
            kind = "ordinal" if s.get("ordinal") else "nominal"
            choices = levels
        else:
            lo, hi = s["bounds"]
            kind = "continuous" if s["precision"] else "integer"
            step = mesh * (hi - lo) if s["precision"] else 1
            choices = [value - step, value + step]
            if s["precision"] and abs(value - original) > s["tol"]:
                active.append(name)
        if original != value:
            yield Move(
                anchor | {name: original},
                "continuous_restore" if kind == "continuous" else "restore",
            )
        for v in choices:
            if v != value and v != original and allowed(s, original, v):
                yield Move(anchor | {name: v}, kind)
    # An independent isotropic direction and its negative on the active continuous face.
    if len(active) >= 2:
        direction = rng.normal(size=len(active))
        direction /= np.linalg.norm(direction)
        for sign in (1, -1):
            z = anchor.copy()
            for n, u in zip(active, direction):
                lo, hi = domain.g.specs[n]["bounds"]
                z[n] = float(anchor[n] + sign * mesh * u * (hi - lo))
            yield Move(z, "refinement")


def sufficient(
    candidate: Candidate, anchor: Candidate, kind: str, mesh: float, cfg: Settings
) -> bool:
    if candidate.rank[:2] != anchor.rank[:2]:
        return candidate.rank[:2] < anchor.rank[:2]
    if candidate.rank >= anchor.rank:
        return False
    margin = (
        cfg.sufficient_decrease_coefficient * mesh**2
        if kind in ("continuous", "continuous_restore", "refinement")
        else cfg.discrete_acceptance_tolerance
    )
    return candidate.score.total < anchor.score.total - margin


class PatternSearch:
    def __init__(self, domain: Domain, cfg: Settings, rng):
        self.domain, self.cfg, self.rng = domain, cfg, rng
        self.anchor = None
        self.retired = set()
        self.mesh = cfg.initial_mesh
        self.counts = Counter()
        self.evaluated = Counter()
        self.reason = "idle"
        self.pending = None

    def begin(self, anchor: Candidate):
        self.anchor = anchor
        self.directions = poll(self.domain, anchor.values, self.mesh, self.rng)
        self.pending = next(self.directions, None)
        self.reason = "polling"

    def finish(self, accepted: Candidate | None):
        if accepted is not None:
            self.counts["accepted"] += 1
            expanded = min(
                self.cfg.maximum_mesh, self.mesh * self.cfg.mesh_expansion_factor
            )
            self.counts["expansions"] += int(expanded > self.mesh)
            self.mesh = expanded
            if accepted.key in self.retired:
                # This record may improve a different anchor, but its poll is exhausted.
                self.anchor = self.pending = None
                self.reason = "already_retired"
                return
            self.begin(accepted)
            return
        self.pending = next(self.directions, None)
        if self.pending is not None:
            return
        self.counts["unsuccessful"] += 1
        self.counts["contractions"] += 1
        self.mesh *= self.cfg.mesh_contraction_factor
        if self.mesh < self.cfg.minimum_mesh:
            self.retired.add(self.anchor.key)
            self.counts["retirements"] += 1
            self.anchor = None
            self.reason = "minimum_mesh"
        else:
            self.begin(self.anchor)

    def advance(self, evaluator):
        if self.pending is None:
            self.finish(None)
            return None
        move = self.pending
        candidate = evaluator.evaluate(
            move.values, "aps", self.anchor, fixed_support=move.kind == "refinement"
        )
        self.evaluated[move.kind] += 1
        accepted = sufficient(candidate, self.anchor, move.kind, self.mesh, self.cfg)
        evaluator.record(candidate, "aps", accepted)
        self.finish(candidate if accepted else None)
        return candidate if accepted else None

    def stop(self, reason: str):
        if self.pending is not None:
            self.counts["incomplete"] += 1
            self.reason = reason
        return dict(
            mesh=self.mesh,
            reason=self.reason,
            anchor=self.anchor.key if self.anchor else None,
            pending=self.pending.kind if self.pending else None,
            evaluated=dict(self.evaluated),
            **self.counts
        )
