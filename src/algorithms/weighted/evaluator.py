"""Single per-attempt path from semantic proposals to a protected incumbent."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import inf

from src.evaluation.actionability import project
from src.utils.query_budget import QueryLedger

from .objective import Objective, Score


@dataclass(frozen=True, slots=True)
class Candidate:
    values: dict
    key: tuple
    rank: tuple
    probability: float | None
    shortfall: float
    violations: int
    score: Score | None

    @property
    def feasible(self) -> bool:
        return self.violations == 0 and self.shortfall == 0


class Evaluator:
    def __init__(self, ds, x, predict, refs, cfg, components, reference=False):
        self.ds, self.x, self.cfg, self.components = ds, x, cfg, components
        self.objective = Objective(refs, x, cfg, reference=reference)
        self.ledger = QueryLedger(
            predict,
            ds.g.names,
            cfg.limits(components.restoration),
            proposal_multiplier=cfg.proposal_limit_multiplier,
        )
        self.cache = {}
        self.rejected = 0
        self.queries = Counter()
        self.proposals = Counter()
        self.best = None
        self.history = []
        self.decisions = sha256()
        self.ranking = sha256()

    def evaluate(
        self,
        raw: dict,
        operator: str,
        parent: Candidate | None = None,
        *,
        fixed_support=False
    ) -> Candidate:
        ledger = self.ledger
        ledger.proposal()
        self.proposals[operator] += 1
        z = project(self.ds.g, self.x, raw, syntax_only=self.components.penalty)
        if z.keys() != self.ds.g.specs.keys():
            return self.reject(z, (), 1)
        key = tuple(z[n] for n in self.ds.g.names)
        phase = "refine" if operator == "restoration" else "search"
        cached = self.cache.get(key)
        if fixed_support:
            changed = self.ds.g.changed
            if changed(self.x, z) != changed(self.x, parent.values) or not changed(
                parent.values, z
            ):
                return self.reject(z, key, 1)
        if cached is not None:
            ledger.cached(key, phase)
            return cached
        issues = self.ds.constraints(self.x, z)
        if issues and (
            not self.components.penalty
            or any(i["category"] in ("schema", "domain") for i in issues)
        ):
            return self.reject(z, key, len(issues))
        p = float(ledger.probabilities([z], phase)[0])
        self.queries[operator] += 1
        if not 0 <= p <= 1:
            raise ValueError("Invalid probability")
        score = self.objective(z, parent.values if parent else None)
        gap = max(0.0, self.cfg.threshold - p)
        if self.components.penalty:
            cost = (
                score.total
                + self.cfg.constraint_penalty * len(issues)
                + self.cfg.validity_penalty * gap
            )
            rank = (0, 0, round(cost, 14))
        else:
            rank = (int(gap > 0), gap, round(score.total, 14))
        candidate = Candidate(z, key, rank, p, gap, len(issues), score)
        self.cache[key] = candidate
        if candidate.feasible and (self.best is None or rank < self.best.rank):
            self.best = candidate
            self.history.append((sum(ledger.rows.values()), rank))
        return candidate

    def reject(self, z, key, count) -> Candidate:
        self.rejected += 1
        return Candidate(z, key, (2, inf, inf), None, inf, count, None)

    def record(self, candidate: Candidate, operator: str, accepted: bool):
        # A bounded digest checks the entire proposal/decision sequence across evaluators.
        self.decisions.update(repr((operator, candidate.key, accepted)).encode())
        self.ranking.update(
            repr((*candidate.rank[:2], round(candidate.rank[2], 11))).encode()
        )

    def diagnostics(self) -> dict:
        obj = self.objective
        return dict(
            rows=dict(self.ledger.rows),
            calls=dict(self.ledger.calls),
            hits=dict(self.ledger.hits),
            requested=dict(self.ledger.requested),
            attempts=self.ledger.attempts,
            limits=self.ledger.limits,
            operator_queries=dict(self.queries),
            operators=dict(self.proposals),
            rejected=self.rejected,
            incumbent=self.history,
            decisions=self.decisions.hexdigest(),
            ranking=self.ranking.hexdigest(),
            objective_seconds=obj.seconds,
            gower_seconds=obj.distance_seconds,
            knn_seconds=obj.knn_seconds,
            incremental=obj.incremental,
        )
