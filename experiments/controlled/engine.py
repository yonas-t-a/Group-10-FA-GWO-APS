"""Instrument the frozen search, sharing its actual step, poll and restore methods."""

from collections import Counter
from dataclasses import asdict
from time import perf_counter

from src.ablation.variants import WEIGHTED_VARIANTS
from src.algorithms.weighted.controller import Controller
from src.algorithms.weighted.evaluator import Evaluator
from src.algorithms.weighted.pattern_search import PatternSearch
from src.algorithms.weighted.search import Search
from src.algorithms.weighted.restoration import restore
from src.evaluation.prediction import Predictor
from src.evaluation.blackbox import Oracle
from src.utils.query_budget import PhaseLimit
from experiments.phase5 import require, FULL
from experiments.tuning_plan import key

PEN, FA, NO, FULL_NAME = WEIGHTED_VARIANTS
PREFIXES = (PEN, FA, NO)
POLICY = "equal-v1-local-linear-reheat"
assert FULL_NAME == FULL


def protocol(cfg):
    return dict(
        policy=POLICY,
        settings=asdict(cfg),
        caps=cfg.limits(True),
        variants={n: c._asdict() for n, c in WEIGHTED_VARIANTS.items()},
        schedule="initial_a*(1-local_rows/local_cap)",
        proposal_cap=cfg.proposal_limit_multiplier * cfg.generation_budget,
    )


class Poll(PatternSearch):
    """Store the initial random state and cursor, not a live Python generator."""

    def begin(self, anchor):
        self.origin = self.rng.bit_generator.state
        self.cursor = 0
        super().begin(anchor)

    def finish(self, accepted):
        if accepted is None:
            self.cursor += 1
        super().finish(accepted)


class Choices(Controller):
    def choose(self, rng, aps):
        choice = super().choose(rng, aps)
        self.draws[choice] += 1
        return choice


class Observed(Evaluator):
    def evaluate(self, raw, operator, parent=None, *, fixed_support=False):
        m = self.counts
        previous = self.ledger.hits.total()
        try:
            child = super().evaluate(raw, operator, parent, fixed_support=fixed_support)
        except PhaseLimit as exc:
            if operator == "restoration" and str(exc) == "refine":
                m["restore_refused"] += 1
            raise
        hit = self.ledger.hits.total() > previous
        changed = child.values != raw
        # A rejected refinement can be support-incompatible yet action-feasible.
        illegal = (
            bool(self.ds.constraints(self.x, raw))
            if changed or child.score is None
            else bool(child.violations)
        )
        m["raw_infeasible"] += int(illegal)
        m["projected"] += int(changed and not self.components.penalty)
        m["syntax_changed"] += int(changed and self.components.penalty)
        if changed:
            m["projection_edits"] += sum(raw[k] != v for k, v in child.values.items())
        m["rejected"] += int(child.score is None)
        if child.score is not None and not hit:
            m["feasible_evaluations"] += int(not child.violations)
            m["favorable_feasible"] += int(child.feasible)
            m["infeasible_evaluations"] += int(bool(child.violations))
        if operator == "restoration":
            m["restore_attempts"] += 1
            m["restore_cached"] += int(hit)
        if operator == "aps":
            self.poll_parent = parent
        return child

    def record(self, child, op, accepted):
        super().record(child, op, accepted)
        if op == "aps" and accepted:
            prev = self.poll_parent
            for k, d in (
                ("shortfall", prev.shortfall - child.shortfall),
                ("objective", prev.score.total - child.score.total),
                ("support", prev.score.sparsity - child.score.sparsity),
            ):
                self.counts[k + "_gain"] += d
                self.counts[k + "_improved"] += int(d > 0)
        if op == "restoration":
            self.counts["restore_accepted" if accepted else "restore_failed"] += 1


class Trial(Search):
    def __init__(self, ds, model, x, refs, cfg, job):
        require(
            job["prefix"] in PREFIXES
            and cfg.threshold == ds.cfg.threshold
            and cfg.generation_budget == ds.cfg.budget
            and not ds.constraints(x, x),
            "Invalid binding",
        )
        self.job = job
        self.online = Predictor(model, ds.g, ds.cfg, ds.cfg.budget)
        self.oracle = Oracle(ds, self.online.predict_single)
        flags = WEIGHTED_VARIANTS[job["prefix"]]
        super().__init__(
            ds, x, self.oracle.request, refs, cfg, flags, int(job["seed"]), False
        )
        self.evaluator = Observed(ds, x, self.oracle.request, refs, cfg, flags)
        self.evaluator.counts = Counter()
        self.ledger = self.evaluator.ledger
        self.ledger.limits = cfg.limits(True)
        self.controller = Choices(cfg)
        self.controller.draws = Counter()
        self.aps = Poll(self.domain, cfg, self.aps.rng)
        self.elapsed = 0.0
        self.stop = None

    def run_stage(self, initial):
        begin = perf_counter()
        try:
            if initial:
                self.initialize(self.evaluator.objective.refs.training, float("inf"))
                if self.exhausted():
                    return "initialization_budget"
                if not self.domain.size:
                    return "fixed_domain"
            while not self.exhausted():
                self.step()
            return "search_budget"
        except PhaseLimit as exc:
            return str(exc)
        finally:
            self.elapsed += perf_counter() - begin

    def first(self):
        require(self.stop is None, "Already initialized")
        self.stop = self.run_stage(True)

    def second(self, prune):
        require(
            self.stop is not None and not getattr(self, "branched", False),
            "Branch order",
        )
        self.branched = True
        if prune:
            require(self.job["prefix"] == NO, "Wrong prefix")
            if self.evaluator.best is None:
                return dict(reason="no_incumbent", accepted=0, complete=False)
            start = perf_counter()
            result = restore(self.evaluator)
            self.elapsed += perf_counter() - start
            return result
        if self.stop != "search_budget":
            return dict(reason=self.stop)
        # The existing Search.step reads its local denominator from the ledger.
        # Rename stage one, keeping the global cap, proposal count and caches.
        ledger = self.ledger
        for c in [ledger.rows, ledger.calls, ledger.requested, ledger.hits]:
            c["prefix"] = c.pop("search", 0)
        ledger.limits = dict(
            prefix=ledger.limits["search"], search=ledger.limits["refine"], refine=0
        )
        return dict(reason=self.run_stage(False))

    def counters(self):
        ev = self.evaluator
        ledger = self.ledger
        aps = self.aps
        q = ledger.rows.total()
        require(
            q == self.online.rows == self.oracle.rows == ev.queries.total()
            and all(v <= ledger.limits[k] for k, v in ledger.rows.items())
            and q <= self.cfg.generation_budget
            and ledger.attempts <= ledger.attempt_limit,
            "Budget mismatch",
        )
        refused = ledger.requested.total() - q - ledger.hits.total()
        require(refused == ev.counts["restore_refused"], "Unaccounted prediction")
        fields = (
            "raw_infeasible",
            "projected",
            "projection_edits",
            "syntax_changed",
            "rejected",
            "feasible_evaluations",
            "infeasible_evaluations",
            "favorable_feasible",
            "restore_attempts",
            "restore_cached",
            "restore_accepted",
            "restore_failed",
            "restore_refused",
            "shortfall_gain",
            "objective_gain",
            "support_gain",
            "shortfall_improved",
            "objective_improved",
            "support_improved",
        )
        return dict(
            **{k: ev.counts[k] for k in fields},
            **{
                op + "_draws": self.controller.draws[op]
                for op in ["gwo", "aps", "restart"]
            },
            **{
                op + "_queries": ev.queries[op]
                for op in ["initialization", "gwo", "aps", "restart", "restoration"]
            },
            **{
                k: aps.counts[k]
                for k in ["unsuccessful", "contractions", "retirements", "expansions"]
            },
            polls=ev.proposals["aps"],
            aps_accepted=aps.counts["accepted"],
            gwo_calls=ev.proposals["gwo"],
            queries=q,
            hits=ledger.hits.total(),
            requested=ledger.requested.total(),
            refused=refused,
            proposals=ledger.attempts,
            generation_s=self.elapsed
        )
