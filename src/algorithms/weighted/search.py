"""Sequential weighted FA-GWO-APS search with isolated per-factual state."""

from dataclasses import asdict
from time import perf_counter

import numpy as np

from src.ablation.variants import WEIGHTED_VARIANTS
from src.utils.query_budget import PhaseLimit

from .config import Settings
from .controller import Controller, leaders, move
from .evaluator import Evaluator
from .objective import References
from .pattern_search import PatternSearch
from .representation import Domain
from .restoration import restore


class Search:
    def __init__(self, ds, x, predict, refs, cfg, components, seed, reference):
        self.cfg, self.components = cfg, components
        self.domain = Domain(ds.g, x)
        self.evaluator = Evaluator(ds, x, predict, refs, cfg, components, reference)
        self.ledger = self.evaluator.ledger
        init, search, directions = np.random.SeedSequence(seed).spawn(3)
        self.init = np.random.default_rng(init)
        self.rng = np.random.default_rng(search)
        self.controller = Controller(cfg)
        self.aps = PatternSearch(self.domain, cfg, np.random.default_rng(directions))
        self.population = []
        self.positions = np.empty((cfg.population_size, self.domain.size))

    def initialize(self, training, deadline: float):
        for attempt in range(self.cfg.maximum_initialization_attempts):
            if perf_counter() >= deadline:
                raise PhaseLimit("time_limit")
            if self.exhausted() or len(self.population) == self.cfg.population_size:
                break
            if attempt < self.cfg.reference_initialization_count:
                vector = self.domain.encode(
                    training.iloc[self.init.integers(len(training))]
                )
            else:
                vector = self.init.random(self.domain.size)
            raw = self.domain.decode(vector)
            candidate = self.evaluator.evaluate(raw, "initialization")
            self.evaluator.record(
                candidate, "initialization", candidate.score is not None
            )
            if candidate.score is not None:
                self.positions[len(self.population)] = (
                    vector
                    if raw == candidate.values
                    else self.domain.encode(candidate.values)
                )
                self.population.append(candidate)
        if len(self.population) < self.cfg.population_size and not self.exhausted():
            candidate = self.evaluator.evaluate(self.domain.x, "initialization")
            self.evaluator.record(candidate, "initialization", True)
            count = self.cfg.population_size - len(self.population)
            self.positions[len(self.population) :] = self.domain.encode(self.domain.x)
            self.population.extend([candidate] * count)

    def exhausted(self):
        return self.ledger.rows["search"] >= self.ledger.limits["search"]

    def step(self):
        pop = self.population
        op = self.controller.choose(self.rng, self.components.aps)
        if op == "aps" and self.aps.anchor is None:
            available = (c for c in pop if c.key not in self.aps.retired)
            anchor = min(available, key=lambda c: c.rank, default=None)
            if anchor is None:
                op = "gwo"
            else:
                self.aps.mesh = self.cfg.initial_mesh
                self.aps.begin(anchor)
        if op == "aps":
            improvement = self.aps.advance(self.evaluator)
            self.controller.update(op, improvement is not None)
            if improvement is not None:
                worst = max(range(len(pop)), key=lambda i: (pop[i].rank, i))
                pop[worst] = improvement
                self.positions[worst] = self.domain.encode(improvement.values)
            return
        indices = leaders(pop)
        if op == "restart":
            slot = int(self.rng.integers(len(pop) - 1))
            slot += int(slot >= indices[0])
            vector = self.rng.random(self.domain.size)
        else:
            slot = int(self.rng.integers(len(pop)))
            a = self.cfg.initial_a * (
                1 - self.ledger.rows["search"] / self.ledger.limits["search"]
            )
            vector = move(self.positions[slot], self.positions[indices], a, self.rng)
        raw = self.domain.decode(vector)
        child = self.evaluator.evaluate(raw, op)
        accepted = child.score is not None and (
            op == "restart" or child.rank < pop[slot].rank
        )
        self.evaluator.record(child, op, accepted)
        self.controller.update(op, accepted)
        if accepted:
            pop[slot] = child
            self.positions[slot] = (
                vector if raw == child.values else self.domain.encode(child.values)
            )

    def run(self, training, seconds: float, started: float, log: dict):
        reason = "search_budget"
        try:
            self.initialize(training, started + seconds)
            if self.exhausted():
                reason = "initialization_budget"
            elif not self.domain.size:
                reason = "fixed_domain"
            else:
                while not self.exhausted():
                    if perf_counter() - started >= seconds:
                        reason = "time_limit"
                        break
                    self.step()
        except PhaseLimit as exc:
            reason = str(exc)
        ev = self.evaluator
        before = ev.best
        cleanup = dict(
            reason="disabled" if not self.components.restoration else "no_incumbent",
            complete=False,
            certified=None,
        )
        if before and self.components.restoration:
            cleanup = restore(ev, deadline=started + seconds)
        log.update(
            ev.diagnostics(),
            credits=self.controller.credits,
            credit_history=self.controller.path,
            transitions=dict(self.controller.updates),
            accepted=dict(self.controller.accepted),
            aps=self.aps.stop(reason),
            restoration=cleanup,
            search_stop=reason,
            elapsed_seconds=perf_counter() - started,
            before_restoration=before.score.total if before else None,
            score=ev.best.score._asdict() if ev.best else None,
            status="found" if ev.best else "no_feasible_candidate",
        )
        return [{"values": ev.best.values.copy()}] if ev.best else []


def generator(
    ds,
    log: dict,
    *,
    cfg: Settings | None = None,
    variant="FA-GWO-APS",
    reference=False,
    seconds=float("inf")
):
    """Bind observed training references once. Every invocation gets a fresh ledger."""
    cfg = cfg or Settings.load()
    if seconds <= 0 or np.isnan(seconds):
        raise ValueError("Expected a positive time limit")
    if cfg.threshold != ds.cfg.threshold or cfg.generation_budget > ds.cfg.budget:
        raise ValueError(
            "Align the generation limit and threshold with the evaluation protocol"
        )
    if hasattr(ds, "declared_rules") and not ds.declared_rules:
        raise ValueError("Load a weighted dataset with experiments.weighted.load")
    components = WEIGHTED_VARIANTS[variant]
    refs = References.observed(ds)
    training = refs.training

    def generate(predict, state, factual, requested, seed):
        started = perf_counter()
        if requested != 1:
            raise ValueError("Phase 1 returns one weighted incumbent")
        if ds.constraints(factual, factual):
            raise ValueError("Factual violates the supplied domain")
        actual_seed = cfg.random_seed if seed is None else seed
        log.clear()
        log.update(
            variant=variant,
            settings=asdict(cfg) | {"random_seed": actual_seed},
            reference_count=len(training),
            evaluator="reference" if reference else "optimized",
        )
        search = Search(
            ds, factual, predict, refs, cfg, components, actual_seed, reference
        )
        return search.run(training, seconds, started, log)

    generate.variant = variant
    generate.reference = reference
    return generate
