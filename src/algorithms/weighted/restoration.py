"""Weighted descent and one-deletion certification are distinct outcomes."""

from time import perf_counter
from src.utils.query_budget import PhaseLimit
from .evaluator import Evaluator


def restore(evaluator: Evaluator, *, deadline: float = float("inf")) -> dict:
    changed = evaluator.ds.g.changed
    factual = evaluator.x
    accepted = 0
    while True:
        anchor = evaluator.best
        witness = False
        for name in changed(factual, anchor.values):
            try:
                if perf_counter() >= deadline:
                    raise PhaseLimit("time_limit")
                trial = evaluator.evaluate(
                    anchor.values | {name: factual[name]}, "restoration", anchor
                )
            except PhaseLimit as exc:
                return dict(
                    accepted=accepted,
                    reason=str(exc),
                    complete=False,
                    certified=False if witness else None,
                )
            improves = (
                trial.feasible
                and trial.score.sparsity < anchor.score.sparsity
                and trial.rank < anchor.rank
            )
            evaluator.record(trial, "restoration", improves)
            if improves:
                accepted += 1
                break
            witness |= trial.feasible
        else:
            return dict(
                accepted=accepted,
                reason="weighted_stop",
                complete=True,
                certified=not witness,
            )
