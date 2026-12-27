"""Branch from one physical prefix and score frozen endpoints independently."""

from hashlib import sha256
from time import perf_counter
from unittest.mock import patch

from experiments.phase5 import defer_fidelity, require, FULL
from src.evaluation.metrics import run_attempt
from src.evaluation.mad import MadDistance
from src.algorithms.weighted.objective import References
from src.utils.records import pack
from .engine import Trial, NO
from .state import encode, decode


def snapshot(t):
    e = t.evaluator
    return dict(
        values=e.best.values.copy() if e.best else None,
        score=e.best.score._asdict() if e.best else None,
        decisions=e.decisions.hexdigest(),
        ranks=e.ranking.hexdigest(),
        **t.counters()
    )


def assess(ds, model, x, job, point, mad):
    # Return a frozen value to the original independent evaluator. No search is invoked.
    z = point["values"]

    def deliver(*unused):
        return [{"values": z.copy()}] if z is not None else []

    start = perf_counter()
    with patch("src.evaluation.metrics.fidelity", defer_fidelity):
        r = run_attempt(
            ds,
            job["classifier"],
            model,
            job["instance_id"],
            x,
            job["prefix"],
            deliver,
            seed=job["seed"],
            single_row=True,
        )
    require(
        not r["error"]
        and r["original_probability"] < ds.cfg.threshold
        and not r["metrics"]["queries"],
        "Independent evaluation",
    )
    m = r["metrics"]
    output = r["outputs"][0] if r["outputs"] else None
    require(
        m["actionable"] == int(z is not None),
        "Archive disagrees with independent audit",
    )
    return dict(
        success_pct=100 * m["actionable"],
        validity_pct=100 * m["validity"],
        satisfaction_pct=100 * int(output["feasible"]) if output else None,
        probability=output["probability"] if output else None,
        changed=m["changed"],
        minimal_pct=m["minimal_pct"],
        gower=m["distance"],
        mad=mad(x, z) if z is not None else None,
        knn=m["knn"],
        lof=m["lof"],
        objective=point["score"]["total"] if point["score"] else None,
        audit_rows=r["queries_by_phase"]["evaluate"]["rows"],
        audit_s=perf_counter() - start,
    )


def execute(ds, model, x, cfg, job, load, save, *, verify=False):
    start = perf_counter()
    refs = References.observed(ds)
    original = None
    payload = load()
    recovered = payload is not None
    if not recovered:
        original = Trial(ds, model, x, refs, cfg, job)
        original.first()
        payload = encode(original)
        save(payload)
        require(load() == payload, "Prefix readback")
    digest = sha256(payload).hexdigest()

    def resume():
        return decode(payload, ds, model, x, refs, cfg, job)

    state = resume()
    before = snapshot(state)
    before["decisions"], before["ranks"] = state.prefix_hashes
    before["stop"] = state.stop
    if verify:
        require(
            original is not None
            and snapshot(original) == {k: v for k, v in before.items() if k != "stop"},
            "Prefix mismatch",
        )
    initial = state.counters()
    ends = {}
    for method in [job["prefix"], FULL] if job["prefix"] == NO else [job["prefix"]]:
        trial = state if method != FULL else resume()
        require(
            trial.counters() == initial
            and trial.prefix_hashes == (before["decisions"], before["ranks"]),
            "Mismatched branches",
        )
        info = trial.second(method == FULL)
        final = snapshot(trial)
        q = final["queries"] - before["queries"]
        require(
            0 <= q <= cfg.limits(True)["refine"]
            and final["restoration_queries"] == (q if method == FULL else 0),
            "Allocation",
        )
        ends[method] = final | dict(
            stop=info["reason"], branch=info, additional_queries=q, prefix_hash=digest
        )
        if verify and method != FULL:
            original.second(False)
            require(
                original.counters() | {"generation_s": 0}
                == trial.counters() | {"generation_s": 0}
                and original.evaluator.best == trial.evaluator.best
                and original.rng.bit_generator.state == trial.rng.bit_generator.state
                and original.aps.rng.bit_generator.state
                == trial.aps.rng.bit_generator.state
                and original.controller.credits == trial.controller.credits
                and original.ledger.cache == trial.ledger.cache,
                "Direct vs resumed continuation",
            )
    mad = MadDistance(ds.g, ds.train)
    for point in [before, *ends.values()]:
        point.update(assess(ds, model, x, job, point, mad))
    return dict(
        job=job,
        prefix_hash=digest,
        checkpoint_bytes=len(payload),
        before=before,
        ends=ends,
        elapsed_s=perf_counter() - start,
        recovered=recovered,
    )
