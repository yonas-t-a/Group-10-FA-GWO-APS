"""Post-return diagnostics. No search state or feedback to the generators."""

import json
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluation.prediction import Predictor
from src.preprocessing.loan_scm import ACTIONABLE, rollout


def unpack(value):
    if isinstance(value, float) and np.isnan(value):
        return None
    return json.loads(value) if isinstance(value, str) else value


def from_records(records, phase):
    """Read canonical checkpoint records once, preserving both identities."""
    from csv import DictReader
    from experiments.final_campaign import check, read, LOCK, plan, validate

    check(read(LOCK))
    with plan(phase).open() as stream:
        tasks = {r["trial_id"]: r for r in DictReader(stream)}
    rows = []
    for record in records:
        uid = record["assignment"]["trial_id"]
        task = tasks.pop(uid, None)
        if task is None:
            raise ValueError("Unexpected or repeated assignment")
        if task["reuse"]:
            if phase != 6 or task["reuse"] != uid:
                raise ValueError("Invalid control reference")
            task = task | {"phase": "5", "reuse": ""}
        validate(record, task)
        row = record["row"]
        rows.append(
            row
            | dict(
                trial_id=uid,
                inner_trial_id=row["trial_id"],
                configuration_id=task["configuration_id"],
                protocol_id=task["protocol_id"],
            )
        )
    if tasks:
        raise ValueError("Incomplete campaign")
    return derive(pd.DataFrame(rows))


def derive(frame):
    """One primary output per attempt. Keep the frozen columns intact."""
    df = frame.copy()
    if df.error.fillna("").ne("").any() or df.status.eq("error").any():
        raise ValueError("Resolve execution errors before summarizing")
    returned = df.returned.eq(1)
    valid = df.validity_pct.eq(100)
    feasible = df.satisfaction_pct.eq(100)
    if (
        not df.returned.isin([0, 1]).all()
        or not df.validity_pct.isin([0, 100]).all()
        or not df.loc[returned, "satisfaction_pct"].isin([0, 100]).all()
        or not df.satisfaction_pct.notna().equals(returned)
        or (valid & ~returned).any()
        or not df.success_pct.eq(100 * (valid & feasible)).all()
    ):
        raise ValueError("Inconsistent output denominator")
    quality = ["changed", "minimal_pct", "gower", "mad", "knn", "lof"]
    if df.loc[~(valid & feasible), quality].notna().any().any():
        raise ValueError("Unexpected quality value on a failed attempt")
    df["acs_all_pct"] = 100 * feasible
    df["infeasible_return_pct"] = 100 - df.satisfaction_pct
    df["violation_pct"] = df.violations.map(lambda v: 100 * bool(unpack(v))).where(
        returned
    )
    df["changed_pct"] = 100 * df.changed / df.factual.map(lambda x: len(unpack(x)))
    df["within_budget_pct"] = 100 * (df.success_pct.eq(100) & df.queries.le(df.budget))
    loan = df.dataset.eq("loan_scm")
    df["causal_pct"] = df.causal.map({"consistent": 100, "inconsistent": 0}).where(
        valid & loan
    )
    df["fidelity_pct"] = 100 * df.fidelity
    df["accounting_s"] = (
        df.total_s - df.preparation_s - df.generation_s - df.verification_s
    )
    if (df.accounting_s < -1e-8).any():
        raise ValueError("Overlapping or invalid elapsed times")
    return df


def intervention(ds, person, x, z, actions=None):
    """Reproduce the frozen minimum normalized-cost witness, including ties."""
    if person not in ds.noise.index:
        return None
    noise = ds.noise.loc[person]
    base = getattr(ds, "base_actions", {})
    if ds.g.changed(x, rollout(noise, base)):
        return None
    if actions is not None:
        try:
            return actions, rollout(noise, base | actions)
        except (TypeError, ValueError):
            return None
    direct = [n for n in ds.g.changed(x, z) if n in ACTIONABLE]
    matches = []
    for k in range(len(direct) + 1):
        for group in combinations(direct, k):
            a = {n: z[n] for n in group}
            try:
                candidate = rollout(noise, base | a)
            except (TypeError, ValueError):
                continue
            if not ds.g.changed(z, candidate):
                cost = np.linalg.norm(
                    [(v - x[n]) / ds.g.ranges[n] for n, v in a.items()]
                )
                matches.append((cost, a, candidate))
    return min(matches, key=lambda item: item[0])[1:] if matches else None


def replay_checks(frame, ds, model):
    """One Loan classifier per call. Score the actual replay after the output is fixed."""
    if (
        ds.name != "loan_scm"
        or not frame.dataset.eq(ds.name).all()
        or frame.classifier.nunique() != 1
    ):
        raise ValueError("One Loan model required")
    predictor = Predictor(model, ds.g, ds.cfg)
    results = []
    for r in frame.itertuples():
        start = perf_counter()
        witness = None
        actions = unpack(getattr(r, "actions", None))
        if r.returned and (r.causal == "consistent" or isinstance(actions, dict)):
            witness = intervention(
                ds, r.instance_id, unpack(r.factual), unpack(r.counterfactual), actions
            )
        p = None
        if witness is not None:
            p = float(predictor.predict(witness[1])[0][0])
        if r.causal == "consistent" and (
            witness is None or ds.g.changed(unpack(r.counterfactual), witness[1])
        ):
            raise ValueError("Archived replay witness does not match")
        favorable = p >= ds.cfg.threshold if p is not None else None
        results.append(
            dict(
                trial_id=r.trial_id,
                replay_probability=p,
                replay_valid=favorable,
                causal_actionable_pct=100
                * int(
                    r.success_pct == 100
                    and r.causal == "consistent"
                    and bool(favorable)
                ),
                replay_rows=int(p is not None),
                replay_s=perf_counter() - start,
                actions=json.dumps(witness[0]) if witness else None,
            )
        )
    return pd.DataFrame(results)
