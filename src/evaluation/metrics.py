"""Attempt execution, evaluation, statistics and local serialization."""

from dataclasses import asdict
from itertools import combinations
import json
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluation.prediction import Predictor, BudgetExceeded


def assess(ds, instance, x, z, actions=None):
    issues = ds.constraints(x, z)
    malformed = any(v["category"] in ("domain", "schema") for v in issues)
    causal, cost = (
        ("indeterminate" if ds.config else "not_applicable", None)
        if malformed
        else ds.causal(instance, x, z, actions)
    )
    if (
        ds.config
        and isinstance(actions, dict)
        and "debt" in actions
        and isinstance(actions["debt"], (int, float))
        and actions["debt"] >= x["debt"]
    ):
        issues.append(
            dict(
                feature="debt",
                category="direction",
                reason="Direct repayment must reduce debt",
            )
        )
    if causal == "inconsistent":
        issues.append(
            dict(
                feature="interventions",
                category="causal",
                reason="No permitted rollout reproduces output",
            )
        )
    return dict(
        violations=issues,
        violation_count=len(issues),
        violated_features=sorted({v["feature"] for v in issues}),
        categories=sorted({v["category"] for v in issues}),
        feasible=not issues and causal != "indeterminate",
        causal=causal,
        direct_cost=cost,
    )


def fidelity(ds, predict, x, valid):
    if not valid:
        return None, None
    local = ds.ref.neighborhood(x)
    if local.empty:
        return None, None
    from scipy.spatial.distance import cdist

    prototypes = pd.DataFrame([x] + valid)
    nearest = cdist(ds.g.encode(local), ds.g.encode(prototypes), "cityblock").argmin(
        axis=1
    )
    actual = predict.predict(local)[1]
    labels = np.array([predict.predict(x)[1][0]] + [1] * len(valid))
    return float(np.mean(labels[nearest] == actual)), float(actual.mean())


def run_attempt(
    ds,
    family,
    model,
    instance,
    x,
    solver,
    generate,
    *,
    seed,
    condition="main",
    configuration="default",
    prepare=None,
    single_row=False,
):
    """prepare(predict) -> state; generate(predict,state,x,requested,seed) -> iterable.

    Each returned item is {'values': semantic dict, 'actions': optional absolute assignments}.
    Each invocation owns its counters. The first valid feasible output represents the attempt.
    """
    cfg = ds.cfg
    requested = cfg.alternatives if condition == "diversity" else 1
    first_valid = first_actionable = None
    history = []

    def observe(start, frame, probs):
        nonlocal first_valid, first_actionable
        for i in np.flatnonzero(probs >= cfg.threshold):
            q = int(start + i + 1)
            if first_valid is None:
                first_valid = q
            if (
                first_actionable is None
                and assess(ds, instance, x, frame.iloc[i].to_dict())["feasible"]
            ):
                first_actionable = q
        history.append((start + len(frame), float(max(probs))))

    prep = Predictor(model, ds.g, cfg)
    online = Predictor(model, ds.g, cfg, cfg.budget, observe)
    verify = Predictor(model, ds.g, cfg)
    error = None
    returned = []
    reason = "returned"
    t = perf_counter()
    online_start = None
    try:
        state = prepare(prep.predict) if prepare else None
        online_start = perf_counter()
        predict = online.predict_single if single_row else online.predict
        for item in generate(predict, state, x.copy(), requested, seed):
            returned.append((online.rows, item))
    except BudgetExceeded as exc:
        reason, error = "budget_exhausted", str(exc)
    except Exception as exc:
        reason, error = "failed", repr(exc)
    end = perf_counter()
    if online_start is None:
        online_start = end
    original = float(verify.predict(x)[0][0])
    rows = []
    distinct = []
    actionable = []
    first_delivered = None
    for delivered_at, item in returned:
        if not isinstance(item, dict) or not isinstance(item.get("values"), dict):
            rows.append(
                dict(
                    values=None,
                    raw_output=repr(item),
                    actions=None,
                    probability=None,
                    valid=False,
                    feasible=False,
                    violations=[
                        dict(
                            feature="*",
                            category="schema",
                            reason="Expected values mapping",
                        )
                    ],
                    causal="indeterminate" if ds.config else "not_applicable",
                    direct_cost=None,
                )
            )
            continue
        z = item["values"]
        row = assess(ds, instance, x, z, item.get("actions"))
        try:
            p = float(verify.predict(z)[0][0])
        except (TypeError, ValueError):
            p = None
        valid = p is not None and p >= cfg.threshold
        row.update(values=z, actions=item.get("actions"), probability=p, valid=valid)
        rows.append(row)
        if valid and all(ds.g.changed(a, z) for a in distinct):
            distinct.append(z)
        if valid and row["feasible"] and all(ds.g.changed(a, z) for a in actionable):
            actionable.append(z)
            if first_delivered is None:
                first_delivered = delivered_at
    metrics = dict(
        validity=int(bool(distinct)),
        actionable=int(bool(actionable)),
        violation_pct=(
            100 * np.mean([bool(r["violations"]) for r in rows]) if rows else None
        ),
    )
    checked = [
        r["causal"] == "consistent"
        for r in rows
        if r["valid"] and r["causal"] in ("consistent", "inconsistent")
    ]
    metrics.update(
        causal_rate=np.mean(checked) if checked else None,
        diversity=(
            np.mean([ds.g.distance(a, b) for a, b in combinations(actionable, 2)])
            if condition == "diversity" and len(actionable) > 1
            else None
        ),
    )
    metrics.update(
        changed=None,
        changed_pct=None,
        distance=None,
        minimal_pct=None,
        knn=None,
        lof=None,
    )
    representative = actionable[0] if actionable else None
    if actionable:
        z = representative
        changed = ds.g.changed(x, z)
        minimal_count = 0
        deletion_tests = 0
        for output in actionable:
            restorations = [dict(output, **{n: x[n]}) for n in ds.g.changed(x, output)]
            feasible = [
                d for d in restorations if assess(ds, instance, x, d)["feasible"]
            ]
            minimal_count += int(not feasible or not verify.predict(feasible)[1].any())
            deletion_tests += len(restorations)
        knn, lof = ds.ref.scores(z)
        metrics.update(
            changed=len(changed),
            changed_pct=100 * len(changed) / len(x),
            minimal_pct=100 * minimal_count / len(actionable),
            distance=ds.g.distance(x, z),
            knn=knn,
            lof=lof,
        )
    metrics["fidelity"], balance = fidelity(ds, verify, x, distinct)
    metrics.update(runtime=end - online_start, queries=online.rows)
    for b in cfg.checkpoints:
        metrics[f"success_at_{b}"] = int(
            first_delivered is not None and first_delivered <= b
        )
    return dict(
        dataset=ds.name,
        model=family,
        instance_id=instance,
        factual=x,
        original_probability=original,
        solver=solver,
        condition=condition,
        seed=seed,
        configuration=configuration,
        protocol=asdict(cfg),
        outputs=rows,
        representative=representative,
        feature_deletion=dict(
            outputs=len(actionable),
            completed=len(actionable),
            certified=minimal_count if actionable else 0,
            restorations=deletion_tests if actionable else 0,
        ),
        requested=requested,
        returned=len(rows),
        distinct_valid=len(distinct),
        distinct_actionable=len(actionable),
        fulfilled=len(actionable) >= requested,
        causal_checked=len(checked),
        indeterminate=sum(r["causal"] == "indeterminate" for r in rows),
        metrics=metrics,
        search_status=(
            "failed"
            if not distinct
            else "valid_actionable" if actionable else "valid_only"
        ),
        budget_exhausted=reason == "budget_exhausted" or online.rows == cfg.budget,
        availability={
            k: (
                "available"
                if v is not None
                else (
                    "not_applicable"
                    if (k == "causal_rate" and not ds.config)
                    or (k == "diversity" and condition != "diversity")
                    else "undefined"
                )
            )
            for k, v in metrics.items()
        },
        local_positive_fraction=balance,
        termination=reason,
        error=error,
        first_delivered_actionable=first_delivered,
        first_valid=first_valid,
        first_actionable=first_actionable,
        history=history,
        preparation_seconds=online_start - t,
        evaluation_seconds=perf_counter() - end,
        queries_by_phase={
            k: dict(rows=p.rows, calls=p.calls)
            for k, p in [("prepare", prep), ("online", online), ("evaluate", verify)]
        },
    )


def perturbations(ds, predict, instance, x, *, with_context=False):
    """Shared single-feature perturbations; synthetic proposals propagate original noise."""
    rng = np.random.default_rng(ds.cfg.seed)
    found = []
    contexts = []
    for _ in range(100 * ds.cfg.perturbations):
        n = rng.choice(ds.g.names)
        s = ds.g.specs[n]
        if s["immutable"]:
            continue
        if s.get("levels"):
            value = rng.choice(s["levels"])
        else:
            width = ds.cfg.radius * ds.g.ranges[n]
            value = round(x[n] + rng.uniform(-width, width), s["precision"])
        z = dict(x, **{n: value})
        if ds.name == "loan_scm":
            from src.preprocessing.loan_scm import rollout

            try:
                z = rollout(ds.noise.loc[instance], {n: value})
            except ValueError:
                continue
        if (
            not ds.constraints(x, z)
            and 0 < ds.g.distance(x, z) <= ds.cfg.radius
            and z not in found
            and predict(z)[1][0] == 0
        ):
            from copy import copy

            context = copy(ds)
            if ds.config:
                context.base_actions = {n: value}
            contexts.append(context)
            found.append(z)
            if len(found) == ds.cfg.perturbations:
                break
    return list(zip(found, contexts)) if with_context else found


def sensitivity(g, x, z, y, w, eps):
    if z is None or w is None or not g.changed(x, y):
        return None
    # Signed numerical/ordinal changes; directed nominal transitions are separate tokens.
    delta = 0.0
    for n, s in g.specs.items():
        levels = s.get("levels")
        if levels and not s.get("ordinal"):
            a = (x[n], z[n]) if x[n] != z[n] else None
            b = (y[n], w[n]) if y[n] != w[n] else None
            if a != b:
                delta += int(a is not None) + int(b is not None)
        else:
            rank = levels.index if levels else float
            scale = max(1, len(levels) - 1) if levels else g.ranges[n]
            if scale:
                delta += abs(rank(z[n]) - rank(x[n]) - rank(w[n]) + rank(y[n])) / scale
    return delta / (g.distance(x, y) + eps)


KEY = ["dataset", "model", "solver", "condition", "configuration"]


def summarize(records):
    frame = pd.DataFrame(
        [
            {**{k: r[k] for k in KEY + ["instance_id", "seed"]}, **r["metrics"]}
            for r in records
        ]
    )
    if frame.duplicated(KEY + ["instance_id", "seed"]).any():
        raise ValueError("Duplicate attempt identity")
    individuals = frame.drop(columns="seed").groupby(KEY + ["instance_id"]).mean()
    values = individuals.reset_index().melt(
        id_vars=KEY + ["instance_id"], var_name="metric"
    )
    values["value"] = pd.to_numeric(values["value"])
    summary = (
        values.groupby(KEY + ["metric"])
        .value.agg(
            [
                "mean",
                "std",
                "median",
                "count",
                lambda v: v.quantile(0.75) - v.quantile(0.25),
            ]
        )
        .rename(columns={"<lambda_0>": "iqr"})
    )
    return individuals, summary


def paired_interval(left, right, seed=42, draws=2000):
    """Indexed per-individual summaries for two methods; resample matched differences."""
    diff = pd.concat([left, right], axis=1, join="inner").dropna().to_numpy()
    if len(diff) < 2:
        return None
    d = diff[:, 0] - diff[:, 1]
    return np.quantile(
        np.random.default_rng(seed).choice(d, (draws, len(d))).mean(axis=1),
        [0.025, 0.975],
    )


def fairness(records, attribute, minimum=2):
    frame = pd.DataFrame(
        [
            (
                r["instance_id"],
                r["factual"][attribute],
                r["metrics"]["actionable"],
                r["metrics"]["distance"],
            )
            for r in records
        ],
        columns=["id", "group", "success", "cost"],
    )
    people = frame.groupby(["group", "id"], dropna=False)[["success", "cost"]].mean()
    groups = people.groupby(level="group", dropna=False).agg(
        {"success": ["size", "mean"], "cost": ["count", "mean"]}
    )

    def gap(metric, count):
        m = groups[metric]
        if len(m) < 2 or (m[count] < minimum).any():
            return None
        return float(m["mean"].max() - m["mean"].min())

    for group, part in people.groupby(level="group", dropna=False):
        for metric in ("success", "cost"):
            values = part[metric].dropna()
            if len(values) >= max(2, minimum):
                lo, hi = paired_interval(values, values * 0)
                groups.loc[group, (metric, "lower")] = lo
                groups.loc[group, (metric, "upper")] = hi
    return groups, gap("success", "size"), gap("cost", "count")


def save(records, path):
    def scalar(v):
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)

    def clean(v):
        if isinstance(v, dict):
            return {k: clean(w) for k, w in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(w) for w in v]
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            return None
        return v

    with path.open("x") as stream:
        for record in records:
            stream.write(
                json.dumps(clean(record), default=scalar, allow_nan=False) + "\n"
            )


def output_rates(records):
    """Output-denominator metrics for one experimental condition."""
    outputs = [o for r in records for o in r["outputs"]]
    checked = [
        o
        for o in outputs
        if o.get("valid") and o["causal"] in ("consistent", "inconsistent")
    ]
    categories = (
        "immutable",
        "direction",
        "domain",
        "transition",
        "cross_feature",
        "causal",
        "schema",
        "constant",
    )
    counts = {
        k: sum(any(v["category"] == k for v in o["violations"]) for o in outputs)
        for k in categories
    }
    return dict(
        attempts=len(records),
        returned=len(outputs),
        violations_by_category=counts,
        violation_pct=(
            100 * sum(bool(o["violations"]) for o in outputs) / len(outputs)
            if outputs
            else None
        ),
        causal_checked=len(checked),
        causal_rate=(
            sum(o["causal"] == "consistent" for o in checked) / len(checked)
            if checked
            else None
        ),
        causal_indeterminate=sum(o["causal"] == "indeterminate" for o in outputs),
        diversity_evaluable=sum(r["metrics"]["diversity"] is not None for r in records),
    )


def stability(ds, base, pairs):
    """Pairs contain a protocol-generated perturbation and matched attempt (or None)."""
    scores = []
    for y, attempt in pairs:
        if attempt is None:
            continue
        if any(
            attempt[k] != base[k]
            for k in ["dataset", "model", "solver", "seed", "configuration"]
        ):
            raise ValueError(
                "Stability pairs must match method, model, configuration and seed"
            )
        if (
            attempt["original_probability"] >= ds.cfg.threshold
            or attempt["factual"] != y
        ):
            continue
        score = sensitivity(
            ds.g,
            base["factual"],
            base["representative"],
            y,
            attempt["representative"],
            ds.cfg.eps,
        )
        if score is not None:
            scores.append(score)
    return dict(
        sensitivity=np.mean(scores) if scores else None,
        evaluable=len(scores),
        requested=ds.cfg.perturbations,
    )
