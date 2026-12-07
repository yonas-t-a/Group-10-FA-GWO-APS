"""Loan-specific geometry and causal replay for the shared evaluation engine."""

from itertools import combinations
import numpy as np
from src.preprocessing.loan_scm import NAMES, ACTIONABLE, rollout


def specifications(train):
    specs = {}
    for n in NAMES:
        specs[n] = dict(
            immutable=n in ("age", "gender"),
            protected=n == "gender",
            ordinal=False,
            precision=12,
            tol=1e-9,
            directly_actionable=n in ACTIONABLE,
            indirectly_changeable=n in ("loan_duration", "income", "savings"),
        )
        if n == "gender":
            specs[n]["levels"] = [0, 1]
        else:
            specs[n]["bounds"] = (train[n].min(), train[n].max())
    return specs


def constraints(x, z):
    if set(z) != set(NAMES):
        return [
            dict(
                feature="*",
                category="schema",
                reason="Expected seven semantic features",
            )
        ]
    issues = []
    for n, v in z.items():
        if (
            not isinstance(v, (int, float, np.number))
            or not np.isfinite(v)
            or (n == "gender" and v not in (0, 1))
            or (n == "age" and v <= -35)
            or (n == "education" and not -0.5 < v < 0.5)
        ):
            issues.append(
                dict(feature=n, category="domain", reason="Outside published domain")
            )
        elif n in ("gender", "age") and abs(x[n] - v) > 1e-9:
            issues.append(
                dict(feature=n, category="immutable", reason="Fixed root variable")
            )
    return issues


def causal(ds, instance, x, z, actions):
    if instance not in ds.noise.index:
        return "indeterminate", None
    u = ds.noise.loc[instance]
    base = getattr(ds, "base_actions", {})
    if ds.g.changed(x, rollout(u, base)):
        return "indeterminate", None
    direct = [n for n in ds.g.changed(x, z) if n in ACTIONABLE]
    options = (
        [actions]
        if actions is not None
        else (
            {n: z[n] for n in group}
            for k in range(len(direct) + 1)
            for group in combinations(direct, k)
        )
    )
    costs = []
    for a in options:
        if not isinstance(a, dict):
            continue
        try:
            end = rollout(u, base | a)
        except (TypeError, ValueError):
            continue
        if not ds.g.changed(z, end):
            costs.append(
                float(
                    np.linalg.norm([(v - x[n]) / ds.g.ranges[n] for n, v in a.items()])
                )
            )
    return ("consistent", min(costs)) if costs else ("inconsistent", None)
