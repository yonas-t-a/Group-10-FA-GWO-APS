"""Factual is the unit of inference. Never test integration runs."""

import numpy as np
import pandas as pd

METRICS = {
    "validity_pct": 1,
    "changed": -1,
    "minimal_pct": 1,
    "gower": -1,
    "mad": -1,
    "knn": -1,
    "lof": -1,
    "satisfaction_pct": 1,
    "success_pct": 1,
    "queries": -1,
    "generation_s": -1,
}
CONDITION = ["dataset", "classifier", "method"]
PERSON = CONDITION + ["instance_id"]


def summaries(frame):
    grouped = frame.groupby(PERSON)
    individuals = grouped[list(METRICS)].agg(["count", "mean", "std"])
    attempts = grouped.size().rename("attempts")
    people = individuals.xs("mean", axis=1, level=1)
    return attempts.to_frame().join(
        individuals.set_axis(
            [f"{name}_{stat}" for name, stat in individuals.columns], axis=1
        )
    ), people.groupby(level=CONDITION).agg(["count", "mean", "std"])


def across_seeds(frame):
    """Spread across independent run means, distinct from between-person spread."""
    runs = frame.groupby(CONDITION + ["seed"], dropna=False)[list(METRICS)].mean()
    return runs.groupby(level=CONDITION).agg(["count", "mean", "std"])


def matched_values(control, other, metric):
    keys = ["instance_id"]
    if not other.method.eq("NICE").all():
        keys.append("seed")
    pair = control.merge(
        other,
        on=keys,
        suffixes=("_full", "_other"),
        validate="1:1" if len(keys) == 2 else "m:1",
    )
    values = [metric + "_full", metric + "_other"]
    return pair.dropna(subset=values).groupby("instance_id")[values].mean()


def holm(raw):
    ordered = raw.dropna().sort_values()
    adjusted = np.maximum.accumulate(
        ordered.to_numpy() * np.arange(len(ordered), 0, -1)
    )
    return pd.Series(np.minimum(adjusted, 1.0), index=ordered.index).reindex(raw.index)


def paired_table(frame, repetitions=30):
    from experiments.build_tables import paired_stats

    if not frame.cohort.eq("experimental").all() or frame.status.eq("error").any():
        raise ValueError("Only complete experimental comparisons are eligible")
    if frame.duplicated(PERSON + ["seed"]).any():
        raise ValueError("Duplicate trial")
    rows = []
    for (dataset, classifier), group in frame.groupby(CONDITION[:2]):
        if group.status.eq("structural_infeasibility").any():
            continue
        control = group[group.method == "FA-GWO-APS"]
        if (
            group.budget.nunique() != 1
            or group.version.nunique() != 1
            or group.model_id.nunique() != 1
        ):
            raise ValueError("Incompatible configurations")
        for method, other in group.groupby("method"):
            if set(control.instance_id) != set(other.instance_id):
                raise ValueError("Unmatched factuals")
            if method == "NICE":
                if other.instance_id.duplicated().any() or other.seed.notna().any():
                    raise ValueError("NICE is deterministic")
            elif any(
                set(s) != set(range(1, repetitions + 1))
                for _, s in other.groupby("instance_id").seed
            ):
                raise ValueError("Missing or unexpected repetitions")
            if method == "FA-GWO-APS":
                continue
            for metric, direction in METRICS.items():
                paired = matched_values(control, other, metric)
                stats = paired_stats(paired.iloc[:, 0], paired.iloc[:, 1])
                rows.append(
                    dict(
                        dataset=dataset,
                        classifier=classifier,
                        other=method,
                        metric=metric,
                        direction=direction,
                        **stats,
                    )
                )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["p_holm"] = result.groupby(
        ["dataset", "classifier", "metric"]
    ).p_raw.transform(holm)
    advantage = result.direction * result.rank_biserial
    result["decision"] = np.select(
        [result.p_holm.isna(), result.p_holm >= 0.05, advantage > 0, advantage < 0],
        ["NA", "=", "+", "−"],
        default="=",
    )
    return result
