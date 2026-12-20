"""Exact statistical functions extracted from the project for offline replay."""

import pandas as pd
import numpy as np
from scipy.stats import rankdata, wilcoxon

MEASURES = {
    "success_pct": [
        "max",
        "Valid and admissible, including replay when applicable, per attempt",
    ],
    "validity_pct": ["max", "Independently predicted favorable per attempt"],
    "satisfaction_pct": ["max", "Feasible per returned candidate"],
    "changed": ["min", "Semantic L0 count per actionable success"],
    "minimal_pct": [
        "max",
        "No single restoration preserves validity and feasibility per success",
    ],
    "gower": ["min", "Mixed Gower distance per success"],
    "mad": [
        "min",
        "L1 divided by training MAD with range then unit fallback, nominal mismatch per success",
    ],
    "knn": ["min", "Mean Gower to five target-label training neighbors per success"],
    "lof": [
        "min",
        "Negative novelty score_samples, 20 Manhattan neighbors across training classes per success",
    ],
    "queries": ["min", "Actual generation rows per attempt"],
    "generation_s": [
        "min",
        "Online seconds per attempt including model-dependent preparation",
    ],
    "causal_pct": [
        "max",
        "Same-noise replay consistency per favorable checkable Loan return",
    ],
    "fidelity": [
        "max",
        "Descriptive local agreement near the factual for valid outputs",
    ],
}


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


def signed_ranks(differences, direction):
    """Paired original-unit interval, oriented effect and two-sided tied-rank test."""
    raw = np.asarray(differences, dtype=float)
    n = len(raw)
    if not np.isfinite(raw).all():
        raise ValueError("Pair only defined factual means")
    if n < 2:
        return dict(
            n=n,
            mean_difference=np.nan,
            p_raw=np.nan,
            rank_biserial=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
        )
    d = raw[raw != 0] * direction
    ranks = rankdata(abs(d))
    effect = float(np.sign(d) @ ranks / ranks.sum()) if len(d) else 0.0
    if not len(d):
        p = 1.0
    elif len(d) <= 20:
        # Integer half-ranks. Count every possible sign assignment by its positive sum.
        scaled = np.rint(2 * ranks).astype(int)
        counts = np.array([1], dtype=np.int64)
        for rank in scaled:
            counts = np.pad(counts, (0, rank)) + np.pad(counts, (rank, 0))
        observed = abs(2 * scaled[d > 0].sum() - scaled.sum())
        tails = abs(2 * np.arange(len(counts)) - scaled.sum()) >= observed
        p = counts[tails].sum() / counts.sum()
    else:
        p = wilcoxon(
            d, method="approx", correction=True, alternative="two-sided"
        ).pvalue
    means = np.random.default_rng(42).choice(raw, (10000, n)).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(
        n=n,
        mean_difference=raw.mean(),
        p_raw=p,
        rank_biserial=effect,
        ci_low=lo,
        ci_high=hi,
    )


def adjust(results):
    """Preserve planned missing contrasts in the family size."""
    out = results.copy()

    def correct(series):
        return holm(series.fillna(1.0)).where(series.notna())

    out["p_holm"] = out.groupby(["family", "metric"]).p_raw.transform(correct)
    significant = out.p_holm.lt(PROTOCOL["statistics"]["alpha"])
    out["decision"] = np.select(
        [
            out.p_holm.isna(),
            significant & (out.rank_biserial > 0),
            significant & (out.rank_biserial < 0),
        ],
        ["NA", "+", "−"],
        default="=",
    )
    return out
