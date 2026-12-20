"""Post-processing for the Phase 4 statistical contract. No automatic tests on real data."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from experiments.final_campaign import FINAL, FULL, plan, read
from src.ablation.variants import WEIGHTED_VARIANTS
from src.evaluation.matched import CONDITION, PERSON, matched_values, holm

PROTOCOL = read(FINAL / "evaluation_protocol.json")
MEASURES = PROTOCOL["metrics"]
ENDPOINTS = [PROTOCOL["statistics"]["primary"], *PROTOCOL["statistics"]["secondary"]]


def summaries(frame):
    """Reduce within each seed first, preserving conditional denominators."""
    if frame.duplicated(PERSON + ["seed"]).any():
        raise ValueError("Duplicate factual and repetition")
    nice = frame[frame.method == "NICE"]
    if nice.seed.notna().any() or nice.duplicated(PERSON).any():
        raise ValueError("NICE timing replicates must be separate")
    if frame.loc[frame.method != "NICE", "seed"].isna().any():
        raise ValueError("Stochastic repetition missing")
    runs = frame.groupby(CONDITION + ["seed"], dropna=False)[list(MEASURES)]
    by_seed = runs.mean()
    by_person = frame.groupby(PERSON)[list(MEASURES)].mean()

    def describe(values):
        return values.groupby(level=CONDITION).agg(["count", "mean", "std"])

    return runs.agg(["count", "mean"]), describe(by_seed), describe(by_person)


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


def paired_table(frame, phase):
    """Require complete frozen assignments, joined by outer manifest trial ID."""
    expected = pd.read_csv(plan(phase))
    keys = PERSON + [
        "seed",
        "trial_id",
        "model_id",
        "configuration_id",
        "protocol_id",
        "budget",
        "cohort",
    ]
    if frame.status.eq("error").any() or frame.duplicated(PERSON + ["seed"]).any():
        raise ValueError("Failed execution or conflicting record")
    coverage = expected[keys].merge(
        frame[keys], how="outer", indicator=True, validate="1:1"
    )
    if not coverage._merge.eq("both").all():
        raise ValueError("Missing or incompatible planned trial")
    quality = ["changed", "minimal_pct", "gower", "mad", "knn", "lof"]
    if frame.loc[frame.success_pct.ne(100), quality].notna().any().any():
        raise ValueError("Quality must be conditional on success")
    results = []
    for (dataset, model), group in frame.groupby(CONDITION[:2]):
        if dataset == "compas":
            continue
        full = group[group.method == FULL]
        for method, other in group.groupby("method"):
            if method == FULL:
                continue
            family = (
                "ablation"
                if method in WEIGHTED_VARIANTS
                else "optional" if method == "MCCE" else "required"
            )
            if dataset == "loan_scm":
                family = "loan_" + family
            for metric in ENDPOINTS:
                if metric == "causal_pct" and dataset != "loan_scm":
                    continue
                values = matched_values(full, other, metric)
                direction = 1 if MEASURES[metric][0] == "max" else -1
                stats = signed_ranks(values.iloc[:, 0] - values.iloc[:, 1], direction)
                delta = direction * (values.iloc[:, 0] - values.iloc[:, 1])
                results.append(
                    dict(
                        wins=int((delta > 0).sum()),
                        ties=int((delta == 0).sum()),
                        losses=int((delta < 0).sum()),
                        family=family,
                        dataset=dataset,
                        classifier=model,
                        other=method,
                        metric=metric,
                        direction=direction,
                        **stats
                    )
                )
    return adjust(pd.DataFrame(results))
