"""Rebuild the main and matched ablation evidence without loading or running predictors."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from . import portable_stats as protocol
from .portable_stats import matched_values

PUB = Path(__file__).resolve().parents[2] / "results"
S, T = PUB / "statistics", PUB / "tables"
POLICY = json.loads((PUB.parent / "configs/publication/metric_execution_policy.json").read_text())
protocol.PROTOCOL = POLICY
METRICS = POLICY["metrics"]
FULL = "FA-GWO-APS"
GROUP = ["dataset", "classifier", "method"]
COUNT = {"adult": 40, "german_credit": 36, "compas": 40, "give_me_some_credit": 40}
METHODS = [FULL, "Wachter", "DiCE-G", "NICE", "MOC"]
QUALITY = ["changed", "minimal_pct", "gower", "mad", "knn", "lof"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def save(frame, name, folder=S):
    frame.to_csv(folder / (name + ".csv"), index=False)


def describe(d):
    metrics = list(METRICS) + ["changed_pct"]
    by_seed = d.groupby(GROUP + ["seed"], dropna=False)[metrics].agg(["mean", "count"])
    by_seed.columns = ["_".join(c) for c in by_seed.columns]
    by_seed = by_seed.reset_index()
    save(by_seed, "Phase5_Seed_Means")
    rows = []
    for keys, block in d.groupby(GROUP):
        runs = block.groupby("seed", dropna=False)[metrics].mean()
        people = block.groupby("instance_id")[metrics].mean()
        for metric in metrics:
            r, f = runs[metric], people[metric]
            rows.append(
                dict(
                    zip(GROUP, keys),
                    metric=metric,
                    mean=r.mean(),
                    seed_sd=r.std(),
                    repetitions=0 if keys[-1] == "NICE" else len(r),
                    defined_aggregates=r.count(),
                    factual_mean=f.mean(),
                    factual_sd=f.std(),
                    eligible_factuals=f.count(),
                    eligible_trials=block[metric].count(),
                    pooled_mean=block[metric].mean(),
                    attempts=len(block),
                    factuals=len(f),
                    deterministic=keys[-1] == "NICE",
                )
            )
    out = pd.DataFrame(rows)
    save(out, "Phase5_Descriptive_Statistics")
    save(
        d.groupby(GROUP + ["status", "termination"]).size().reset_index(name="records"),
        "Termination",
        T,
    )
    counts = (
        d.groupby(GROUP)
        .agg(
            records=("method", "size"),
            structural=("structural", "sum"),
            returned=("returned", "sum"),
            valid=("validity_pct", "sum"),
            actionable=("success_pct", "sum"),
            queries=("queries", "sum"),
            verification=("verification_rows", "sum"),
            exhausted=("exhausted", "sum"),
            batch_refused=("batch_refused", "sum"),
            generation_s=("generation_s", "sum"),
        )
        .reset_index()
    )
    for name in ("valid", "actionable"):
        counts[name] = (counts[name] / 100).astype(int)
    save(counts, "Coverage", T)
    return out


def paired(d):
    results = []
    for (dataset, model), g in d[~d.structural].groupby(GROUP[:2]):
        full = g[g.method == FULL]
        for method in METHODS[1:]:
            other = g[g.method == method]
            keys = ["instance_id"] if method == "NICE" else ["instance_id", "seed"]
            joined = full.merge(
                other,
                on=keys,
                validate="m:1" if method == "NICE" else "1:1",
                suffixes=("_f", "_b"),
            )
            for metric in METRICS:
                direct = 1 if protocol.MEASURES[metric][0] == "max" else -1
                both = joined.dropna(subset=[metric + "_f", metric + "_b"])
                # NICE's single measurement enters inference once per eligible factual.
                if method == "NICE":
                    a = full.groupby("instance_id")[metric].mean()
                    b = other.set_index("instance_id")[metric]
                    pair = pd.concat([a, b], axis=1).dropna().sort_index()
                else:
                    pair = matched_values(full, other, metric)
                vals = pair.to_numpy()
                diff = vals[:, 0] - vals[:, 1]
                aligned = direct * diff
                stats = protocol.signed_ranks(diff, direct)
                r = rankdata(abs(aligned[aligned != 0]))
                positives = r[aligned[aligned != 0] > 0].sum()
                negatives = r.sum() - positives
                if len(pair) > 1:
                    effect = (positives - negatives) / r.sum() if len(r) else 0
                    assert np.isclose(effect, stats["rank_biserial"])
                means = vals.mean(axis=0) if len(pair) else [np.nan, np.nan]
                lo, hi = sorted([direct * stats["ci_low"], direct * stats["ci_high"]])
                results.append(
                    dict(
                        dataset=dataset,
                        classifier=model,
                        other=method,
                        metric=metric,
                        family="required",
                        direction=direct,
                        common_stochastic_trials=(
                            len(both) if method != "NICE" else None
                        ),
                        full_trials=len(both),
                        other_trials=len(pair) if method == "NICE" else len(both),
                        full_mean=means[0],
                        other_mean=means[1],
                        n_nonzero=len(r),
                        W=min(positives, negatives) if len(pair) > 1 else None,
                        positive_ranks=positives,
                        negative_ranks=negatives,
                        oriented_difference=direct * stats["mean_difference"],
                        oriented_low=lo,
                        oriented_high=hi,
                        **stats,
                    )
                )
    out = protocol.adjust(pd.DataFrame(results))
    assert len(out) == 264 and out.groupby("metric").size().eq(24).all()
    for _, g in out.groupby("metric"):
        independent = multipletests(g.p_raw.fillna(1), method="holm")[1]
        np.testing.assert_allclose(g.p_holm.dropna(), independent[g.p_raw.notna()])
    out["family_size"] = 24
    out["test"] = np.select(
        [out.n < 2, out.n_nonzero == 0, out.n_nonzero <= 20],
        ["untestable", "all zero", "exact signed ranks"],
        default="normal corrected",
    )
    save(out, "Phase5_Paired_Wilcoxon_Results")
    keys = ["dataset", "classifier", "other", "metric"]
    save(
        out[
            keys
            + [
                "n",
                "n_nonzero",
                "direction",
                "full_mean",
                "other_mean",
                "rank_biserial",
                "mean_difference",
                "ci_low",
                "ci_high",
                "oriented_difference",
                "oriented_low",
                "oriented_high",
            ]
        ],
        "Phase5_Effect_Sizes_Confidence_Intervals",
    )
    save(
        out[
            keys
            + [
                "n",
                "n_nonzero",
                "common_stochastic_trials",
                "full_trials",
                "other_trials",
            ]
        ],
        "Phase5_Matched_Sample_Sizes",
    )
    save(
        out[keys + ["n", "p_holm", "rank_biserial", "decision"]], "Phase5_Win_Tie_Loss"
    )
    for grouping in [["other"], ["metric"], ["other", "metric"]]:
        tab = pd.crosstab([out[col] for col in grouping], out.decision).reindex(
            columns=["+", "=", "−", "NA"], fill_value=0
        )
        save(tab.reset_index(), "WTL_" + "_".join(grouping), T)
    return out


VARIANTS = P, F, N = ("Penalty-GWO", "FA-GWO", "FA-GWO-APS-NoPrune")
CONDITION = GROUP
METRICS = {m: 1 if protocol.MEASURES[m][0] == "max" else -1 for m in METRICS}
signed_ranks = protocol.signed_ranks
adjust = protocol.adjust


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


PAIRS = [(FULL, m, "ablation") for m in VARIANTS] + [
    (F, P, "adjacent"),
    (N, F, "adjacent"),
]


def contrasts(df):
    results = []
    for (dataset, model), group in df.groupby(CONDITION[:2]):
        if dataset == "compas":
            continue
        for left, right, family in PAIRS:
            a, b = (
                group[group.method == m].set_index(["instance_id", "seed"])
                for m in (left, right)
            )
            require(
                a.index.is_unique
                and b.index.is_unique
                and a.index.sort_values().equals(b.index.sort_values()),
                "Pairing",
            )
            for metric, direction in METRICS.items():
                common = pd.concat(
                    [a[metric], b[metric]], axis=1, keys=["left", "right"]
                ).dropna()
                paired = common.groupby(level="instance_id").mean()
                diff = (paired.left - paired.right).to_numpy()
                stats = signed_ranks(diff, direction)
                oriented = direction * diff
                nonzero = oriented[oriented != 0]
                ranks = rankdata(abs(nonzero))
                w = (
                    min(ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum())
                    if len(diff) >= 2
                    else np.nan
                )
                results.append(
                    dict(
                        dataset=dataset,
                        classifier=model,
                        method=left,
                        other=right,
                        family=family,
                        metric=metric,
                        direction=direction,
                        paired_rows=len(common),
                        left_mean=paired.left.mean(),
                        right_mean=paired.right.mean(),
                        eligible_left=a[metric].count(),
                        eligible_right=b[metric].count(),
                        nonzero=len(nonzero),
                        W=w,
                        wins=int((oriented > 0).sum()),
                        ties=int((oriented == 0).sum()),
                        losses=int((oriented < 0).sum()),
                        **stats,
                    )
                )
    return adjust(pd.DataFrame(results))


def ablation_summary(data):
    rows = []
    keys = GROUP + ["seed"]
    runs = data.groupby(keys)[list(METRICS)].mean().reset_index()
    macro = (
        runs[runs.dataset != "compas"]
        .groupby(["method", "seed"])[list(METRICS)]
        .mean()
        .reset_index()
    )
    macro["dataset"] = "macro_searchable"
    macro["classifier"] = "both"
    for keys, block in pd.concat([runs, macro]).groupby(GROUP):
        dataset, model, method = keys
        sub = data[data.method == method]
        sub = (
            sub[~sub.structural]
            if dataset == "macro_searchable"
            else sub[(sub.dataset == dataset) & (sub.classifier == model)]
        )
        assert len(block) == 15
        for metric in METRICS:
            values = block[metric]
            rows.append(
                dict(
                    zip(GROUP, keys),
                    metric=metric,
                    attempts=len(sub),
                    eligible=sub[metric].count(),
                    seeds=15,
                    defined_seeds=values.count(),
                    mean=values.mean(),
                    seed_sd=values.std(),
                )
            )
    save(pd.DataFrame(rows), "Phase6_Ablation_Summary")
    save(runs, "Phase6_Seed_Means")


def tally(tests, cols, filename):
    table = tests.groupby(cols + ["decision"]).size().unstack(fill_value=0)
    table = table.reindex(columns=["+", "=", "−", "NT"], fill_value=0)
    save(table.reset_index(), filename)


def accounting(frame, phase):
    out = (
        frame.groupby(GROUP)
        .agg(
            completed=("trial_id", "size"),
            structural=("structural", "sum"),
            factuals=("instance_id", "nunique"),
            seeds=("seed", "nunique"),
            returned=("returned", "sum"),
            successes=("success_pct", lambda s: int(s.sum() / 100)),
            generation_queries=("queries", "sum"),
            max_used=("queries", "max"),
            audit_queries=("verification_rows", "sum"),
            generation_s=("generation_s", "sum"),
        )
        .reset_index()
    )
    out["phase"] = phase
    out["reused"] = (phase == 6) & out.method.eq(FULL)
    out["cap"] = 7500
    out["expected"] = out.dataset.map(COUNT) * np.where(
        out.method.eq("NICE"), 1, 30 if phase == 5 else 15
    )
    out["missing"] = out.expected - out.completed
    assert out.missing.eq(0).all()
    out["searches"] = out.completed - out.structural
    out["failed_searches"] = out.searches - out.successes
    return out


if __name__ == "__main__":
    T.mkdir(parents=True, exist_ok=True)
    five = read(S / "Phase5_Main_Results_30seed.csv")
    six = read(S / "Phase6_Ablation_Results_15seed.csv")
    describe(five)
    a = paired(five)
    ablation_summary(six)
    b = contrasts(six)
    b["contrast"] = [
        {(F, P): "A", (N, F): "B", (FULL, N): "C", (FULL, P): "D", (FULL, F): "E"}[i]
        for i in zip(b.method, b.other)
    ]
    b["family_size"] = b.groupby(["family", "metric"]).metric.transform("size")
    assert len(b) == 330 and set(b.family_size) == {12, 18}
    for _, g in b.groupby(["family", "metric"]):
        adjusted = multipletests(g.p_raw.fillna(1), method="holm")[1]
        np.testing.assert_allclose(g.p_holm.dropna(), adjusted[g.p_raw.notna()])
    a["method"] = FULL
    for frame in (a, b):
        frame["decision"] = frame.decision.replace("NA", "NT")
    tally(a, ["other", "metric"], "Phase5_Main_Win_Tie_Loss")
    tally(b, ["contrast", "method", "other", "metric"], "Phase6_Ablation_Win_Tie_Loss")
    save(b, "Phase6_Ablation_Paired_Tests")
    a = a.rename(
        columns={
            "full_mean": "left_mean",
            "other_mean": "right_mean",
            "n_nonzero": "nonzero",
            "common_stochastic_trials": "paired_rows",
        }
    )
    combined = pd.concat([a.assign(phase=5), b.assign(phase=6)])
    save(
        combined[
            [
                "phase",
                "dataset",
                "classifier",
                "method",
                "other",
                "family",
                "metric",
                "direction",
                "paired_rows",
                "left_mean",
                "right_mean",
                "n",
                "nonzero",
                "W",
                "mean_difference",
                "ci_low",
                "ci_high",
                "rank_biserial",
                "p_raw",
                "p_holm",
                "family_size",
                "decision",
            ]
        ],
        "Complete_Statistical_Comparisons",
    )
    save(
        pd.concat([accounting(five, 5), accounting(six, 6)]),
        "Experimental_Budget_and_Completion",
    )
    print(pd.crosstab(b.contrast, b.decision))
