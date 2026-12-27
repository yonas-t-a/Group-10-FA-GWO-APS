"""Analyze each controlled timing seed separately, with stratified intervals."""

import pandas as pd
import numpy as np
from scipy.stats import rankdata
from experiments import phase5 as p5
from experiments.phase5 import require
from experiments.report_data import RELEASE, save_csv
from experiments.import_snapshot import read
from src.evaluation.protocol_stats import signed_ranks
from src.evaluation.matched import holm

METHODS = RELEASE["methods"]
CONDITION = ["dataset", "classifier"]
PAIR = CONDITION + ["instance_id"]


def csv(path, table):
    save_csv(table, path)


def verify(root, seed):
    df = read(root / "runtime" / f"seed-{seed:02}.csv")
    require(
        df.trial_id.nunique() == len(df) == 560
        and set(df.method) == set(METHODS)
        and df.timing_seed.eq(seed).all()
        and not df.duplicated([*PAIR, "method"]).any()
        and df.order_index.tolist() == list(range(1, 561))
        and df.groupby(PAIR).size().eq(7).all()
        and df.structural.eq(df.dataset.eq("compas")).all()
        and df.queries.between(0, 7500).all()
        and df.budget.eq(7500).all()
        and df.queries.eq(df.requested_rows - df.cache_hits - df.refused_rows).all()
        and df.loc[df.method == "NICE", "seed"].isna().all()
        and df.loc[df.method != "NICE", "seed"].eq(seed).all(),
        "Timing schedule or ledger",
    )
    require(
        set(df.dataset) == set(RELEASE["counts"])
        and df.classifier.isin(RELEASE["models"]).all()
        and df.online_s.gt(0).all()
        and df.loc[df.structural, "queries"].eq(0).all(),
        "Unmatched timing conditions",
    )
    np.testing.assert_allclose(
        df.online_s, df.generation_s + df.immutable_predicate_s, atol=1e-12
    )
    return df


def describe(group):
    t = group.online_s
    eligible = group[group.success_pct == 100]
    q1, q3 = t.quantile([0.25, 0.75])
    row = dict(
        n=len(group),
        mean_s=t.mean(),
        sd_s=t.std(),
        median_s=t.median(),
        q1_s=q1,
        q3_s=q3,
        iqr_s=q3 - q1,
        min_s=t.min(),
        max_s=t.max(),
        queries_mean=group.queries.mean(),
        queries_sd=group.queries.std(),
        queries_total=group.queries.sum(),
        independent_rows=group.verification_rows.sum(),
        validity_pct=group.validity_pct.mean(),
        returned=group.returned.sum(),
        satisfaction_pct=group.satisfaction_pct.mean(),
        success_pct=group.success_pct.mean(),
        eligible=len(eligible),
        success_only_s=eligible.online_s.mean(),
        preparation_s=group.preparation_s.mean(),
        verification_s=group.verification_s.mean(),
        structural_checks=group.structural.sum(),
        mean_check_s=group.structural_check_s.mean(),
        infeasible=group.status.eq("structural_infeasibility").sum(),
    )
    for k in p5.QUALITY:
        row[k] = eligible[k].mean()
        row[k + "_sd"] = eligible[k].std()
    return row


def summary(df):
    return pd.DataFrame(
        [dict(method=m, **describe(df[df.method == m])) for m in METHODS]
    ).set_index("method")


def analyze(root, seed):
    S = root / "statistics" / f"runtime-{seed:02}"
    df = verify(root, seed)
    active = df[~df.structural]
    primary, checks, all_attempts = map(summary, (active, df[df.structural], df))
    reference = p5.FULL
    primary["relative"] = primary.mean_s / primary.at[reference, "mean_s"]
    conditions = []
    for (dataset, family), part in df.groupby(CONDITION):
        for method in METHODS:
            conditions.append(
                dict(
                    dataset=dataset,
                    classifier=family,
                    method=method,
                    population="structural" if dataset == "compas" else "optimization",
                    **describe(part[part.method == method]),
                )
            )
    strata = pd.DataFrame(conditions)
    require(len(strata) == 56 and strata.n.eq(10).all(), "Condition sizes")
    times = active.pivot(index=PAIR, columns="method", values="online_s").sort_index()
    require(times.shape == (60, 7) and times.notna().all().all(), "Timing pairs")
    rng = np.random.default_rng(42)
    indices = np.concatenate(
        [
            rng.choice(ix, size=(10000, len(ix)))
            for ix in times.groupby(level=CONDITION).indices.values()
        ],
        axis=1,
    )
    means = times[METHODS].to_numpy()[indices].mean(axis=1)
    primary["ci_low_s"], primary["ci_high_s"] = np.quantile(
        means, [0.025, 0.975], axis=0
    )
    tests = []
    for k, m in enumerate(METHODS[1:], 1):
        diff = (times[reference] - times[m]).to_numpy()
        result = signed_ranks(diff, -1)
        nz = diff[diff != 0]
        ranks = rankdata(abs(nz))
        oriented = -(np.sign(nz) @ ranks) / ranks.sum() if len(nz) else 0
        require(np.isclose(oriented, result["rank_biserial"]), "Effect sign")
        lo, hi = np.quantile(means[:, 0] - means[:, k], [0.025, 0.975])
        result.update(
            ci_low=lo,
            ci_high=hi,
            comparator=m,
            relative=primary.at[m, "relative"],
            nonzero=len(nz),
            faster=int((diff < 0).sum()),
            slower=int((diff > 0).sum()),
        )
        tests.append(result)
    contrasts = pd.DataFrame(tests)
    contrasts["p_holm"] = holm(contrasts.p_raw.fillna(1)).where(contrasts.p_raw.notna())
    contrasts["result"] = [
        (
            "NT"
            if pd.isna(r.p_holm)
            else (
                "Tie"
                if r.p_holm >= 0.05 or not r.rank_biserial
                else "Win" if r.rank_biserial > 0 else "Loss"
            )
        )
        for r in contrasts.itertuples()
    ]
    ordered = contrasts.sort_values("p_raw")
    np.testing.assert_allclose(
        ordered.p_holm,
        np.minimum(
            1, np.maximum.accumulate(ordered.p_raw.to_numpy() * np.arange(6, 0, -1))
        ),
    )
    for name, table in [
        ("optimization_runtime_summary", primary),
        ("compas_structural_runtime_summary", checks),
        ("overall_attempt_runtime_summary", all_attempts),
    ]:
        csv(S / (name + ".csv"), table.reset_index())
    csv(S / "paired_runtime_contrasts.csv", contrasts)
    csv(
        S / "runtime_bootstrap_intervals.csv",
        contrasts[["comparator", "n", "mean_difference", "ci_low", "ci_high"]],
    )
    csv(S / "runtime_by_dataset_and_classifier.csv", strata)
    csv(
        S / "local_benchmark_query_summary.csv",
        primary[
            ["n", "queries_mean", "queries_sd", "queries_total", "independent_rows"]
        ].reset_index(),
    )
    csv(
        S / "quality_runtime_tradeoff_summary.csv",
        primary[
            ["n", "eligible", "success_pct", "mean_s", "success_only_s", *p5.QUALITY]
        ].reset_index(),
    )
