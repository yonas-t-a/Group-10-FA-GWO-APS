"""Build the eleven paper tables from the frozen results snapshot."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from experiments.report_data import (
    CONFIG,
    KEY,
    METRICS,
    ROOT,
    final_rank,
    grouped_gaps,
    matched,
    person_values,
    read_trials,
    reserved,
)
from src.ablation.variants import VARIANT_LABELS


def uncertainty(part, dataset, metric):
    """Resample people, preserving all their seeds; group gaps use within-group resampling."""
    rng = np.random.default_rng(42)
    draws = 2000
    sd = np.nan
    if metric in ("group_success_gap", "group_cost_gap"):
        attr = CONFIG["fairness_attribute"][dataset]
        outcome = "actionable" if metric == "group_success_gap" else "distance"
        means = (
            part.assign(group=part.factual.map(lambda x: json.loads(x)[attr]))
            .groupby(["group", "instance_id"])[outcome]
            .mean()
        )
        samples = []
        for _, g in means.dropna().groupby(level="group"):
            a = g.to_numpy()
            samples.append(rng.choice(a, (draws, len(a))).mean(axis=1))
        boot = np.ptp(samples, axis=0)
    elif metric in ("violation_pct", "causal_rate"):
        num, den = (
            ("violating_outputs", "returned")
            if metric == "violation_pct"
            else ("causal_consistent", "causal_checked")
        )
        pairs = part.groupby("instance_id")[[num, den]].sum()
        sd = (pairs[num] / pairs[den].replace(0, np.nan)).std()
        if (pairs[den] > 0).sum() < 2:
            return sd, np.nan, np.nan
        totals = pairs.to_numpy()[
            rng.integers(len(pairs), size=(draws, len(pairs)))
        ].sum(axis=1)
        boot = totals[totals[:, 1] > 0, 0] / totals[totals[:, 1] > 0, 1]
    else:
        values = person_values(part, metric).to_numpy()
        if metric == "minimal_pct":
            values = values / 100
        if len(values) < 2:
            return np.nan, np.nan, np.nan
        sd = np.std(values, ddof=1)
        boot = rng.choice(values, (draws, len(values))).mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return sd, low, high


def comparison(main, diversity, stability):
    records, denominators = [], []
    for key, group in main.groupby(KEY):
        d, f, m = key
        row = dict(zip(KEY, key))

        def subset(frame):
            return frame[
                (frame.dataset == d) & (frame.classifier == f) & (frame.method == m)
            ]

        groups = {"diversity": subset(diversity), "sensitivity": subset(stability)}
        gaps = dict(
            zip(["group_success_gap", "group_cost_gap"], grouped_gaps(group, d))
        )
        for metric, name in METRICS.items():
            part = groups.get(metric, group)
            status, unit = "available", "people with a measurement"
            n = 0
            val = np.nan
            if metric in gaps:
                val = gaps[metric]
                if CONFIG["fairness_attribute"][d]:
                    n = group.loc[
                        (
                            group.distance.notna()
                            if metric == "group_cost_gap"
                            else group.actionable.notna()
                        ),
                        "instance_id",
                    ].nunique()
                unit = "people contributing to protected-group means"
            elif metric in ("violation_pct", "causal_rate"):
                num, den = (
                    ("violating_outputs", "returned")
                    if metric == "violation_pct"
                    else ("causal_consistent", "causal_checked")
                )
                n = int(group[den].sum())
                if n:
                    val = group[num].sum() / n
                unit = den
            elif metric in part and len(part):
                values = person_values(part, metric)
                n = len(values)
                val = values.mean()
                if metric == "minimal_pct":
                    val /= 100
            if pd.isna(val):
                status = "NR" if part.empty else "NA"
                if m == "NICE" and metric == "diversity":
                    status = "NA"
            row[name] = val if status == "available" else status
            sd, low, high = (
                uncertainty(part, d, metric) if status == "available" else (np.nan,) * 3
            )
            denominators.append(
                dict(zip(KEY, key))
                | dict(
                    metric=name,
                    status=status,
                    estimate=val,
                    person_sd=sd,
                    ci_low=low,
                    ci_high=high,
                    eligible_n=n,
                    denominator_unit=unit,
                    included_trials=len(part),
                    included_people=part.instance_id.nunique(),
                    seeds=" ".join(map(str, sorted(part.seed.unique()))),
                )
            )
        records.append(row)
    return pd.DataFrame(records), pd.DataFrame(denominators)


def descriptive_tables(root):
    sizes, models, parameters = [], [], []
    nested = pd.read_csv(root / "evidence/nested-predictive-metrics.csv")
    loan = json.loads((root / "evidence/loan-predictive-results.json").read_text())
    for d in CONFIG["datasets"]:
        meta = json.loads((ROOT / f"data/metadata/{d}/preprocessing.json").read_text())
        counts = meta["split_target_counts"]
        sizes.append(
            dict(
                dataset=d,
                rows=sum(sum(y.values()) for y in counts.values()),
                inputs=len(meta["model_input_columns"]),
                **{name: len(fields) for name, fields in meta["feature_types"].items()},
                **{split: sum(values.values()) for split, values in counts.items()},
                unfavorable=sum(x["0"] for x in counts.values()),
                favorable=sum(x["1"] for x in counts.values()),
                reserved_held_out=len(reserved(d)),
                split_classes_json=json.dumps(counts),
            )
        )
        for f in CONFIG["classifiers"]:
            cfg = json.loads((ROOT / f"models/{d}/{f}/configuration.json").read_text())
            scores = (
                loan[f]["test"]
                if d == "loan_scm"
                else nested[(nested.dataset == d) & (nested.model == f)].iloc[0]
            )
            models.append(
                dict(
                    dataset=d,
                    classifier=f,
                    evaluation=(
                        "held-out test"
                        if d == "loan_scm"
                        else "pooled nested outer-fold predictions"
                    ),
                    threshold=cfg["threshold"],
                    **{
                        k: scores[k]
                        for k in (
                            "accuracy",
                            "precision",
                            "recall",
                            "f1",
                            "roc_auc",
                            "balanced_accuracy",
                            "tn",
                            "fp",
                            "fn",
                            "tp",
                        )
                    },
                )
            )
            for k, v in cfg.get("classifier_parameters", cfg.get("params")).items():
                parameters.append(
                    dict(dataset=d, component=f, parameter=k, value=json.dumps(v))
                )
        for k in ("desired_class", "threshold", "audit_reserve", "generation_budget"):
            v = CONFIG[k][d] if k == "generation_budget" else CONFIG[k]
            parameters.append(
                dict(dataset=d, component="protocol", parameter=k, value=json.dumps(v))
            )
    for key in ("fa_gwo_aps", "dice_genetic", "mcce", "nice"):
        for k, v in CONFIG[key].items():
            parameters.append(
                dict(dataset="all", component=key, parameter=k, value=json.dumps(v))
            )
    return {
        "dataset-summary": pd.DataFrame(sizes),
        "predictive-model-performance": pd.DataFrame(models),
        "hyperparameter-configuration": pd.DataFrame(parameters),
    }


def paired_stats(a, b):
    v = (a - b).dropna().to_numpy()
    if len(v) < 2:
        return dict(
            n=len(v),
            mean_difference=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
            p_raw=np.nan,
            rank_biserial=np.nan,
        )
    nonzero = v[v != 0]
    ranks = rankdata(abs(nonzero))
    effect = np.dot(np.sign(nonzero), ranks) / ranks.sum() if len(nonzero) else 0.0
    lo, hi = np.quantile(
        np.random.default_rng(42).choice(v, (2000, len(v))).mean(axis=1), [0.025, 0.975]
    )
    return dict(
        n=len(v),
        mean_difference=v.mean(),
        ci_low=lo,
        ci_high=hi,
        p_raw=wilcoxon(v).pvalue if len(nonzero) else 1.0,
        rank_biserial=effect,
    )


ENDPOINTS = ("actionable", "changed", "distance", "runtime", "queries")


def add_statistics(stats, d, f, other, control, treatment, kind):
    for metric in ENDPOINTS:
        if other == "NICE":
            a, b = person_values(control, metric), person_values(treatment, metric)
        else:
            pair = control.merge(
                treatment, on=["instance_id", "seed"], suffixes=("_full", "_other")
            )
            columns = [metric + "_full", metric + "_other"]
            pair = pair.dropna(subset=columns).groupby("instance_id")[columns].mean()
            a, b = pair[columns[0]], pair[columns[1]]
        stats.append(
            dict(
                dataset=d,
                classifier=f,
                comparison=f"FA-GWO-APS minus {other}",
                experiment=kind,
                metric=metric,
                **paired_stats(a, b),
            )
        )


def trials_by_variant(main, ablation, stats):
    comparison_seeds = set(json.loads((ROOT / "configs/ablation.json").read_text())["comparison_seeds"])
    rows, gaps = [], []
    for d in CONFIG["datasets"]:
        ids = set(reserved(d)[:3])
        for f in CONFIG["classifiers"]:
            full = main[
                (main.dataset == d)
                & (main.classifier == f)
                & (main.method == "FA-GWO-APS")
                & main.instance_id.isin(ids)
            ]
            for variant in VARIANT_LABELS:
                part = ablation[
                    (ablation.dataset == d)
                    & (ablation.classifier == f)
                    & (ablation.method == variant)
                ]

                def complete(frame):
                    return {
                        s
                        for s, g in frame.groupby("seed")
                        if set(g.instance_id) == ids and len(g) == len(ids)
                    }

                seeds = complete(part) & complete(full) & comparison_seeds
                groups = [full[full.seed.isin(seeds)], part[part.seed.isin(seeds)]]
                if seeds:
                    add_statistics(stats, d, f, variant, *groups, "ablation")
                for name, g in zip(["FA-GWO-APS", variant], groups):
                    row = dict(
                        dataset=d,
                        classifier=f,
                        matched_variant=variant,
                        method=name,
                        people=g.instance_id.nunique(),
                        repetitions=len(seeds),
                        seeds=" ".join(map(str, sorted(seeds))),
                        attempts=len(g),
                        status="available" if seeds else "NR",
                    )
                    for metric in ENDPOINTS:
                        vals = (
                            person_values(g, metric)
                            if len(g)
                            else pd.Series(dtype=float)
                        )
                        row[metric] = vals.mean()
                        row[metric + "_sd"] = vals.std()
                    rows.append(row)
                if seeds:
                    keyed = [
                        g.set_index(["instance_id", "seed"]).optimizer.map(final_rank)
                        for g in groups
                    ]
                    for index, left in keyed[0].items():
                        right = keyed[1].at[index]
                        if not left or not right:
                            continue
                        best = min(left, right)
                        for name, rank in zip(["FA-GWO-APS", variant], [left, right]):
                            first = next(
                                (j for j in range(4) if rank[j] != best[j]), None
                            )
                            gaps.append(
                                dict(
                                    dataset=d,
                                    classifier=f,
                                    instance_id=index[0],
                                    seed=index[1],
                                    paired_variant=variant,
                                    method=name,
                                    reference="better observed lexicographic incumbent in matched pair",
                                    certified_optimum="NA",
                                    first_differing_component=(
                                        (
                                            "unequal_class",
                                            "shortfall",
                                            "changed",
                                            "quality",
                                        )[first]
                                        if first is not None
                                        else "tie"
                                    ),
                                    reference_gap=(
                                        rank[first] - best[first]
                                        if first is not None
                                        else 0
                                    ),
                                )
                            )
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def build_tables(snapshot_dir, output_dir):
    root, out = Path(snapshot_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_main = read_trials(root, "main")
    main = matched(all_main, "main")
    diversity = matched(read_trials(root, "supplementary/diversity"), "diversity")
    stability = matched(read_trials(root, "supplementary/stability"), "stability")
    comp, denominators = comparison(main, diversity, stability)
    tables = descriptive_tables(root)
    for f, filename in (
        ("lr", "logistic-regression"),
        ("mlp", "multilayer-perceptron"),
    ):
        tables[filename] = comp[comp.classifier == f].drop(columns="classifier")
    stat, fitness, compute = [], [], []
    for (d, f, m), g in main.groupby(KEY):
        if m != "FA-GWO-APS":
            full = main[
                (main.dataset == d)
                & (main.classifier == f)
                & (main.method == "FA-GWO-APS")
            ]
            add_statistics(stat, d, f, m, full, g, "main")
        scored = [r for r in g.optimizer.map(final_rank) if r]
        for j, metric in enumerate(
            (
                "unfavorable_indicator",
                "probability_shortfall",
                "changed_features",
                "quality",
            )
        ):
            vals = pd.Series([r[j] for r in scored], dtype=float)
            fitness.append(
                dict(
                    dataset=d,
                    classifier=f,
                    method=m,
                    component=metric,
                    eligible_runs=len(vals),
                    best_lexicographic=min(scored)[j] if scored else np.nan,
                    mean=vals.mean(),
                    median=vals.median(),
                    sd=vals.std(),
                    status=(
                        "available" if scored else "NA" if m != "FA-GWO-APS" else "NR"
                    ),
                )
            )
        compute.append(
            dict(
                dataset=d,
                classifier=f,
                method=m,
                people=g.instance_id.nunique(),
                repetitions=g.seed.nunique(),
                attempts=len(g),
                online_seconds=g.runtime.mean(),
                preparation_seconds=g.preparation_seconds.mean(),
                evaluation_seconds=g.evaluation_seconds.mean(),
                online_queries=g.queries.mean(),
                budget=CONFIG["generation_budget"][d],
                success_within_budget=g.within_budget.mean(),
            )
        )
    tables["fitness-statistics"] = pd.DataFrame(fitness)
    tables["computational-performance"] = pd.DataFrame(compute)
    tables["ablation"], tables["optimality-gap"] = trials_by_variant(
        all_main, read_trials(root, "ablation"), stat
    )
    stats = pd.DataFrame(stat)
    for _, frame in stats.dropna(subset=["p_raw"]).groupby(
        ["experiment", "dataset", "classifier", "metric"]
    ):
        raw = frame.p_raw.sort_values()
        stats.loc[raw.index, "p_holm"] = np.minimum(
            1, np.maximum.accumulate(raw.to_numpy() * np.arange(len(raw), 0, -1))
        )
    tables["statistical-analysis"] = stats
    sensitivity = pd.read_csv(root / "evidence/development-sensitivity.csv").rename(
        columns={"value": "restart_probability", "amplitude": "initial_gwo_amplitude"}
    )
    tables["sensitivity-analysis"] = sensitivity.assign(
        cohort="development", generation_allowance=1360, seeds="101 202 303"
    )
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, na_rep="NA")
    denominators.to_csv(out.parent / "metric-denominators.csv", index=False)
    return tables


if __name__ == "__main__":
    build_tables(ROOT / "results", ROOT / "results/tables")
