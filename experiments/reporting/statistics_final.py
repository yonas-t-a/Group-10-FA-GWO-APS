"""Rebuild the seven-method report and the equal-budget component tests."""

import argparse
import json
import pandas as pd
from experiments import additional
from experiments.controlled import analysis
from experiments.import_snapshot import check_inputs, load_blocks, controlled_cost
from experiments.phase5 import FULL, require, configuration
from experiments.report_data import RESULTS, LOCAL, RELEASE, save_csv
from src.evaluation.matched import METRICS, CONDITION, matched_values
from src.evaluation.protocol_stats import signed_ranks, adjust

METHODS = RELEASE["methods"]


def comparisons(active):
    rows = []
    for (dataset, model), group in active.groupby(CONDITION[:2]):
        control = group[group.method == FULL]
        for method in METHODS[1:]:
            other = group[group.method == method]
            for metric, direction in METRICS.items():
                pairs = matched_values(control, other, metric)
                delta = pairs.iloc[:, 0] - pairs.iloc[:, 1]
                reduction = None
                if metric in ("changed", "gower", "mad") and len(pairs) >= 2:
                    full, baseline = pairs.mean()
                    if baseline > 0:
                        reduction = 100 * (baseline - full) / baseline
                rows.append(
                    dict(
                        dataset=dataset,
                        classifier=model,
                        family="expanded",
                        other=method,
                        metric=metric,
                        direction=direction,
                        reduction=reduction,
                        **signed_ranks(delta, direction),
                    )
                )
    out = adjust(pd.DataFrame(rows))
    require(out.groupby("metric").size().eq(36).all(), "Incorrect Holm family")
    out.decision = out.decision.map({"+": "Win", "−": "Loss", "=": "Tie", "NA": "NT"})
    return out


def counts(tests, keys):
    return (
        tests.groupby(keys + ["decision"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Win", "Tie", "Loss", "NT"], fill_value=0)
        .reset_index()
    )


def main_tables(main, stats, tables):
    active = main[~main.structural]
    seeds = active.groupby(CONDITION + ["seed"], dropna=False)[list(METRICS)].agg(
        ["mean", "count"]
    )
    seeds.columns = ["_".join(pair) for pair in seeds.columns]
    save_csv(seeds.reset_index(), stats / "seed_means.csv")
    means = seeds.groupby(level=CONDITION).agg(
        {name + "_mean": ["count", "mean", "std"] for name in METRICS}
    )
    means.columns = [
        name.removesuffix("_mean") + "_" + stat for name, stat in means.columns
    ]
    groups = active.groupby(CONDITION)
    means = (
        means.join(groups.instance_id.nunique().rename("factuals"))
        .join(groups[list(METRICS)].count().add_suffix("_eligible"))
        .reset_index()
    )
    for name, model in [
        ("logistic-regression", "lr"),
        ("multilayer-perceptron", "mlp"),
    ]:
        save_csv(means[means.classifier == model], tables / (name + ".csv"))
    tests = comparisons(active)
    save_csv(tests, stats / "paired_contrasts.csv")
    save_csv(counts(tests, ["metric"]), stats / "win_tie_loss.csv")
    save_csv(counts(tests, ["other", "metric"]), tables / "WTL_other_metric.csv")
    save_csv(counts(tests, ["other"]), tables / "WTL_other.csv")
    totals = main.groupby("method").agg(
        assignments=("queries", "size"),
        checks=("structural", "sum"),
        queries=("queries", "sum"),
        independent=("verification_rows", "sum"),
        generation_s=("generation_s", "sum"),
        returned=("returned", "sum"),
        successes=("success_pct", lambda x: int(x.sum() / 100)),
    )
    totals["searches"] = totals.assignments - totals.checks
    save_csv(totals.reset_index(), stats / "method_totals.csv")
    save_csv(
        main.groupby(CONDITION + ["status", "termination"])
        .size()
        .reset_index(name="attempts"),
        tables / "Termination.csv",
    )
    coverage = main.groupby(CONDITION).agg(
        records=("queries", "size"),
        structural=("structural", "sum"),
        returned=("returned", "sum"),
        valid=("validity_pct", lambda x: int(x.sum() / 100)),
        actionable=("success_pct", lambda x: int(x.sum() / 100)),
        queries=("queries", "sum"),
        verification=("verification_rows", "sum"),
        exhausted=("exhausted", "sum"),
        batch_refused=("batch_refused", "sum"),
        generation_s=("generation_s", "sum"),
    )
    save_csv(coverage.reset_index(), tables / "Coverage.csv")
    configs = means[
        CONDITION
        + [
            k + "_" + s
            for k in ("queries", "generation_s", "success_pct")
            for s in ("mean", "std")
        ]
    ]
    save_csv(configs, tables / "computational-performance.csv")
    configurations = []
    for method in METHODS:
        options = (
            additional.OPTIONS
            if method == additional.AIME
            else configuration(method)["parameters"]
        )
        configurations.append(
            dict(
                method=method,
                configuration_id=main.loc[
                    main.method == method, "configuration_id"
                ].iloc[0],
                parameters=json.dumps(options),
                budget=RELEASE["budget"],
            )
        )
    save_csv(pd.DataFrame(configurations), tables / "Configurations.csv")


def ablation_tables(abl, stats, tables):
    active = abl[~abl.structural]
    cost = controlled_cost(active)
    save_csv(pd.DataFrame([cost]), stats / "ablation_cost.csv")
    folder = stats / "ablation"
    folder.mkdir(exist_ok=True)
    analysis.analyze(active, folder, expected=15)
    seed = (
        active[active.stage == "end"]
        .groupby(["method", "seed", "dataset", "classifier"])[list(METRICS)]
        .mean()
    )
    values = seed.groupby(level=["method", "seed"]).mean()
    require(values.notna().all().all(), "Missing condition in controlled summary")
    summary = values.groupby(level="method").agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    save_csv(summary.reset_index(), tables / "ablation.csv")
    tests = pd.read_csv(folder / "paired.csv")
    primary = tests[tests.metric.isin(METRICS)]
    require(len(primary) == 396, "Wrong controlled comparison count")
    tests = primary[
        (primary.dataset == "give_me_some_credit")
        & (primary.classifier == "mlp")
        & (primary.metric == "queries")
    ].copy()
    query = (
        active[(active.dataset == "give_me_some_credit") & (active.classifier == "mlp")]
        .groupby(["stage", "method", "instance_id"])
        .queries.mean()
    )
    nonzero = []
    for row in tests.itertuples():
        first = "pre" if row.family == "prefix" else "end"
        second = "pre" if row.family in ("prefix", "direct") else "end"
        diff = query[first, row.method] - query[second, row.other]
        nonzero.append(diff.ne(0).sum())
    tests["nonzero"] = nonzero
    summary = counts(primary, ["family", "comparison"])
    save_csv(
        tests.merge(summary, on=["family", "comparison"], validate="1:1"),
        tables / "ablation_tests.csv",
    )
    print("Controlled study:", cost)


def report(root):
    if root == RESULTS:
        check_inputs()
    main = load_blocks(root, "main")
    abl = load_blocks(root, "ablation")
    stats, tables = root / "statistics", root / "tables"
    stats.mkdir(exist_ok=True, parents=True)
    main_tables(main, stats, tables)
    ablation_tables(abl, stats, tables)
    if root == RESULTS:
        from experiments.runtime.statistics import analyze

        for seed in (1, 2):
            analyze(root, seed)
    print(
        f"{len(main):,} main records, {abl.stage.eq('end').sum():,} ablation records including {abl.structural.sum():,} structural checks."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    report(LOCAL if parser.parse_args().local else RESULTS)
