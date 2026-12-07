"""Select balanced held-out comparisons from the saved per-seed trials."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.records import CONFIG, ROOT

KEY = ["dataset", "classifier", "method"]
METRICS = {
    "validity": "validity_rate",
    "changed": "changed_feature_count",
    "changed_pct": "changed_feature_percentage",
    "minimal_pct": "one_deletion_minimality_rate",
    "distance": "gower_distance",
    "knn": "knn_manifold_distance",
    "lof": "local_outlier_factor",
    "fidelity": "local_surrogate_fidelity",
    "actionable": "actionable_success_rate",
    "violation_pct": "constraint_violation_rate",
    "causal_rate": "causal_consistency_rate",
    "diversity": "pairwise_diversity",
    "runtime": "execution_time_seconds",
    "queries": "predictive_model_queries",
    "within_budget": "success_within_query_budget",
    "sensitivity": "local_explanation_sensitivity",
    "group_success_gap": "group_recourse_success_gap",
    "group_cost_gap": "group_recourse_cost_gap",
}


def read_trials(root, folder):
    files = sorted((Path(root) / folder).glob("*.csv"))
    return (
        pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        if files
        else pd.DataFrame(columns=KEY + ["instance_id", "seed"])
    )


def reserved(dataset):
    return pd.read_csv(
        ROOT / f"data/factual_instances/{dataset}_factual.csv"
    ).instance_id.tolist()


def matched(frame, condition):
    blocks = []
    for d, rows in frame.groupby("dataset"):
        ids = set(reserved(d)[: None if condition == "main" else 10])
        seeds = set(range(1, CONFIG["report_seed_cap"] + 1))
        for f in CONFIG["classifiers"]:
            for m in CONFIG["methods"]:
                part = rows[(rows.classifier == f) & (rows.method == m)]
                complete = {
                    s
                    for s, g in part.groupby("seed")
                    if len(g) == len(ids) and set(g.instance_id) == ids
                }
                if m == "NICE":
                    if 1 not in complete:
                        seeds.clear()
                else:
                    seeds &= complete
        if seeds:
            blocks.append(
                rows[
                    rows.seed.isin(seeds) & (rows.method != "NICE")
                    | ((rows.method == "NICE") & (rows.seed == 1))
                ]
            )
    return pd.concat(blocks, ignore_index=True) if blocks else frame.iloc[:0].copy()


def person_values(rows, metric):
    return rows.groupby("instance_id")[metric].mean().dropna()


def final_rank(optimizer):
    path = json.loads(optimizer).get("incumbent", [])
    return tuple(path[-1][1]) if path else None


def grouped_gaps(rows, dataset):
    attr = CONFIG["fairness_attribute"][dataset]
    if not attr or rows.empty:
        return (np.nan, np.nan)
    people = (
        rows.assign(group=rows.factual.map(lambda x: json.loads(x)[attr]))
        .groupby(["group", "instance_id"])[["actionable", "distance"]]
        .mean()
    )

    def gap(metric):
        groups = people[metric].groupby(level="group")
        means = groups.mean()
        return (
            means.max() - means.min()
            if len(means) >= 2 and groups.count().min() >= 2
            else np.nan
        )

    return gap("actionable"), gap("distance")
