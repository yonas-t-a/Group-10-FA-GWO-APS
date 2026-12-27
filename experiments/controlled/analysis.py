"""Predeclared paired contrasts. No independent observations for repeated checkpoints."""

import pandas as pd

from src.evaluation.protocol_stats import signed_ranks, adjust
from src.evaluation.matched import METRICS, matched_values
from .engine import PEN, FA, NO, FULL, require


MEASURES = {**METRICS, "objective": -1}
# Prefix and final component tests exclude the duplicate allocation contrast.
PAIRS = {
    "prefix": [("pre", FA, "pre", PEN), ("pre", NO, "pre", FA)],
    "final": [("end", FA, "end", PEN), ("end", NO, "end", FA)],
    "direct": [("end", FULL, "pre", NO)],
    "allocation": [("end", FULL, "end", NO)],
}
FAMILIES = {k: 6 * len(v) for k, v in PAIRS.items()}


def rows(result):
    job = result["job"]
    base = {
        k: job[k] for k in ("dataset", "classifier", "instance_id", "seed", "cohort")
    }
    for stage, method, record in [
        ("pre", job["prefix"], result["before"]),
        *(("end", m, r) for m, r in result["ends"].items()),
    ]:
        yield base | dict(
            stage=stage,
            method=method,
            prefix_hash=result["prefix_hash"],
            checkpoint_bytes=result["checkpoint_bytes"],
        ) | {
            k: v
            for k, v in record.items()
            if k
            not in ("values", "score", "branch", "ranks", "decisions", "prefix_hash")
        }


def analyze(df, folder, expected=None):
    require(
        set(df.cohort) == {"experimental"} and "compas" not in set(df.dataset),
        "Only searchable production records",
    )
    require(expected == 15 and len(df) == 232 * 7 * expected, "Incomplete study")
    require(set(df.seed) == set(range(1, expected + 1)), "Seeds")
    keys = ["dataset", "classifier", "stage", "method"]
    require(
        not df.duplicated(keys + ["instance_id", "seed"]).any(), "Duplicate endpoint"
    )
    runs = df.groupby(keys + ["seed"])[list(MEASURES)].mean()
    summary = runs.groupby(level=keys).agg(["count", "mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    result = []
    for (dataset, family), g in df.groupby(keys[:2]):

        def point(stage, name):
            return g[g.stage.eq(stage) & g.method.eq(name)]

        for group, pairs in PAIRS.items():
            for a, m, b, n in pairs:
                left, right = point(a, m), point(b, n)
                if group in ("allocation", "direct"):
                    ids = ["instance_id", "seed"]
                    require(
                        left.set_index(ids)
                        .prefix_hash.sort_index()
                        .equals(right.set_index(ids).prefix_hash.sort_index()),
                        "Unmatched branches",
                    )
                for metric, direction in MEASURES.items():
                    pair = matched_values(left, right, metric)
                    result.append(
                        dict(
                            dataset=dataset,
                            classifier=family,
                            family=group,
                            method=m,
                            other=n,
                            comparison=f"{m} {a} vs {n} {b}",
                            metric=metric,
                            direction=direction,
                            **signed_ranks(
                                pair.iloc[:, 0] - pair.iloc[:, 1], direction
                            ),
                        )
                    )
    out = adjust(pd.DataFrame(result))
    for group, size in FAMILIES.items():
        require(
            out[out.family == group].groupby("metric").size().eq(size).all(),
            "Holm family",
        )
    out["decision"] = out.decision.map(
        {"+": "Win", "−": "Loss", "=": "Tie", "NA": "NT"}
    )
    summary.to_csv(folder / "summary.csv")
    runs.to_csv(folder / "seed_means.csv")
    out.to_csv(folder / "paired.csv", index=False)
    out[out.metric.isin(METRICS)].groupby(
        ["family", "metric", "decision"]
    ).size().unstack(fill_value=0).reindex(
        columns=["Win", "Tie", "Loss", "NT"], fill_value=0
    ).to_csv(
        folder / "win_tie_loss.csv"
    )
