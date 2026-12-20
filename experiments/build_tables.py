"""Generate standalone LaTeX table fragments from the verified CSVs."""

from pathlib import Path
import json
import pandas as pd

root = Path(__file__).resolve().parents[1] / "results"
dest = root / "tables"


def read(name):
    return pd.read_csv(
        root / (name + ".csv"),
        float_precision="round_trip",
        keep_default_na=False,
        na_values=[""],
    )


def insert(key, lines):
    rows = "\n".join(
        x if isinstance(x, str) else " & ".join(map(str, x)) + r" \\" for x in lines
    )
    (dest / f"{key}.tex").write_text(rows + "\n")


datasets = {
    "adult": "Adult Income",
    "german_credit": "South German Credit",
    "compas": "COMPAS",
    "give_me_some_credit": "GiveMeSomeCredit",
}
methods = {
    "FA-GWO-APS": "FA-GWO-APS",
    "Wachter": "Wachter",
    "DiCE-G": "DiCE-Genetic",
    "NICE": "NICE-Native",
    "MOC": "MOC",
}
ds = read("tables/Datasets")
insert(
    "data",
    [
        [
            datasets[r.dataset],
            r.samples,
            r.train,
            r.validation,
            r.test,
            f"{r.favourable_rate*100:.1f}",
            f"{r.continuous}/{r.integer}/{r.ordinal}/{r.nominal}",
            f"{int(r.D)}/{int(r.encoded)}",
            r.mutable,
            f"{r.experimental}/{r.experimental_pool}",
        ]
        for r in ds.itertuples()
    ],
)
rows = []
for m in read("tables/Predictive_models").query("split=='test'").itertuples():
    s = json.loads(m.selected)
    params = (
        str(s["C"])
        if m.model == "lr"
        else (
            ",".join(map(str, s["hidden_layer_sizes"]))
            + f" / {s['alpha']:g} / {s['learning_rate_init']:g}"
        ).replace("1e-05", r"$10^{-5}$")
    )
    label = (r"\multirow{2}{*}{" + datasets[m.dataset] + "}") if m.model == "lr" else ""
    rows.append(
        [label, m.model.upper(), params]
        + [
            f"{x*100:.2f}"
            for x in [
                m.accuracy,
                m.precision,
                m.recall,
                m.f1,
                m.roc_auc,
                m.balanced_accuracy,
                m.adverse_recall,
            ]
        ]
    )
insert("models", rows)

desc = read("statistics/Phase5_Descriptive_Statistics")


def fmt(x, precision=2):
    if abs(x) < 1e-9:
        return "0"
    if abs(x) >= 1000:
        return f"{x:.0f}"
    if abs(x) >= 100:
        return f"{x:.1f}".removesuffix(".0")
    if abs(x) < 0.005:
        return f"{x:.1g}".replace("e-0", "e-")
    return f"{x:.{precision}f}"


def cell(block, metric, method):
    b = block.loc[metric]
    r = b.loc[method]
    up = metric.endswith("_pct")
    best = b["mean"].max() if up else b["mean"].min()
    scale = 1000 if metric in ("gower", "knn") else 1
    if pd.isna(r["mean"]):
        return "NA"
    value = fmt(r["mean"] * scale)
    if method == "FA-GWO-APS" and abs(best - r["mean"]) <= 1e-12:
        value = r"\textbf{" + value + "}"
    sd = "--" if pd.isna(r.seed_sd) else fmt(r.seed_sd * scale)
    return value + r"\,(" + sd + ")"


fields = (
    "validity_pct satisfaction_pct success_pct changed minimal_pct "
    "gower mad knn lof queries generation_s"
).split()
for model in ("lr", "mlp"):
    rows = []
    for dataset in ("adult", "german_credit", "give_me_some_credit"):
        block = desc[(desc.dataset == dataset) & (desc.classifier == model)]
        block = block.set_index(["metric", "method"]).sort_index()
        if rows:
            rows.append(r"\midrule")
        group = r"\multirow{5}{*}{" + datasets[dataset] + "}"
        for method, label in methods.items():
            rows.append(
                [group, label] + [cell(block, field, method) for field in fields]
            )
            group = ""
    insert(model, rows)

tests = read("statistics/Phase5_Paired_Wilcoxon_Results")
metrics = dict(
    zip(
        "success_pct validity_pct satisfaction_pct changed minimal_pct gower mad knn lof queries generation_s".split(),
        ["AS", "PV", "ACS", "$S$", "Min", "$G$", "$L$", "$K$", "LOF", "$Q$", "$T$"],
    )
)
tally = read("tables/WTL_other_metric").set_index(["other", "metric"])


def count(row):
    return "/".join(str(int(row[k])) for k in ["+", "=", "−", "NA"])


rows = [
    [symbol] + [count(tally.loc[(name, key)]) for name in list(methods)[1:]]
    for key, symbol in metrics.items()
]
rows.extend(
    [
        r"\midrule",
        ["Total"] + [count(tally.loc[name].sum()) for name in list(methods)[1:]],
    ]
)
insert("tally", rows)


def prob(x):
    if x >= 0.001:
        return f"{x:.3f}"
    a, b = f"{x:.1e}".split("e")
    return "$" + a + r"\cdot10^{" + str(int(b)) + "}$"


def signed(x):
    return "$" + f"{x:.2f}" + "$"


rows = []
contrasts = [
    "adult lr NICE success_pct",
    "adult mlp NICE success_pct",
    "adult lr DiCE-G knn",
    "german_credit lr DiCE-G changed",
    "german_credit lr Wachter mad",
    "german_credit mlp Wachter mad",
    "german_credit mlp NICE knn",
    "german_credit lr MOC generation_s",
    "give_me_some_credit mlp NICE success_pct",
    "give_me_some_credit lr NICE validity_pct",
    "give_me_some_credit mlp MOC success_pct",
    "give_me_some_credit lr MOC generation_s",
]
previous = None
for spec in contrasts:
    ds, model, method, key = spec.split()
    if previous != ds:
        if previous:
            rows.append(r"\addlinespace[3pt]")
        rows.append(r"\multicolumn{9}{@{}l}{\textit{" + datasets[ds] + r"}}\\")
        previous = ds
    b = tests[
        (tests.dataset == ds)
        & (tests.classifier == model)
        & (tests.other == method)
        & (tests.metric == key)
    ]
    r = b.iloc[0]
    scale = 1000 if key == "knn" else 1
    rows.append(
        [
            model.upper(),
            methods[method],
            metrics[key],
            f"{r.n}/{r.n_nonzero}",
            signed(r.mean_difference * scale),
            f"$[{r.ci_low*scale:.2f},{r.ci_high*scale:.2f}]$",
            signed(r.rank_biserial),
            prob(r.p_raw),
            prob(r.p_holm),
        ]
    )
insert("tests", rows)
macro = (
    read("statistics/Phase6_Ablation_Summary")
    .query("dataset=='macro_searchable'")
    .set_index(["method", "metric"])
)
variants = ["Penalty-GWO", "FA-GWO", "FA-GWO-APS-NoPrune", "FA-GWO-APS"]


def display(method, metric):
    r = macro.loc[method, metric]
    factor = 1000 if metric in ("gower", "knn") else 1
    digits = {"changed": 3, "queries": 0, "generation_s": 1}.get(metric, 2)
    return f'{r["mean"]*factor:.{digits}f}\\,({r.seed_sd*factor:.{digits}f})'


insert(
    "ablation",
    [
        [("Full " + m if m == variants[-1] else m)]
        + [
            display(m, k)
            for k in ("changed", "gower", "knn", "queries", "generation_s")
        ]
        for m in variants
    ],
)
audit = read("statistics/Phase6_Ablation_Paired_Tests")
rows = []
for code, label in zip(
    "ABCDE",
    [
        "FA-GWO vs. Penalty",
        "NoPrune vs. FA-GWO",
        "Full vs. NoPrune",
        "Full vs. Penalty",
        "Full vs. FA-GWO",
    ],
):
    block = audit[audit.contrast == code]
    test = block[
        (block.dataset == "give_me_some_credit")
        & (block.classifier == "mlp")
        & (block.metric == "queries")
    ].iloc[0]
    counts = "/".join(
        str(int(block.decision.eq(k).sum())) for k in ["+", "=", "−", "NT"]
    )
    rows.append(
        [
            label,
            counts,
            f'{test["n"]}/{test.nonzero}',
            f"${test.mean_difference:.0f}$",
            signed(test.rank_biserial),
            prob(test.p_raw),
            prob(test.p_holm),
        ]
    )
insert("component", rows)
