"""Create the four manuscript figures and their exact plotting inputs."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

base = Path(__file__).resolve().parents[2] / "results"
mpl.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.edgecolor": "#82929c",
        "axes.titleweight": "bold",
        "xtick.labelsize": 7.5,
    }
)
names = ["FA-GWO-APS", "Wachter", "DiCE-G", "NICE", "MOC"]
colors = ["#004a72", "#a14909", "#007963", "#9b386f", "#534ba4"]
marks = ["o", "s", "^", "D", "P"]
datasets = {
    "adult": "Adult Income",
    "german_credit": "South German Credit",
    "give_me_some_credit": "GiveMeSomeCredit",
}
keys = ["dataset", "classifier"]
stats = base / "statistics"
desc = pd.read_csv(stats / "Phase5_Descriptive_Statistics.csv")
means = (
    desc[desc.dataset.isin(datasets)]
    .pivot(index=keys + ["method"], columns="metric", values="mean")
    .reset_index()
)
paired = pd.read_csv(stats / "Phase5_Paired_Wilcoxon_Results.csv").rename(
    columns={"other": "method"}
)
labels = [name + " " + m for name in datasets.values() for m in ("LR", "MLP")]
index = []


def draw(slug, title, rq, purpose, metrics, headings, kind):
    stem = "phase5-" + slug
    folder = base / "figures"
    data = base / "figure_data" / (stem + ".csv")
    infer = kind in ("forest", "reduction")
    if infer:
        frame = paired[paired.metric.isin(metrics)].copy()
        if kind == "reduction":
            frame["reduction_pct"] = (
                100 * (1 - frame.full_mean / frame.other_mean)
            ).where((frame.n >= 2) & (frame.other_mean > 0))
    else:
        frame = means[keys + ["method", *metrics]].copy()
    frame["condition"] = (
        frame.dataset.map(datasets) + " " + frame.classifier.str.upper()
    )
    frame.to_csv(data, index=False)
    frame = pd.read_csv(data)
    fig, axes = plt.subplots(1, 2, figsize=(5.15, 2.85), sharey=True)
    fig.subplots_adjust(left=0.302, right=0.978, bottom=0.115, top=0.79, wspace=0.15)
    for ax, metric, heading in zip(axes, metrics, headings):
        ax.set_title(heading, fontsize=8.5, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.45, color="#cfd7de")
        for y in [1, 3, 5]:
            ax.axhspan(y - 0.5, y + 0.5, color="#f1f5f8", zorder=-2)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_yticks(np.arange(6), labels, fontsize=7.3)
        ax.set_ylim(5.5, -0.5)
        if infer:
            ax.axvline(0, lw=0.75, c="0.45")
        if kind == "cost":
            ax.set_xscale("log")
            ticks = (
                [500, 1000, 2500, 7500] if metric == "queries" else [0.2, 1, 5, 25, 125]
            )
            ax.set_xticks(ticks, [str(x) for x in ticks])
            ax.minorticks_off()
            ax.set_xlim((420, 9600) if metric == "queries" else (0.12, 315))
        elif kind != "forest":
            ax.set_xlim((-10, 105) if infer else (-4, 104))
            ax.set_xticks(range(0, 101, 25))
        for i, name in enumerate(names):
            if infer and not i:
                continue
            sub = frame[frame.method == name]
            if infer:
                sub = sub[sub.metric == metric]
            sub = sub.set_index("condition").loc[labels]
            y = np.arange(6) + (i - (2.5 if infer else 2)) * (0.19 if infer else 0.168)
            if kind == "forest":
                ax.hlines(y, sub.ci_low, sub.ci_high, color=colors[i], lw=1)
            field = {"forest": "mean_difference", "reduction": "reduction_pct"}.get(
                kind, metric
            )
            ax.scatter(
                sub[field],
                y,
                marker=marks[i],
                color=colors[i],
                s=12,
                zorder=4,
                linewidth=0.3,
            )
            for yy in y[sub[field].isna()]:
                ax.text(
                    0.085 if metric == "lof" else 0.96,
                    yy,
                    "NT",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=6.8,
                )
    handles = [
        Line2D(
            [],
            [],
            color=c,
            marker=m,
            ls="",
            ms=4,
            label={"NICE": "NICE-Native", "DiCE-G": "DiCE-Genetic"}.get(n, n),
        )
        for n, c, m in zip(names, colors, marks)
        if not infer or n != names[0]
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        frameon=False,
        ncol=len(handles),
        handlelength=0.75,
        columnspacing=1.1,
        handletextpad=0.35,
    )
    for ext in ("pdf", "svg"):
        fig.savefig(folder / (stem + "." + ext), dpi=600, facecolor="white")
    plt.close(fig)
    index.append(
        dict(
            filename="figures/" + stem + ".pdf",
            description=title,
            source_data=str(data.relative_to(base)),
            upstream="statistics/Phase5_"
            + ("Paired_Wilcoxon_Results" if infer else "Descriptive_Statistics")
            + ".csv",
            generating_script="experiments/reporting/generate.py",
            research_question=rq,
            scientific_purpose=purpose,
            latex_label="fig:p5-" + slug,
            inclusion="Main text",
        )
    )


draw(
    "validity-actionability",
    "Rates over all searches",
    "RQ1",
    "Separate prediction flips from usable returns",
    ["validity_pct", "success_pct"],
    ["Predictive validity (%)", "Actionable success (%)"],
    "rate",
)
draw(
    "relative-improvement",
    "Paired reductions relative to comparator",
    "RQ1",
    "Assess size and sign of matched quality changes",
    ["changed", "gower"],
    ["Fewer changes (%)", "Lower Gower distance (%)"],
    "reduction",
)
draw(
    "statistical-effects",
    "Mean differences with factual bootstrap intervals",
    "RQ2",
    "Contrast class proximity with local density",
    ["knn", "lof"],
    ["Neighbour distance gap", "LOF difference"],
    "forest",
)
draw(
    "quality-efficiency",
    "Resource use on the same attempts as the success figure",
    "RQ3",
    "Separate query economy from wall time",
    ["queries", "generation_s"],
    ["Charged rows (log scale)", "Seconds (log scale)"],
    "cost",
)
pd.DataFrame(index).to_csv(base / "figures" / "Figure_List.csv", index=False)
