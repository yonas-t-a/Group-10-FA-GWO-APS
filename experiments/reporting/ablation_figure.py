"""Paired resource differences, with factual-level bootstrap intervals."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

root = Path(__file__).resolve().parents[2] / "results"
mpl.rcParams.update(
    {
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#8596a1",
    }
)
src = "statistics/Phase6_Ablation_Paired_Tests.csv"
name = "ablation-component-effects"
data = "figure_data/" + name + ".csv"
df = pd.read_csv(root / src, float_precision="round_trip")
plot = df[df.contrast.isin(list("ABC")) & df.metric.isin(["queries", "generation_s"])]
assert len(plot) == 36
plot.to_csv(root / data, index=False)
styles = [
    ("A", "Feasibility handling", "#004a72", "o"),
    ("B", "APS", "#a14909", "s"),
    ("C", "Pruning allocation", "#007963", "D"),
]
datasets = {
    "adult": "Adult Income",
    "german_credit": "South German Credit",
    "give_me_some_credit": "GiveMeSomeCredit",
}
grid = [(k, c) for k in datasets for c in ["lr", "mlp"]]
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.49), sharey=True)
fig.subplots_adjust(left=0.298, right=0.978, bottom=0.12, top=0.795, wspace=0.145)
for ax, metric, label in zip(
    axes,
    ["queries", "generation_s"],
    ["Model queries (thousands)", "Generation time (s)"],
):
    scale = 1000 if metric == "queries" else 1
    ax.set_title(label, fontsize=8.3, weight="bold", pad=5)
    ax.axvline(0, color="#65747f", lw=0.8)
    for j in range(1, 6):
        ax.axhline(j - 0.5, color="#d6dfe4", lw=0.55)
    for i, (c, _, color, marker) in enumerate(styles):
        rows = plot[(plot.metric == metric) & (plot.contrast == c)].set_index(
            ["dataset", "classifier"]
        )
        for j, key in enumerate(grid):
            row = rows.loc[key]
            y = j + (i - 1) * 0.24
            ax.plot(
                [row.ci_low / scale, row.ci_high / scale], [y, y], lw=1.3, color=color
            )
            ax.plot(
                row.mean_difference / scale,
                y,
                marker=marker,
                ms=3.8,
                mec=color,
                mfc="white" if row.decision == "=" else color,
            )
    ax.set_ylim(5.54, -0.55)
    ax.set_yticks(range(6), [datasets[d] + " " + c.upper() for d, c in grid])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2)
    ax.margins(x=0.08)
axes[0].set_xticks([-8, -6, -4, -2, 0])
handles = [
    Line2D([], [], marker=m, ms=4, lw=0, color=color, label=t)
    for _, t, color, m in styles
]
fig.legend(
    handles=handles,
    ncol=3,
    frameon=False,
    loc="upper center",
    handlelength=1,
    columnspacing=1.6,
)
for ext in ["pdf", "svg"]:
    fig.savefig(root / f"figures/{name}.{ext}", facecolor="white")
path = root / "figures/Figure_List.csv"
items = pd.read_csv(path)
items = items[items.research_question != "RQ4"].copy().reset_index(drop=True)
items.loc[len(items)] = [
    f"figures/{name}.pdf",
    "Sequential effects with 95% intervals",
    data,
    src,
    "experiments/reporting/ablation_figure.py",
    "RQ4",
    "Distinguish query and time differences",
    "fig:ablation-effects",
    "Main text",
]
items.to_csv(path, index=False)
