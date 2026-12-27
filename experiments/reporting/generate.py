"""Rebuild the original two-panel manuscript figures for the seven-method campaign."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


from experiments.report_data import RELEASE

DATA = {
    "adult": "Adult Income",
    "german_credit": "South German Credit",
    "give_me_some_credit": "GiveMeSomeCredit",
}
METHODS = RELEASE["methods"]
NAMES = [
    {"DiCE-G": "DiCE-Genetic", "NICE": "NICE-Native"}.get(name, name)
    for name in METHODS
]
ROWS = [(d, c) for d in DATA for c in RELEASE["models"]]


COLORS = ["#004a72", "#a14909", "#007963", "#9b386f", "#534ba4", "#87522a", "#39657b"]
MARKS = ["o", "s", "^", "D", "P", "v", "X"]
LABELS = [f"{DATA[d]} {c.upper()}" for d, c in ROWS]
FIGURES = {
    "validity-actionability": [
        ("validity_pct", "Predictive validity (%)"),
        ("success_pct", "Actionable success (%)"),
    ],
    "matched-reductions": [
        ("changed", "Fewer changes (%)"),
        ("gower", "Lower Gower distance (%)"),
    ],
    "manifold-plausibility": [
        ("knn", "Neighbour distance gap"),
        ("lof", "LOF difference"),
    ],
    "computational-cost": [
        ("queries", "Charged rows (log scale)"),
        ("generation_s", "Seconds (log scale)"),
    ],
}


def format_axis(ax, metric, title):
    ax.set_title(title, fontsize=8.5, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=0.45, color="#cfd7de")
    for y in (1, 3, 5):
        ax.axhspan(y - 0.5, y + 0.5, color="#f1f5f8", zorder=-2)
    ax.tick_params(axis="both", length=0, pad=4)
    ax.set_yticks(range(6), LABELS, fontsize=7.3)
    ax.set_ylim(5.5, -0.5)
    if metric in ("queries", "generation_s"):
        ax.set_xscale("log")
        ticks = [500, 1000, 2500, 7500] if metric == "queries" else [0.2, 1, 5, 25, 125]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim((420, 9600) if metric == "queries" else (0.12, 315))
    elif metric.endswith("_pct"):
        ax.set_xlim(-4, 104)
        ax.set_xticks(range(0, 101, 25))
    else:
        ax.axvline(0, lw=0.75, c="0.45")
        if metric in ("changed", "gower"):
            ax.set_xlim(-26 if metric == "gower" else -10, 105)
            ax.set_xticks(range(0, 101, 25))
        elif metric == "knn":
            ax.set_xlim(-0.029, 0.089)
            ax.set_xticks([-0.025, 0, 0.025, 0.05, 0.075])
            ax.tick_params(axis="x", labelsize=6.65)
        else:
            ax.set_xlim(-1.65, 0.25)
            ax.set_xticks([-1.5, -1, -0.5, 0])


def draw(slug, panels, means, tests, folder):
    paired = slug in ("matched-reductions", "manifold-plausibility")
    methods = range(int(paired), len(METHODS))
    fig, axes = plt.subplots(1, 2, figsize=(370.607 / 72, 205.093 / 72), sharey=True)
    fig.subplots_adjust(left=0.302, right=0.978, bottom=0.115, top=0.79, wspace=0.15)
    for ax, (metric, title) in zip(axes, panels):
        format_axis(ax, metric, title)
        for i in methods:
            name = METHODS[i]
            y = np.arange(6) + ((i - 3.5) * 0.15 if paired else (i - 3) * 0.13)
            if paired:
                sub = tests.loc[[(d, c, name, metric) for d, c in ROWS]]
                if metric in ("knn", "lof"):
                    ax.hlines(y, sub.ci_low, sub.ci_high, color=COLORS[i], lw=1)
                    x = sub.mean_difference.to_numpy()
                else:
                    x = sub.reduction.to_numpy()
                for yy, n, value in zip(y, sub.n, x):
                    if np.isnan(value):
                        # Stagger adjacent NT labels on the GiveMeSomeCredit LR row.
                        pos = 0.09 if metric == "lof" else 0.96
                        if i == 5:
                            pos += 0.13 if metric == "lof" else -0.13
                        ax.text(
                            pos,
                            yy,
                            "NT" if n < 2 else "ND",
                            transform=ax.get_yaxis_transform(),
                            ha="right",
                            va="center",
                            fontsize=6.1,
                        )
                    elif value < ax.get_xlim()[0]:
                        ax.annotate(
                            f"−{abs(value):.2f}%",
                            xy=(0.006, yy),
                            xytext=(0.655, yy),
                            xycoords=ax.get_yaxis_transform(),
                            color=COLORS[i],
                            ha="left",
                            va="center",
                            fontsize=6.2,
                            arrowprops=dict(
                                arrowstyle="-|>",
                                color=COLORS[i],
                                lw=0.65,
                                shrinkB=0,
                                shrinkA=1,
                            ),
                        )
            else:
                x = np.array(
                    [means.at[(d, c, name), metric + "_mean"] for d, c in ROWS]
                )
            ax.scatter(
                x,
                y,
                marker=MARKS[i],
                color=COLORS[i],
                s=8.1 if paired else 6.5,
                zorder=4,
                linewidth=0.28,
            )
    handles = [
        Line2D([], [], color=COLORS[i], marker=MARKS[i], ls="", ms=3.7, label=NAMES[i])
        for i in methods
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.993),
        frameon=False,
        ncol=len(handles),
        handlelength=0.75,
        columnspacing=0.92,
        handletextpad=0.35,
        fontsize=7.55 if paired else 6.95,
    )
    for ext in ("pdf", "svg"):
        fig.savefig(
            folder / f"fagwo-{slug}.{ext}",
            facecolor="white",
            metadata={"CreationDate": None} if ext == "pdf" else {"Date": None},
        )
    plt.close(fig)


def render(folder, means, tests):
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "pdf.fonttype": 42,
            "axes.edgecolor": "#82929c",
            "axes.titleweight": "bold",
            "xtick.labelsize": 7.5,
        }
    )

    for slug, panels in FIGURES.items():
        draw(slug, panels, means, tests, folder)
