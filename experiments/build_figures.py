"""Render publication figures from the packaged snapshot on demand."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from experiments.build_tables import build_tables
from experiments.report_data import CONFIG, ROOT, final_rank, matched, read_trials


COLORS = {
    "FA-GWO-APS": "#16697a",
    "DiCE-Genetic": "#bd5524",
    "MCCE": "#6465a0",
    "NICE": "#738a32",
}
NAMES = {
    "adult": "Adult",
    "german_credit": "South German Credit",
    "loan_scm": "Loan SCM",
}
SHORT = {
    "FA-GWO-APS": "FA-GWO-APS",
    "DiCE-Genetic": "DiCE",
    "MCCE": "MCCE",
    "NICE": "NICE",
}


def finish(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=600, facecolor="white", bbox_inches="tight")
    fig.savefig(
        out / (name + ".svg"),
        format="svg",
        facecolor="white",
        bbox_inches="tight",
        metadata={"Date": None},
    )
    plt.close(fig)


def panel_grid():
    return plt.subplots(2, 3, figsize=(10, 5.5), constrained_layout=True, squeeze=False)


def grid_labels(ax, d, f):
    ax.set_title(f"{NAMES[d]} · {f.upper()}", fontsize=10)
    ax.spines[["right", "top"]].set_visible(False)


def overview(main, out, filename, metric, label, kind):
    fig, axes = panel_grid()
    for col, d in enumerate(CONFIG["datasets"]):
        for pos, f in enumerate(CONFIG["classifiers"]):
            ax = axes[pos, col]
            grid_labels(ax, d, f)
            for i, (m, color) in enumerate(COLORS.items()):
                rows = main[
                    (main.dataset == d) & (main.classifier == f) & (main.method == m)
                ]
                values = rows.groupby("instance_id")[metric].mean().dropna()
                if values.empty:
                    ax.text(
                        i,
                        0.05,
                        "NA",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        fontsize=7,
                    )
                elif kind == "bar":
                    ax.bar(i, values.mean(), color=color, width=0.65)
                else:
                    box = ax.boxplot(
                        values,
                        positions=[i],
                        widths=0.55,
                        patch_artist=True,
                        showfliers=False,
                        medianprops={"color": "black"},
                    )
                    box["boxes"][0].set_facecolor(color)
            ax.set_xticks(range(4), SHORT.values(), fontsize=7, rotation=18)
            if col == 0:
                ax.set_ylabel(label)
            if kind == "bar":
                ax.set_ylim(0, 1.05)
    finish(fig, out, filename)


def optimizer_plots(main, out, family):
    fig_c, cross = plt.subplots(2, 3, figsize=(10, 5.1), constrained_layout=True)
    fig_v, spread = plt.subplots(2, 3, figsize=(10, 5.1), constrained_layout=True)
    for col, d in enumerate(CONFIG["datasets"]):
        g = main[
            (main.classifier == family)
            & (main.dataset == d)
            & (main.method == "FA-GWO-APS")
        ].copy()
        grid = np.unique(
            np.geomspace(1, CONFIG["generation_budget"][d], 75).astype(int)
        )
        trajectories = []
        for opt in g.optimizer:
            trace = json.loads(opt).get("incumbent", [])
            scores = np.full((len(grid), 2), np.nan)
            if trace:
                queries, ranks = zip(*trace)
                idx = np.searchsorted(queries, grid, side="right") - 1
                scores[idx >= 0] = np.array(ranks)[idx[idx >= 0], 2:]
            trajectories.append(scores)
        g["rank"] = g.optimizer.map(final_rank)
        for j, label in enumerate(["Changed features (S)", "Quality at incumbent S"]):
            ax, bx = cross[j, col], spread[j, col]
            for panel in (ax, bx):
                grid_labels(panel, d, family)
                if col == 0:
                    panel.set_ylabel(label)
            matrix = np.array(trajectories)[:, :, j]
            # Each factual contributes one seed-average at each recorded query threshold.
            wide = pd.DataFrame(matrix, index=g.instance_id).groupby(level=0).mean()
            curve = wide.median()
            ax.step(grid, curve, where="post", color=COLORS["FA-GWO-APS"])
            ax.fill_between(
                grid,
                wide.quantile(0.25),
                wide.quantile(0.75),
                step="post",
                color=COLORS["FA-GWO-APS"],
                alpha=0.18,
            )
            ax.set_xscale("log")
            ax.set_xlabel("Cumulative model queries")
            g["value"] = [r[2 + j] if r else np.nan for r in g["rank"]]
            seed_means = g.groupby("seed").value.mean().dropna()
            if len(seed_means):
                bx.boxplot(seed_means, positions=[1], widths=0.3, showfliers=False)
                bx.scatter(
                    np.linspace(0.88, 1.12, len(seed_means)),
                    seed_means,
                    color=COLORS["FA-GWO-APS"],
                    s=13,
                    zorder=3,
                )
            bx.set_xticks([1], [f"{len(seed_means)} seed means"])
    fig_c.suptitle(
        "FA-GWO-APS · favorable lexicographic incumbents (median and IQR across people)"
    )
    fig_v.suptitle(
        "FA-GWO-APS · variation across seeds in the final favorable incumbent"
    )
    finish(fig_c, out, "convergence-" + family)
    finish(fig_v, out, "fitness-variance-" + family)


def method_comparison(main, out):
    fig, axes = plt.subplots(6, 3, figsize=(11.5, 12.8), constrained_layout=True)
    styles = ["-", "--", "-.", ":"]
    for col, dataset in enumerate(CONFIG["datasets"]):
        budget = CONFIG["generation_budget"][dataset]
        for block, family in enumerate(CONFIG["classifiers"]):
            progress, sparsity, proximity = axes[3 * block : 3 * block + 3, col]
            grid_labels(progress, dataset, family)
            progress.set(
                xscale="log",
                xlim=(1, budget),
                ylim=(-0.035, 1.04),
                xlabel="Generation queries",
            )
            for i, (method, color) in enumerate(COLORS.items()):
                rows = main[
                    (main.dataset == dataset)
                    & (main.classifier == family)
                    & (main.method == method)
                ]
                if rows.empty:
                    continue
                delivered = rows.first_delivered_actionable
                if not delivered.notna().eq(rows.actionable.eq(1)).all():
                    raise ValueError(
                        f"Inconsistent actionable delivery counts for {dataset}/{family}/{method}"
                    )
                events = delivered.dropna().value_counts().sort_index().cumsum()
                queries = np.unique(np.r_[1, events.index, budget])
                rates = events.reindex(queries, method="ffill").fillna(0) / len(rows)
                progress.step(
                    queries, rates, where="post", color=color, ls=styles[i], lw=1.7
                )
                for ax, metric in [(sparsity, "changed"), (proximity, "distance")]:
                    values = (
                        rows.loc[rows.actionable.eq(1)]
                        .groupby("seed")[metric]
                        .mean()
                        .dropna()
                    )
                    if values.empty:
                        ax.text(
                            i,
                            0.1,
                            "NA",
                            transform=ax.get_xaxis_transform(),
                            ha="center",
                            fontsize=7,
                            color=color,
                        )
                        continue
                    if method == "NICE":
                        ax.scatter(i, values.iloc[0], marker="D", color=color, s=18)
                    else:
                        offset = (
                            np.linspace(-0.12, 0.12, len(values))
                            if len(values) > 1
                            else [0]
                        )
                        ax.scatter(
                            i + np.asarray(offset), values, s=10, color=color, alpha=0.7
                        )
                        ax.hlines(
                            values.median(), i - 0.19, i + 0.19, color=color, lw=2
                        )
            for ax in (sparsity, proximity):
                ax.set_xticks(range(4), ["FA", "DiCE", "MCCE", "NICE"])
                ax.set_xlim(-0.55, 3.55)
                ax.spines[["right", "top"]].set_visible(False)
            if col == 0:
                progress.set_ylabel("Actionable success rate")
                sparsity.set_ylabel("Changed features\n(seed mean)")
                proximity.set_ylabel("Gower distance\n(seed mean)")
    handles = [
        Line2D([], [], color=c, ls=s, label=m)
        for (m, c), s in zip(COLORS.items(), styles)
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel(
        "Steps: first actionable output, all attempts included.   Dots: seed means for actionable outputs; bars: medians.\n"
        "Diamond: deterministic NICE.   NA: no actionable outputs.",
        fontsize=9,
    )
    finish(fig, out, "query-progress-and-seed-variability")


def validity_actionability_gap(comparison, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True, layout="constrained")
    methods = list(COLORS)

    def number(value):
        return f"{value:.2f}".rstrip("0").rstrip(".")

    for ax, (family, title) in zip(axes, [("lr", "Logistic regression"), ("mlp", "Multilayer perceptron")]):
        keys = [(family, "loan_scm", method) for method in methods]
        rates = comparison[["validity_rate", "actionable_success_rate"]].reindex(keys)
        rates = rates.apply(pd.to_numeric, errors="coerce") * 100
        x = np.arange(len(methods))
        colors = [COLORS[m] for m in methods]
        valid = ax.bar(x - .19, rates.validity_rate, .36,
                       color=[to_rgba(c, .14) for c in colors], edgecolor=colors, hatch="//")
        actionable = ax.bar(x + .19, rates.actionable_success_rate, .36, color=colors)
        for bars, values in [(valid, rates.validity_rate), (actionable, rates.actionable_success_rate)]:
            ax.bar_label(bars, labels=[number(v) + "%" if pd.notna(v) else "" for v in values],
                         padding=3, fontsize=8)
        gaps = rates.validity_rate - rates.actionable_success_rate
        ax.set_xticks(x, [f"{m}\n{number(g)} pp" if pd.notna(g) else f"{m}\nNA"
                          for m, g in zip(methods, gaps)])
        ax.set_title(title)
        ax.set_ylim(0, 113)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", color="0.90", linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Share of held-out attempts")
    axes[1].legend(handles=[Patch(facecolor="white", edgecolor="0.35", hatch="//", label="Predictive validity"),
                            Patch(facecolor="0.35", label="Actionable success")],
                   loc="upper center", bbox_to_anchor=(.5, -.17), ncols=2, frameon=False)
    fig.suptitle("Validity–Actionability Gap on Loan SCM", fontsize=14, fontweight="bold")
    fig.supxlabel("Values below each method give validity minus actionable success in percentage points (pp).",
                  fontsize=9)
    finish(fig, out, "validity-actionability-gap")


def relative_sparsity_proximity(comparison, out):
    baselines = [m for m in COLORS if m != "FA-GWO-APS"]
    conditions = [(f, d) for d in CONFIG["datasets"] for f in CONFIG["classifiers"]]
    metrics = {"changed_feature_count": "Changed-feature count (S)", "gower_distance": "Gower distance"}
    reductions = {}
    for metric in metrics:
        means = comparison[metric].unstack("method").reindex(
            index=conditions, columns=["FA-GWO-APS", *baselines]
        ).apply(pd.to_numeric, errors="coerce")
        reference = means[baselines].replace(0, np.nan)
        reductions[metric] = 100 * reference.sub(means["FA-GWO-APS"], axis=0) / reference

    # A common symmetric scale keeps regressions visible, including increases above 100%.
    values = np.stack([frame.to_numpy() for frame in reductions.values()])
    finite = values[np.isfinite(values)]
    limit = max(100, 25 * np.ceil(abs(finite).max() / 25)) if finite.size else 100
    norm = Normalize(-limit, limit)
    cmap = plt.get_cmap("RdBu").with_extremes(bad="#e8eaed")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, layout="constrained")
    for ax, (metric, frame) in zip(axes, reductions.items()):
        image = ax.pcolormesh(np.arange(len(baselines) + 1) - .5, np.arange(len(conditions) + 1) - .5,
                              frame.to_numpy(), cmap=cmap, norm=norm, shading="flat")
        ax.set_ylim(len(conditions) - .5, -.5)
        ax.set_title(metrics[metric], pad=9)
        ax.set_xticks(range(len(baselines)), baselines)
        ax.set_yticks(range(len(conditions)), [f"{NAMES[d]} · {f.upper()}" for f, d in conditions])
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        for row, (family, dataset) in enumerate(conditions):
            if row and dataset != conditions[row - 1][1]:
                ax.axhline(row - .5, color="white", lw=2)
            for col, value in enumerate(frame.iloc[row]):
                label = "NA" if pd.isna(value) else f"{value:+.1f}%" if value else "0.0%"
                ax.text(col, row, label, ha="center", va="center", fontsize=10,
                        color="white" if abs(value) > .62 * limit else "#17232b")
    fig.suptitle("Relative Sparsity and Proximity Improvement", fontsize=14, fontweight="bold")
    bar = fig.colorbar(image, ax=axes, location="bottom", shrink=.65, aspect=48, pad=.08)
    bar.solids.set_rasterized(False)
    bar.ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    bar.set_label("FA-GWO-APS reduction relative to each baseline (%)")
    fig.supxlabel("Each method is averaged over its eligible factuals. Negative values indicate an increase.\n"
                  "NA indicates an unavailable mean or a zero baseline mean.", fontsize=9)
    finish(fig, out, "relative-sparsity-proximity-improvement")


def build_figures(snapshot_dir, output_dir, tables=None):
    root, out = Path(snapshot_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    main = matched(read_trials(root, "main"), "main")
    # Derive the same tables even when rendering an externally supplied snapshot.
    from tempfile import TemporaryDirectory

    if tables is None:
        with TemporaryDirectory() as tmp:
            tables = build_tables(root, Path(tmp) / "tables")
    with plt.rc_context(
        {
            "font.size": 8,
            "svg.fonttype": "none",
            "svg.hashsalt": "group-10-fa-gwo-aps",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    ):
        comparison = pd.concat(
            {family: tables[name].set_index(["dataset", "method"])
             for family, name in [("lr", "logistic-regression"), ("mlp", "multilayer-perceptron")]},
            names=["classifier"],
        )
        validity_actionability_gap(comparison, out)
        relative_sparsity_proximity(comparison, out)
        method_comparison(main, out)
        for family in CONFIG["classifiers"]:
            optimizer_plots(main, out, family)
        overview(
            main,
            out,
            "actionable-success",
            "actionable",
            "Actionable success rate",
            "bar",
        )
        overview(main, out, "sparsity-comparison", "changed", "Changed features", "box")
        overview(main, out, "proximity-comparison", "distance", "Gower distance", "box")
        fig, axes = panel_grid()
        for col, d in enumerate(CONFIG["datasets"]):
            for row, metric in enumerate(["knn", "lof"]):
                ax = axes[row, col]
                ax.set_title(NAMES[d])
                for j, (m, color) in enumerate(COLORS.items()):
                    for k, f in enumerate(CONFIG["classifiers"]):
                        g = main[
                            (main.dataset == d)
                            & (main.classifier == f)
                            & (main.method == m)
                        ]
                        values = g.groupby("instance_id")[metric].mean().dropna()
                        if len(values):
                            ax.scatter(
                                j + 0.13 * (k - 0.5),
                                values.median(),
                                marker=["o", "^"][k],
                                color=color,
                            )
                ax.set_xticks(range(4), SHORT.values(), rotation=18, fontsize=7)
                if col == 0:
                    ax.set_ylabel(["Median favorable k-NN distance", "Median LOF"][row])
        classifiers = [
            Line2D([], [], marker=s, color="black", ls="", label=f)
            for s, f in [("o", "LR"), ("^", "MLP")]
        ]
        axes[0, 0].legend(handles=classifiers)
        finish(fig, out, "plausibility-comparison")
        fig, axes = panel_grid()
        for col, d in enumerate(CONFIG["datasets"]):
            for row, metric in enumerate(["queries", "runtime"]):
                ax = axes[row, col]
                for m, color in COLORS.items():
                    for k, f in enumerate(CONFIG["classifiers"]):
                        g = main[
                            (main.dataset == d)
                            & (main.classifier == f)
                            & (main.method == m)
                        ]
                        ax.scatter(
                            g[metric].mean(),
                            g.within_budget.mean(),
                            color=color,
                            marker=["o", "^"][k],
                        )
                ax.set_xscale("symlog", linthresh=0.01)
                ax.set_ylim(-0.03, 1.08)
                ax.set_xlabel(
                    ["Mean generation queries", "Mean generation time (s)"][row]
                )
                if not col:
                    ax.set_ylabel("Success within budget")
                ax.set_title(NAMES[d])
        handles = [
            Line2D([], [], marker="o", color=c, ls="", label=SHORT[m])
            for m, c in COLORS.items()
        ]
        fig.legend(handles=handles + classifiers, loc="outside lower center", ncols=6)
        finish(fig, out, "computational-efficiency")
        ab = tables["ablation"].query("attempts>0")
        fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
        if len(ab):
            pivot = ab.pivot(
                index=["dataset", "classifier", "matched_variant"],
                columns="method",
                values="actionable",
            )
            for i, (key, r) in enumerate(pivot.iterrows()):
                ax.plot([r["FA-GWO-APS"], r[key[-1]]], [i, i], color="0.65")
                ax.scatter(r["FA-GWO-APS"], i, color=COLORS["FA-GWO-APS"], marker="o")
                ax.scatter(r[key[-1]], i, color="#a85531", marker="x")
            ax.set_yticks(
                range(len(pivot)), [" · ".join(k) for k in pivot.index], fontsize=7
            )
            ax.set_xlabel("Actionable success rate (circle = full, cross = variant)")
        ax.set_title("Components on matched held-out factuals and seeds")
        finish(fig, out, "ablation-analysis")
        stats = (
            tables["statistical-analysis"]
            .query("experiment=='main' and metric=='actionable'")
            .dropna(subset=["rank_biserial"])
        )
        fig, ax = plt.subplots(figsize=(8, 5.3), constrained_layout=True)
        for i, r in enumerate(stats.itertuples()):
            ax.plot([r.ci_low, r.ci_high], [i, i], color="0.45")
            ax.scatter(
                r.mean_difference,
                i,
                color=COLORS[r.comparison.split(" minus ")[1]],
                s=15,
            )
        ax.set_yticks(
            range(len(stats)),
            [
                f"{NAMES[r.dataset]} · {r.classifier.upper()} · {r.comparison.split(' minus ')[1]}"
                for r in stats.itertuples()
            ],
            fontsize=7,
        )
        ax.axvline(0, color="0.4", ls="--", lw=0.8)
        ax.set_xlabel(
            "Paired actionable-success difference (FA-GWO-APS minus comparator), 95% bootstrap CI"
        )
        finish(fig, out, "statistical-comparison")
        sens = tables["sensitivity-analysis"]
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), constrained_layout=True)
        for ax, (d, g) in zip(axes, sens.groupby("dataset")):
            for f, marker in (("lr", "o"), ("mlp", "^")):
                for a, group in g[g.model == f].groupby("initial_gwo_amplitude"):
                    group = group.sort_values("restart_probability")
                    ax.plot(
                        group.restart_probability,
                        group.success,
                        marker=marker,
                        label=f"{f.upper()}, a₀={a:g}",
                        lw=0.9,
                    )
            ax.set(
                xlabel="Restart probability",
                ylabel="Development actionable success",
                title=NAMES[d],
            )
            ax.legend(fontsize=6, ncols=2)
        finish(fig, out, "sensitivity-analysis")
        example = (
            main[(main.method == "FA-GWO-APS") & (main.actionable == 1)]
            .sort_values(["dataset", "classifier", "instance_id", "seed"])
            .iloc[0]
        )
        x, z = json.loads(example.factual), json.loads(example.representative)
        changes = [[key, str(x[key]), str(z[key])] for key in x if x[key] != z[key]]
        fig, ax = plt.subplots(
            figsize=(7, max(2, 1 + 0.45 * len(changes))), constrained_layout=True
        )
        ax.axis("off")
        ax.table(
            cellText=changes,
            colLabels=["Feature", "Factual", "Counterfactual"],
            loc="center",
            cellLoc="left",
        )
        ax.set_title(
            f"FA-GWO-APS · {NAMES[example.dataset]} · {example.classifier.upper()} · {example.instance_id} · seed {example.seed}"
        )
        finish(fig, out, "counterfactual-case-study")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results/figures")
    args = ap.parse_args()
    build_figures(args.snapshot_dir, args.output_dir)
