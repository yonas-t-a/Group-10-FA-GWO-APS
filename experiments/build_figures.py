"""Render the five manuscript figures and retain their plotted values."""

import argparse
import matplotlib as mpl
import pandas as pd

from experiments.import_snapshot import read
from experiments.report_data import RESULTS, LOCAL, save_csv
from experiments.reporting import ablation_figure, generate
from experiments.controlled.engine import FULL, NO, FA


def build(root):
    folder = root / "figures"
    data = root / "figure_data"
    folder.mkdir(exist_ok=True, parents=True)
    stats = root / "statistics"
    means = pd.concat(
        [
            read(root / "tables" / name)
            for name in ("logistic-regression.csv", "multilayer-perceptron.csv")
        ]
    )
    tests = read(stats / "paired_contrasts.csv")
    paired = read(stats / "ablation" / "paired.csv")
    plot = paired[
        paired.family.isin(["final", "allocation"])
        & paired.metric.isin(["queries", "generation_s"])
    ].copy()
    plot["contrast"] = plot.method.map({FA: "A", NO: "B", FULL: "C"})
    save_csv(means, data / "main.csv")
    save_csv(
        tests[tests.metric.isin(["changed", "gower", "knn", "lof"])],
        data / "matched.csv",
    )
    save_csv(plot, data / "ablation.csv")
    with mpl.rc_context({"svg.hashsalt": "fagwo"}):
        generate.render(
            folder,
            means.set_index(["dataset", "classifier", "method"]),
            tests.set_index(["dataset", "classifier", "other", "metric"]),
        )
    with mpl.rc_context({"svg.hashsalt": "fagwo"}):
        ablation_figure.render(folder, plot)
    for svg in folder.glob("fagwo-*.svg"):
        lines = svg.read_text().splitlines()
        svg.write_text("\n".join(line.rstrip() for line in lines) + "\n")
    index = [
        {
            "file": p.name,
            "data": (
                "ablation.csv"
                if "ablation" in p.name
                else (
                    "matched.csv"
                    if any(v in p.name for v in ["manifold", "reductions"])
                    else "main.csv"
                )
            ),
        }
        for p in sorted(folder.glob("fagwo-*"))
    ]
    save_csv(pd.DataFrame(index), folder / "Figure_List.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    build(LOCAL if parser.parse_args().local else RESULTS)
