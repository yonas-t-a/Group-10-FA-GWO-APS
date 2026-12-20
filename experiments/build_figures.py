"""Regenerate the publication figures and underlying data."""

from runpy import run_module

from experiments.report_data import RESULTS

if __name__ == "__main__":
    for name in ("figures", "figure_data"):
        (RESULTS / name).mkdir(parents=True, exist_ok=True)
    for module in ("generate", "ablation_figure"):
        run_module("experiments.reporting." + module, run_name="__main__")
