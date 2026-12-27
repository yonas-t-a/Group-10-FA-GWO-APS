# Weighted FA-GWO-APS

Reproduce the seven-method comparison, the controlled four-variant ablation and the separate single-worker runtime benchmark from published trial records. The report works offline after setup. It needs no Kaggle account, R installation, training or new searches.

## Setup

Use Bash, Git and Python 3.13 with `venv`.

```bash
git clone https://github.com/yonas-t-a/Group-10-FA-GWO-APS.git
cd Group-10-FA-GWO-APS
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --timeout 120 -r requirements-report.txt
python -m pip check
```

## Reproduce the paper

```bash
./reproduce.sh report
```

The command checks the per-seed files, recomputes the paired tests and descriptive statistics, and rebuilds five figures in PDF and SVG. A successful run ends with `Report complete.` The [results guide](results/README.md) describes the denominators, statistical families and timing protocol.

| Study | Expected coverage | Outputs |
|---|---|---|
| Main | 56,472 assignments with six stochastic methods and deterministic NICE | [LR](results/tables/logistic-regression.csv) · [MLP](results/tables/multilayer-perceptron.csv) · [Paired tests](results/statistics/paired_contrasts.csv) |
| Controlled ablation | 18,720 final records with four variants and 15 matched seeds | [Means and SDs](results/tables/ablation.csv) · [Contrasts](results/tables/ablation_tests.csv) · [Cost](results/statistics/ablation_cost.csv) |
| Local timing | Two separate runs of 560 measurements | [Primary](results/statistics/runtime-01/paired_runtime_contrasts.csv) · [Repeat](results/statistics/runtime-02/paired_runtime_contrasts.csv) |
| Figures | Four main figures and one ablation figure | [Index](results/figures/Figure_List.csv) · [Plot data](results/figure_data/) |

## Verify and test

```bash
./reproduce.sh verify
./reproduce.sh test
./reproduce.sh full --plan
./reproduce.sh full --sample
```

Verification checks all eight frozen LR and MLP pipelines, model configurations, the original freeze and published trial checksums. Tests use synthetic fixtures and saved data. Native integration tests require the additional setup below. The sample runs a synthetic four-variant test. For a byte-level archive check, run `(cd results && sha256sum --quiet -c SHA256SUMS)` before rebuilding. Plot bytes can vary with rendering libraries.

## Optional local execution

The repository includes the four datasets and frozen models. See [dataset terms](data/COPYRIGHT.md). Only load trusted model binaries. Full baseline setup requires Git, curl, x86-64 Linux, R 4.5.x or 4.6.x and access to the upstream packages.

```bash
./reproduce.sh setup
./reproduce.sh preprocess
./reproduce.sh test
```

The setup command installs pinned baseline sources into `.upstream/`. Preprocessing verifies splits and held-out cases and builds `inputs/`. The following examples start new searches using frozen models.

```bash
./reproduce.sh main --dataset adult --classifier lr --algorithm AIME-PSO-Adapted --seed 1
./reproduce.sh main --dataset german_credit --classifier mlp --algorithm NICE
./reproduce.sh ablation --dataset adult --classifier lr --algorithm FA-GWO-APS --seed 1
```

Use method names from [publication.json](configs/publication.json). Omit the seed for NICE. In searchable conditions either APS variant writes both branches from one checkpoint. New outputs stay in the ignored `reproduced/` directory. Resume with the same command. The separate `./reproduce.sh train` command is optional.

| Command | Action |
|---|---|
| `./reproduce.sh full --execute` | Run the full main and controlled studies locally, then rebuild their local report. This is expensive. |
| `./reproduce.sh report --local` | Rebuild from complete local runs in `reproduced/controlled/`. |
| `./reproduce.sh tables` | Recompute published CSV tables and statistics. |
| `./reproduce.sh figures` | Rebuild figures from the most recent published tables. |
| `./reproduce.sh runtime --seed 1` | Reanalyze one archived timing run. Use 2 for the repeat. |

To collect fresh timing measurements after baseline setup and preprocessing, install `python -m pip install -r requirements-runtime.txt` and run `./reproduce.sh runtime --execute --seed 1` on an idle Linux machine. Use seed 2 separately for the repeat. The runner follows the saved order, warms up the methods and checkpoints each measurement. Durations depend on the machine and system load.

## Group 10 members

| No. | Full student name | Student ID |
|---:|---|---|
| 1 | Lamesgin Desalegn | UGR/0690/15 |
| 2 | Natnael Endale | UGR/5583/15 |
| 3 | Ruth Ambaw | UGR/8802/15 |
| 4 | Yitbarek Alemu | UGR/7554/15 |
| 5 | Yonas Tessema | ATR/0419/14 |

**Designated submitter** — Yonas Tessema
