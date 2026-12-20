# Weighted FA-GWO-APS

Feasibility-Aware Grey Wolf Optimization with Adaptive Pattern Search generates counterfactual explanations for tabular classifiers. This repository includes the frozen models, trial records and analysis code for the main comparison and component ablation study.

**Run `./reproduce.sh report` after [setup](#setup) to reproduce the published analysis.** To generate new counterfactuals from the frozen models, follow [Rerun the experiments](#rerun-the-experiments).

## Setup

Use Git, Bash and Python 3.13 with `venv`. Run the commands from a terminal.

```bash
git clone https://github.com/yonas-t-a/Group-10-FA-GWO-APS.git
cd Group-10-FA-GWO-APS
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --timeout 120 -r requirements-report.txt
python -m pip check
```

The repository includes the four benchmark datasets and eight frozen LR and MLP pipelines. Report generation works offline after installation. It requires no Kaggle credentials, R installation or model training.

## Reproduce the published results

Run one command from the repository root.

```bash
./reproduce.sh report
```

The command checks the published trials and shared controls, including failed searches. It recomputes descriptive statistics, paired Wilcoxon tests, Holm corrections, effect sizes and confidence intervals. It writes the CSV summaries and five figures in PDF and SVG to `results/`. It does not start any new searches.

A successful run reports **37,752 main records**, **18,720 ablation records** and **4,680 shared controls**. Count each shared control once for a total of **51,792 distinct assignments**. The last line starts with `Report complete.`

| Output | Where to look |
|---|---|
| Main comparison | [Descriptive statistics](results/statistics/Phase5_Descriptive_Statistics.csv) |
| Component ablation | [Ablation summary](results/statistics/Phase6_Ablation_Summary.csv) |
| Paired tests, effect sizes and 95% intervals | [Statistical comparisons](results/statistics/Complete_Statistical_Comparisons.csv) |
| Queries, timing and completion | [Computational budget](results/statistics/Experimental_Budget_and_Completion.csv) |
| Dataset, model and experiment summaries | [CSV tables](results/tables/) |
| Figures and underlying values | [Figure index](results/figures/Figure_List.csv) · [PDF and SVG](results/figures/) · [Plot data](results/figure_data/) |

See the [results guide](results/README.md) for metric denominators, shared controls, archived inputs and undefined values.

## Verify the release

For a byte-level integrity check, run these optional commands **before** rebuilding the report. The checksum file describes the published files. Rendering libraries and timestamps can change regenerated figure bytes.

```bash
(cd results && sha256sum --quiet -c SHA256SUMS)
python data/download.py --check
./reproduce.sh verify
```

The first command uses GNU `sha256sum` and is silent on success. The other commands check the COMPAS and Give Me Some Credit source files, frozen configuration and eight models. Review the [dataset terms](data/COPYRIGHT.md) and load only trusted model files.

## Rerun the experiments

**Use a separate clone for new searches.** Repeat the Python setup there. Full execution replaces per-seed CSVs and can take substantial computing time. Published case labels and local record IDs must remain in separate working copies.

The native MOC installer requires **x86-64 Linux, curl and R 4.5.x or 4.6.x**. Setup downloads the pinned baseline implementations and R packages into `.upstream/`.

```bash
./reproduce.sh setup
./reproduce.sh preprocess
./reproduce.sh test
./reproduce.sh full --plan
./reproduce.sh full --sample
```

Preprocessing verifies the splits and held-out cases and prepares worker inputs in `inputs/`. The plan prints assignment counts. The sample checks all four variants on synthetic inputs. Neither starts the full campaign.

<details>
<summary>Numerical reproducibility and local summaries</summary>

Preprocessing checks recomputed validation probabilities within an absolute tolerance of `1e-12` before writing the archived precision. The worker inputs must match the frozen checksums. Local dataset and model summaries go to `inputs/tables/` to preserve the original validation and timing records under `results/tables/`.

Numerical libraries can change the ordering of almost identical prediction scores. In a clean installation the COMPAS MLP test ROC-AUC differed by 0.00000264, with no changes in classification.

</details>

To run every main comparison and ablation, then rebuild the report, use one command.

```bash
./reproduce.sh full --execute
```

Run the same command after an interruption. It validates and reuses local checkpoints in `reproduced/`. The published CSVs are analysis inputs and cannot resume a search. Use only one writer per trial.

## Experimental scope

| Dataset | Train | Validation | Test | Held-out cases |
|---|---:|---:|---:|---:|
| Adult Income | 28,490 | 4,071 | 16,281 | 40 |
| South German Credit | 700 | 100 | 200 | 36 |
| COMPAS | 4,319 | 618 | 1,235 | 40 |
| Give Me Some Credit | 104,813 | 14,970 | 29,947 | 40 |

- **Main comparison.** FA-GWO-APS, Wachter, DiCE-Genetic and MOC use 30 seeds per case and classifier. Deterministic NICE runs once.
- **Ablation.** Four variants share the first 15 seeds. The full method reuses the matching main records.
- **Budget.** Each search allows up to 7,500 online prediction rows. Independent verification is counted separately.
- **COMPAS.** The frozen actionability rules leave no mutable features. These assignments are structural checks with zero generation queries. Loan SCM is historical supplementary data outside this comparison.

The [experiment configuration](configs/publication.json), [ablation variants](configs/final/ablation_variants.json) and [model manifest](models/release-manifest.csv) identify the settings and artifacts used.

## Other commands

| Command | Purpose |
|---|---|
| `./reproduce.sh statistics` or `./reproduce.sh tables` | Recalculate statistics and CSV summaries without plotting. |
| `./reproduce.sh figures` | Regenerate plots and their data from the current statistics. |
| `./reproduce.sh preprocess --dataset compas` | Prepare one dataset from its pinned source files. |
| `./reproduce.sh main --dataset adult --classifier lr --algorithm FA-GWO-APS --seed 1` | Run one main comparison block in the separate clone. |
| `./reproduce.sh ablation --dataset adult --classifier lr --algorithm FA-GWO --seed 1` | Run one ablation block in the separate clone. |
| `./reproduce.sh train --jobs 3` | Optionally refit models under `models/refit/`. The frozen pipelines remain unchanged. |

If the report detects mixed or modified trial files, use a clean clone for published replay. For a complete archive with original factual IDs, run `./reproduce.sh export /path/to/statistics-directory` and then `./reproduce.sh report` in a separate clone.

## Group 10 members

| No. | Full student name | Student ID |
|---:|---|---|
| 1 | Lamesgin Desalegn | UGR/0690/15 |
| 2 | Natnael Endale | UGR/5583/15 |
| 3 | Ruth Ambaw | UGR/8802/15 |
| 4 | Yitbarek Alemu | UGR/7554/15 |
| 5 | Yonas Tessema | ATR/0419/14 |

**Designated submitter** — Yonas Tessema
