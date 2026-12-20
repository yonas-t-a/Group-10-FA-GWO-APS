# Weighted FA-GWO-APS

## Repository structure

```text
configs/
  publication.json           Active datasets, methods, seeds and model-query cap
  publication/               Source checksums, baseline versions and metric policy
  final/                     Frozen settings and four ablation variants
  main.json, ablation.json   Historical dependencies of the frozen source
data/
  COPYRIGHT.md               Attribution, access terms and official downloads
  download.py                Fetch and verify external inputs
  metadata/                  Source provenance and feature rules
  raw/                       Benchmark inputs
  processed/                 Archived preprocessing artifacts
  splits/                    Split membership
  factual_instances/         Factual cohorts
models/
  release-manifest.csv       Required paths, checksums and distribution status
  <dataset>/{lr,mlp}/        Configuration and frozen pipeline
  refit/                     Independent local refits
src/
  algorithms/weighted/       FA-GWO-APS search and restoration
  ablation/                  Component switches
  baselines/                 NICE, DiCE-Genetic, Wachter and MOC adapters
  preprocessing/             Dataset preparation and model loading
  evaluation/                Actionability, predictive queries and metrics
  utils/                     Shared record and budget utilities
experiments/
  phase6/                    Matched ablation execution
  reporting/                 Paired statistics and plotting
tests/                       Synthetic, release and integration tests
docs/licenses/               Third-party notices
inputs/                      Local verified worker inputs
reproduced/                  Local trial checkpoints
results/                     Generated locally
  main/                      Comparison CSVs by classifier, method and seed
  ablation/                  Matched ablation CSVs
  statistics/                Validated trials and statistical comparisons
  tables/                    Dataset and model summaries, LaTeX table rows
  figure_data/               Plot inputs
  figures/                   PDF, SVG and figure index
```

## Commands

### Install and verify

Use Python 3.13 and Git. The pinned MOC installer requires x86-64 Linux and R 4.5.x or 4.6.x.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-report.txt
./reproduce.sh verify
./reproduce.sh setup
./reproduce.sh test
./reproduce.sh full --plan
./reproduce.sh full --sample
```

Verification checks all eight frozen LR and MLP pipelines. No refitting is required. Setup installs the pinned upstream code and R library into `.upstream/`. The sample exercises all four variants on synthetic inputs.

### Prepare the frozen inputs

Review [dataset copyright and official downloads](data/COPYRIGHT.md). For Give Me Some Credit, authenticate the Kaggle CLI or place the original ZIP in `data/raw/` as described there. Only load trusted model artifacts.

```bash
python data/download.py                    # download missing COMPAS and Give Me Some Credit data
python data/download.py --check            # verify both raw files offline
./reproduce.sh preprocess --dataset adult   # one dataset
./reproduce.sh preprocess                   # all four, plus dataset and classifier tables
./reproduce.sh train --jobs 3               # optional independent refits in models/refit/
```

Refits leave frozen files unchanged. Only pipelines and prepared inputs matching the frozen checksums can enter the evaluation.

### Run locally

```bash
./reproduce.sh main --dataset adult --classifier lr --algorithm FA-GWO-APS --seed 1
./reproduce.sh main --dataset german_credit --classifier mlp --algorithm NICE
./reproduce.sh ablation --dataset adult --classifier lr --algorithm FA-GWO --seed 1
./reproduce.sh full --execute
```

Choose datasets and methods from `configs/publication.json` and variants from `configs/final/ablation_variants.json`. Omit the seed for NICE. The comparison uses 30 stochastic seeds and the matched ablation uses the first 15. COMPAS receives structural checks only. The cap is 7,500 online predictive rows per attempt.

Full execution requires all four prepared datasets. It resumes verified local JSON checkpoints, reuses full-method controls and replaces the corresponding generated CSVs. Run a single writer per trial. Example output is `results/main/adult-lr-fa-gwo-aps-seed-01.csv`.

### Replay an authorized archive without generation

Use a separate clean checkout for archive replay. Export validates both complete CSVs and writes the per-seed files. Archive CSVs do not serve as execution checkpoints.

```text
<statistics-directory>/Phase5_Main_Results_30seed.csv
<statistics-directory>/Phase6_Ablation_Results_15seed.csv
```

```bash
./reproduce.sh export /path/to/statistics-directory
./reproduce.sh statistics   # recombine and validate per-seed files, compute paired statistics
./reproduce.sh figures      # regenerate from statistics
./reproduce.sh tables       # also needs Datasets.csv and Predictive_models.csv
./reproduce.sh report       # statistics, tables and figures together
```

For tables, run the complete preprocessing command or place the corresponding archived `Datasets.csv` and `Predictive_models.csv` in `results/tables/`.
