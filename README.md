# Weighted FA-GWO-APS

## Repository structure

```text
configs/
  publication.json           Active datasets, methods, seeds and model-query cap
  publication/               Checksums, validation scores, versions and metric policy
  final/                     Frozen settings and four ablation variants
  main.json, ablation.json   Historical dependencies of the frozen source
data/
  COPYRIGHT.md               Attribution, terms and optional source recovery
  download.py                Verify or restore two raw inputs
  metadata/                  Source provenance and feature rules
  raw/                       Benchmark inputs
  processed/                 Encoded CSVs and fitted transformers
  splits/                    Split membership and held-out test CSVs
  factual_instances/         Selected test cases and frozen LR/MLP predictions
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
inputs/                      Verified worker inputs and local summaries
reproduced/                  Local trial checkpoints
results/                     Published results and regenerated outputs
  main/                      Comparison CSVs by classifier, method and seed
  ablation/                  Matched ablation CSVs
  statistics/                Validated trials and statistical comparisons
  tables/                    Dataset and model summaries, LaTeX table rows
  figure_data/               Plot inputs
  figures/                   PDF, SVG and figure index
```

## Commands

### Verify and reproduce the published analysis

Use Bash and Python 3.13 from the repository root. The checkout includes Adult Income, South German Credit, COMPAS and Give Me Some Credit, all eight frozen pipelines and the published results. No separate dataset downloads or Kaggle credentials are required. Loan SCM is a historical supplementary dataset. Review [dataset terms](data/COPYRIGHT.md) and load only trusted model files.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --timeout 120 -r requirements-report.txt
python -m pip check
python data/download.py --check
./reproduce.sh verify
(cd results && sha256sum --quiet -c SHA256SUMS)
./reproduce.sh report
```

Check the release hashes **before** regeneration. `./reproduce.sh report` accepts the published pseudonymized trial files directly. It verifies the inputs, recomputes statistics and rebuilds tables and figures in place. Graphics metadata and font rendering can vary by environment. This step needs no R installation, refitting or new searches.

```bash
./reproduce.sh statistics    # validate both analyses and recompute paired statistics
./reproduce.sh tables        # rebuild LaTeX rows
./reproduce.sh figures       # regenerate plot inputs, PDF and SVG files
```

### Check the included data without training

```bash
./reproduce.sh preprocess
./reproduce.sh full --plan
```

For COMPAS and Give Me Some Credit, preprocessing checks the included CSVs and rebuilds missing exports from the raw data and frozen pipelines. Run `./reproduce.sh preprocess --dataset compas` or `./reproduce.sh preprocess --dataset give_me_some_credit` to check just one. The plan prints counts without launching searches.

| Dataset | Encoded rows | Train | Validation | Test | Selected test cases |
|---|---:|---:|---:|---:|---:|
| Adult Income | 48,842 | 28,490 | 4,071 | 16,281 | 40 |
| South German Credit | 1,000 | 700 | 100 | 200 | 36 |
| COMPAS | 6,172 | 4,319 | 618 | 1,235 | 40 |
| Give Me Some Credit | 149,730 | 104,813 | 14,970 | 29,947 | 40 |

### Prepare for local execution

For the full test suite and new searches, install Git, curl and R 4.5.x or 4.6.x on x86-64 Linux. Setup downloads pinned baseline code and R packages into `.upstream/`.

```bash
./reproduce.sh setup
./reproduce.sh test
./reproduce.sh full --sample                  # four variants on synthetic inputs
```

Preprocessing reconstructs the frozen inputs locally. To handle numerical differences between linear algebra libraries, it checks recomputed validation probabilities against the archived values within an absolute tolerance of `1e-12` before writing the archived precision. All prepared worker inputs must still match their frozen checksums.

Local summaries go to `inputs/tables/` to preserve the published validation and timing columns. The report uses the original summaries in `results/tables/`. Very close prediction scores can change rank across numerical libraries. In a clean installation, COMPAS MLP test ROC-AUC differed by 0.00000264 with no classification changes.

```bash
python data/download.py                       # optional, restore missing raw inputs
./reproduce.sh train --jobs 3                 # optional, independent refits in models/refit/
```

### Run locally

```bash
./reproduce.sh main --dataset adult --classifier lr --algorithm FA-GWO-APS --seed 1
./reproduce.sh main --dataset german_credit --classifier mlp --algorithm NICE
./reproduce.sh ablation --dataset adult --classifier lr --algorithm FA-GWO --seed 1
./reproduce.sh full --execute
```

Choose datasets and methods from `configs/publication.json` and variants from `configs/final/ablation_variants.json`. Omit the seed for NICE. The comparison uses 30 stochastic seeds and the matched ablation uses the first 15. COMPAS receives structural checks only. The cap is 7,500 online predictive rows per attempt.

Use a separate checkout for new runs. Full execution requires all four prepared datasets. It resumes verified local JSON checkpoints, reuses full-method controls and replaces the corresponding generated CSVs. Run a single writer per trial. Example output is `results/main/adult-lr-fa-gwo-aps-seed-01.csv`.

### Replay an authorized archive without generation

For an archive with original factual IDs, use a separate checkout. Skip export for the included publication files. Export validates both complete CSVs and writes the per-seed files. Archive CSVs do not serve as execution checkpoints.

```text
<statistics-directory>/Phase5_Main_Results_30seed.csv
<statistics-directory>/Phase6_Ablation_Results_15seed.csv
```

```bash
./reproduce.sh export /path/to/statistics-directory
./reproduce.sh report
```

Report generation rejects mixed publication and local files. For local records, it verifies original cohort identities and requires both complete analyses. Use the matching dataset and model summaries in `results/tables/`.
