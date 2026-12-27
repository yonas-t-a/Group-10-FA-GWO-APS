# Experimental records

Run `./reproduce.sh report` from the project root. Inputs are the per-seed CSVs in `main/`, `ablation/` and `runtime/`. They use dataset-specific case labels. A case label is a linkage key within a dataset and does not guarantee anonymity. Original trial payloads, feature vectors, operational logs and cloud credentials are excluded.

## Main comparison

Adult Income (40), South German Credit (36), GiveMeSomeCredit (40) and COMPAS (40) use LR and MLP. FA-GWO-APS, Wachter, DiCE-Genetic, MOC, AIME-PSO-Adapted and MCCE each use seeds 1–30. NICE runs once per factual and classifier. The 56,472 assignments comprise 41,992 searches and 14,480 COMPAS checks. COMPAS has no editable variables under the frozen rules. Structural checks remain separate and use zero generation queries.

The LR and MLP summaries cover three searchable datasets. For each metric, `_eligible` counts eligible observations and `_count` counts defined seed means. The SD is across seed means. NICE has no stochastic SD. Validity and actionable success retain failures. Constraint satisfaction conditions on returns. Quality metrics condition on actionable successes. Empty populations remain undefined.

Each pair uses matched factuals and seeds, with NICE reused for matching only. Average differences within factuals before testing. Two-sided signed-rank tests use Holm adjustment over 36 comparisons per endpoint, with untestable cases retained in the family. Intervals use 10,000 factual bootstrap draws with seed 42. Positive rank-biserial effects favor the first method. The 396 main tests include historical generation time on shared Kaggle CPUs.

## Controlled ablation

The four arms use 15 matched seeds. Each allows 6,000 initial queries and 1,500 additional queries. Penalty-GWO, FA-GWO and NoPrune continue search with a restarted linear coefficient schedule when eligible. Full FA-GWO-APS uses the remaining allowance for restoration from the same saved APS state. Early stops and cache hits can reduce usage. The active release settings in `configs/publication.json` supplement the checksum-protected original configurations.

Filter `stage=end` for final outcomes. The 10,440 initial searches yield 13,920 final searchable endpoints. The 4,800 reused COMPAS checks bring the total to 18,720 final records. The first-stage observations are paired checkpoints, never additional repetitions. The physical generation cost sums first-stage queries once and adds each branch's additional queries. Independent verification counts first-stage and final audits separately.

Each seed weights the six searchable conditions equally. The paired tests use separate Holm families per endpoint for first-stage components (12), final components (12), direct restoration (6) and allocation (6). The 396 primary contrasts exclude the 36 weighted-objective diagnostics also retained in `statistics/ablation/paired.csv`. In `tables/ablation_tests.csv`, query columns illustrate GiveMeSomeCredit MLP and win/tie/loss counts cover all six conditions and eleven endpoints.

## Controlled timing

The two timing schedules each contain 420 optimization measurements and 140 structural checks on one CPU worker. Each method has 60 searchable factual–classifier pairs per schedule. Analyze schedules separately. Seed 1 is primary and seed 2 is a timing repeat, including an unseeded execution of NICE. The online timer includes the immutable-domain predicate and generation. Report preparation and independent verification separately. Bootstrap intervals for the local comparison resample within dataset–classifier strata. See [recorded hardware](runtime/hardware.json) and [settings](../configs/runtime.json).

`tables/Datasets.csv`, `tables/Predictive_models.csv` and `tables/MOC_duration.csv` are archived context. The report does not retrain predictive models. The release checksum file covers the archived records and published outputs.
