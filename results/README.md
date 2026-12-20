# Final experimental results

The comparison covers 156 held-out factuals across four datasets and two frozen classifiers. The ablation uses the same factuals and classifiers.

| Analysis | Repetitions | Assignments | Searches | COMPAS checks |
|---|---|---:|---:|---:|
| [Main comparison](statistics/Phase5_Main_Results_30seed.csv) | 30 per stochastic method, one for NICE | 37,752 | 28,072 | 9,680 |
| [Four-variant ablation](statistics/Phase6_Ablation_Results_15seed.csv) | 15 matched seeds | 18,720 | 13,920 | 4,800 |
| [Shared full-method controls](statistics/Phase6_Matched_Full_Method_Controls.csv) | First 15 seeds | 4,680 | 3,480 | 1,200 |
| Distinct assignments | | 51,792 | 38,512 | 13,280 |

The shared controls appear in both analyses. Count each control once when combining workloads. COMPAS has no mutable features under the frozen rules. Its structural checks use zero generation queries and are reported separately from the three searchable datasets.

## Files

- [Main](main/) and [ablation](ablation/) contain the same trial measurements as the two combined CSVs, partitioned by dataset, classifier, method and seed. NICE has one deterministic file per dataset and classifier.
- [Budget and completion](statistics/Experimental_Budget_and_Completion.csv) reports query counts, timing, failed searches, missing records and control reuse. Each search had a 7,500-row generation cap. Independent audit rows are separate.
- [Descriptive statistics](statistics/Phase5_Descriptive_Statistics.csv) and [ablation summary](statistics/Phase6_Ablation_Summary.csv) include coverage and the number of defined measurements. Validity and actionable success count all attempts. Constraint satisfaction conditions on a returned candidate. Quality metrics condition on actionable success. Blank conditional values are undefined.
- [Paired comparisons](statistics/Complete_Statistical_Comparisons.csv) include 264 main and 330 ablation contrasts. Repeated observations are averaged within factuals after matching. The mean difference is the first method minus the second in original units. Positive rank-biserial effects favor the first method. The analysis uses two-sided Wilcoxon tests, Holm correction by family and metric, and 95% factual bootstrap intervals. NT denotes an untestable contrast.
- [Tables](tables/) includes the predictive model and dataset summaries, configuration and coverage CSVs, and eight LaTeX table fragments. [Figure index](figures/Figure_List.csv) links five PDF figures to their [plotting inputs](figure_data/) and scripts. Each figure also has an SVG version.

## Replay the published analysis

Run these commands from the repository root in a working copy after installing the reporting dependencies. Verify checksums before regeneration. Graphics metadata can change when plots are rebuilt.

```bash
python -m pip install -r requirements-report.txt
(cd results && sha256sum -c --quiet SHA256SUMS)
./reproduce.sh report
```

The commands verify all 1,448 per-seed and deterministic files and both combined CSVs and require no raw data, fitted models or new experiments. The dataset, classifier, configuration and MOC duration tables are archived inputs.

The publication uses dataset-local case labels and corresponding trial keys. Join cases using both dataset and instance_id. Labels preserve pairing across methods, classifiers, seeds and analyses. The trial CSVs omit source record IDs, the lookup between labels and source rows, feature vectors, model binaries and checkpoints. The archive audit describes the original campaign. SHA256SUMS covers this release.

For new runs or an original archive, use a separate working copy. The `statistics` and `report` commands recognize the checksummed publication snapshot automatically. For local results, they require complete files with the original cohort identities. Mixing the two sets will fail validation.
