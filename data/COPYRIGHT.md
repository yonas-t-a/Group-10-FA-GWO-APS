# Dataset copyright, attribution and access

Each source retains its own terms. This repository grants no additional rights to the underlying data. The [source manifest](metadata/phase3.json) records the versions, original filenames, favorable labels and SHA-256 digests used for the experiments.

## Included data and provenance

The raw COMPAS CSV and Give Me Some Credit ZIP are included in `data/raw/` alongside the UCI inputs. All eight frozen pipelines are listed in the [model manifest](../models/release-manifest.csv). Verify the existing files offline with `python data/download.py --check`. The [published analysis](../results/README.md) runs independently of these inputs.

### COMPAS

Credit ProPublica for the data and analysis accompanying [Machine Bias](https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing). See its [methodology](https://www.propublica.org/article/how-we-analyzed-the-compas-recidivism-algorithm), [source repository](https://github.com/propublica/compas-analysis) and [general data terms](https://projects.propublica.org/datastore/terms/). Check the applicable permissions before sharing the raw dataset.

The [original CSV](https://raw.githubusercontent.com/propublica/compas-analysis/bafff5da3f2e45eca6c2d5055faad269defd135a/compas-scores-two-years.csv) is stored as `data/raw/compas-scores-two-years.csv`. It contains personal identifiers, including names and dates of birth. Preprocessing filters the screening cohort, derives age at screening and excludes names and dates from the model inputs.

### Give Me Some Credit

The included ZIP comes from the [official Kaggle competition](https://www.kaggle.com/competitions/GiveMeSomeCredit/data). Review the [competition rules](https://www.kaggle.com/competitions/GiveMeSomeCredit/rules) and [Kaggle terms](https://www.kaggle.com/terms) before using or sharing the data.

The original ZIP is stored as `data/raw/GiveMeSomeCredit.zip`. Keep it compressed. The benchmark uses the labeled `cs-training.csv` member, removes invalid age and delinquency codes, and treats absence of serious delinquency as favorable. Repacking the ZIP changes its checksum.

### Included derived files

For `compas` and `give_me_some_credit`, the repository also includes the following files under `data/`.

- `processed/<dataset>.csv` contains encoded predictors and the favorable target. The matching `<dataset>_transformer.joblib` comes from the frozen pipeline.
- `splits/<dataset>.csv` assigns rows to training, validation or testing. The corresponding `<dataset>_test.csv` retains the semantic test features and original missing values.
- `factual_instances/<dataset>_factual.csv` contains 40 held-out cases per dataset, their features, labels and both classifiers’ predictions and favorable probabilities. Six selected Give Me Some Credit cases use training-set imputation for missing features.

The derived CSVs use row identifiers that can be linked to the raw files. Treat them as sensitive. COMPAS names and birth dates are excluded from the derived files. The published results use separate dataset-local case labels.

### Optional recovery of missing files

Run from the repository root. To restore a missing ZIP automatically, install and authenticate the [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli) and complete any required access steps on the competition page. Never put credentials in this repository. Manual downloads to the paths above also work.

```bash
python data/download.py --dataset compas
python data/download.py --dataset give_me_some_credit
python data/download.py --check
./reproduce.sh verify
./reproduce.sh preprocess
```

Running `python data/download.py` without arguments fetches both missing inputs. Existing files are verified in place. A mismatch stops preparation. Compare the source version against the manifest before proceeding.

## Other data and attribution

| Dataset | Source and terms | Processing |
|---|---|---|
| Adult Income | Barry Becker and Ron Kohavi (1996), [Adult](https://doi.org/10.24432/C5XW20), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | The raw files retain the official training and test partitions. Preprocessing handles missing values and excludes the survey weight and redundant education label. |
| South German Credit | [South German Credit](https://doi.org/10.24432/C5QG88) (2020), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | The corrected source table is retained. Preprocessing assigns stratified splits and encodes mixed feature types. |
| Loan SCM, historical supplementary data | [Karimi and von Kügelgen, upstream implementation](https://github.com/charmlab/recourse/tree/130d72a5b51bc14b5e0a66e99d471a5145f7de7f), [MIT notice for upstream code](../docs/licenses/loan_scm-MIT.txt) | This project generated the synthetic realization with seed 42. See the [equations and provenance](metadata/loan_scm/dataset_metadata.json). |

For the UCI datasets, retain attribution, link to the license and identify changes when sharing adaptations.
