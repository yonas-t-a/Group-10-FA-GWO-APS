# Dataset copyright, attribution and access

Each source retains its own terms. This repository grants no additional rights to the underlying data. The [source manifest](metadata/phase3.json) records the versions, original filenames, favorable labels and SHA-256 digests used for the experiments.

## Official downloads

The four fitted COMPAS and Give Me Some Credit pipelines are included in [models](../models/release-manifest.csv). To run the experiments, obtain both raw inputs from their publishers. To analyze the [published results](../results/README.md), neither download is needed.

### COMPAS

Credit ProPublica for the data and analysis accompanying [Machine Bias](https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing). See its [methodology](https://www.propublica.org/article/how-we-analyzed-the-compas-recidivism-algorithm), [source repository](https://github.com/propublica/compas-analysis) and [general data terms](https://projects.propublica.org/datastore/terms/). Those terms restrict republication of complete raw datasets. This project links to the pinned source and does not redistribute the CSV.

Download the [original CSV](https://raw.githubusercontent.com/propublica/compas-analysis/bafff5da3f2e45eca6c2d5055faad269defd135a/compas-scores-two-years.csv) as `data/raw/compas-scores-two-years.csv`. It contains personal identifiers. Keep it local. Preprocessing filters the screening cohort, derives age at screening and excludes names and dates from the model inputs.

### Give Me Some Credit

Use the [official Kaggle competition download](https://www.kaggle.com/competitions/GiveMeSomeCredit/data). Review the [competition rules](https://www.kaggle.com/competitions/GiveMeSomeCredit/rules) and [Kaggle terms](https://www.kaggle.com/terms) before downloading. This repository does not assert a separate license for the competition data or redistribute the archive.

Save the original ZIP as `data/raw/GiveMeSomeCredit.zip`. Keep it compressed. The benchmark uses the labeled `cs-training.csv` member, removes invalid age and delinquency codes, and treats absence of serious delinquency as favorable. Repacking the ZIP changes its checksum.

### Download and verify

Run from the repository root. For automatic Kaggle access, install and authenticate the [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli) and complete any required access steps on the competition page. Never put credentials in this repository. Manual downloads to the paths above also work.

```bash
python data/download.py --dataset compas
python data/download.py --dataset give_me_some_credit
python data/download.py --check
./reproduce.sh verify
./reproduce.sh preprocess
```

Running `python data/download.py` without arguments fetches both missing inputs. Existing files are verified in place. A mismatch stops preparation. Compare the source version against the manifest before proceeding.

## Included data and attribution

| Dataset | Source and terms | Processing |
|---|---|---|
| Adult Income | Barry Becker and Ron Kohavi (1996), [Adult](https://doi.org/10.24432/C5XW20), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | The raw files retain the official training and test partitions. Preprocessing handles missing values and excludes the survey weight and redundant education label. |
| South German Credit | [South German Credit](https://doi.org/10.24432/C5QG88) (2020), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | The corrected source table is retained. Preprocessing assigns stratified splits and encodes mixed feature types. |
| Loan SCM, historical supplementary data | [Karimi and von Kügelgen, upstream implementation](https://github.com/charmlab/recourse/tree/130d72a5b51bc14b5e0a66e99d471a5145f7de7f), [MIT notice for upstream code](../docs/licenses/loan_scm-MIT.txt) | This project generated the synthetic realization with seed 42. See the [equations and provenance](metadata/loan_scm/dataset_metadata.json). |

For the UCI datasets, retain attribution, link to the license and identify changes when sharing adaptations.
