"""Prepare reproducible model inputs and original-scale test records."""

import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
SEED = 42

ADULT_COLUMNS = (
    "age workclass fnlwgt education education_num marital_status occupation "
    "relationship race sex capital_gain capital_loss hours_per_week native_country target"
).split()
ADULT_NUMERIC = "age education_num capital_gain capital_loss hours_per_week".split()
GERMAN_NUMERIC = "laufzeit hoehe alter".split()
GERMAN_ORDINAL = "beszeit rate wohnzeit bishkred".split()


def read_adult(path, prefix):
    frame = pd.read_csv(
        path,
        names=ADULT_COLUMNS,
        sep=",",
        skipinitialspace=True,
        comment="|",
        na_values=["?"],
        index_col=False,
    )
    frame["target"] = frame["target"].str.rstrip(".").map({"<=50K": 0, ">50K": 1})
    frame.insert(0, "instance_id", [f"{prefix}-{i}" for i in range(1, len(frame) + 1)])
    return frame


def make_splits(frame, official_test=None):
    indexes = frame.index
    if official_test is None:
        development, test = train_test_split(
            indexes,
            test_size=0.2,
            random_state=SEED,
            stratify=frame.loc[indexes, "target"],
        )
        validation_size = 0.125
    else:
        development = indexes[~official_test]
        test = indexes[official_test]
        validation_size = 0.125
    train, validation = train_test_split(
        development,
        test_size=validation_size,
        random_state=SEED,
        stratify=frame.loc[development, "target"],
    )
    memberships = pd.Series(index=indexes, dtype="object", name="split")
    for label, rows in (("train", train), ("validation", validation), ("test", test)):
        if memberships.loc[rows].notna().any():
            raise ValueError("Split memberships overlap")
        memberships.loc[rows] = label
    if memberships.isna().any() or memberships.nunique() != 3:
        raise ValueError("Split memberships must cover all records")
    return memberships


def fit_transform(features, train, numeric, ordered_categories):
    quantitative = [column for column in numeric if column not in ordered_categories]
    categorical = features.columns.difference(numeric, sort=False).tolist()
    transformer = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                quantitative,
            ),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                categorical,
            ),
        ]
        + (
            [
                (
                    "ordered",
                    make_pipeline(
                        OrdinalEncoder(categories=list(ordered_categories.values())),
                        StandardScaler(),
                    ),
                    list(ordered_categories),
                )
            ]
            if ordered_categories
            else []
        ),
        verbose_feature_names_out=False,
    )
    transformer.fit(features.loc[train])
    names = transformer.get_feature_names_out()
    encoded = transformer.transform(features)
    if len(set(names)) != len(names) or not np.isfinite(encoded).all():
        raise ValueError("Encoded features must have unique names and finite values")
    return (
        transformer,
        pd.DataFrame(encoded, columns=names, index=features.index),
        categorical,
    )


def save_dataset(
    name,
    frame,
    *,
    files,
    numeric,
    ordinal,
    protected,
    immutable,
    excluded=(),
    official_test=None,
    action_metadata=None,
    ordered_categories=None,
):
    if (
        not frame.instance_id.is_unique
        or frame.instance_id.isna().any()
        or set(frame.target) != {0, 1}
    ):
        raise ValueError(
            f"{name}: expected unique IDs and binary labels without missing values"
        )
    frame["target"] = frame["target"].astype(int)
    original = frame.drop(columns=["instance_id", "target"])
    features = original.drop(columns=list(excluded))
    split = make_splits(frame, official_test)
    train = split.eq("train")
    ordered_categories = ordered_categories or {}
    transformer, encoded, categorical = fit_transform(
        features, train, numeric, ordered_categories
    )
    test = split.eq("test")

    metadata = summarize(
        frame,
        original,
        features,
        encoded,
        split,
        transformer,
        numeric,
        categorical,
        protected,
        ordered_categories,
    )
    metadata.update(
        {
            "seed": SEED,
            "input_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in files
            },
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
            "split_policy": (
                "Official Adult test and 87.5/12.5 source-train split"
                if official_test is not None
                else "Stratified 70/10/20 train, validation, test"
            ),
            "feature_types": {
                "numerical": [column for column in numeric if column not in ordinal],
                "ordinal": ordinal,
                "categorical": categorical,
            },
            "protected_fields": protected,
            "immutable_fields": immutable,
            "actionability_metadata": action_metadata,
            "excluded_predictors": list(excluded),
        }
    )

    processed = DATA / "processed"
    outputs = {
        processed
        / f"{name}.csv": pd.concat(
            [frame[["instance_id"]], encoded, frame[["target"]]], axis=1
        ),
        DATA
        / "splits"
        / f"{name}.csv": pd.concat([frame["instance_id"], split], axis=1),
        DATA / "splits" / f"{name}_test.csv": frame.loc[test],
    }
    for path, output in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(path, index=False, lineterminator="\n")
    joblib.dump(transformer, processed / f"{name}_transformer.joblib")
    (DATA / "metadata" / name / "preprocessing.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"{name}: {len(frame):,} rows, {encoded.shape[1]} encoded features, "
        + ", ".join(
            f"{label} {split.eq(label).sum():,}"
            for label in ("train", "validation", "test")
        )
    )


def summarize(
    frame,
    original,
    features,
    encoded,
    split,
    transformer,
    numeric,
    categorical,
    protected,
    ordered_categories,
):
    numeric_pipeline = transformer.named_transformers_["numeric"]
    scaler = numeric_pipeline.named_steps["standardscaler"]
    categorical_pipeline = transformer.named_transformers_["categorical"]
    encoder = categorical_pipeline.named_steps["onehotencoder"]
    category_names = iter(encoder.get_feature_names_out(categorical))
    train = split.eq("train")
    train_keys = pd.util.hash_pandas_object(features.loc[train], index=False)
    quantitative = [column for column in numeric if column not in ordered_categories]
    statistics = features[quantitative].describe().round(6)
    ordered_transform = {}
    if ordered_categories:
        ordered_scaler = transformer.named_transformers_["ordered"].named_steps[
            "standardscaler"
        ]
        ordered_transform = {
            column: {
                "encoded_column": column,
                "categories_in_order": levels,
                "mean": float(mean),
                "scale": float(scale),
            }
            for (column, levels), mean, scale in zip(
                ordered_categories.items(), ordered_scaler.mean_, ordered_scaler.scale_
            )
        }
    return {
        "raw_predictor_count": original.shape[1],
        "model_input_columns": list(features.columns),
        "processed_dimensions": {"rows": len(encoded), "predictors": encoded.shape[1]},
        "encoded_columns": list(encoded.columns),
        "original_missing_counts": original.isna().sum().to_dict(),
        "duplicate_predictor_rows_beyond_first": int(features.duplicated().sum()),
        "held_out_rows_matching_training_predictors": {
            label: int(
                pd.util.hash_pandas_object(features.loc[split.eq(label)], index=False)
                .isin(train_keys)
                .sum()
            )
            for label in ("validation", "test")
        },
        "split_target_counts": pd.crosstab(split, frame.target).to_dict(orient="index"),
        "protected_target_counts": {
            column: pd.crosstab(frame[column], frame.target).to_dict(orient="index")
            for column in protected
        },
        "numeric_statistics": statistics.astype(object)
        .where(statistics.notna(), None)
        .to_dict(),
        "categorical_counts": {
            column: features[column].value_counts().to_dict() for column in categorical
        },
        "ordered_transform": ordered_transform,
        "numeric_transform": {
            column: {
                "encoded_column": column,
                "impute_median": float(median),
                "mean": float(mean),
                "scale": float(scale),
            }
            for column, median, mean, scale in zip(
                quantitative,
                numeric_pipeline.named_steps["simpleimputer"].statistics_,
                scaler.mean_,
                scaler.scale_,
            )
        },
        "categorical_transform": {
            column: {
                "impute_mode": mode,
                "categories": levels.tolist(),
                "encoded_columns": [str(next(category_names)) for _ in levels],
            }
            for column, mode, levels in zip(
                categorical,
                categorical_pipeline.named_steps["simpleimputer"].statistics_,
                encoder.categories_,
            )
        },
    }


def dataset_inputs():
    adult_train = RAW / "adult.data"
    adult_test = RAW / "adult.test"
    adult = pd.concat(
        [read_adult(adult_train, "adult-train"), read_adult(adult_test, "adult-test")],
        ignore_index=True,
    )
    yield "adult", adult, dict(
        files=[adult_train, adult_test],
        numeric=ADULT_NUMERIC,
        ordinal=["education_num"],
        protected=["race", "sex"],
        immutable=["age", "race", "sex", "native_country"],
        excluded=["fnlwgt", "education"],
        official_test=adult.instance_id.str.startswith("adult-test-"),
    )

    german_file = RAW / "SouthGermanCredit.asc"
    german = pd.read_csv(german_file, sep=r"\s+").rename(columns={"kredit": "target"})
    german.insert(0, "instance_id", [f"german-{i}" for i in range(1, len(german) + 1)])
    yield "german_credit", german, dict(
        files=[german_file],
        numeric=GERMAN_NUMERIC + GERMAN_ORDINAL,
        ordinal=GERMAN_ORDINAL,
        protected=["alter", "famges", "gastarb"],
        immutable=["alter"],
    )


def active_dataset_inputs():
    """Read the current benchmark manifest; historical scripts retain dataset_inputs()."""
    import json

    names = json.loads((DATA / "active_benchmarks.json").read_text())["datasets"]
    for item in dataset_inputs():
        if item[0] in names:
            yield item
        if item[0] == "german_credit":
            break
    if "loan_scm" in names:
        file = RAW / "loan_scm.csv"
        frame = pd.read_csv(file, float_precision="round_trip")
        yield "loan_scm", frame, dict(
            files=[file],
            numeric=list(frame.columns[2:-1]),
            ordinal=[],
            protected=["gender"],
            immutable=["gender", "age"],
        )


def main():
    for name, rows, options in active_dataset_inputs():
        save_dataset(name, rows, **options)


if __name__ == "__main__":
    main()
