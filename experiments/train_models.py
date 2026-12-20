"""Refit the selected legacy classifiers using the archived split and model settings."""

import argparse
import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from threadpoolctl import threadpool_limits

from experiments.verify import digest
from src.preprocessing.prepare_data import active_dataset_inputs
from src.utils.records import CONFIG, ROOT

MODELS = ROOT / "models"
REFITS = MODELS / "refit"


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Archived input checksum mismatch: {path}")
    return path


def refit(dataset, family, config, template, x, y):
    if list(template.feature_names_in_) != list(x.columns):
        raise ValueError(
            f"{dataset}: preprocessing and classifier feature order differ"
        )
    if config["sklearn_version"] != sklearn.__version__:
        raise ValueError(
            f"Install scikit-learn {config['sklearn_version']} to reproduce this fit"
        )
    loan = dataset == "loan_scm"
    params = config["params" if loan else "classifier_parameters"].copy()
    if loan and family == "mlp":
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    classifier = (LogisticRegression if family == "lr" else MLPClassifier)(**params)
    scaler = config["scaler"] if loan else config["candidate"]["scaler"]
    steps = [("preprocess", clone(template))]
    if scaler not in (None, "original"):
        steps.append(
            ("scale", {"minmax": MinMaxScaler, "standard": StandardScaler}[scaler]())
        )
    steps.append(("classifier", classifier))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        if loan:
            # The Loan benchmark fitted its named preprocessing steps before its classifier.
            pipeline = Pipeline(steps)
            classifier.fit(pipeline[:-1].fit_transform(x, y), y)
        else:
            pipeline = make_pipeline(*(step for _, step in steps)).fit(x, y)
    return pipeline


def check_predictions(probabilities, reference, threshold):
    error = float(np.max(np.abs(probabilities - reference)))
    if not np.allclose(
        probabilities, reference, rtol=0, atol=1e-10
    ) or not np.array_equal(probabilities >= threshold, reference >= threshold):
        raise ValueError(
            f"Refit differs from the archived predictions (max error {error:g})"
        )
    return error


def train_one(dataset, family, frame, split, template, factuals, manifest, destination):
    folder = MODELS / dataset / family
    cfg_path = folder / "configuration.json"
    cfg_hash = manifest[str(cfg_path.relative_to(ROOT))]
    config = json.loads(checked(cfg_path, cfg_hash).read_text())
    threshold = config["threshold"]
    train_ids = split[split.isin(["train", "validation"])].index
    test_ids = split[split.eq("test")].index
    x, y = frame[config["input_features"]], frame.target
    model = refit(dataset, family, config, template, x.loc[train_ids], y.loc[train_ids])

    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        model_path = Path(tmp) / "model.joblib"
        joblib.dump(model, model_path)
        fitted = joblib.load(model_path)
        test_x, test_y = x.loc[test_ids], y.loc[test_ids]
        p = fitted.predict_proba(test_x)[:, 1]
        labels = p >= threshold
        factual_error = check_predictions(
            pd.Series(p, index=test_ids).loc[factuals.index].to_numpy(),
            factuals[f"{family}_probability_favorable"].to_numpy(),
            threshold,
        )
        original = folder / "model.joblib"
        original_hash = manifest[str(original.relative_to(ROOT))]
        test_error = None
        if original.exists():
            frozen = joblib.load(checked(original, original_hash))
            test_error = check_predictions(
                p, frozen.predict_proba(test_x)[:, 1], threshold
            )
        model_hash = digest(model_path)
        report = dict(
            dataset=dataset,
            classifier=family,
            seed=config["seed"],
            threshold=threshold,
            scikit_learn=sklearn.__version__,
            split_counts=split.value_counts().to_dict(),
            fit_rows=len(train_ids),
            iterations=int(np.max(fitted[-1].n_iter_)),
            converged=True,
            configuration_sha256=cfg_hash,
            refit_sha256=model_hash,
            frozen_sha256=original_hash,
            byte_identical=model_hash == original_hash,
            held_out_max_probability_difference=test_error,
            factual_rows=len(factuals),
            factual_max_probability_difference=factual_error,
            held_out=dict(
                accuracy=accuracy_score(test_y, labels),
                precision=precision_score(test_y, labels),
                recall=recall_score(test_y, labels),
                f1=f1_score(test_y, labels),
                roc_auc=roc_auc_score(test_y, p),
                balanced_accuracy=balanced_accuracy_score(test_y, labels),
                confusion_matrix=confusion_matrix(
                    test_y, labels, labels=[0, 1]
                ).tolist(),
            ),
        )
        report_path = Path(tmp) / "evaluation.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        model_path.replace(destination / model_path.name)
        report_path.replace(destination / report_path.name)
    parity = (
        f"held-out max |Δp| {test_error:g}"
        if test_error is not None
        else "checked archived factuals"
    )
    print(
        f"{dataset}/{family}: {len(train_ids):,} fit, {len(test_ids):,} test, {parity}; "
        f"{destination.relative_to(ROOT)}",
        flush=True,
    )
    return fitted


def train_models(output, *, datasets, classifiers, resume=False):
    models = {}
    frozen = json.loads((ROOT / "configs/frozen-inputs.json").read_text())
    manifest = (
        pd.read_csv(MODELS / "manifest.csv")
        .set_index("file", verify_integrity=True)
        .sha256
    )
    for dataset, frame, options in active_dataset_inputs():
        if dataset not in datasets:
            continue
        meta = json.loads(
            (ROOT / f"data/metadata/{dataset}/preprocessing.json").read_text()
        )
        for path in options["files"]:
            checked(path, meta["input_sha256"][path.name])
        split_file = f"data/splits/{dataset}.csv"
        split = (
            pd.read_csv(checked(ROOT / split_file, frozen[split_file]))
            .set_index("instance_id", verify_integrity=True)
            .split
        )
        frame = frame.set_index("instance_id", verify_integrity=True)
        if set(split.index) != set(frame.index) or set(split) != {
            "train",
            "validation",
            "test",
        }:
            raise ValueError(
                f"{dataset}: raw records and archived split membership disagree"
            )
        fact_file = f"data/factual_instances/{dataset}_factual.csv"
        factuals = pd.read_csv(
            checked(ROOT / fact_file, frozen[fact_file]), float_precision="round_trip"
        )
        factuals = factuals.set_index("instance_id", verify_integrity=True)
        if not split.loc[factuals.index].eq("test").all():
            raise ValueError(f"{dataset}: reserved factuals must be held out")
        template = joblib.load(ROOT / f"data/processed/{dataset}_transformer.joblib")
        with threadpool_limits(limits=1):
            for family in classifiers:
                destination = output / dataset / family
                model_path = destination / "model.joblib"
                report_path = destination / "evaluation.json"
                if resume and report_path.is_file():
                    report = json.loads(report_path.read_text())
                    models[dataset, family] = joblib.load(
                        checked(model_path, report["refit_sha256"])
                    )
                else:
                    models[dataset, family] = train_one(
                        dataset,
                        family,
                        frame,
                        split,
                        template,
                        factuals,
                        manifest,
                        destination,
                    )
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["adult", "german_credit"])
    parser.add_argument("--classifier", choices=CONFIG["classifiers"])
    args = parser.parse_args()
    train_models(
        REFITS,
        datasets=[args.dataset] if args.dataset else ["adult", "german_credit"],
        classifiers=[args.classifier] if args.classifier else CONFIG["classifiers"],
    )


if __name__ == "__main__":
    main()
