"""Fit the four new pipelines. Each grid sees training and validation rows only."""

import argparse
import json
import warnings
from itertools import product
from time import perf_counter

import joblib
import numpy as np
import sklearn
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.preprocessing.benchmarks import (
    CATEGORIES,
    NEW,
    ROOT,
    SETTINGS,
    memberships,
    records,
    save_json,
    sha,
    train_hash,
)


def probabilities(model, x):
    (col,) = np.flatnonzero(model.classes_ == 1)
    p = model.predict_proba(x)[:, col]
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid favourable probabilities")
    return p


def metrics(y, p):
    pred = p >= SETTINGS["threshold"]
    scores = dict(
        accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        roc_auc=float(roc_auc_score(y, p)),
        confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    )
    for label, prefix, prob in [(1, "", p), (0, "adverse_", 1 - p)]:
        precision, recall, _ = precision_recall_curve(y == label, prob)
        for metric, fn in [
            ("precision", precision_score),
            ("recall", recall_score),
            ("f1", f1_score),
        ]:
            scores[prefix + metric] = float(
                fn(y, pred, pos_label=label, zero_division=0)
            )
        scores[prefix + "pr_auc"] = float(auc(recall, precision))
        scores[prefix + "average_precision"] = float(
            average_precision_score(y == label, prob)
        )
    return scores


def preprocessing(name, names):
    if name == "compas":
        return ColumnTransformer(
            [
                (
                    "numeric",
                    StandardScaler(),
                    [n for n in names if n not in CATEGORIES],
                ),
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CATEGORIES,
                ),
            ]
        )
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
    )


def candidates(family):
    cfg = SETTINGS[family]
    if family == "lr":
        return [
            LogisticRegression(
                C=c, max_iter=cfg["max_iter"], random_state=SETTINGS["seed"]
            )
            for c in cfg["C"]
        ]
    fixed = {k: cfg[k] for k in ("max_iter", "batch_size", "n_iter_no_change")}
    return [
        MLPClassifier(
            hidden_layer_sizes=tuple(h), alpha=a, random_state=SETTINGS["seed"], **fixed
        )
        for h, a in product(cfg["hidden_layer_sizes"], cfg["alpha"])
    ]


def trial(model, train, y, validation, labels):
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train, y)
    seconds = perf_counter() - start
    result = dict(
        parameters=model.get_params(deep=True),
        fit_seconds=seconds,
        iterations=int(np.max(model.n_iter_)),
        converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        warnings=[str(w.message) for w in caught],
        validation=metrics(labels, probabilities(model, validation)),
    )
    print(
        type(model).__name__,
        result["iterations"],
        round(seconds, 2),
        round(result["validation"]["roc_auc"], 6),
        flush=True,
    )
    return result, model


def train_dataset(name, jobs):
    start = perf_counter()
    frame = records(name)
    split = memberships(name, frame, prepare=True)
    loading = perf_counter() - start
    x = frame.drop(columns="target")
    train = split.eq("train")
    val = split.eq("validation")
    transformer = None
    checksum = train_hash(frame.loc[train])
    for family in ("lr", "mlp"):
        folder = ROOT / "models" / "refit" / name / family
        artifact = folder / "model.joblib"
        config = folder / "configuration.json"
        if config.exists():
            info = json.loads(config.read_text())
            if (
                info["model_sha256"] != sha(artifact)
                or info["training_sha256"] != checksum
                or info["grid"] != SETTINGS
            ):
                raise ValueError(f"Frozen artifact mismatch for {folder}")
            continue
        if artifact.exists():
            raise FileExistsError(artifact)
        if transformer is None:
            start = perf_counter()
            transformer = preprocessing(name, list(x)).fit(x[train])
            xt, xv = transformer.transform(x[train]), transformer.transform(x[val])
            prep = perf_counter() - start
        print("Training", name, family, flush=True)
        results = Parallel(n_jobs=jobs if family == "mlp" else 1)(
            delayed(trial)(m, xt, frame.target[train], xv, frame.target[val])
            for m in candidates(family)
        )
        valid = [i for i, (r, _) in enumerate(results) if r["converged"]]
        if not valid:
            raise ValueError("No converged trial")
        best = max(valid, key=lambda i: results[i][0]["validation"]["roc_auc"])
        selected, model = results[best]
        pipeline = make_pipeline(transformer, model)
        folder.mkdir(exist_ok=True, parents=True)
        joblib.dump(pipeline, artifact)
        reloaded = joblib.load(artifact)
        np.testing.assert_allclose(
            probabilities(reloaded, x[val]),
            probabilities(model, xv),
            rtol=0,
            atol=1e-12,
        )
        save_json(
            config,
            dict(
                dataset=name,
                classifier=family,
                grid=SETTINGS,
                seed=SETTINGS["seed"],
                threshold=SETTINGS["threshold"],
                input_features=list(x),
                encoded_features=transformer.get_feature_names_out().tolist(),
                favourable=1,
                original_adverse_label=1,
                training_sha256=checksum,
                model_sha256=sha(artifact),
                sklearn_version=sklearn.__version__,
                numpy_version=np.__version__,
                loading_seconds=loading,
                preprocessing_seconds=prep,
                selected_index=best,
                trials=[r for r, _ in results],
                **selected,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    for dataset in reversed(NEW):
        train_dataset(dataset, args.jobs)
