"""Reconstruct and checksum the local worker inputs without refitting models."""

import argparse

import joblib
import numpy as np
import pandas as pd

from experiments.fit_benchmarks import metrics, probabilities
from experiments.report_data import RESULTS, save_csv
from src.utils.records import pack
from experiments.phase5 import COUNTS, ROOT, require
from experiments.tuning_store import atomic
from experiments.verify import verify
from src.preprocessing.benchmarks import DATA, NEW, SETTINGS, memberships, records
from src.preprocessing.phase3 import COHORTS, checked_model, dataset, manifest


def select(pool, name, cohort):
    count = 10 if cohort == "development" else 40
    retained = []
    if name not in NEW and cohort == "experimental":
        path = DATA / f"factual_instances/{name}_factual.csv"
        previous = pd.read_csv(
            path, index_col="instance_id", float_precision="round_trip"
        )
        previous = previous.drop(columns=["fnlwgt", "education"], errors="ignore")
        pd.testing.assert_frame_equal(
            previous,
            pool.loc[previous.index, previous.columns],
            check_dtype=False,
            rtol=1e-8,
            atol=1e-10,
        )
        retained = list(previous.index)
    available = pool.drop(index=retained)
    added = available.sample(
        n=min(count - len(retained), len(available)), random_state=SETTINGS["seed"]
    )
    return pool.loc[retained + list(added.index)].copy()


def cohorts(ds, frame, split, models):
    name = ds.name
    candidates = frame.loc[split.ne("train")].copy()
    for family, model in models.items():
        p = probabilities(model, candidates[ds.g.names])
        candidates[f"{family}_probability_favorable"] = p
        candidates[f"{family}_prediction"] = (p >= 0.5).astype(int)
        candidates[f"{family}_margin"] = 0.5 - p
    eligible = candidates.loc[
        candidates.lr_prediction.eq(0) & candidates.mlp_prediction.eq(0)
    ]
    fixed = sum(s["immutable"] for s in ds.g.specs.values())
    counts = {}
    summaries = []
    for cohort, partition in COHORTS.items():
        pool = eligible.loc[split.loc[eligible.index].eq(partition)]
        facts = select(pool, name, cohort)
        facts["dataset"] = name
        facts["source_id"] = [
            idx if name == "adult" else idx.split("-")[-1] for idx in facts.index
        ]
        facts["split"] = partition
        facts["eligible"] = True
        facts["selection_seed"] = SETTINGS["seed"]
        facts["version"] = "phase3-v1"
        facts["immutable_count"] = fixed
        facts["mutable_count"] = len(ds.g.names) - fixed
        if name == "loan_scm":
            facts["noise_id"] = facts.index
        # Preserve the raw row link and missingness. Geometry needs complete scalar coordinates.
        missing = facts[ds.g.names].isna()
        facts["imputed_fields"] = [
            "|".join(missing.columns[r]) for r in missing.to_numpy()
        ]
        for field in missing.columns[missing.any()]:
            column = ds.train[field]
            fill = (
                column.mode()[0] if ds.g.specs[field].get("levels") else column.median()
            )
            facts[field] = facts[field].fillna(fill)
        for family, model in models.items():
            p = facts[f"{family}_probability_favorable"]
            if len(facts):
                np.testing.assert_allclose(
                    probabilities(model, facts[ds.g.names]), p, atol=1e-10, rtol=0
                )
            summaries.append(
                dict(
                    dataset=name, cohort=cohort, model=family, **p.describe().to_dict()
                )
            )
        counts[f"{cohort}_pool"] = len(pool)
        counts[cohort] = len(facts)
        counts[f"{cohort}_imputed"] = int(missing.any(axis=1).sum())
        path = manifest(name, cohort)
        path.parent.mkdir(parents=True, exist_ok=True)
        facts.to_csv(path)
    return counts, summaries


def summaries(ds, frame, split, counts, models):
    test = frame.loc[split.eq("test")]
    performance = []
    for family, model in models.items():
        params = model[-1].get_params()
        tuned = (
            ["C"]
            if family == "lr"
            else ["hidden_layer_sizes", "alpha", "learning_rate_init"]
        )
        scores = metrics(test.target, probabilities(model, test[ds.g.names]))
        performance.append(
            dict(
                dataset=ds.name,
                model=family,
                split="test",
                selected=pack({k: params[k] for k in tuned}),
                **scores,
            )
        )
    kinds = dict(ordinal=0, nominal=0, continuous=0, integer=0)
    for spec in ds.g.specs.values():
        if spec.get("levels"):
            kind = "ordinal" if spec["ordinal"] else "nominal"
        else:
            kind = "continuous" if spec["precision"] else "integer"
        kinds[kind] += 1
    summary = dict(
        dataset=ds.name,
        samples=len(frame),
        favourable_rate=frame.target.mean(),
        **split.value_counts().to_dict(),
        **kinds,
        D=len(ds.g.names),
        encoded=models["lr"][-1].n_features_in_,
        mutable=sum(not s["immutable"] for s in ds.g.specs.values()),
        **counts,
    )
    return summary, performance


def validation_scores(name, observed):
    """Retain the frozen CSV precision after checking locally computed probabilities."""
    saved = pd.read_csv(
        ROOT / "configs/publication/validation_probabilities.csv",
        float_precision="round_trip",
    )
    reference = saved.loc[saved.dataset.eq(name), observed.columns].to_numpy()
    require(reference.shape == observed.shape, "Validation cohort size changed")
    require((observed.to_numpy() < 0.5).all(), "Validation classification changed")
    # BLAS implementations can differ in the last digits of a dot product.
    np.testing.assert_allclose(observed.to_numpy(), reference, rtol=0, atol=1e-12)
    return reference


def export_benchmark(name, frame, split, models, held):
    """Rebuild the flat release files from the verified models and held-out cohort."""
    features = frame.drop(columns="target")
    transformer = models["lr"][0]
    columns = transformer.get_feature_names_out()
    encoded = transformer.transform(features)
    other = models["mlp"][0]
    np.testing.assert_array_equal(columns, other.get_feature_names_out())
    np.testing.assert_allclose(encoded, other.transform(features), rtol=0, atol=1e-12)
    require(np.isfinite(encoded).all(), f"Nonfinite encoded values for {name}")
    processed = pd.DataFrame(encoded, index=frame.index, columns=columns)
    processed["target"] = frame.target

    fields = list(frame.columns)
    for family in models:
        fields.extend([f"{family}_prediction", f"{family}_probability_favorable"])
    files = {
        DATA / "processed" / f"{name}.csv": processed,
        DATA / "splits" / f"{name}_test.csv": frame.loc[split.eq("test")],
        DATA / "factual_instances" / f"{name}_factual.csv": held[fields],
    }
    for path, table in files.items():
        if path.exists():
            # Validate existing exports without rewriting platform-dependent last digits.
            saved = pd.read_csv(
                path, index_col="instance_id", float_precision="round_trip"
            )
            pd.testing.assert_frame_equal(
                saved, table, rtol=0, atol=1e-12, obj=str(path)
            )
        else:
            save_csv(table.reset_index(), path)
    path = DATA / "processed" / f"{name}_transformer.joblib"
    if not path.exists():
        joblib.dump(transformer, path)


def prepare(name):
    verify([name])
    frame = records(name)
    split = memberships(name, frame, prepare=True)
    ds = dataset(name, frame, split)
    models = {f: checked_model(ds, f)[0] for f in ("lr", "mlp")}
    counts, _ = cohorts(ds, frame, split, models)
    require(counts["experimental"] == COUNTS[name], "Factual count mismatch")
    dest = ROOT / "inputs" / name
    dest.mkdir(parents=True, exist_ok=True)
    ds.train.assign(target=ds.train_labels).to_csv(dest / "training.csv")
    for cohort, output in (("experimental", "held"), ("development", "validation")):
        facts = pd.read_csv(
            manifest(name, cohort),
            index_col="instance_id",
            float_precision="round_trip",
        )
        fields = list(ds.g.names)
        if cohort == "experimental":
            held = facts
        else:
            scores = [f"{f}_probability_favorable" for f in models]
            facts[scores] = validation_scores(name, facts[scores])
            fields.extend(scores)
        facts[fields].to_csv(dest / f"{output}.csv")
    atomic(
        dest / "schema.json",
        dict(specs=ds.g.specs, protected=ds.protected, config=ds.config),
    )
    verify([name], prepared=True)
    if name in NEW:
        export_benchmark(name, frame, split, models, held)
    print(name, counts["experimental"], "held-out factuals verified")
    return summaries(ds, frame, split, counts, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=COUNTS)
    args = parser.parse_args()
    if args.dataset:
        prepare(args.dataset)
    else:
        summaries_by_dataset, scores = zip(*(prepare(name) for name in COUNTS))
        # Local summaries lack the historical validation and timing columns.
        base = ROOT / "inputs" if (RESULTS / "SHA256SUMS").exists() else RESULTS
        save_csv(pd.DataFrame(summaries_by_dataset), base / "tables/Datasets.csv")
        save_csv(
            pd.DataFrame([r for pair in scores for r in pair]),
            base / "tables/Predictive_models.csv",
        )
