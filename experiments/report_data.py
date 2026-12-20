"""Shared plan and publication CSV layout for local execution and archive replay."""

from itertools import product

from experiments.phase5 import CAP, COUNTS, FULL, ROOT, key, require
from experiments.phase6.core import METHODS, PROTOCOL, assign
from experiments.tuning_store import atomic
from experiments.verify import FILES, RELEASE

RESULTS = ROOT / "results"
NAMES = {
    "main": "Phase5_Main_Results_30seed.csv",
    "ablation": "Phase6_Ablation_Results_15seed.csv",
}
COLUMNS = """trial_id dataset classifier instance_id seed model_id protocol_id budget changed_pct
batch_refused exhausted method structural configuration_id returned verification_rows status cache_hits
refinement_rows initialization_rows termination validity_pct changed minimal_pct gower mad knn lof
satisfaction_pct success_pct queries generation_s""".split()


def methods(stage):
    return RELEASE["methods"] if stage == "main" else (*METHODS, FULL)


def seeds(stage, method):
    return [None] if method == "NICE" else RELEASE[stage + "_seeds"]


def blocks(stage):
    for name, model, method in product(COUNTS, RELEASE["models"], methods(stage)):
        for seed in seeds(stage, method):
            yield name, model, method, seed


def assignment(name, model, person, index, method, seed):
    if method in METHODS:
        return assign(assignment(name, model, person, index, FULL, seed), method, "a")
    require(
        method in methods("main") and seed in seeds("main", method),
        "Method or seed out of scope",
    )
    info = dict(
        protocol_id=RELEASE["protocol_id"],
        configuration_id=PROTOCOL["configuration_ids"][method],
        dataset=name,
        classifier=model,
        model_id=FILES[f"models/{name}/{model}/model.joblib"],
        instance_id=person,
        method=method,
        seed=seed,
        budget=CAP,
        cohort="experimental",
    )
    slot = 1 + (index % 5 if seed is None else (seed - 1) // 6)
    return dict(
        trial_id=key(info),
        phase="5",
        slot=str(slot),
        reuse="",
        structural=str(name == "compas"),
        scope="primary",
        optional="False",
        **info,
    ) | dict(seed=str(seed or ""), budget=str(CAP))


def columns(stage):
    return COLUMNS + (["restoration_queries"] if stage == "ablation" else [])


def filename(stage, name, model, method, seed):
    slug = "dice-genetic" if method == "DiCE-G" else method.lower()
    label = "deterministic" if seed is None else f"seed-{seed:02}"
    return RESULTS / stage / f"{name.replace('_', '-')}-{model}-{slug}-{label}.csv"


def save_csv(frame, path):
    atomic(path, frame.to_csv(index=False).encode())
