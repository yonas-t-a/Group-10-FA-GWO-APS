"""Shared plan and publication CSV layout for local execution and archive replay."""

from itertools import product

from experiments.phase5 import CAP, COUNTS, FULL, ROOT, key, require
from experiments.phase6.core import METHODS, PROTOCOL, assign
from experiments.tuning_store import atomic
from experiments.verify import FILES, RELEASE
from experiments.additional import CONFIG_IDS

RESULTS = ROOT / "results"
LOCAL = ROOT / "reproduced" / "controlled"
NAMES = ("main", "ablation")
COLUMNS = """trial_id dataset classifier instance_id seed model_id protocol_id budget changed_pct
batch_refused exhausted method structural configuration_id returned verification_rows status cache_hits
refinement_rows initialization_rows termination validity_pct changed minimal_pct gower mad knn lof
satisfaction_pct success_pct queries generation_s""".split()

ABLATION_COLUMNS = """dataset classifier instance_id seed cohort stage method prefix_hash
checkpoint_bytes raw_infeasible projected projection_edits syntax_changed rejected
feasible_evaluations infeasible_evaluations favorable_feasible restore_attempts
restore_cached restore_accepted restore_failed restore_refused shortfall_gain
objective_gain support_gain shortfall_improved objective_improved support_improved
gwo_draws aps_draws restart_draws initialization_queries gwo_queries aps_queries
restart_queries restoration_queries unsuccessful contractions retirements expansions
polls aps_accepted gwo_calls queries hits requested refused proposals generation_s stop
success_pct validity_pct satisfaction_pct probability changed minimal_pct gower mad
knn lof objective audit_rows audit_s additional_queries budget structural""".split()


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
        configuration_id=CONFIG_IDS.get(method)
        or PROTOCOL["configuration_ids"][method],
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
        phase="7" if method in CONFIG_IDS else "5",
        slot=str(slot),
        reuse="",
        structural=str(name == "compas"),
        scope="primary",
        optional="False",
        **info,
    ) | dict(seed=str(seed or ""), budget=str(CAP))


def filename(stage, name, model, method, seed, root=RESULTS):
    slug = "dice-genetic" if method == "DiCE-G" else method.lower()
    label = "deterministic" if seed is None else f"seed-{seed:02}"
    return root / stage / f"{name.replace('_', '-')}-{model}-{slug}-{label}.csv"


def save_csv(frame, path):
    atomic(path, frame.to_csv(index=False).encode())
