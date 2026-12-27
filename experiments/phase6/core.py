"""Original variant identities and frozen parameter checks for checkpoint compatibility."""

from experiments.final_campaign import configuration
from experiments.phase5 import CAP, FULL, ROOT, key, read, require
from src.ablation.variants import WEIGHTED_VARIANTS
from src.algorithms.weighted.config import Settings

METHODS = ("Penalty-GWO", "FA-GWO", "FA-GWO-APS-NoPrune")
PROTOCOL = read(ROOT / "configs/final/evaluation_protocol.json")
SEEDS = PROTOCOL["seeds"]
VARIANTS = read(ROOT / "configs/final/ablation_variants.json")["variants"]
PARAMS = configuration(FULL)["parameters"]


def uid(job):
    fields = (
        "protocol_id",
        "configuration_id",
        "dataset",
        "classifier",
        "model_id",
        "instance_id",
        "method",
        "cohort",
    )
    return key({k: job[k] for k in fields} | dict(seed=int(job["seed"]), budget=CAP))


def assign(base, method, owner):
    require(
        base["method"] == FULL and method in METHODS and owner in ("a", "b"), "Scope"
    )
    position = SEEDS.index(int(base["seed"])) + 1
    require((position <= 15) == (owner == "a"), "Seed ownership")
    job = base | dict(
        method=method,
        phase="6",
        phase5_slot=base["slot"],
        slot=str(1 + ((position - 1) % 15) // 3),
        owner=owner,
        position=str(position),
        configuration_id=VARIANTS[method]["configuration_id"],
    )
    job["trial_id"] = uid(job)
    return job


def audit_configuration():
    expected = [
        (True, False, False),
        (False, False, False),
        (False, True, False),
        (False, True, True),
    ]
    cfg = Settings(**PARAMS)
    require(
        SEEDS == list(range(1, 31)) and cfg == Settings.load(),
        "Unexpected frozen profile",
    )
    require(
        (
            cfg.lambda_man,
            cfg.lambda_spar,
            cfg.knn_k,
            cfg.population_size,
            cfg.initial_a,
            cfg.initial_mesh,
            cfg.minimum_mesh,
            cfg.mesh_contraction_factor,
            cfg.minimum_operator_probability,
            cfg.credit_learning_rate,
            cfg.restart_probability,
            cfg.threshold,
            cfg.generation_budget,
            cfg.constraint_penalty,
            cfg.validity_penalty,
        )
        == (0.25, 0.25, 5, 30, 2, 0.1, 0.00625, 0.5, 0.2, 0.1, 0.05, 0.5, 7500, 10, 10),
        "Parameter mismatch",
    )
    for name, flags in zip((*METHODS, FULL), expected):
        variant = VARIANTS[name].copy()
        digest = variant.pop("configuration_id")
        require(
            WEIGHTED_VARIANTS[name] == flags
            and variant["components"] == WEIGHTED_VARIANTS[name]._asdict()
            and variant["allocation"] == cfg.limits(flags[2])
            and variant["full_config"] == configuration(FULL)["configuration_id"]
            and digest == PROTOCOL["configuration_ids"][name]
            and (name == FULL or digest == key(variant)),
            "Ablation mismatch: " + name,
        )
