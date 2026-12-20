"""Phase 6 assignments and validation. Search and metrics come from the Phase 5 package."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments import phase5 as p5
from experiments.final_campaign import configuration
from experiments.phase5 import CAP, COUNTS, FULL, ROOT, key, read, require
from experiments.tuning_store import atomic
from src.ablation.variants import WEIGHTED_VARIANTS
from src.algorithms.weighted.config import Settings
from src.evaluation.audited import derive
from src.utils.records import pack

METHODS = ("Penalty-GWO", "FA-GWO", "FA-GWO-APS-NoPrune")
NAMES = dict(zip(METHODS, ("penalty_gwo", "fa_gwo", "fa_gwo_aps_noprune")))
PROTOCOL = read(ROOT / "configs/final/evaluation_protocol.json")
SEEDS = PROTOCOL["seeds"]
VARIANTS = read(ROOT / "configs/final/ablation_variants.json")["variants"]
PARAMS = configuration(FULL)["parameters"]
OUT = ROOT / "results/phase6"
BUNDLE = ROOT / "reproduced/p5/upload/mandatory.bin"
FREEZE = p5.PLAN.with_name("frozen_configuration_manifest.json")
THREADS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with Path(path).open(newline="") as f:
        yield from csv.DictReader(f)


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


def jobs_for(method, slot, owner):
    require(
        method in METHODS and slot in range(1, 6) and owner in ("a", "b"), "Assignment"
    )
    start = 3 * (slot - 1) + (15 if owner == "b" else 0)
    seeds = set(SEEDS[start : start + 3])
    jobs = [
        assign(r, method, owner)
        for r in rows(p5.PLAN)
        if r["method"] == FULL and int(r["seed"]) in seeds
    ]
    require(
        len(jobs) == len({r["trial_id"] for r in jobs}) == 936
        and all(r["slot"] == str(slot) for r in jobs),
        "Incomplete or overlapping partition",
    )
    return jobs


def check_science(row, job):
    name = job["method"]
    require(
        row["reference_seed"] == 42
        and row["causal"] in (None, "not_applicable")
        and bool(row["termination"]),
        "Unexpected protocol",
    )
    require(row["structural"] == (job["dataset"] == "compas"), "Structural convention")
    if row["structural"]:
        require(row["queries"] == 0 and row["verification_rows"] == 1, "COMPAS charged")
        return
    d = row["diagnostics"]
    flags = WEIGHTED_VARIANTS[name]
    allocation = VARIANTS[name]["allocation"]
    require(
        d["variant"] == name
        and d["settings"] == PARAMS | {"random_seed": int(job["seed"])}
        and d["evaluator"] == "optimized"
        and d["limits"] == allocation,
        "Settings drift",
    )
    require(
        d["operator_queries"] == row["query_phases"]
        and sum(d["rows"].values()) == row["queries"]
        and all(0 <= v <= allocation[k] for k, v in d["rows"].items())
        and d["attempts"] <= 750000,
        "Ledger drift",
    )
    if not flags.aps:
        require(
            not d["operators"].get("aps") and not d["aps"]["evaluated"], "APS active"
        )
    if not flags.restoration:
        require(
            d["restoration"]["reason"] == "disabled"
            and not d["operators"].get("restoration"),
            "Pruning active",
        )
    else:
        require(d["restoration"]["reason"] != "disabled", "Pruning disabled")
    if row["success_pct"] == 100:
        require(
            row["deletions"]["completed"] == 1
            and row["deletions"]["restorations"] == row["changed"]
            and row["minimal_pct"] == 100 * row["deletions"]["certified"],
            "Deletion audit",
        )
    require(
        row["status"] in ("valid_actionable", "failed", "valid_only"),
        "Unrecognized outcome",
    )


def validate(record, job, campaign):
    p5.verify_record(record, job, campaign)
    check_science(record["row"], job)


def execute(job, campaign):
    name = job["method"]
    require(
        name in METHODS
        and job["phase"] == "6"
        and not job["reuse"]
        and job["dataset"] in COUNTS
        and job["trial_id"] == uid(job)
        and job["configuration_id"] == VARIANTS[name]["configuration_id"]
        and job["cohort"] == "experimental",
        "Not a new mandatory ablation",
    )
    ds = p5.dataset(job["dataset"])
    return compute(job, campaign, ds, ds.facts)


def compute(job, campaign, ds, frame):
    name = job["method"]
    require(name in METHODS and job["dataset"] == ds.name, "Unknown variant or dataset")
    person, family, seed = job["instance_id"], job["classifier"], int(job["seed"])
    info = p5.identity(ds, family, person, name, seed, job["cohort"], PARAMS)
    x = frame.loc[person, ds.g.names].to_dict()
    row = p5.measure(ds, ds.models[family], x, info, PARAMS)
    row.update(
        notebook=int(job["slot"]),
        campaign=campaign,
        policy=p5.VERSION,
        checkpoint_id=job["trial_id"],
        configuration_id=job["configuration_id"],
        protocol_id=job["protocol_id"],
        structural=job["structural"] == "True",
        preparation_rows=0,
        fidelity_status="deferred",
        reference_seed=42,
    )
    extra = derive(pd.DataFrame([row])).iloc[0]
    row.update({k: extra[k] for k in p5.EXTRA})
    rec = json.loads(pack(dict(assignment=job, row=row)))
    rec["sha256"] = key(rec)
    validate(rec, job, campaign)
    return rec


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
