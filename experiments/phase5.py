"""Mandatory campaign. The frozen trial and search code are imported unchanged."""

import csv
import json
from functools import lru_cache
from unittest.mock import patch

import pandas as pd

from experiments.final_campaign import ROOT, FULL, configuration, read, validate
from experiments.task2 import identity, trial
from experiments.tuning_data import TrainingDataset
from experiments.tuning_plan import key
from src.evaluation.audited import derive
from src.utils.records import pack

OUT = ROOT / "results/phase5"
PLAN = OUT / "manifests/phase5_execution_manifest.csv"
POLICY = OUT / "manifests/metric_execution_policy.json"
VERSION = "mandatory-v1"
ORDER = {
    FULL: "fa_gwo_aps",
    "NICE": "nice_native",
    "DiCE-G": "dice_genetic",
    "Wachter": "wachter",
    "MOC": "moc",
}
COUNTS = {"adult": 40, "german_credit": 36, "compas": 40, "give_me_some_credit": 40}
QUALITY = ("changed", "minimal_pct", "gower", "mad", "knn", "lof")
EXTRA = ("acs_all_pct", "changed_pct", "violation_pct", "within_budget_pct")
CAP = 7500


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tasks_for(method, slot):
    require(method in ORDER and slot in range(1, 6), "Outside mandatory plan")
    with PLAN.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["method"] == method and int(r["slot"]) == slot
        ]
    n = (64 if slot == 1 else 62) if method == "NICE" else 1872
    require(len(rows) == n == len({r["trial_id"] for r in rows}), "Wrong allocation")
    return rows


def defer_fidelity(*args):
    return None, None


def measure(ds, model, x, info, params):
    # Each process runs one trial at a time. Only the post-return prototype scorer is disabled.
    with patch("src.evaluation.metrics.fidelity", defer_fidelity):
        row = trial(ds, model, x, info, parameters=params)
    require(not row["error"] and row["fidelity"] is None, str(row["error"])[:200])
    return row


@lru_cache(maxsize=1)
def dataset(name):
    require(name in COUNTS, "Unexpected dataset")
    ds = TrainingDataset(ROOT, name, CAP)
    ds.facts = pd.read_csv(
        ROOT / f"inputs/{name}/held.csv",
        index_col="instance_id",
        float_precision="round_trip",
    )
    require(
        len(ds.facts) == COUNTS[name]
        and ds.facts.index.is_unique
        and not ds.facts.index.intersection(ds.train.index).size
        and not ds.facts.index.intersection(ds.dev.index).size,
        "Invalid test cohort",
    )
    return ds


def execute(job, campaign):
    method = job["method"]
    require(
        method in ORDER and job["phase"] == "5" and job["cohort"] == "experimental",
        "Out of scope",
    )
    ds = dataset(job["dataset"])
    model = job["classifier"]
    uid = job["instance_id"]
    cfg = configuration(method)
    require(
        cfg["configuration_id"] == job["configuration_id"]
        and int(job["budget"]) == cfg["budget"] == CAP,
        "Changed configuration",
    )
    info = identity(
        ds,
        model,
        uid,
        method,
        int(job["seed"]) if job["seed"] else None,
        "experimental",
        cfg["parameters"],
    )
    x = ds.facts.loc[uid, ds.g.names].to_dict()
    row = measure(ds, ds.models[model], x, info, cfg["parameters"])
    row.update(
        notebook=int(job["slot"]),
        campaign=campaign,
        policy=VERSION,
        checkpoint_id=job["trial_id"],
        configuration_id=job["configuration_id"],
        protocol_id=job["protocol_id"],
        structural=job["structural"] == "True",
        preparation_rows=0,
        fidelity_status="deferred",
        reference_seed=42,
    )
    derived = derive(pd.DataFrame([row])).iloc[0]
    row.update({k: derived[k] for k in EXTRA})
    record = json.loads(pack(dict(assignment=job, row=row)))
    record["sha256"] = key(record)
    verify_record(record, job, campaign)
    return record


def verify_record(record, job, campaign):
    validate(record, job)
    r = record["row"]
    require(
        r["campaign"] == campaign
        and r["policy"] == VERSION
        and r["configuration_id"] == job["configuration_id"]
        and r["checkpoint_id"] == job["trial_id"]
        and r["notebook"] == int(job["slot"])
        and r["protocol_id"] == job["protocol_id"],
        "Record binding",
    )
    require(
        r["budget"] == CAP
        and r["remaining"] == CAP - r["queries"]
        and r["preparation_rows"] == 0,
        "Budget mismatch",
    )
    require(
        r["fidelity"] is None and r["fidelity_status"] == "deferred",
        "Unexpected fidelity",
    )
    returned = r["counterfactual"] is not None
    valid = returned and r["probability"] is not None and r["probability"] >= 0.5
    success = valid and r["satisfaction_pct"] == 100
    require(
        r["original_probability"] < 0.5
        and r["returned"] == int(returned)
        and r["validity_pct"] == 100 * valid
        and (
            r["satisfaction_pct"] in (0, 100)
            if returned
            else r["satisfaction_pct"] is None
        )
        and r["success_pct"] == 100 * success,
        "Invalid denominator",
    )
    require(
        all((r[k] is not None) == success for k in (*QUALITY, "changed_pct")),
        "Conditional measurement",
    )
    require(
        1 + returned <= r["verification_rows"] <= 1 + returned + (r["changed"] or 0),
        "Unexpected verification queries",
    )
    require(
        r["structural"] == (job["dataset"] == "compas")
        and (not r["structural"] or (not returned and r["queries"] == 0)),
        "Structural record",
    )
