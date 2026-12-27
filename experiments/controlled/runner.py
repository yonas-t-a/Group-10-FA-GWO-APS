"""Run one controlled search per prefix and persist both APS outcomes."""

import json
from dataclasses import asdict

import pandas as pd

from experiments.phase5 import FULL, dataset, identity, key, measure, read, require
from experiments.report_data import ABLATION_COLUMNS, LOCAL, RELEASE, filename, save_csv
from experiments.tuning_store import atomic
from experiments.verify import FILES
from src.algorithms.weighted.config import Settings
from src.utils.records import pack
from .analysis import rows
from .engine import NO, protocol
from .trial import execute


def run_case(ds, model, uid, prefix, seed):
    cfg = Settings.load()
    job = dict(
        dataset=ds.name,
        classifier=model,
        instance_id=uid,
        prefix=prefix,
        model_id=FILES[f"models/{ds.name}/{model}/model.joblib"],
        seed=seed,
        cohort="experimental",
        config=key(protocol(cfg)),
    )
    path = LOCAL / "checkpoints" / "ablation" / key(job)
    done = path.with_suffix(".json")
    if done.is_file():
        saved = read(done)
        result = saved["result"]
        require(
            saved["digest"] == key(result) and result["job"] == job,
            "Controlled checkpoint mismatch",
        )
        return result
    x = ds.facts.loc[uid, ds.g.names].to_dict()
    predictor = ds.models[model]
    if ds.name == "compas":
        require(
            all(s["immutable"] for s in ds.g.specs.values()), "COMPAS domain changed"
        )
        params = asdict(cfg)
        info = identity(ds, model, uid, prefix, seed, "experimental", params)
        row = measure(ds, predictor, x, info, params)
        require(
            row["queries"] == 0 and row["status"] == "structural_infeasibility",
            "COMPAS check",
        )
        result = dict(job=job, structural=row)
    else:
        checkpoint = path.with_suffix(".gz")
        result = execute(
            ds,
            predictor,
            x,
            cfg,
            job,
            lambda: checkpoint.read_bytes() if checkpoint.exists() else None,
            lambda payload: atomic(checkpoint, payload),
        )
    result = json.loads(pack(result))
    atomic(done, dict(result=result, digest=key(result)))
    return result


def run_block(name, model, method, seed):
    ds = dataset(name)
    prefix = NO if method == FULL and name != "compas" else method
    records = []
    for uid in ds.facts.index:
        result = run_case(ds, model, uid, prefix, seed)
        if "structural" in result:
            r = result["structural"]
            records.append(
                dict(
                    dataset=name,
                    classifier=model,
                    instance_id=uid,
                    seed=seed,
                    cohort="experimental",
                    method=method,
                    stage="end",
                    queries=r["queries"],
                    hits=0,
                    requested=0,
                    refused=0,
                    restoration_queries=0,
                    additional_queries=0,
                    success_pct=0,
                    validity_pct=0,
                    stop=r["status"],
                    generation_s=r["generation_s"],
                    audit_rows=r["verification_rows"],
                )
            )
        else:
            records.extend(rows(result))
    frame = pd.DataFrame(records).assign(
        budget=RELEASE["budget"], structural=name == "compas"
    )
    if name == "compas":
        # Structural checks have no search state or conditional quality scores.
        frame = frame.reindex(columns=ABLATION_COLUMNS)
    else:
        frame = frame.loc[:, ABLATION_COLUMNS]
    for arm, group in frame.groupby("method"):
        save_csv(group, filename("ablation", name, model, arm, seed, LOCAL))
    print(name, model, prefix, seed, "verified", flush=True)
