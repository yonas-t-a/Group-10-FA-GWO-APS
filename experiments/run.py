"""Run a single local seed block and reuse verified trial checkpoints."""

import argparse

import pandas as pd

from experiments import moc_duration, phase5
from experiments.phase6 import core
from experiments.report_data import (
    COUNTS,
    RELEASE,
    RESULTS,
    ROOT,
    assignment,
    columns,
    filename,
    methods,
    save_csv,
    seeds,
)
from experiments.tuning_store import atomic
from experiments.verify import verify


def checkpoint(job):
    campaign = RELEASE["reference"]
    path = ROOT / "reproduced" / campaign / (job["trial_id"] + ".json")
    reduced = job["phase"] == "6"
    if path.exists():
        record = phase5.read(path)
        validate = core.validate if reduced else phase5.verify_record
        validate(record, job, campaign)
    else:
        execute = core.execute if reduced else moc_duration.execute_job
        record = execute(job, campaign)
        atomic(path, record)
    return record["row"]


def run_block(stage, name, model, method, seed):
    phase5.require(
        method in methods(stage) and seed in seeds(stage, method),
        "Invalid method or seed",
    )
    rows = []
    for i, uid in enumerate(phase5.dataset(name).facts.index):
        job = assignment(name, model, uid, i, method, seed)
        row = checkpoint(job)
        out = {k: row[k] for k in columns("main")}
        out["trial_id"] = job["trial_id"]
        if stage == "ablation":
            out["restoration_queries"] = row["query_phases"].get("restoration", 0)
        rows.append(out)
    path = filename(stage, name, model, method, seed)
    save_csv(pd.DataFrame(rows), path)
    print(path.relative_to(RESULTS), len(rows), "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["main", "ablation"])
    parser.add_argument("--dataset", choices=COUNTS, required=True)
    parser.add_argument("--classifier", choices=RELEASE["models"], required=True)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.algorithm not in methods(args.stage) or args.seed not in seeds(
        args.stage, args.algorithm
    ):
        parser.error(
            "Use a configured method and seed. Omit --seed for deterministic NICE."
        )
    verify([args.dataset], prepared=True)
    run_block(args.stage, args.dataset, args.classifier, args.algorithm, args.seed)
