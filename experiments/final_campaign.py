"""Validate a signed-off local protocol. Dry runs only read the planned IDs."""

import argparse
import csv
import fcntl
import gzip
import json
from importlib.metadata import version
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from experiments.task2 import FULL, ROOT, SOURCES, identity, trial
from experiments.tuning_plan import key
from experiments.tuning_store import atomic
from src.ablation.variants import WEIGHTED_VARIANTS
from src.preprocessing.benchmarks import sha
from src.utils.records import pack

FINAL = ROOT / "configs/final"
RESULTS = ROOT / "results/phase4/task3"
LOCK = RESULTS / "final_configuration_manifest.json"
FILES = {
    FULL: "fa_gwo_aps",
    "Wachter": "wachter",
    "DiCE-G": "dice_genetic",
    "NICE": "nice",
    "MOC": "moc",
    "MCCE": "mcce",
}


def read(path):
    return json.loads(path.read_text())


def plan(phase):
    if phase not in (5, 6):
        raise ValueError("Unknown campaign")
    return RESULTS / f"phase{phase}_execution_plan.csv"


def check(lock, paths=ROOT):
    if key(lock["files"]) != lock["id"]:
        raise ValueError("Configuration manifest checksum mismatch")
    for name, expected in lock["files"].items():
        if sha(paths / name) != expected:
            raise ValueError(f"Changed frozen artifact {name}")


def configuration(method):
    owner = FULL if method in WEIGHTED_VARIANTS else method
    config = read(FINAL / (FILES[owner] + ".json"))
    if config["method"] != owner or config["source"] != SOURCES[method]:
        raise ValueError("Wrong implementation")
    return config


def authorize(approval, lock, phase):
    if (
        not approval
        or approval.get("freeze_id") != lock["id"]
        or approval.get("phase") != phase
        or not all(
            approval.get(k) is True
            for k in ("execute", "compas", "mixed_coverage", "nice_constraints")
        )
    ):
        raise PermissionError(
            "Explicit campaign approval and scientific decisions required"
        )


@lru_cache(maxsize=1)
def resources(dataset, family, budget):
    from src.preprocessing.phase3 import load_cohort

    ds, model, frame = load_cohort(dataset, family, "experimental")
    ds.cfg = replace(ds.cfg, budget=budget, checkpoints=(budget,))
    return ds, model, frame


def evaluate(task):
    family = task["classifier"]
    method = task["method"]
    config = configuration(method)
    ds, model, frame = resources(task["dataset"], family, int(task["budget"]))
    if config["budget"] != ds.cfg.budget:
        raise ValueError("Mismatched budget")
    person = task["instance_id"]
    x = frame.loc[person].to_dict()
    seed = int(task["seed"]) if task["seed"] else None
    info = identity(
        ds, family, person, method, seed, "experimental", config["parameters"]
    )
    row = trial(ds, model, x, info, parameters=config["parameters"])
    if (
        row["error"]
        or row["queries"] > ds.cfg.budget
        or row["model_id"] != task["model_id"]
    ):
        raise ValueError(f"Failed trial {task['trial_id']}: {row['error']}")
    return row


def validate(record, task):
    content = {k: record[k] for k in ("assignment", "row")}
    if key(content) != record["sha256"] or content["assignment"] != task:
        raise ValueError("Unverified completion")
    row = content["row"]
    for field in (
        "model_id",
        "dataset",
        "classifier",
        "instance_id",
        "method",
        "cohort",
    ):
        if row[field] != task[field]:
            raise ValueError("Trial identity mismatch")
    q = row["queries"]
    if (
        str(row["seed"] or "") != task["seed"]
        or row["error"]
        or row["budget"] != int(task["budget"])
        or not 0 <= q <= row["budget"]
        or q != sum(row["query_phases"].values())
        or row["requested_rows"] != q + row["cache_hits"] + row["refused_rows"]
        or row["verification_rows"] < 1
        or (task["structural"] == "True")
        != (row["status"] == "structural_infeasibility")
    ):
        raise ValueError("Invalid completion ledger")


def checkpoint(folder, rows):
    payload = gzip.compress(pack(rows).encode(), compresslevel=3, mtime=0)
    destination = folder / ("block-" + key([r["sha256"] for r in rows]) + ".json.gz")
    atomic(destination, payload)
    if json.loads(gzip.decompress(destination.read_bytes())) != rows:
        raise ValueError("Checkpoint readback failed")


def remaining(tasks, folders):
    jobs = {r["trial_id"]: r for r in tasks}
    if len(jobs) != len(tasks):
        raise ValueError("Overlapping assignments")
    seen = {}
    for folder in folders:
        for file in folder.glob("block-*.json.gz"):
            rows = json.loads(gzip.decompress(file.read_bytes()))
            if file.name != "block-" + key([r["sha256"] for r in rows]) + ".json.gz":
                raise ValueError("Checkpoint block mismatch")
            for record in rows:
                uid = record["assignment"]["trial_id"]
                if uid not in jobs:
                    raise ValueError("Unexpected completion")
                validate(record, jobs[uid])
                if seen.setdefault(uid, record["sha256"]) != record["sha256"]:
                    raise ValueError("Conflicting completion")
    # A local interruption may leave individual trial files ahead of the last block.
    for file in (p for folder in folders for p in folder.glob("trial-*.json")):
        uid = file.stem[6:]
        record = read(file)
        validate(record, jobs[uid])
        if seen.setdefault(uid, record["sha256"]) != record["sha256"]:
            raise ValueError("Conflicting local completion")
    return [t for uid, t in jobs.items() if uid not in seen]


def dispatch(tasks, out, workers, seconds):
    # Retry an interrupted chunk by mounting its previously verified record directory.
    todo = iter(tasks[:200])
    block = []
    start = time.monotonic()
    active = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(active) < workers and time.monotonic() - start < seconds:
                task = next(todo, None)
                if task is None:
                    break
                path = out / ("trial-" + task["trial_id"] + ".json")
                active[pool.submit(evaluate, task)] = task, path
            if not active:
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                task, path = active.pop(future)
                record = json.loads(pack(dict(assignment=task, row=future.result())))
                record["sha256"] = key(record)
                atomic(path, record)
                validate(read(path), task)
                block.append(record)
                if len(block) == 50:
                    checkpoint(out, block)
                    block = []
    if block:
        checkpoint(out, block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=[5, 6], required=True)
    parser.add_argument("--slot", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--nice-timing", action="store_true")
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/final")
    args = parser.parse_args()
    lock = read(LOCK)
    check(lock)
    with plan(args.phase).open() as f:
        tasks = [
            r
            for r in csv.DictReader(f)
            if int(r["slot"]) == args.slot and not r["reuse"]
        ]
    if args.nice_timing:
        if args.phase != 5:
            raise ValueError("NICE timing belongs to Phase 5 only")
        tasks = [
            r | dict(trial_id=key([r["trial_id"], "timing", i]), timing=str(i))
            for r in tasks
            if r["method"] == "NICE"
            for i in range(2, 31)
        ]
    print("Assigned", len(tasks), "slot", args.slot, "execute", args.execute)
    if not args.execute:
        return
    approval = read(args.approval) if args.approval else {}
    authorize(approval, lock, args.phase)
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        name, pin = line.split("==")
        if (
            name in {"numpy", "pandas", "scipy", "joblib", "scikit-learn"}
            and version(name) != pin
        ):
            raise RuntimeError("Incompatible " + name)
    from experiments.tuning_runner import workers

    stream = "timing" if args.nice_timing else "solutions"
    relative = Path(lock["id"]) / f"phase{args.phase}" / str(args.slot) / stream
    out = args.output / relative
    out.mkdir(exist_ok=True, parents=True)
    with (out / "slot.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folders = [out]
        if args.restore:
            folders.extend(args.restore.glob("**/" + str(relative)))
        pending = remaining(tasks, folders)
        if args.restore and approval.get("previous", {}).get(str(args.slot)) != len(
            tasks
        ) - len(pending):
            raise ValueError("Restore all verified prior blocks before advancing")
        dispatch(pending, out, workers(), 1200)


if __name__ == "__main__":
    main()
