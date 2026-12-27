"""Replay a recorded timing schedule in isolation, without overwriting publication data."""

import argparse
import fcntl
import pandas as pd
from experiments.import_snapshot import check_inputs
from experiments.phase5 import COUNTS, require
from experiments.report_data import LOCAL, RESULTS, save_csv
from experiments.verify import verify
from .statistics import analyze, verify as timing_records


def schedule(seed):
    frame = timing_records(RESULTS, seed)
    cases = {}
    for name in COUNTS:
        ids = pd.read_csv(
            RESULTS.parent / "data" / "factual_instances" / f"{name}_factual.csv"
        ).instance_id
        cases[name] = {f"case-{i:03}": uid for i, uid in enumerate(sorted(ids), 1)}
    for entry in frame.to_dict("records"):
        job = {
            k: entry[k]
            for k in (
                "trial_id",
                "dataset",
                "classifier",
                "method",
                "model_id",
                "configuration_id",
                "order_index",
                "timing_seed",
            )
        }
        yield job | dict(
            instance_id=cases[entry["dataset"]][entry["instance_id"]],
            cohort="experimental",
            seed="" if entry["method"] == "NICE" else seed,
        )


def run(seed):
    from .measurement import warmup, quiet, measure, sample, interruption

    jobs = list(schedule(seed))
    verify(COUNTS, prepared=True)
    path = LOCAL / "runtime" / f"seed-{seed:02}.csv"
    partial = path.with_suffix(".partial")
    require(not path.exists(), "Timing run already finished")
    done = (
        pd.read_csv(partial, float_precision="round_trip").to_dict("records")
        if partial.exists()
        else []
    )
    require(
        [r["trial_id"] for r in done] == [j["trial_id"] for j in jobs[: len(done)]],
        "Timing checkpoint changed",
    )
    columns = pd.read_csv(RESULTS / "runtime" / path.name, nrows=0).columns
    warmup(seed)
    for job in jobs[len(done) :]:
        _, before = quiet()
        record = measure(job)
        reason, _ = interruption(before, sample())
        require(not reason, f"Timing interrupted ({reason}). Rerun to resume.")
        done.append({k: record[k] for k in columns})
        save_csv(pd.DataFrame(done), partial)
        print(len(done), "/", len(jobs), flush=True)
    partial.replace(path)
    analyze(LOCAL, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute", action="store_true", help="Collect new local measurements"
    )
    parser.add_argument("--seed", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    check_inputs()
    if args.execute:
        LOCAL.mkdir(exist_ok=True, parents=True)
        with (LOCAL / "runtime.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.seed)
    else:
        analyze(RESULTS, args.seed)
        print(f"Rebuilt runtime statistics for seed {args.seed}.")
