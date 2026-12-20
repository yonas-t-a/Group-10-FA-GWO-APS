"""Execute only assigned development trials. Run from the verified package root."""

import argparse
import fcntl
import json
import os
import resource
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from pathlib import Path

from experiments.task2 import ROOT, identity, trial
from experiments.tuning_data import TrainingDataset
from experiments.tuning_plan import BUDGET, POLICY, jobs, key
from experiments.tuning_store import Store, atomic
from src.preprocessing.benchmarks import sha
from src.utils.records import pack, write_rows


def verify(root=ROOT):
    project = json.loads((root / "package.json").read_text())
    if project["id"] != key({k: v for k, v in project.items() if k != "id"}):
        raise ValueError("Manifest mismatch")
    for name, h in project["files"].items():
        if sha(root / name) != h:
            raise ValueError(f"Changed input {name}")
    return project


@lru_cache(maxsize=1)
def dataset(name):
    return TrainingDataset(ROOT, name, BUDGET)


def execute(job):
    started = time.process_time()
    ds = dataset(job["dataset"])
    f = job["classifier"]
    x = ds.dev.loc[job["instance_id"], ds.g.names].to_dict()
    params = job["parameters"]
    info = identity(
        ds, f, job["instance_id"], job["method"], job["seed"], parameters=params
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.filterwarnings("ignore", message="X has feature names")
        row = trial(ds, ds.models[f], x, info, parameters=params)
    if row["error"]:
        raise RuntimeError(row["error"])
    return (
        row
        | job
        | dict(
            checkpoint_id=job["trial_id"],
            cpu_s=time.process_time() - started,
            peak_worker_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    )


def workers():
    cpu = len(os.sched_getaffinity(0))
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    if Path("/sys/fs/cgroup/cpu.max").exists():
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpu = min(cpu, int(quota) // int(period))
    limit = Path("/sys/fs/cgroup/memory.max")
    if limit.exists() and limit.read_text().strip() != "max":
        ram = min(
            ram,
            int(limit.read_text()) - int(limit.with_name("memory.current").read_text()),
        )
    return max(1, min(cpu, int(ram // (1600 * 1024**2)), 4))


def run(store, count, seconds):
    start = last_report = last_backup = time.monotonic()
    todo = store.pending()
    existing = len(store.jobs) - len(todo)
    running = {}
    rows = []
    errors = 0
    idx = 0
    with ProcessPoolExecutor(max_workers=count) as pool:
        while running or idx < len(todo):
            while (
                len(running) < count
                and idx < len(todo)
                and time.monotonic() - start < seconds
            ):
                job = todo[idx]
                idx += 1
                store.begin(job["trial_id"])
                running[pool.submit(execute, job)] = job
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                job = running.pop(future)
                uid = job["trial_id"]
                try:
                    row = future.result()
                    store.commit(uid, row)
                    rows.append(
                        {k: row[k] for k in ("success_pct", "generation_s", "queries")}
                    )
                except Exception as exc:
                    errors += 1
                    store.fail(uid, exc)
                    print("execution error", uid[:12], str(exc)[:300], flush=True)
                    if errors >= 3:
                        seconds = 0
                now = time.monotonic()
                n = len(rows)
                if (
                    n and n % POLICY["checkpoint_batch"] == 0
                ) or now - last_backup >= POLICY["checkpoint_seconds"]:
                    store.snapshot()
                    last_backup = now
                if now - last_report > 30 or n == 1 or not running:
                    elapsed = now - start
                    success = sum(r["success_pct"] == 100 for r in rows)
                    progress = {
                        k: job[k]
                        for k in (
                            "stage",
                            "notebook",
                            "method",
                            "configuration",
                            "dataset",
                            "classifier",
                            "seed",
                        )
                    }
                    progress.update(
                        completed=n + existing,
                        remaining=len(todo) - n,
                        workers=count,
                        elapsed_s=elapsed,
                        eta_s=elapsed * (len(todo) - n) / n if n else None,
                        successful=success,
                        failed=n - success,
                        errors=errors,
                        interrupted=store.db.execute(
                            "SELECT count(*) FROM events WHERE action='interrupted'"
                        ).fetchone()[0],
                        queries=sum(r["queries"] for r in rows),
                        mean_generation_s=sum(r["generation_s"] for r in rows)
                        / max(n, 1),
                        durable_at=None,
                    )
                    atomic(store.folder / "progress.json", progress)
                    print(pack(progress), flush=True)
                    last_report = now
    return store.snapshot()


def assignment(project, request):
    stage = request["stage"]
    full = list(jobs(project, stage, request.get("selection")))
    slots = request["slots"]
    if (
        project["id"] != request["project"]
        or len(slots) != len(full)
        or set(slots) - set(range(6))
    ):
        raise ValueError("Invalid partition")
    return [
        job | {"notebook": i} for job, i in zip(full, slots) if i == request["notebook"]
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    project = verify()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checks = {n: dataset(n).errors for n in POLICY["datasets"]}
        atomic(out / "predictions.json", checks)
        if not args.request:
            print(checks)
            return
        request = json.loads(args.request.read_text())
        tasks = assignment(project, request)
        atomic(out / "assignment.json", request)
        store = Store(out, tasks)
        path = run(store, workers(), min(1200, request["seconds"]))
        atomic(
            out / "complete.json",
            dict(
                path=path.name,
                sha256=sha(path),
                assigned=len(tasks),
                project=project["id"],
            ),
        )
        print("Saved", path.name, flush=True)


if __name__ == "__main__":
    main()
