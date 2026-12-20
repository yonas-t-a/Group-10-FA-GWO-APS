"""Bounded Kaggle sessions. Only successful saved notebook versions are durable."""

import csv
import gzip
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

from experiments.phase5 import (
    ORDER,
    POLICY,
    VERSION,
    ROOT,
    execute,
    tasks_for,
    verify_record,
    key,
    pack,
    require,
    read,
)
from experiments.tuning_runner import verify, workers
from experiments.tuning_store import atomic
from src.preprocessing.benchmarks import sha

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
WINDOW = 3 * 3600


def filename(method, slot):
    return f"p5-{ORDER[method]}-{slot}.json.gz"


def restore(path, jobs, campaign):
    snapshot = json.loads(gzip.decompress(path.read_bytes()))
    digest = snapshot.pop("checksum")
    require(
        digest == key(snapshot)
        and snapshot["campaign"] == campaign
        and snapshot["plan"] == key(jobs),
        "Incompatible snapshot",
    )
    lookup = {j["trial_id"]: j for j in jobs}
    done = {}
    for record in snapshot["records"]:
        uid = record["assignment"]["trial_id"]
        require(uid in lookup and uid not in done, "Unexpected or duplicate trial")
        verify_record(record, lookup[uid], campaign)
        done[uid] = record
    return done, snapshot["errors"], snapshot["session"]


def publish(path, jobs, campaign, done, errors, session):
    snapshot = dict(
        campaign=campaign,
        plan=key(jobs),
        records=list(done.values()),
        errors=errors,
        session=session,
    )
    snapshot["checksum"] = key(snapshot)
    atomic(path, gzip.compress(pack(snapshot).encode(), compresslevel=3, mtime=0))
    restored, _, _ = restore(path, jobs, campaign)
    require(list(restored) == list(done), "Checkpoint readback failed")
    return sha(path)


def previous(method, slot, campaign, session, prior_sha):
    jobs = tasks_for(method, slot)
    name = filename(method, slot)
    matches = list(INPUT.rglob(name))
    if session == 1:
        require(not matches and not prior_sha, "Cannot restart an existing assignment")
        return jobs, {}, []
    require(
        len(matches) == 1 and sha(matches[0]) == prior_sha,
        "Mount exact previous saved output",
    )
    done, errors, number = restore(matches[0], jobs, campaign)
    require(
        number == session - 1 and len(done) < len(jobs), "Stale or completed assignment"
    )
    return jobs, done, errors


def progress(done, total, start, initial, errors, job):
    rows = [r["row"] for r in done.values()]
    success = sum(r["success_pct"] == 100 for r in rows)
    structural = sum(r["structural"] for r in rows)
    elapsed = time.time() - start
    count = len(done)
    return dict(
        method=job["method"],
        slot=job["slot"],
        dataset=job["dataset"],
        classifier=job["classifier"],
        instance_id=job["instance_id"],
        seed=job["seed"],
        completed=count,
        remaining=total - count,
        successful=success,
        scientific_failures=count - success - structural,
        structural=structural,
        execution_errors=len(errors),
        queries=sum(r["queries"] for r in rows),
        cache_hits=sum(r["cache_hits"] for r in rows),
        verification_rows=sum(r["verification_rows"] for r in rows),
        elapsed_s=elapsed,
        estimated_remaining_s=(
            elapsed * (total - count) / (count - initial) if count > initial else None
        ),
    )


def run_session(method, slot, campaign, session, prior_sha, start):
    jobs, done, errors = previous(method, slot, campaign, session, prior_sha)
    initial = len(done)
    root = OUTPUT / f"slot-{slot}" / ORDER[method]
    root.mkdir(parents=True, exist_ok=True)
    path = root / filename(method, slot)
    pending = [j for j in jobs if j["trial_id"] not in done]
    require(
        pending
        and all(
            sum(e["trial_id"] == j["trial_id"] for e in errors) < 2 for j in pending
        ),
        "Review repeated errors",
    )
    # Keep the frozen ownership. Process each dataset together to reuse only training geometry.
    count = workers()
    print(
        "Starting",
        method,
        slot,
        session,
        "workers",
        count,
        "remaining",
        len(pending),
        flush=True,
    )
    cursor = 0
    running = {}
    errors_at_start = len(errors)
    last = time.time()
    trial_dir = Path("/tmp") / f"journal-{os.getpid()}"
    trial_dir.mkdir()
    stop = start + WINDOW - 600
    with ProcessPoolExecutor(max_workers=count) as pool:
        while running or cursor < len(pending):
            while (
                len(running) < count
                and cursor < len(pending)
                and time.time() < stop
                and len(errors) == errors_at_start
            ):
                job = pending[cursor]
                cursor += 1
                running[pool.submit(execute, job, campaign)] = job
            if not running:
                break
            ready, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in ready:
                job = running.pop(future)
                uid = job["trial_id"]
                try:
                    result = future.result()
                    verify_record(result, job, campaign)
                    atomic(trial_dir / f"trial-{uid}.json", result)
                    done[uid] = result
                except Exception as exc:
                    errors.append(
                        dict(
                            trial_id=uid,
                            session=session,
                            category=type(exc).__name__,
                            message=str(exc)[:300],
                        )
                    )
                    atomic(root / "errors.json", errors)
                    print("Execution exception", uid, type(exc).__name__, flush=True)
                state = progress(done, len(jobs), start, initial, errors, job)
                state.update(
                    session=session,
                    campaign=campaign,
                    previous_sha256=prior_sha,
                    active=[j["trial_id"] for j in running.values()],
                )
                atomic(root / "progress.json", state)
                if len(done) == initial + 1 or len(done) % 25 == 0 or not running:
                    print(
                        json.dumps(
                            {
                                k: v
                                for k, v in state.items()
                                if k not in ("active", "instance_id")
                            }
                        ),
                        flush=True,
                    )
                if time.time() - last >= 1200:
                    publish(path, jobs, campaign, done, errors, session)
                    last = time.time()
    digest = publish(path, jobs, campaign, done, errors, session)
    receipt = dict(
        campaign=campaign,
        method=method,
        slot=slot,
        session=session,
        sha256=digest,
        previous_sha256=prior_sha,
        completed=len(done),
        remaining=len(jobs) - len(done),
        new=len(done) - initial,
        errors=len(errors) - errors_at_start,
        started=start,
        ended=time.time(),
        workers=count,
    )
    atomic(root / f"receipt-{slot}.json", receipt)
    print("Saved pending Kaggle version completion", receipt, flush=True)


def main(request):
    require(
        OUTPUT.is_dir() and INPUT.is_dir() and request["version"] == VERSION,
        "Kaggle only",
    )
    package = verify()
    campaign = package["id"]
    require(
        request["campaign"] == campaign and read(POLICY)["fidelity"] == "deferred",
        "Settings",
    )
    method, slot = request["method"], request["slot"]
    if request["action"] == "merge":
        from experiments.phase5_results import merge

        require(slot == 1, "Only slot one merges")
        merge(INPUT, OUTPUT, campaign, method)
        return
    require(request["action"] == "run", "Explicit execution required")
    index = list(ORDER).index(method)
    if index:
        prev = list(ORDER)[index - 1]
        file = f"accepted-{ORDER[prev]}.json"
        certificates = list(INPUT.rglob(file))
        require(
            len(certificates) == 1 and sha(certificates[0]) == request["acceptance"],
            "Missing method acceptance",
        )
        info = read(certificates[0])
        require(
            info["campaign"] == campaign
            and info["method"] == prev
            and info["verified"]
            and info["completed"] == (312 if prev == "NICE" else 9360),
            "Previous method incomplete",
        )
        if slot == 1:
            shutil.copyfile(certificates[0], OUTPUT / file)
    run_session(
        method,
        slot,
        campaign,
        request["session"],
        request["previous"],
        request["start"],
    )


if __name__ == "__main__":
    main(read(Path(sys.argv[1])))
