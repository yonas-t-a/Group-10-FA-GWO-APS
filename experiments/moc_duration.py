"""Versioned Phase 5 worker entry point for the German duration compatibility case."""

import sys
from copy import copy
from pathlib import Path
from unittest.mock import patch

from experiments import phase5_worker as worker
from experiments.phase5 import execute, read, require
from src.baselines import moc
from src.preprocessing.benchmarks import sha

VERSION = "moc-factual-bound-v1"
DIGEST = sha(Path(__file__))
native_search = moc.search


def search(ref, x, seed, predict, options, log):
    duration = ref.g.specs["laufzeit"]
    require(
        ref.name == "german_credit" and x["laufzeit"] == 72
        and tuple(duration["bounds"]) == (4, 60)
        and duration["precision"] == 0 and not duration["immutable"]
        and duration.get("direction", "either") == "either",
        "Unexpected duration schema or factual",
    )
    # Only the private copy passed to R sees this interval. No output repair.
    local = copy(ref)
    local.g = copy(ref.g)
    local.g.specs = ref.g.specs | {"laufzeit": duration | {"bounds": [4, 72]}}
    log["factual_bound_correction"] = dict(
        version=VERSION, sha256=DIGEST, feature="laufzeit", native=[4, 72],
        changed_values=[4, 60], unchanged=72,
    )
    return native_search(local, x, seed, predict, options, log)


def execute_job(job, campaign):
    if (job["method"], job["dataset"], job["instance_id"]) != (
        "MOC", "german_credit", "german-720"
    ):
        return execute(job, campaign)
    # One job per process at a time. Restore the original interface even on failure.
    with patch.object(moc, "search", search):
        return execute(job, campaign)


def main(request):
    require(
        request["method"] == "MOC" and request["action"] == "run"
        and request["session"] >= 4 and request["adapter_sha256"] == DIGEST,
        "Unexpected recovery request",
    )
    worker.atomic(worker.OUTPUT / f"adapter-{request['slot']}.json", dict(
        version=VERSION, sha256=DIGEST, campaign=request["campaign"],
        session=request["session"], previous_sha256=request["previous"],
        instance_id="german-720", native=[4, 72], unchanged=72, changed_values=[4, 60],
    ))
    with patch.object(worker, "execute", execute_job):
        worker.main(request)


if __name__ == "__main__":
    main(read(Path(sys.argv[1])))
