"""Time generation and the immutable-domain check in one sequential worker."""

import contextlib
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import psutil

from experiments import phase5 as p5, additional as extra, task2, moc_duration
from experiments.phase5 import ROOT, require, key, dataset as load
from experiments.verify import digest as sha
from src.baselines import moc
from src.utils.records import pack
from .statistics import PAIR, METHODS

CONFIGS = {m: p5.configuration(m) for m in METHODS if m != extra.AIME}
CONFIG_IDS = {m: c["configuration_id"] for m, c in CONFIGS.items()} | extra.CONFIG_IDS


def option(path):
    file = Path(path)
    return file.read_text().strip() if file.exists() else None


def now():
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def sample():
    # No system/process polling inside generation.
    cpu = psutil.cpu_times()
    swap = psutil.swap_memory()
    moving = any(
        "kaggle" in (proc.info["name"] or "")
        and "output" in (proc.info["cmdline"] or [])
        for proc in psutil.process_iter(["name", "cmdline"], ad_value="")
    )
    return dict(
        t=time.monotonic(),
        boot=time.clock_gettime(time.CLOCK_BOOTTIME),
        cpu=sum(os.times()[:4]),
        busy=cpu.user + cpu.system + cpu.nice + cpu.irq + cpu.softirq,
        memory=psutil.virtual_memory().available,
        swap=swap.sin + swap.sout,
        ac=option("/sys/class/power_supply/AC/online"),
        moving=moving,
    )


def quiet():
    start = time.monotonic()
    while True:
        idle = 100 - psutil.cpu_percent(interval=1)
        s = sample()
        if idle >= 70 and s["memory"] >= 2**30 and s["ac"] != "0" and not s["moving"]:
            return time.monotonic() - start, s
        print(
            now(),
            "Waiting for idle CPU, memory, AC or transfer",
            idle,
            s["memory"],
            s["ac"],
            flush=True,
        )
        time.sleep(20)


def interruption(a, b):
    dt = b["t"] - a["t"]
    other = (b["busy"] - a["busy"] - b["cpu"] + a["cpu"]) / dt
    reasons = []
    if b["boot"] - a["boot"] - dt > 0.5:
        reasons.append("suspend")
    if b["ac"] == "0":
        reasons.append("AC loss")
    if b.get("moving"):
        reasons.append("collector transfer")
    if dt >= 1 and other > 2.0:
        reasons.append("other workload above two logical CPUs")
    if b["swap"] - a["swap"] > 64 * 2**20:
        reasons.append("swap above 64 MiB")
    return ", ".join(reasons), other


def measure(job):
    name, family, uid, method = [job[k] for k in (*PAIR, "method")]
    ds = load(name)
    seed = None if method == "NICE" else int(job["seed"])
    frame = ds.dev if job["cohort"] == "development" else ds.facts
    require(
        uid in frame.index
        and job["model_id"] == sha(ROOT / f"models/{name}/{family}/model.joblib")
        and job["configuration_id"] == CONFIG_IDS[method]
        and ds.cfg.budget == 7500
        and ds.cfg.threshold == 0.5,
        "Binding",
    )
    x = frame.loc[uid, ds.g.names].to_dict()
    model = ds.models[family]
    gate = []

    def timed_all(values):
        start = time.perf_counter_ns()
        result = all(values)
        gate.append((result, (time.perf_counter_ns() - start) / 1e9))
        return result

    module = extra if method == extra.AIME else task2
    correction = (method, name, uid) == ("MOC", "german_credit", "german-720")
    bound = (
        patch.object(moc, "search", moc_duration.search)
        if correction
        else contextlib.nullcontext()
    )
    with warnings.catch_warnings(), bound, patch.object(
        module, "all", timed_all, create=True
    ):
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        warnings.filterwarnings("ignore", message="X has feature names")
        start = now()
        if method == extra.AIME:
            r = extra.aime_trial(ds, model, x, job)
        else:
            params = CONFIGS[method]["parameters"]
            info = task2.identity(ds, family, uid, method, seed, job["cohort"], params)
            r = p5.measure(ds, model, x, info, params)
        end = now()
    ((fixed, predicate),) = gate
    require(fixed == (name == "compas"), "Structure")
    if correction:
        require(
            "factual_bound_correction" in r["diagnostics"], "MOC correction missing"
        )
    r.update(
        trial_id=job["trial_id"],
        configuration_id=job["configuration_id"],
        structural=fixed,
        immutable_predicate_s=predicate,
        structural_check_s=predicate if fixed else None,
        online_s=r["generation_s"] + predicate,
        started=start,
        ended=end,
        order_index=int(job["order_index"]),
        timing_seed=int(job["timing_seed"]),
        corrected_bound=correction,
    )
    check(r, job)
    return json.loads(pack(r))


def check(r, j):
    require(
        all(
            r[k] == j[k]
            for k in ["trial_id", *PAIR, "model_id", "method", "configuration_id"]
        )
        and r["seed"] == (None if j["method"] == "NICE" else int(j["seed"]))
        and r["timing_seed"] == int(j["timing_seed"])
        and r["order_index"] == int(j["order_index"])
        and r["original_probability"] < 0.5
        and r["fidelity"] is None
        and not r["error"],
        "Outcome binding",
    )
    q = r["queries"]
    require(
        0 <= q <= r["budget"] == 7500
        and r["remaining"] == 7500 - q
        and q
        == r["requested_rows"] - r["cache_hits"] - r["refused_rows"]
        == sum(r["query_phases"].values())
        and r["verification_rows"] >= 1 + r["returned"]
        and r["online_s"] > 0
        and r["generation_s"] >= 0,
        "Timing/ledger",
    )
    if r["method"] == p5.FULL and q:
        phases = r["diagnostics"]["rows"]
        require(
            phases.get("search", 0) <= 6000
            and phases.get("refine", 0) <= 1500
            and sum(phases.values()) == q,
            "Allocation",
        )
    valid = (
        r["counterfactual"] is not None
        and r["probability"] is not None
        and r["probability"] >= 0.5
    )
    success = valid and r["satisfaction_pct"] == 100
    require(
        r["success_pct"] == 100 * success
        and r["validity_pct"] == 100 * valid
        and (r["satisfaction_pct"] is not None) == bool(r["returned"])
        and all((r[f] is not None) == success for f in p5.QUALITY),
        "Metric eligibility",
    )
    if r["dataset"] == "compas":
        require(
            not q and not r["returned"] and r["status"] == "structural_infeasibility",
            "COMPAS",
        )


def warmup(seed):
    rows = []
    for i, method in enumerate(
        [
            "NICE",
            "NICE",
            "Wachter",
            "DiCE-G",
            "MCCE",
            extra.AIME,
            p5.FULL,
            "MOC",
            p5.FULL,
        ]
    ):
        name = "compas" if i == 8 else "adult"
        ds = load(name)
        job = dict(
            dataset=name,
            classifier="lr",
            method=method,
            instance_id=ds.dev.index[0],
            cohort="development",
            model_id=sha(ROOT / f"models/{name}/lr/model.joblib"),
            configuration_id=CONFIG_IDS[method],
            timing_seed=seed,
            seed="" if method == "NICE" else seed,
            order_index=0,
            trial_id=key(["warmup", i]),
        )
        quiet()
        print(now(), "Warmup", name, method, flush=True)
        r = measure(job)
        rows.append(
            {
                k: r[k]
                for k in (
                    "dataset",
                    "instance_id",
                    "method",
                    "seed",
                    "online_s",
                    "queries",
                    "verification_rows",
                    "status",
                    "preparation_s",
                )
            }
            | dict(output_hash=key(r["counterfactual"]))
        )

        if i == 1:
            require(
                rows[0]["output_hash"] == rows[1]["output_hash"]
                and rows[0]["queries"] == rows[1]["queries"],
                "NICE replay",
            )
