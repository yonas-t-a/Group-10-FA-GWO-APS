"""Single strict-budget attempt with independent, post-return verification."""

import json
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter

from src.ablation.variants import WEIGHTED_VARIANTS
from src.algorithms.weighted.config import Settings
from src.algorithms.weighted.search import generator
from src.baselines import moc, strict, wachter
from src.evaluation.blackbox import Oracle, records
from src.evaluation.mad import MadDistance
from src.evaluation.metrics import run_attempt
from src.preprocessing.benchmarks import REPORT, ROOT, sha
from src.utils.query_budget import PhaseLimit
from src.utils.records import pack

OUT = REPORT / "task2"
PROTOCOL = json.loads((ROOT / "configs/evaluation_protocol.json").read_text())
OPTIONS = json.loads((ROOT / "configs/baselines.json").read_text())
FULL = "FA-GWO-APS"
METHODS = [FULL, *PROTOCOL["comparators"], *PROTOCOL["optional"]]
SOURCES = {
    **dict.fromkeys(WEIGHTED_VARIANTS, "weighted-v1"),
    "Wachter": "mixed-mad-v1",
    "MOC": "counterfactuals-1.0.0",
    "DiCE-G": "dice-ml-0.12-8a3aea404f85",
    "NICE": "NICEx-0122ec374f38",
    "MCCE": "mccepy-63e4fa38b3fe",
}


def digest(obj):
    return sha256(pack(obj).encode()).hexdigest()


def identity(ds, family, instance, method, seed, cohort="development", parameters=None):
    if method == "NICE":
        seed = None
    if method not in SOURCES or ds.cfg.desired != 1 or ds.cfg.threshold != 0.5:
        raise ValueError("Unexpected method or classification protocol")
    for field in ("threshold", "desired", "knn", "lof", "reference_cap"):
        if getattr(ds.cfg, field) != PROTOCOL[field]:
            raise ValueError(field)
    if ds.cfg.seed != PROTOCOL["reference_seed"]:
        raise ValueError("Reference seed mismatch")
    config = (
        parameters
        or OPTIONS.get(method)
        or asdict(Settings.load(generation_budget=ds.cfg.budget))
    )
    info = dict(
        version=PROTOCOL["version"],
        cohort=cohort,
        dataset=ds.name,
        classifier=family,
        model_id=sha(ROOT / "models" / ds.name / family / "model.joblib"),
        instance_id=instance,
        method=method,
        source=SOURCES[method],
        seed=seed,
        config_id=digest([method, config, PROTOCOL]),
        budget_id=f"strict-{ds.cfg.budget}",
    )
    return dict(trial_id=digest(info), **info)


def trial(ds, model, x, info, *, parameters=None):
    method, seed = info["method"], info["seed"]
    instance = info["instance_id"]
    if info != identity(
        ds, info["classifier"], instance, method, seed, info["cohort"], parameters
    ):
        raise ValueError("Trial configuration drift")
    log = {}
    fixed = all(s["immutable"] for s in ds.g.specs.values())
    weighted = method in WEIGHTED_VARIANTS
    start = perf_counter()
    mad = MadDistance(ds.g, ds.train)
    if not fixed:
        if weighted:
            cfg = (
                Settings(**parameters)
                if parameters
                else Settings.load(generation_budget=ds.cfg.budget)
            )
            if cfg.generation_budget != ds.cfg.budget:
                raise ValueError("Mismatched search cap")
            generate = generator(ds, log, cfg=cfg, variant=method)
        elif method != "Wachter":
            ref = strict.reference(ds)
            log.update(
                reference_size=len(ref.train),
                reference_id=digest(ref.train.index.tolist()),
            )
    prep = perf_counter() - start
    oracle = None

    def invoke(callback, state, factual, requested, trial_seed):
        nonlocal oracle
        oracle = Oracle(ds, callback)
        if fixed:
            log["stop"] = "structural_infeasibility"
            return []
        predict = oracle.request
        opts = parameters or OPTIONS.get(method)
        try:
            if weighted:
                outputs = generate(predict, None, factual, 1, trial_seed)
            elif method == "Wachter":
                outputs = wachter.search(
                    ds, factual, trial_seed, predict, opts, log, mad
                )
            elif method == "DiCE-G":
                outputs = strict.dice(ds, ref, predict, factual, trial_seed, opts, log)
            elif method == "NICE":
                outputs = strict.nice(ref, predict, factual, opts, log)
            elif method == "MOC":
                outputs = moc.search(ref, factual, trial_seed, predict, opts, log)
            elif method == "MCCE":
                outputs = strict.mcce(ref, predict, factual, trial_seed, opts, log)
            else:
                raise ValueError(method)
        except PhaseLimit:
            log["interrupted"] = True
            return []
        if len(outputs) > 1:
            raise ValueError("Expected one primary candidate")
        for output in outputs:
            records(output["values"], ds.g)
        return outputs

    result = run_attempt(
        ds,
        info["classifier"],
        model,
        instance,
        x,
        method,
        invoke,
        seed=seed,
        configuration=info["config_id"],
        single_row=True,
    )
    m = result["metrics"]
    trace = log if weighted and not fixed and "rows" in log else None
    account = oracle.report(m["queries"], trace)
    if (
        result["original_probability"] >= ds.cfg.threshold
        or result["queries_by_phase"]["prepare"]["rows"]
    ):
        raise RuntimeError("Unexpected favorable factual or unmetered preparation")
    out = result["outputs"][0] if result["outputs"] else {}
    stop = log.get("stop", result["termination"])
    if trace:
        stop = trace["search_stop"] + "/" + trace["restoration"]["reason"]
    elif log.get("interrupted"):
        stop = "budget_exhausted" if account["exhausted"] else "batch_refused"
    elif not out and stop == "returned":
        stop = "no_solution"
    row = dict(
        **info,
        **account,
        first_valid=result["first_valid"],
        first_actionable=result["first_actionable"],
        returned_at=m["queries"] if out else None,
        verification_rows=result["queries_by_phase"]["evaluate"]["rows"],
        factual=x,
        original_probability=result["original_probability"],
        counterfactual=out.get("values"),
        probability=out.get("probability"),
        returned=int(bool(out)),
        validity_pct=100 * m["validity"],
        satisfaction_pct=100 * int(out["feasible"]) if out else None,
        success_pct=100 * m["actionable"],
        changed=m["changed"],
        minimal_pct=m["minimal_pct"],
        gower=m["distance"],
        mad=mad(x, result["representative"]) if m["actionable"] else None,
        knn=m["knn"],
        lof=m["lof"],
        causal=out.get("causal"),
        fidelity=m["fidelity"],
        violations=out.get("violations"),
        deletions=result["feature_deletion"],
        preparation_s=prep,
        generation_s=m["runtime"],
        verification_s=result["evaluation_seconds"],
        total_s=perf_counter() - start,
        termination=stop,
        error=result["error"],
        status=(
            "error" if result["error"] else stop if fixed else result["search_status"]
        ),
        diagnostics=log,
    )
    return row
