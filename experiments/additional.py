"""Run the two additional baselines against the frozen model interface."""

import json
import warnings
from time import perf_counter
from unittest.mock import patch

import pandas as pd

from experiments import phase5
from experiments.final_campaign import FINAL, configuration, read
from experiments.task2 import digest, identity
from experiments.tuning_plan import key
from src.baselines import aime_pso, strict
from src.evaluation.audited import derive
from src.evaluation.blackbox import Oracle
from src.evaluation.mad import MadDistance
from src.evaluation.metrics import run_attempt
from experiments.verify import FILES

from src.utils.records import pack

AIME = "AIME-PSO-Adapted"
OPTIONS = read(FINAL / "aime_pso.json")
PROTOCOL = read(FINAL / "evaluation_protocol.json")
MCCE = configuration("MCCE")
CONFIG_IDS = {AIME: key(OPTIONS), "MCCE": MCCE["configuration_id"]}


def aime_trial(ds, model, x, job):
    family, uid, seed = job["classifier"], job["instance_id"], int(job["seed"])
    info = dict(
        version=PROTOCOL["version"],
        cohort=job["cohort"],
        dataset=ds.name,
        classifier=family,
        model_id=job["model_id"],
        instance_id=uid,
        method=AIME,
        source=OPTIONS["source"],
        seed=seed,
        config_id=CONFIG_IDS[AIME],
        budget_id=f"strict-{ds.cfg.budget}",
    )
    log = {}
    start = perf_counter()
    mad = MadDistance(ds.g, ds.train)
    fixed = all(s["immutable"] for s in ds.g.specs.values())
    if not fixed:
        ref = strict.reference(ds)
        log.update(
            reference_size=len(ref.train), reference_id=digest(ref.train.index.tolist())
        )
    prep = perf_counter() - start
    oracle = None

    def generate(callback, state, factual, requested, trial_seed):
        nonlocal oracle
        oracle = Oracle(ds, callback)
        if fixed:
            log["stop"] = "structural_infeasibility"
            return []
        return aime_pso.search(ref, oracle.request, factual, trial_seed, OPTIONS, log)

    with patch("src.evaluation.metrics.fidelity", phase5.defer_fidelity):
        result = run_attempt(
            ds,
            family,
            model,
            uid,
            x,
            AIME,
            generate,
            seed=seed,
            configuration=CONFIG_IDS[AIME],
            single_row=True,
        )
    if result["error"]:
        raise RuntimeError(result["error"])
    m = result["metrics"]
    account = oracle.report(m["queries"])
    out = result["outputs"][0] if result["outputs"] else {}
    return dict(
        trial_id=digest(info),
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
        termination=log["stop"],
        error=result["error"],
        status=log["stop"] if fixed else result["search_status"],
        diagnostics=log,
    )


def execute(job, campaign):
    ds = phase5.dataset(job["dataset"])
    family, uid, method = job["classifier"], job["instance_id"], job["method"]
    phase5.require(
        job["cohort"] == "experimental"
        and uid in ds.facts.index
        and job["protocol_id"] == key(PROTOCOL)
        and job["budget"] == "7500"
        and job["configuration_id"] == CONFIG_IDS[method]
        and job["model_id"] == FILES[f"models/{ds.name}/{family}/model.joblib"],
        "Unbound experimental assignment",
    )
    x = ds.facts.loc[uid, ds.g.names].to_dict()
    model = ds.models[family]
    if method == AIME:
        row = aime_trial(ds, model, x, job)
    else:
        params = MCCE["parameters"]
        info = identity(
            ds, family, uid, method, int(job["seed"]), "experimental", params
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            warnings.filterwarnings("ignore", message="X has feature names")
            row = phase5.measure(ds, model, x, info, params)
    row.update(
        notebook=int(job["slot"]),
        campaign=campaign,
        policy=phase5.VERSION,
        checkpoint_id=job["trial_id"],
        configuration_id=job["configuration_id"],
        protocol_id=job["protocol_id"],
        structural=job["structural"] == "True",
        preparation_rows=0,
        fidelity_status="deferred",
        reference_seed=42,
    )
    derived = derive(pd.DataFrame([row])).iloc[0]
    row.update({k: derived[k] for k in phase5.EXTRA})
    result = json.loads(pack(dict(assignment=job, row=row)))
    result["sha256"] = key(result)
    phase5.verify_record(result, job, campaign)
    return result
