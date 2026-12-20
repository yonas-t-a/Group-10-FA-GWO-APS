"""Accept one complete mandatory method using only verified saved outputs."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.phase5 import (
    ORDER,
    PLAN,
    EXTRA,
    POLICY,
    tasks_for,
    require,
    read,
    pack,
)
from experiments.phase5_worker import filename, restore
from experiments.tuning_store import atomic
from src.evaluation.audited import derive
from src.evaluation.protocol_stats import summaries, CONDITION
from src.preprocessing.benchmarks import sha


def summarize(frame, folder):
    frame = derive(frame)
    metrics = read(POLICY)["metrics"] + list(EXTRA)
    seeds, summary, people = summaries(frame)
    keys = CONDITION + ["seed"]
    extra = frame.groupby(keys, dropna=False)[list(EXTRA)].agg(["count", "mean"])
    seeds = seeds.join(extra)
    seeds = seeds.loc[:, seeds.columns.get_level_values(0).isin(metrics)]
    run_means = seeds.xs("mean", axis=1, level=1)
    summary = summary.join(
        run_means[list(EXTRA)].groupby(level=CONDITION).agg(["count", "mean", "std"])
    )
    summary = summary.loc[:, summary.columns.get_level_values(0).isin(metrics)]
    for table, name in [
        (seeds, "seed_summary"),
        (summary, "dataset_classifier_summary"),
        (people, "factual_variation"),
    ]:
        table.columns = ["_".join(pair) for pair in table.columns]
        table.to_csv(folder / f"{name}.csv")
    counts = frame.groupby(CONDITION).agg(
        attempts=("trial_id", "size"),
        returned=("returned", "sum"),
        structural=("structural", "sum"),
        successes=("success_pct", lambda s: s.eq(100).sum()),
        repetitions=("seed", lambda s: max(1, s.nunique())),
    )
    counts["scientific_failures"] = (
        counts.attempts - counts.structural - counts.successes
    )
    counts.join(
        frame.groupby(CONDITION)[metrics].count().add_suffix("_eligible")
    ).to_csv(folder / "method_summary.csv")
    frame.groupby(CONDITION + ["status", "termination"], dropna=False).size().rename(
        "attempts"
    ).to_csv(folder / "failure_summary.csv")
    frame.groupby(CONDITION)[
        [
            "generation_s",
            "verification_s",
            "preparation_s",
            "total_s",
            "queries",
            "verification_rows",
        ]
    ].agg(["mean", "sum"]).to_csv(folder / "runtime_summary.csv")
    ids = [
        "trial_id",
        "dataset",
        "classifier",
        "method",
        "instance_id",
        "seed",
        "structural",
        "status",
    ]
    frame.loc[
        frame.structural, ids + ["queries", "generation_s", "verification_rows"]
    ].to_csv(folder / "structural_infeasibility.csv", index=False)
    frame[
        ids + ["model_id", "configuration_id", "protocol_id", "budget", *metrics]
    ].to_csv(folder / "statistical_analysis_inputs.csv", index=False)
    frame[
        ids
        + [
            "queries",
            "budget",
            "requested_rows",
            "model_calls",
            "api_calls",
            "cache_hits",
            "refused_rows",
            "initialization_rows",
            "verification_rows",
        ]
    ].to_csv(folder / "query_verification.csv", index=False)
    for name in ["missing_trials", "duplicate_trials"]:
        pd.DataFrame(columns=["trial_id"]).to_csv(folder / (name + ".csv"), index=False)
    for k in (
        "factual",
        "counterfactual",
        "diagnostics",
        "query_phases",
        "violations",
        "deletions",
    ):
        frame[k] = frame[k].map(pack)
    frame.to_csv(folder / "merged_trials.csv", index=False)
    return dict(
        completed=len(frame),
        structural=int(frame.structural.sum()),
        search=int((~frame.structural).sum()),
        queries=int(frame.queries.sum()),
        verification_rows=int(frame.verification_rows.sum()),
        generation_s=float(frame.generation_s.sum()),
        successes=int(frame.success_pct.eq(100).sum()),
        scientific_failures=int(counts.scientific_failures.sum()),
    )


def merge(source, out, campaign, method):
    folder = out / ORDER[method]
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    evidence = []
    for slot in range(1, 6):
        (path,) = source.rglob(filename(method, slot))
        jobs = tasks_for(method, slot)
        done, errors, session = restore(path, jobs, campaign)
        require(len(done) == len(jobs), "Incomplete slot")
        evidence.append(
            dict(
                slot=slot,
                session=session,
                sha256=sha(path),
                recovered_errors=len(errors),
                completed=len(done),
            )
        )
        shutil.copyfile(path, folder / path.name)
        for uid, record in done.items():
            row = record["row"]
            records.append(
                row
                | dict(
                    trial_id=uid,
                    inner_trial_id=row["trial_id"],
                    sha256=record["sha256"],
                )
            )
    frame = pd.DataFrame(records)
    require(
        frame.trial_id.is_unique and len(frame) == (312 if method == "NICE" else 9360),
        "Coverage mismatch",
    )
    recomputed = derive(frame)
    for k in EXTRA:
        np.testing.assert_allclose(
            frame[k].astype(float), recomputed[k].astype(float), equal_nan=True
        )
    pd.DataFrame(evidence).to_csv(folder / "checkpoint_verification.csv", index=False)
    result = summarize(frame, folder)
    acceptance = dict(
        campaign=campaign,
        method=method,
        verified=True,
        missing=0,
        duplicates=0,
        overshoots=0,
        manifest=sha(PLAN),
        files={f.name: sha(f) for f in sorted(folder.glob("*"))},
        **result,
    )
    atomic(out / f"accepted-{ORDER[method]}.json", acceptance)
    print(acceptance, flush=True)
