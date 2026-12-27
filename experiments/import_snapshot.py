"""Read complete seed blocks without mixing archived and local results."""

from experiments.phase5 import ROOT

import pandas as pd

from experiments.controlled.engine import NO
from experiments.phase5 import CAP, COUNTS, FULL, QUALITY, require
from experiments.report_data import RESULTS, blocks, filename, RELEASE, assignment
from experiments.verify import digest


def read(path):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def check_inputs():
    paths = {
        filename(stage, *block)
        for stage in ("main", "ablation")
        for block in blocks(stage)
    }
    paths.update(RESULTS / "runtime" / f"seed-{seed:02}.csv" for seed in (1, 2))
    hashes = {}
    for line in (RESULTS / "SHA256SUMS").read_text().splitlines():
        value, path = line.split("  ", 1)
        hashes[RESULTS / path] = value
    for path in paths:
        require(
            path.is_file() and digest(path) == hashes.get(path),
            f"Missing or modified release input: {path.name}",
        )


def load_blocks(root, stage):
    parts = []
    people = {}
    for name, model, method, seed in blocks(stage):
        path = filename(stage, name, model, method, seed, root)
        part = read(path)
        require(
            part.dataset.eq(name).all()
            and part.classifier.eq(model).all()
            and part.method.eq(method).all()
            and (part.seed.isna() if seed is None else part.seed.eq(seed)).all(),
            f"Wrong block: {path.name}",
        )
        if name not in people:
            people[name] = (
                {f"case-{i:03}" for i in range(1, COUNTS[name] + 1)}
                if root == RESULTS
                else set(read(ROOT / "inputs" / name / "held.csv").instance_id)
            )
        stages = (
            {"pre", "end"}
            if stage == "ablation" and method != FULL and name != "compas"
            else {"end"}
        )
        if stage == "main":
            job = assignment(name, model, "validation", 0, method, seed)
            require(
                all(
                    part[field].eq(job[field]).all()
                    for field in ("model_id", "configuration_id", "protocol_id")
                ),
                f"Model/config mismatch: {path}",
            )
            part["stage"] = "end"
        require(
            set(part.stage) == stages
            and all(
                set(g.instance_id) == people[name] and len(g) == COUNTS[name]
                for _, g in part.groupby("stage")
            ),
            f"Incomplete cohort: {path.name}",
        )
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    fixed = frame.dataset.eq("compas")
    require(
        frame.structural.eq(fixed).all()
        and frame.loc[fixed, "queries"].eq(0).all()
        and frame.budget.eq(CAP).all()
        and frame.queries.between(0, CAP).all()
        and frame.generation_s.ge(0).all(),
        "Budget, timing or structural mismatch",
    )
    success = frame.validity_pct.eq(100) & frame.satisfaction_pct.eq(100)
    require(
        frame.success_pct.eq(success * 100).all()
        and frame[list(QUALITY)].notna().eq(success, axis=0).all().all(),
        "Conditional denominators",
    )
    if stage == "main":
        require(
            frame.trial_id.is_unique
            and frame.status.notna().all()
            and not frame.status.eq("error").any()
            and frame.status.eq("structural_infeasibility").eq(fixed).all()
            and frame.verification_rows.ge(1).all(),
            "Invalid main record",
        )
    else:
        require(
            frame.cohort.eq("experimental").all()
            and frame.loc[fixed, "stop"].eq("structural_infeasibility").all(),
            "Invalid controlled population",
        )
    return frame


def controlled_cost(df):
    pre = df[df.stage == "pre"]
    final = df[df.stage == "end"]
    join = ["dataset", "classifier", "instance_id", "seed", "prefix_hash"]
    branches = final.merge(
        pre[join + ["queries", "method"]],
        on=join,
        how="left",
        suffixes=("", "_pre"),
        validate="m:1",
    )
    limits = RELEASE["controlled"]
    require(
        branches.method.replace({FULL: NO}).eq(branches.method_pre).all()
        and pre.queries.between(0, limits["stage1"]).all()
        and branches.additional_queries.between(0, limits["stage2"]).all()
        and branches.queries.eq(
            branches.queries_pre + branches.additional_queries
        ).all()
        and branches.loc[branches.method == FULL, "additional_queries"]
        .eq(branches.loc[branches.method == FULL, "restoration_queries"])
        .all()
        and df.queries.eq(df.requested - df.hits - df.refused).all(),
        "Controlled branch or ledger mismatch",
    )
    return dict(
        physical_searches=len(pre),
        final_endpoints=len(final),
        generation_rows=int(pre.queries.sum() + final.additional_queries.sum()),
        audit_rows=int(df.audit_rows.sum()),
        restoration_attempts=int(final.restore_attempts.sum()),
        accepted_deletions=int(final.restore_accepted.sum()),
    )
