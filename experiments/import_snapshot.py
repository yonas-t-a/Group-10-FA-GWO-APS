"""Validate both complete publication tables before writing any per-seed results."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from experiments.phase5 import CAP, COUNTS, FULL, QUALITY, require
from experiments.report_data import (
    NAMES,
    RELEASE,
    RESULTS,
    assignment,
    blocks,
    columns,
    filename,
    save_csv,
)


def read(path):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def validate(frame, stage):
    require(
        list(frame) == columns(stage) and frame.trial_id.is_unique,
        "Schema or duplicate ID",
    )
    require(
        frame.budget.eq(CAP).all()
        and frame.queries.between(0, CAP).all()
        and frame.verification_rows.ge(1).all()
        and frame.generation_s.ge(0).all()
        and frame.status.notna().all()
        and not frame.status.eq("error").any(),
        "Execution ledger",
    )
    fixed = frame.dataset.eq("compas")
    require(
        frame.structural.eq(fixed).all()
        and frame.queries[fixed].eq(0).all()
        and frame.status.eq("structural_infeasibility").eq(fixed).all(),
        "Structural checks",
    )
    success = frame.validity_pct.eq(100) & frame.satisfaction_pct.eq(100)
    require(
        frame.success_pct.eq(100 * success).all()
        and frame.satisfaction_pct.notna().eq(frame.returned.eq(1)).all()
        and frame[[*QUALITY, "changed_pct"]].notna().eq(success, axis=0).all().all(),
        "Inconsistent success or quality denominators",
    )
    for name, count in COUNTS.items():
        people = frame.loc[frame.dataset.eq(name), "instance_id"].unique()
        digest = hashlib.sha256("\n".join(sorted(people)).encode()).hexdigest()
        require(
            len(people) == count and digest == RELEASE["cohorts"][name],
            "Unexpected factuals",
        )
    groups = frame.groupby(["dataset", "classifier", "method", "seed"], dropna=False)
    expected = set(blocks(stage))
    verified = {}
    for (name, model, method, seed), part in groups:
        block = name, model, method, None if pd.isna(seed) else int(seed)
        require(
            block in expected and (pd.isna(seed) or seed == int(seed)),
            "Unexpected block",
        )
        expected.remove(block)
        require(
            len(part) == COUNTS[name] and part.instance_id.is_unique, "Incomplete block"
        )
        for row in part.itertuples():
            job = assignment(name, model, row.instance_id, 0, method, block[-1])
            require(
                all(
                    getattr(row, k) == job[k]
                    for k in ("model_id", "protocol_id", "configuration_id", "trial_id")
                ),
                "Identity mismatch",
            )
        verified[block] = part
    require(not expected, f"Missing {len(expected)} blocks")
    return verified


def collect(source=None):
    tables = {}
    grouped = {}
    for stage, name in NAMES.items():
        if source:
            frame = read(source / name)
        else:
            parts = []
            for block in blocks(stage):
                part = read(filename(stage, *block))
                require(list(part) == columns(stage), "Unexpected column order")
                dataset, model, method, seed = block
                require(
                    part.dataset.eq(dataset).all()
                    and part.classifier.eq(model).all()
                    and part.method.eq(method).all()
                    and (
                        part.seed.isna() if seed is None else part.seed.eq(seed)
                    ).all(),
                    f"Wrong file contents for {block}",
                )
                parts.append(part)
            frame = pd.concat(parts, ignore_index=True)
        grouped[stage] = validate(frame, stage)
        tables[stage] = frame
    main, ablation = tables["main"], tables["ablation"]
    controls = main[main.method.eq(FULL) & main.seed.isin(RELEASE["ablation_seeds"])]
    repeated = ablation[ablation.method.eq(FULL)][columns("main")]
    pd.testing.assert_frame_equal(
        controls.set_index("trial_id").sort_index(),
        repeated.set_index("trial_id").sort_index(),
        check_dtype=False,
        check_exact=True,
    )
    for stage, frame in tables.items():
        if source:
            for block, part in grouped[stage].items():
                save_csv(part, filename(stage, *block))
        save_csv(frame, RESULTS / "statistics" / NAMES[stage])
        print(stage, len(frame), "records verified in", len(grouped[stage]), "blocks")
    print(len(controls), "identical controls reused")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics_directory", type=Path, nargs="?")
    collect(parser.parse_args().statistics_directory)
