"""Re-execute the published trial manifest and promote a verified result tree."""

import argparse
import csv
import fcntl
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from experiments.run import run
from experiments.train_models import REFITS, train_models
from experiments.verify import digest, verify
from src.utils.records import CONFIG, ROOT, slug, write_rows

SOURCE = ROOT / "results"
WORK = ROOT / "reproduced/full"
MAX_SEED = max(CONFIG["planned_seeds"])
IDENTITY = ("dataset", "classifier", "method", "condition", "seed")


def read_csv(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def trial_plan(source, max_seed, sample):
    _, inventory = read_csv(source / "evidence/inventory.csv")
    listed = {entry["file"] for entry in inventory}
    packaged = {
        str(path.relative_to(source))
        for folder in ("main", "ablation", "supplementary")
        for path in (source / folder).rglob("*.csv")
    }
    if listed != packaged:
        raise ValueError(
            f"Trial inventory differs from packaged files. "
            f"Unlisted: {sorted(packaged - listed)}. Missing: {sorted(listed - packaged)}."
        )
    blocks = []
    # Main files must exist before their stability perturbations are generated.
    for entry in sorted(
        inventory, key=lambda r: (r["condition"] == "stability", r["file"])
    ):
        if int(entry["seed"]) > max_seed:
            continue
        if sample:
            if entry["classifier"] != "lr" or entry["seed"] != "1":
                continue
            sample_nice = entry["method"] == "NICE" and entry["dataset"] in (
                "loan_scm",
                "german_credit",
            )
            sample_fa = (entry["dataset"], entry["method"], entry["condition"]) == (
                "loan_scm",
                "FA-GWO-APS",
                "main",
            )
            sample_ablation = (entry["dataset"], entry["method"]) == ("german_credit", "aps")
            if not (sample_nice or sample_fa or sample_ablation):
                continue
        columns, rows = read_csv(source / entry["file"])
        ids = [r["instance_id"] for r in rows]
        blocks.append((entry, columns, ids[:1] if sample else ids))
    if not blocks:
        raise ValueError("No archived trials match this selection")
    return blocks


def fingerprint(source):
    """Keep checkpoints from different code, inputs and snapshots separate."""
    h = hashlib.sha256(sys.version.encode())
    for folder in (
        ROOT / "configs",
        ROOT / "data",
        ROOT / "models",
        ROOT / "src",
        ROOT / "experiments",
        source,
    ):
        for p in sorted(folder.rglob("*")):
            if p.is_relative_to(REFITS):
                continue
            if p.is_file() and "__pycache__" not in p.parts:
                h.update(
                    str(p.relative_to(ROOT)).encode() + b"\0" + bytes.fromhex(digest(p))
                )
    for requirement in (ROOT / "requirements.txt").read_text().splitlines():
        package = requirement.split("==", 1)[0]
        h.update(f"{requirement}={version(package)}\n".encode())
    return h.hexdigest()


def check_block(path, entry, columns, ids):
    if not path.exists():
        return 0
    header, rows = read_csv(path)
    if header != columns or [r["instance_id"] for r in rows] != ids[: len(rows)]:
        raise ValueError(f"Checkpoint layout or trial IDs differ: {path}")
    for row in rows:
        if (
            None in row
            or None in row.values()
            or any(row[k] != entry[k] for k in IDENTITY)
        ):
            raise ValueError(f"Invalid checkpoint row: {path}")
    return len(rows)


def execute_blocks(stage, blocks, models):
    inventory = []
    for entry, columns, ids in blocks:
        path = stage / entry["file"]
        if check_block(path, entry, columns, ids) < len(ids):
            args = argparse.Namespace(
                dataset=entry["dataset"],
                classifier=entry["classifier"],
                algorithm=slug(entry["method"]),
                seed=int(entry["seed"]),
                condition=entry["condition"],
                output_root=stage,
            )
            model = (
                None
                if models is None
                else models[entry["dataset"], entry["classifier"]]
            )
            run(
                args,
                instance_ids=ids,
                columns=columns,
                allow_archived_main=False,
                model=model,
            )
        if check_block(path, entry, columns, ids) != len(ids):
            raise ValueError(f"Incomplete reproduction: {path}")
        inventory.append(dict(entry, rows=len(ids), sha256=digest(path)))
    return inventory


def save_evidence(source, stage, inventory):
    evidence = stage / "evidence"
    evidence.mkdir(exist_ok=True)
    for name in (
        "nested-predictive-metrics.csv",
        "loan-predictive-results.json",
        "development-sensitivity.csv",
    ):
        shutil.copyfile(source / "evidence" / name, evidence / name)
    write_rows(evidence / "inventory.csv", sorted(inventory, key=lambda e: e["file"]))
    total = sum(e["rows"] for e in inventory)
    snapshot = dict(
        cutoff_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        unique_trials=total,
        sources={"reproduction": total},
    )
    (evidence / "snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n")


def reports(source, stage, inventory):
    from experiments.build_figures import build_figures
    from experiments.build_tables import build_tables

    tables = build_tables(stage, stage / "tables")
    build_figures(stage, stage / "figures", tables)
    verify(stage)
    _, original = read_csv(source / "evidence/inventory.csv")
    expected = {p.relative_to(source) for p in source.rglob("*") if p.is_file()}
    expected -= {Path(row["file"]) for row in original}
    expected |= {Path(row["file"]) for row in inventory}
    actual = {p.relative_to(stage) for p in stage.rglob("*") if p.is_file()}
    figures = {p for p in actual if p.parent == Path("figures") and p.suffix == ".png"}
    vectors = {p.with_suffix(".svg") for p in figures}
    if (
        len(figures) != 16
        or not vectors <= actual
        or actual != expected | figures | vectors
    ):
        raise ValueError("Generated result filenames differ from the reference layout")
    for rel in actual:
        if rel.suffix == ".csv":
            with (source / rel).open(newline="") as old, (stage / rel).open(
                newline=""
            ) as new:
                if next(csv.reader(old)) != next(csv.reader(new)):
                    raise ValueError(f"CSV header changed: {rel}")


def finish_publication(journal):
    """The journal survives an interruption between the two directory renames."""
    work = WORK / journal.read_text().strip()
    stage, backup = work / "results", work / "previous-results"
    if not backup.exists():
        SOURCE.rename(backup)
    if not SOURCE.exists():
        try:
            stage.rename(SOURCE)
        except OSError:
            backup.rename(SOURCE)
            raise
    if stage.exists() or not backup.is_dir() or not SOURCE.is_dir():
        raise RuntimeError(f"Unexpected publication state in {work}")
    journal.unlink()
    print(f"Published {SOURCE}. Previous snapshot: {backup}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-seed",
        type=int,
        choices=CONFIG["planned_seeds"],
        default=MAX_SEED,
        help=f"Inclusive upper bound on archived seeds (default {MAX_SEED})",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Show the workload without generating trials",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run a few archived factuals in a separate preview",
    )
    args = parser.parse_args()
    if args.plan:
        blocks = trial_plan(SOURCE, args.max_seed, args.sample)
        print(
            "Classifier stage: archived pipelines (sample)"
            if args.sample
            else "Classifier stage: save six refitted LR/MLP pipelines under models/refit/full/<run>/"
        )
        print(
            f"Maximum seed {args.max_seed}; {len(blocks)} files; {sum(len(ids) for _, _, ids in blocks)} archived trials."
        )
        return

    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = WORK / "publishing"
        if journal.exists():
            if args.sample or args.max_seed < MAX_SEED:
                parser.error(
                    "An interrupted publication is pending. Resume it with ./reproduce.sh full."
                )
            finish_publication(journal)
            return
        verify(SOURCE)
        blocks = trial_plan(SOURCE, args.max_seed, args.sample)
        signature = fingerprint(SOURCE)
        mode = "sample" if args.sample else "run"
        work = WORK / f"{mode}-{args.max_seed}-{signature[:16]}"
        stage = work / "results"
        stage.mkdir(parents=True, exist_ok=True)
        for partial in stage.rglob(".reproduce-*.tmp"):
            partial.unlink()
        if not args.sample:
            for directory in SOURCE.rglob("*"):
                if directory.is_dir():
                    (stage / directory.relative_to(SOURCE)).mkdir(
                        parents=True, exist_ok=True
                    )
        methods = {entry["method"] for entry, _, _ in blocks}
        if "MCCE" in methods or "DiCE-Genetic" in methods:
            from experiments.setup_baselines import setup

            setup()
            if "MCCE" in methods:
                from src.baselines.mcce import official_mcce

                official_mcce()
        if "NICE" in methods:
            from src.baselines.nice import official_nice

            official_nice()
        print(
            f"Reproducing {sum(len(ids) for _, _, ids in blocks)} trials in {stage}",
            flush=True,
        )
        models = (
            None
            if args.sample
            else train_models(
                REFITS / "full" / work.name,
                datasets=CONFIG["datasets"],
                classifiers=CONFIG["classifiers"],
                resume=True,
            )
        )
        inventory = execute_blocks(stage, blocks, models)
        save_evidence(SOURCE, stage, inventory)
        if args.sample:
            print(f"Verified sample trial files in {stage}", flush=True)
            return
        reports(SOURCE, stage, inventory)
        if args.max_seed < MAX_SEED:
            print(f"Verified reduced-seed results in {stage}", flush=True)
            return
        if signature != fingerprint(SOURCE):
            raise RuntimeError("Inputs or source results changed during reproduction")
        tmp = journal.with_suffix(".tmp")
        tmp.write_text(work.name)
        tmp.replace(journal)
        finish_publication(journal)


if __name__ == "__main__":
    main()
