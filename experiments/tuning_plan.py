"""Deterministic two-stage design. Assign identical controls only once."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from experiments.task2 import FULL, OPTIONS, ROOT, SOURCES, Settings

TUNING = ROOT / "configs/tuning"
POLICY = json.loads((TUNING / "protocol.json").read_text())
CHANGES = json.loads((TUNING / "candidates.json").read_text())
GROUPS = tuple(CHANGES)
BUDGET = POLICY["stages"]["1"]["budget"]


def key(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def candidates():
    result = {"reference": ("objective", FULL, {})}
    for group in GROUPS[:-1]:
        for label, delta in CHANGES[group].items():
            result[label] = group, FULL, delta
    for method, changes in CHANGES["baselines"].items():
        result[method] = "baselines", method, {}
        for label, delta in changes.items():
            result[method + "-" + label] = "baselines", method, delta
    return result


def jobs(project, stage=1, selection=None):
    spec = POLICY["stages"][str(stage)]
    if stage not in (1, 2) or spec != {
        "people": 3 if stage == 1 else 5,
        "seeds": list(range(1, 4 if stage == 1 else 6)),
        "budget": 250,
    }:
        raise ValueError("Development only")
    designs = candidates()
    if stage == 2:
        if not selection or len(selection["joint"]) != 2:
            raise ValueError("Rank completed Stage 1 first")
        designs = {n: v for n, v in designs.items() if n in selection["keep"]}
        designs.update(
            {n: ("joint", FULL, params) for n, params in selection["joint"].items()}
        )
    seen = set()
    for name, (group, method, delta) in designs.items():
        worker = 1 if group == "joint" else GROUPS.index(group) + 1
        base = (
            asdict(Settings.load(generation_budget=BUDGET))
            if method == FULL
            else OPTIONS[method]
        )
        parameters = base | delta
        if method == FULL:
            Settings(**parameters)
        config_id = key([method, parameters, POLICY])
        for dataset in POLICY["datasets"]:
            fixed = dataset == "compas"
            if fixed and name != "reference":
                continue
            for family in POLICY["classifiers"]:
                model_id = project["files"][f"models/{dataset}/{family}/model.joblib"]
                for i, person in enumerate(project["ids"][dataset][: spec["people"]]):
                    for seed in [None] if method == "NICE" or fixed else spec["seeds"]:
                        identity = dict(
                            version=POLICY["version"],
                            project=project["id"],
                            cohort="development",
                            dataset=dataset,
                            classifier=family,
                            model_id=model_id,
                            instance_id=person,
                            method=method,
                            seed=seed,
                            config_id=config_id,
                            budget=BUDGET,
                            source=SOURCES[method],
                        )
                        uid = key(identity)
                        if uid in seen:
                            raise ValueError("Overlapping trial")
                        seen.add(uid)
                        prior = (
                            stage == 2
                            and group != "joint"
                            and i < 3
                            and seed in (None, 1, 2, 3)
                        )
                        yield dict(
                            **identity,
                            trial_id=uid,
                            group=group,
                            configuration=name,
                            parameters=parameters,
                            stage=1 if prior else stage,
                            notebook=worker,
                            structural=fixed,
                        )


def allocate(items, completed=(), overrides=None):
    missing = {
        row["trial_id"]: row for row in items if row["trial_id"] not in completed
    }
    shards = {i: [] for i in range(1, 6)}
    for uid, job in missing.items():
        slot = (overrides or {}).get(uid, job["notebook"])
        shards[slot].append(job | {"notebook": slot})
    return shards
