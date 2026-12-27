"""Verify the published implementation and locally supplied research inputs."""

import csv
import hashlib
from pathlib import Path

from experiments.controlled.engine import POLICY, NO, FULL
from src.algorithms.weighted.config import Settings
from experiments.phase5 import CAP, COUNTS, ROOT, key, read, require
from experiments.phase6.core import PROTOCOL, SEEDS, audit_configuration

RELEASE = read(ROOT / "configs/publication.json")
FREEZE = read(ROOT / "configs/publication/frozen_configuration_manifest.json")
FILES = FREEZE["files"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(path, expected):
    require(path.is_file() and digest(path) == expected, f"Missing or changed: {path}")


def verify(datasets=(), *, prepared=False):
    audit_configuration()
    timing = read(ROOT / "configs/runtime.json")
    stages = RELEASE["controlled"]
    require(
        stages == dict(stage1=6000, stage2=1500, policy=POLICY, shared=[NO, FULL])
        and Settings.load().limits(True)
        == dict(search=stages["stage1"], refine=stages["stage2"])
        and timing["budget"] == CAP
        and timing["protocol_hash"] == key(PROTOCOL)
        and key(read(ROOT / "configs/final/aime_pso.json"))
        == timing["config_ids"]["AIME-PSO-Adapted"],
        "Controlled budget or baseline mismatch",
    )
    require(
        key({k: v for k, v in FREEZE.items() if k != "id"}) == FREEZE["id"]
        and key(PROTOCOL) == RELEASE["protocol_id"],
        "Frozen identity mismatch",
    )
    require(
        RELEASE["counts"] == COUNTS
        and RELEASE["budget"] == CAP
        and RELEASE["methods"]
        == [FULL, "Wachter", "DiCE-G", "NICE", "MOC", "AIME-PSO-Adapted", "MCCE"]
        and RELEASE["models"] == ["lr", "mlp"]
        and RELEASE["deterministic"] == ["NICE"]
        and RELEASE["main_seeds"] == SEEDS
        and RELEASE["ablation_seeds"] == SEEDS[:15]
        and RELEASE["reference"] == FREEZE["id"],
        "Unexpected protocol",
    )
    check(ROOT / "experiments/moc_duration.py", RELEASE["moc_duration_sha256"])
    for name, expected in FILES.items():
        if (
            name.startswith(("src/", "configs/", "experiments/", "data/metadata/"))
            or name == "requirements.txt"
        ):
            check(ROOT / name, expected)
        elif name.endswith("metric_execution_policy.json"):
            check(ROOT / "configs/publication/metric_execution_policy.json", expected)
        elif prepared and name.startswith("inputs/") and name.split("/")[1] in datasets:
            check(ROOT / name, expected)
    missing = []
    with (ROOT / "models/release-manifest.csv").open() as stream:
        models = list(csv.DictReader(stream))
    require(
        len(models) == 8
        and {r["model"] for r in models}
        == {k for k in FILES if k.startswith("models/")},
        "Incomplete model manifest",
    )
    for row in models:
        path = ROOT / row["model"]
        check(path.with_name("configuration.json"), row["configuration_sha256"])
        require(row["sha256"] == FILES[row["model"]], "Model binding")
        if (
            path.exists()
            or row["distribution"] == "included"
            or row["dataset"] in datasets
        ):
            check(path, row["sha256"])
        else:
            missing.append(row["model"])
        split = ROOT / "data/splits" / (row["dataset"] + ".csv")
        if split.exists() or (prepared and row["dataset"] in datasets):
            check(split, row["split_sha256"])
    return missing


if __name__ == "__main__":
    absent = verify()
    from experiments.import_snapshot import check_inputs

    check_inputs()
    print("Published trial checksums verified.")
    print(f"Release checks passed. Verified {8 - len(absent)}/8 frozen models.")
    for path in absent:
        print("Supply locally before execution:", path)
