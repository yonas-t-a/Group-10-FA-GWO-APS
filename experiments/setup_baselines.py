"""Install pinned official sources into the repository's ignored dependency cache."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from src.utils.records import ROOT

PINS = {
    "NICE": (
        "https://github.com/ADMAntwerp/NICE.git",
        "0122ec374f388bce2f3556e0afa185ba603722e3",
    ),
    "mccepy": (
        "https://github.com/NorskRegnesentral/mccepy.git",
        "63e4fa38b3fe2506710104b96d2a2f34c665e70e",
    ),
}
DICE = "8a3aea404f857fa599bfa7da663d94823b674688"


def setup(cache=None):
    dst = ROOT / ".upstream"
    dst.mkdir(exist_ok=True)
    for name, (url, rev) in PINS.items():
        work = dst / name
        if not work.exists():
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--no-local",
                    str(cache / name) if cache else url,
                    str(work),
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(work), "checkout", "--quiet", "--detach", rev],
                check=True,
            )
            if cache:
                subprocess.run(
                    ["git", "-C", str(work), "remote", "set-url", "origin", url],
                    check=True,
                )
        actual = subprocess.check_output(
            ["git", "-C", str(work), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != rev:
            raise RuntimeError(f"Unexpected {name} revision {actual}")
    if not (dst / "dice").is_dir():
        if cache:
            shutil.copytree(
                cache / "dice",
                dst / "dice",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        else:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--target",
                    str(dst / "dice"),
                    "raiutils==0.4.2",
                    f"dice-ml @ git+https://github.com/interpretml/DiCE.git@{DICE}",
                ],
                check=True,
            )
    checkout = dst / "dice"
    from importlib.metadata import distributions

    versions = {
        dist.metadata["Name"].lower().replace("_", "-"): dist.version
        for dist in distributions(path=[str(checkout)])
    }
    genetic = checkout / "dice_ml/explainer_interfaces/dice_genetic.py"
    if (
        hashlib.sha256(genetic.read_bytes()).hexdigest()
        != "7b53f4f3c9f894a94a97f2ede43e00586bb668a472ca464a71c0b8c77f526385"
    ):
        raise RuntimeError("Unexpected DiCE genetic implementation")
    if versions.get("dice-ml") != "0.12" or versions.get("raiutils") != "0.4.2":
        raise RuntimeError("Unexpected DiCE or raiutils version")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cache",
        type=Path,
        help="Existing pinned upstream cache for offline installation.",
    )
    setup(ap.parse_args().cache)
