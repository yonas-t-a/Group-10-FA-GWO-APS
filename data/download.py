"""Fetch the two external benchmarks after reviewing data/COPYRIGHT.md."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent
RAW = DATA / "raw"
SOURCES = json.loads((DATA / "metadata/phase3.json").read_text())
DATASETS = ("compas", "give_me_some_credit")


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(
            f"{path.name} does not match the frozen source. SHA-256 {actual}"
        )


def fetch(dataset, check_only):
    source = SOURCES[dataset]
    filename, expected = next(iter(source["raw"].items()))
    target = RAW / filename
    if not target.exists():
        if check_only:
            raise SystemExit(f"Missing {target}. See data/COPYRIGHT.md.")
        with TemporaryDirectory(dir=RAW, prefix=".download-") as tmp:
            path = Path(tmp) / filename
            if dataset == "compas":
                with urlopen(source["url"], timeout=90) as response, path.open(
                    "wb"
                ) as out:
                    shutil.copyfileobj(response, out)
            else:
                if not shutil.which("kaggle"):
                    raise SystemExit(
                        "Install the Kaggle CLI or supply the ZIP as described in data/COPYRIGHT.md."
                    )
                subprocess.run(
                    [
                        "kaggle",
                        "competitions",
                        "download",
                        "GiveMeSomeCredit",
                        "-p",
                        tmp,
                    ],
                    check=True,
                )
            verify(path, expected)
            target.hardlink_to(path)
    else:
        verify(target, expected)
    print(f"Verified data/raw/{filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument(
        "--check", action="store_true", help="Verify local files without network access"
    )
    args = parser.parse_args()
    for name in [args.dataset] if args.dataset else DATASETS:
        fetch(name, args.check)
