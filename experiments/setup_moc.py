"""Install the exact Linux R 4.5 binaries into the ignored project library."""

import hashlib
import platform
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from src.utils.records import ROOT

REPO = "https://packagemanager.posit.co/cran/__linux__/noble/2026-12-14/src/contrib"
LIB = ROOT / ".upstream/R"


def check():
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            f'.libPaths(c("{LIB}",.libPaths())); library(counterfactuals); library(jsonlite); '
            'stopifnot(packageVersion("counterfactuals")=="1.0.0"); print(sessionInfo())',
        ],
        check=True,
    )


def install():
    r = subprocess.check_output(
        ["Rscript", "--vanilla", "-e", "cat(as.character(getRversion()))"], text=True
    )
    if (
        not r.startswith(("4.5.", "4.6."))
        or platform.system() != "Linux"
        or platform.machine() != "x86_64"
    ):
        raise RuntimeError("Binary lock requires x86-64 Linux and R 4.5.x or 4.6.x")
    LIB.mkdir(parents=True, exist_ok=True)
    lock = (
        "configs/tuning/moc-r46.sha256"
        if r.startswith("4.6.")
        else "configs/moc-linux.sha256"
    )
    pins = (ROOT / lock).read_text().splitlines()
    if len(pins) != 58:
        raise ValueError("Incomplete MOC lock")
    with TemporaryDirectory() as tmp:

        def fetch(line):
            expected, name = line.split()
            path = Path(tmp) / name
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "-A",
                    f"R ({r} x86_64-pc-linux-gnu x86_64 linux-gnu)",
                    f"{REPO}/{name}",
                    "-o",
                    str(path),
                ],
                check=True,
            )
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Binary hash mismatch for {name}")
            return path

        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(fetch, pins))
        for path in paths:
            with tarfile.open(path) as f:
                f.extractall(LIB, filter="data")
    check()


if __name__ == "__main__":
    install()
