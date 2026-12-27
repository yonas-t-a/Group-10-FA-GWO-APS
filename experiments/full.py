"""Plan the local campaign by default. Execution requires an explicit opt-in."""

import argparse
import subprocess
import sys

from experiments.report_data import COUNTS, FULL, NAMES, ROOT, blocks
from experiments.run import run_block
from experiments.verify import verify


def plan():
    totals = {}
    for stage in NAMES:
        total = sum(COUNTS[b[0]] for b in blocks(stage))
        reused = sum(
            COUNTS[b[0]]
            for b in blocks(stage)
            if stage == "ablation" and b[2] == FULL and b[0] != "compas"
        )
        totals[stage] = (total, reused)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument(
        "--sample", action="store_true", help="Use synthetic fixtures only"
    )
    modes.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    for stage, (total, reused) in plan().items():
        print(
            f"{stage}   {total:,} rows"
            + (f" with {reused:,} shared APS prefixes" if reused else ""),
            flush=True,
        )
    if args.sample:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "tests.test_weighted.Weighted.test_all_variants_and_replay",
            ],
            check=True,
        )
    if args.execute:
        verify(COUNTS, prepared=True)
        for stage in NAMES:
            for block in blocks(stage):
                if stage == "ablation" and block[2] == FULL and block[0] != "compas":
                    continue  # Both branches were emitted by NoPrune.
                run_block(stage, *block)
        subprocess.run([str(ROOT / "reproduce.sh"), "report", "--local"], check=True)


if __name__ == "__main__":
    main()
