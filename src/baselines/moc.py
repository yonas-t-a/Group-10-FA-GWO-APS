"""Lossless row accounting for the official R MOCClassif search."""

import json
import os
from pathlib import Path
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory, TemporaryFile

import pandas as pd

from src.utils.query_budget import PhaseLimit
from src.utils.records import ROOT, pack

OBJECTIVES = ("dist_target", "dist_x_interest", "no_changed", "dist_train")


def run_worker(folder, predict):
    env = dict(os.environ, R_LIBS_USER=str(ROOT / ".upstream/R"))
    script = Path(__file__).with_suffix(".R")
    result = None
    with TemporaryFile(mode="w+") as err, Popen(
        ["Rscript", "--vanilla", str(script)],
        cwd=folder,
        text=True,
        env=env,
        stdin=PIPE,
        stdout=PIPE,
        stderr=err,
    ) as worker:
        try:
            for line in worker.stdout:
                if line.startswith("@predict "):
                    request = json.loads(line[9:])
                    try:
                        answer = pack(predict(request["rows"], request["stage"]))
                    except PhaseLimit:
                        answer = "STOP"
                    print(answer, file=worker.stdin, flush=True)
                elif line.startswith("@done "):
                    result = json.loads(line[6:])
        except BaseException:
            worker.kill()
            raise
        err.seek(0)
        messages = err.read().strip()
        if worker.wait() or result is None:
            raise RuntimeError("MOC worker failed " + messages[-1500:])
        result["messages"] = messages
        return result


def search(ds, x, seed, predict, options, log):
    specs = ds.g.specs
    # paradox rejects hyphenated GiveMeSomeCredit column names.
    aliases = {n: n.replace("-", "_") for n in specs}
    if len(set(aliases.values())) != len(specs):
        raise ValueError("Ambiguous R feature names")

    def renamed(mapping):
        return {aliases[n]: v for n, v in mapping.items()}

    levels = {
        n: {str(v): v for v in s["levels"]} for n, s in specs.items() if s.get("levels")
    }
    fixed = [n for n, s in specs.items() if s["immutable"]]
    lower, upper = {}, {}
    for n, s in specs.items():
        if n in levels or n in fixed:
            continue
        lo, hi = s["bounds"]
        lower[n] = x[n] if s.get("direction") == "increase_only" else lo
        upper[n] = x[n] if s.get("direction") == "decrease_only" else hi
        if lower[n] == upper[n]:
            fixed.append(n)

    def decode(row):
        z = {}
        for n, s in specs.items():
            v = row[aliases[n]]
            if n in levels:
                v = levels[n][str(v)]
            elif abs(v - x[n]) <= 1e-14 * max(1, abs(x[n])):
                v = x[n]
            else:
                v = round(v, s["precision"])
            z[n] = v
        return z

    def callback(rows, stage):
        return predict([decode(r) for r in rows], stage)[0]

    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        info = dict(
            seed=seed,
            specs=renamed(specs),
            fixed=[aliases[n] for n in fixed],
            lower=renamed(lower),
            upper=renamed(upper),
            threshold=ds.cfg.threshold,
            options=options,
            labels=ds.train_labels.to_list(),
        )
        (folder / "input.json").write_text(pack(info))
        data = pd.concat([pd.DataFrame([x]), ds.train], ignore_index=True)[ds.g.names]
        for n, codes in levels.items():
            data[n] = data[n].map({v: k for k, v in codes.items()})
        data.rename(columns=aliases).to_csv(folder / "data.csv", index=False)
        result = run_worker(folder, callback)
    front = result.pop("front")
    log.update(result, archive=front, aliases=aliases)
    eligible = [r for r in front if r["dist_target"] == 0]
    if not eligible:
        return []
    winner = min(
        eligible, key=lambda r: (tuple(r[n] for n in OBJECTIVES), pack(decode(r)))
    )
    return [{"values": decode(winner)}]
