"""Mixed-type, derivative-free access to Wachter et al.'s penalized objective."""

import numpy as np

from src.evaluation.actionability import allowed
from src.utils.query_budget import PhaseLimit


def objective(p, distance, penalty, target):
    return penalty * (p - target) ** 2 + distance


def adjust(penalty, low, high, found, factor):
    if found:
        high = penalty
    else:
        low = penalty
    return ((low + high) / 2 if high is not None else penalty * factor), low, high


def search(ds, x, seed, predict, cfg, log, distance):
    rng = np.random.default_rng(seed)
    categories, numeric = {}, {}
    for n, s in ds.g.specs.items():
        if s["immutable"]:
            continue
        if s.get("levels"):
            categories[n] = [v for v in s["levels"] if allowed(s, x[n], v)]
        else:
            lo, hi = s["bounds"]
            if s.get("direction") == "increase_only":
                lo = x[n]
            if s.get("direction") == "decrease_only":
                hi = x[n]
            if hi > lo:
                numeric[n] = (lo, hi, s["precision"])

    def legal(n, value):
        lo, hi, digits = numeric[n]
        v = round(max(lo, min(hi, value)), digits)
        if lo <= v <= hi and allowed(ds.g.specs[n], x[n], v):
            return v if digits else int(v)
        return x[n]

    best = None
    penalty, low, high = cfg["penalty"], 0.0, None
    log["penalties"] = []

    def evaluate(rows, stage):
        nonlocal best, found
        probs, _ = predict(rows, stage)
        losses = []
        for row, p in zip(rows, probs, strict=True):
            d = distance(x, row)
            if p >= ds.cfg.threshold:
                found = True
                if best is None or d < best[0]:
                    best = (d, row)
            losses.append(objective(p, d, penalty, cfg["target"]))
        return losses

    def descend(z):
        (loss,) = evaluate([z], "initialization")
        for _ in range(cfg["iterations"]):
            # Two-sided differences in MAD units, one-sided at a bound.
            probes = []
            for n, (_, _, digits) in numeric.items():
                h = max(10.0**-digits, cfg["step"] * distance.scales[n])
                probes.extend(z | {n: legal(n, z[n] + sign * h)} for sign in (-1, 1))
            step = z.copy()
            if probes:
                values = evaluate(probes, "gradient")
                for i, n in enumerate(numeric):
                    width = probes[2 * i + 1][n] - probes[2 * i][n]
                    if width:
                        scale = distance.scales[n]
                        grad = (values[2 * i + 1] - values[2 * i]) * scale / width
                        step[n] = legal(n, z[n] - cfg["learning_rate"] * scale * grad)
            moves = [step]
            moves.extend(
                z | {n: v}
                for n, levels in categories.items()
                for v in levels
                if v != z[n]
            )
            losses = evaluate(moves, "refinement")
            i = int(np.argmin(losses))
            if loss - losses[i] <= cfg["tolerance"]:
                break
            z, loss = moves[i], losses[i]
        return z

    try:
        z = x
        for _ in range(cfg["penalty_steps"]):
            log["penalties"].append(penalty)
            found = False
            z = descend(z)
            for _ in range(cfg["restarts"]):
                start = x.copy()
                for n, (lo, hi, _) in numeric.items():
                    start[n] = legal(n, rng.uniform(lo, hi))
                for n, levels in categories.items():
                    start[n] = levels[rng.integers(len(levels))]
                candidate = descend(start)
                new_loss, current_loss = evaluate([candidate, z], "ranking")
                if new_loss < current_loss:
                    z = candidate
            penalty, low, high = adjust(penalty, low, high, found, cfg["factor"])
            if high is not None and high - low <= cfg["tolerance"]:
                break
    except PhaseLimit:
        log["interrupted"] = True
    return [{"values": best[1]}] if best else []
