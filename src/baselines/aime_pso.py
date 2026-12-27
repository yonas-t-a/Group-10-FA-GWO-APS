"""AIME-PSO-Adapted. Nakanishi et al. (2025), Algorithm 1 and Section III-H."""

import numpy as np

from src.evaluation.actionability import project, violations
from src.utils.query_budget import PhaseLimit


def inverse_operator(features, probabilities, ridge):
    """Equation 2 with observations in rows, both raw class probabilities."""
    x = np.asarray(features, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(x),) or not len(x) or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Expected one probability per training row")
    y = np.column_stack((1 - p, p))
    if ridge == 0:
        return (np.linalg.pinv(y) @ x).T
    if ridge < 0:
        raise ValueError("Negative ridge")
    return np.linalg.solve(y.T @ y + ridge * np.eye(2), y.T @ x).T


class Space:
    """Independent search coordinates. Only semantic records reach the model."""

    def __init__(self, geometry, factual):
        self.g, self.x = geometry, factual
        self.groups, self.numbers = {}, {}
        self.size = 0
        for name, spec in geometry.specs.items():
            levels = spec.get("levels")
            if levels:
                self.groups[name] = (slice(self.size, self.size + len(levels)), levels)
                self.size += len(levels)
            else:
                low, high = spec["bounds"]
                self.numbers[name] = (self.size, low, high - low)
                self.size += 1
        self.anchor = self.encode([factual])[0]

    def encode(self, rows):
        matrix = np.zeros((len(rows), self.size))
        for i, row in enumerate(rows):
            for name, (group, levels) in self.groups.items():
                matrix[i, group.start + levels.index(row[name])] = 1
            for name, (j, low, span) in self.numbers.items():
                matrix[i, j] = (row[name] - low) / span if span else 0
        return matrix

    def repair(self, position):
        raw = {
            name: levels[position[group].argmax()]
            for name, (group, levels) in self.groups.items()
        }
        for name, (j, low, span) in self.numbers.items():
            # The protocol permits exact retention even outside training bounds.
            raw[name] = (
                self.x[name]
                if position[j] == self.anchor[j]
                else low + span * min(1.0, max(0.0, float(position[j])))
            )
        row = project(self.g, self.x, raw)
        if violations(self.g, self.x, row):
            raise ValueError("Unresolved actionability violation after projection")
        return row


def objective(positions, anchor, weights, probabilities, threshold, cfg):
    # Eq. 29 writes epsilon + 1/w. Only exact zero needs a finite substitute.
    scale = cfg["epsilon"] + 1 / np.where(weights == 0, cfg["epsilon"], weights)
    distance = np.abs(positions - anchor) @ scale
    hinge = np.maximum(0.0, threshold - probabilities)
    # All four residual penalties vanish on validated, re-encoded records.
    return cfg["distance"] * distance + cfg["hinge"] * hinge


def initialize(anchor, representative, rng, cfg):
    n = cfg["particles"]
    x = np.empty((n, len(anchor)))
    x[0], x[1] = anchor, representative
    x[2:] = anchor + rng.normal(0, cfg["position_sd"], x[2:].shape)
    return x, rng.normal(0, cfg["velocity_sd"], x.shape)


def move(x, v, personal, leader, inertia, rng, cfg):
    r1, r2 = rng.random((2, len(x)))
    velocity = (
        inertia * v
        + cfg["cognitive"] * r1 * (personal - x)
        + cfg["social"] * r2 * (leader - x)
    )
    return x + velocity, velocity


def search(ref, predict, factual, seed, cfg, log):
    """Keep the best evaluated J through restarts and whole-batch refusals."""
    rng = np.random.default_rng(seed)
    space = Space(ref.g, factual)
    anchor = space.anchor
    tau = ref.cfg.threshold
    p0 = float(predict(factual, "anchor")[0][0])
    p = predict(ref.train, "inverse")[0]
    inverse = inverse_operator(
        space.encode(ref.train.to_dict("records")), p, cfg["ridge"]
    )
    representative = inverse @ [1 - p0, p0]
    weights = np.abs(representative)
    log.update(
        inverse_rows=len(p),
        inverse_shape=inverse.shape,
        zero_weights=int((weights == 0).sum()),
        restarts=0,
        iterations=0,
        stop="iteration_limit",
        improvements=[],
    )

    def evaluate(raw, stage):
        rows = [space.repair(position) for position in raw]
        vectors = space.encode(rows)
        probs = predict(rows, stage)[0]
        scores = objective(vectors, anchor, weights, probs, tau, cfg)
        return rows, vectors, probs, scores

    best = np.inf
    winner = None
    stagnant = 0
    restart = True
    try:
        for t, inertia in enumerate(np.linspace(*cfg["inertia"], cfg["iterations"]), 1):
            if restart:
                initial, velocity = initialize(anchor, representative, rng, cfg)
                rows, x, probabilities, costs = evaluate(initial, "initialization")
                personal = x.copy()
                i = int(costs.argmin())
                if costs[i] < best:
                    best, winner, leader = costs[i], rows[i], x[i].copy()
                    log["improvements"].append((t - 1, best, probabilities[i]))
                restart = False
            # All look-aheads use old velocities. Score in one batch, then
            # advance leaders sequentially as in Algorithm 1, lines 8–18.
            rows, proposals, probabilities, scores = evaluate(x + velocity, "search")
            previous = best
            for i, score in enumerate(scores):
                if score < costs[i]:
                    costs[i], personal[i] = score, proposals[i]
                if score < best:
                    best, winner, leader = score, rows[i], proposals[i].copy()
                    log["improvements"].append((t, best, probabilities[i]))
                x[i], velocity[i] = move(
                    x[i], velocity[i], personal[i], leader, inertia, rng, cfg
                )
            stagnant = stagnant + 1 if best == previous else 0
            log["iterations"] = t
            if stagnant >= cfg["stagnation"]:
                log["stop"] = "stagnation"
                break
            tol = cfg["collapse_tolerance"]
            collapsed = (
                np.max(np.abs(velocity)) <= tol or np.max(np.abs(x - anchor)) <= tol
            )
            if (
                collapsed
                and log["restarts"] < cfg["max_restarts"]
                and t < cfg["iterations"]
            ):
                restart = True
                log["restarts"] += 1
                stagnant = 0
    except PhaseLimit:
        log["stop"] = "batch_refused"
    log["best_objective"] = best if winner is not None else None
    return [{"values": winner}] if winner is not None else []
