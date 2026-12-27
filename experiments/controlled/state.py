"""Portable, non-executable exact search checkpoint. Rebind the model from the freeze."""

from collections import Counter
import gzip, hashlib, json
import numpy as np
from src.algorithms.weighted.evaluator import Candidate
from src.algorithms.weighted.objective import Score
from src.algorithms.weighted.pattern_search import poll
from src.utils.records import pack
from .engine import Trial, require, key, protocol


def encode(t):
    e, l, a, c = t.evaluator, t.ledger, t.aps, t.controller
    require(t.stop and not getattr(t, "branched", False), "Only checkpoint the prefix")
    require(
        len(e.cache) == len(l.cache) == l.rows.total()
        and all(l.cache[k] == v.probability for k, v in e.cache.items()),
        "Cache",
    )
    state = dict(
        job=t.job,
        x=e.x,
        config=key(protocol(t.cfg)),
        stop=t.stop,
        elapsed=t.elapsed,
        rng=[r.bit_generator.state for r in [t.init, t.rng, a.rng]],
        positions=t.positions[: len(t.population)],
        pop=[v.key for v in t.population],
        best=e.best.key if e.best else None,
        cache=[
            [k, v.rank, v.probability, v.shortfall, v.violations, v.score]
            for k, v in e.cache.items()
        ],
        ledger={
            k: getattr(l, k)
            for k in (
                "rows",
                "calls",
                "hits",
                "requested",
                "limits",
                "attempts",
                "attempt_limit",
            )
        },
        evaluation={
            k: getattr(e, k)
            for k in ("proposals", "queries", "counts", "history", "rejected")
        },
        objective_anchor=e.objective.anchor,
        decisions=e.decisions.hexdigest(),
        ranking=e.ranking.hexdigest(),
        control={
            k: getattr(c, k)
            for k in ("credits", "path", "accepted", "updates", "draws")
        },
        poll=dict(
            counts=a.counts,
            evaluated=a.evaluated,
            retired=sorted(a.retired, key=repr),
            mesh=a.mesh,
            reason=a.reason,
            anchor=a.anchor.key if a.anchor else None,
            pending=a.pending,
            origin=getattr(a, "origin", None),
            cursor=getattr(a, "cursor", 0),
        ),
    )
    raw = pack(state).encode()
    return gzip.compress(hashlib.sha256(raw).digest() + raw, compresslevel=2, mtime=0)


def decode(payload, ds, model, x, refs, cfg, job):
    blob = gzip.decompress(payload)
    require(hashlib.sha256(blob[32:]).digest() == blob[:32], "Corrupt prefix")
    d = json.loads(blob[32:])
    require(
        d["job"] == job and d["x"] == x and d["config"] == key(protocol(cfg)),
        "Wrong checkpoint binding",
    )
    t = Trial(ds, model, x, refs, cfg, job)
    e, l, a, c = t.evaluator, t.ledger, t.aps, t.controller
    t.stop, t.elapsed = d["stop"], d["elapsed"]
    for raw, rank, p, gap, n, score in d["cache"]:
        k = tuple(raw)
        e.cache[k] = Candidate(
            dict(zip(l.features, k, strict=True)),
            k,
            tuple(rank),
            p,
            gap,
            n,
            Score(*score),
        )
        l.cache[k] = p
    e.best = e.cache[tuple(d["best"])] if d["best"] is not None else None
    t.population = [e.cache[tuple(k)] for k in d["pop"]]
    if t.population:
        t.positions[: len(t.population)] = d["positions"]
    for target, name in [(l, "ledger"), (c, "control"), (e, "evaluation")]:
        for k, v in d[name].items():
            setattr(
                target, k, Counter(v) if isinstance(getattr(target, k), Counter) else v
            )
    obj = e.objective
    if d["objective_anchor"] is not None:
        obj.anchor = np.array(d["objective_anchor"])
        obj.base = obj.full(obj.anchor)
    for rng, state in zip([t.init, t.rng, a.rng], d["rng"]):
        rng.bit_generator.state = state
    z = d["poll"]
    a.mesh, a.reason = z["mesh"], z["reason"]
    a.retired = {tuple(k) for k in z["retired"]}
    a.counts, a.evaluated = Counter(z["counts"]), Counter(z["evaluated"])
    a.cursor, a.origin = z["cursor"], z["origin"]
    if z["anchor"] is not None:
        a.anchor = e.cache[tuple(z["anchor"])]
        a.rng.bit_generator.state = a.origin
        a.directions = poll(a.domain, a.anchor.values, a.mesh, a.rng)
        for _ in range(a.cursor + 1):
            a.pending = next(a.directions, None)
        require(
            json.loads(pack(a.pending)) == z["pending"]
            and a.rng.bit_generator.state == d["rng"][2],
            "Poll replay mismatch",
        )
    # The outer ledger receives only fresh calls. All successful calls are singletons.
    o = t.oracle
    q = l.rows.total()
    o.ledger.cache = l.cache.copy()
    o.ledger.rows["online"] = o.ledger.requested["online"] = o.ledger.calls[
        "online"
    ] = q
    o.counts["search"] = o.calls = t.online.rows = t.online.calls = q
    require(
        len(l.cache) == q
        and l.limits == cfg.limits(True)
        and l.attempt_limit == cfg.proposal_limit_multiplier * cfg.generation_budget,
        "Ledger",
    )
    t.prefix_hashes = (d["decisions"], d["ranking"])
    t.counters()
    return t
