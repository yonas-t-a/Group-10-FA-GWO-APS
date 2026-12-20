"""Task 2 adapters. The archived preparation protocol stays untouched."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluation.actionability import allowed


def reference(ds):
    complete = ds.train.dropna()
    size = min(len(complete), ds.cfg.reference_cap, max(1, ds.cfg.budget // 2))
    train = complete.sample(size, random_state=ds.cfg.seed)
    return SimpleNamespace(
        g=ds.g,
        name=ds.name,
        cfg=ds.cfg,
        train=train,
        train_labels=ds.train_labels.loc[train.index],
    )


def nice(ds, predict, x, options, log):
    from .nice import CONFIG, NiceSparsity

    if options != CONFIG:
        raise ValueError("Use pinned NICE sparsity settings")
    # NICEx copies donor values verbatim. Represent continuous donors at legal precision.
    if ds.name == "loan_scm":
        ds.train = ds.train.copy()
        for n in ds.g.ranges:
            ds.train[n] = ds.train[n].map(
                lambda v: round(v, ds.g.specs[n]["precision"])
            )
    adapter = NiceSparsity(ds)
    state = adapter.prepare(lambda rows: predict(rows, "initialization"))
    if not np.any(state.data.candidates_mask & (state.data.X_train_class == 0)):
        log["stop"] = "no_justified_neighbor"
        return []
    return list(adapter.generate(predict, state, x, 1, None))


def mcce(ds, predict, x, seed, options, log):
    from .mcce import McceAdapter

    ds.cfg = replace(ds.cfg, seed=seed)
    k = min(options["k"], max(1, ds.cfg.budget - len(ds.train)))

    class Conditioned(McceAdapter):
        def decode(self, frame):
            decoded = super().decode(frame)
            # Inverse min-max scaling rounds an unchanged Loan root to 12 digits.
            for n in self.numeric:
                if ds.g.specs[n]["immutable"]:
                    same = frame[n].eq((x[n] - self.minimum[n]) / self.scale[n])
                    decoded.loc[same, n] = x[n]
            return decoded

    adapter = Conditioned(ds, k)
    with patch.object(pd.Series, "iteritems", pd.Series.items, create=True):
        state = adapter.prepare(lambda rows: predict(rows, "initialization"))
    from mcce import cart, metrics

    # Preserve the upstream per-leaf reset, parameterizing its hard-coded zero.
    rng = np.random.RandomState(seed)
    random = SimpleNamespace(seed=lambda _: rng.seed(seed), choice=rng.choice)
    sampling = SimpleNamespace(**(vars(np) | {"random": random}))
    distance = SimpleNamespace(**(vars(np) | {"float": float}))
    with patch.object(cart, "np", sampling), patch.object(metrics, "np", distance):
        outputs = list(
            adapter.generate(lambda rows: predict(rows, "ranking"), state, x, 1, seed)
        )
    log.update(k=k, positive=adapter.positive_count, **adapter.times)
    return outputs


def dice(ds, reference, predict, x, seed, options, log):
    from .dice_genetic import DiceGeneticAdapter  # loads the pinned raiutils path
    from raiutils.exceptions import UserConfigValidationException  # isort: skip

    class Genetic(DiceGeneticAdapter):
        def arguments(self, engine, factual, requested):
            args = super().arguments(engine, factual, requested)
            ranges = args["permitted_range"]
            for n in self.mutable:
                s = ds.g.specs[n]
                if n in self.levels:
                    ranges[n] = [
                        v for v in ranges[n] if allowed(s, x[n], self.levels[n][v])
                    ]
                elif s.get("direction") == "decrease_only":
                    ranges[n][1] = x[n]
                elif s.get("direction") == "increase_only":
                    ranges[n][0] = x[n]
            return args | options

        def decode(self, frame):
            decoded = super().decode(frame)
            # DiCE casts floating columns to float32, including fixed coordinates.
            for n in self.numeric:
                s = ds.g.specs[n]
                v = decoded[n].astype(float)
                decoded[n] = v.round(s["precision"]).mask(
                    v.eq(float(np.float32(x[n])))
                    | v.eq(x[n])
                    | v.eq(round(float(np.float32(x[n])), s["precision"])),
                    x[n],
                )
            return decoded

    adapter = Genetic(ds)
    stage = "initialization"

    def callback(rows):
        return predict(rows, stage)

    engine = adapter.explainer(callback)
    native_tree = engine.build_KD_tree
    positions = ds.train.index.get_indexer(reference.train.index)

    def build(data, *args):
        return native_tree(data.iloc[positions].copy(), *args)

    engine.build_KD_tree = build
    native_search = engine.find_counterfactuals
    last_population = None
    native_loss = engine.compute_loss

    def loss(population, *args):
        nonlocal last_population
        last_population = population
        return native_loss(population, *args)

    engine.compute_loss = loss

    def find(
        query, desired_range, desired_class, features, maxiterations, thresh, verbose
    ):
        nonlocal stage
        stage = "search"
        try:
            return native_search(
                query,
                desired_range,
                desired_class,
                features,
                maxiterations,
                thresh,
                verbose,
            )
        except ValueError as exc:
            # A singleton makes the native top-half parent set empty. Finish
            # on that exact population using the native terminal validity check.
            if (
                str(exc) != "empty range for randrange()"
                or last_population is None
                or len(last_population) != 1
            ):
                raise
            log["stop"] = "singleton_population"
            engine.cfs = last_population.copy()
            return native_search(
                query, desired_range, desired_class, features, 0, thresh, verbose
            )

    engine.find_counterfactuals = find
    try:
        return list(adapter.generate(callback, engine, x, 1, seed))
    except UserConfigValidationException as exc:
        if "No counterfactuals found" not in str(exc):
            raise
        log.setdefault("stop", "no_native_solution")
        return []
