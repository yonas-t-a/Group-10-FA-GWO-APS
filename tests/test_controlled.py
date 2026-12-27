"""Synthetic mathematical tests plus offline deployment checks. No held-out queries."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from tests.test_weighted import fixture
from src.algorithms.weighted.config import Settings
from src.algorithms.weighted.objective import References
from src.algorithms.weighted.controller import move
from src.algorithms.weighted.search import Search
from experiments.controlled.engine import Trial, NO, FA, PEN
from experiments.controlled.state import encode, decode


class Model:
    classes_ = np.arange(2)

    def predict_proba(self, x):
        p = 0.1 + 0.6 * x.a.to_numpy() + 0.2 * x.b.to_numpy()
        return np.column_stack((1 - p, p))


class Controlled(unittest.TestCase):
    def setUp(self):
        self.ds, self.x = fixture()
        self.ds.cfg = replace(self.ds.cfg, budget=100)
        self.refs = References.observed(self.ds)
        self.cfg = Settings.load(generation_budget=100)
        self.job = dict(prefix=NO, seed=1)
        self.model = Model()
        self.t = self.fresh()

    def fresh(self, name=NO):
        return Trial(
            self.ds,
            self.model,
            self.x,
            self.refs,
            self.cfg,
            self.job | dict(prefix=name),
        )

    def recover(self, data):
        return decode(data, self.ds, self.model, self.x, self.refs, self.cfg, self.job)

    def candidate(self, **kw):
        return self.t.evaluator.evaluate(self.x | kw, "initialization")

    def prune(self):
        self.t.stop = "search_budget"
        return self.t.second(True)

    def test_no_favorable(self):
        self.candidate()
        self.assertEqual(self.prune()["reason"], "no_incumbent")
        self.assertIsNone(self.t.evaluator.best)

    def test_minimal(self):
        self.candidate(a=1.0)
        result = self.prune()
        self.assertTrue(result["certified"])
        self.assertEqual(result["accepted"], 0)

    def test_removable(self):
        self.candidate(a=1.0, b=1.0)
        self.assertEqual(self.prune()["accepted"], 1)
        self.assertEqual(self.t.evaluator.best.values, self.x | dict(a=1.0))
        self.assertEqual(self.t.counters()["restore_attempts"], 3)

    def test_cached(self):
        self.candidate()
        self.candidate(a=1.0)
        self.prune()
        self.assertEqual(self.t.counters()["restore_cached"], 1)
        self.assertEqual(self.t.counters()["restoration_queries"], 0)

    def test_exhausted_restore(self):
        self.candidate(a=1.0, b=1.0)
        self.t.ledger.limits["refine"] = 1
        r = self.prune()
        self.assertFalse(r["complete"])
        self.assertIsNone(r["certified"])
        self.assertEqual(self.t.counters()["refused"], 1)

    def test_early_initialization(self):
        self.ds.cfg = replace(self.ds.cfg, budget=8)
        self.cfg = replace(self.cfg, generation_budget=8)
        t = self.fresh()
        t.first()
        self.assertEqual(t.stop, "initialization_budget")
        q = t.online.rows
        t.second(False)
        self.assertEqual(t.online.rows, q)

    def test_proposal_cap(self):
        self.t.ledger.attempt_limit = 2
        self.t.first()
        self.assertEqual(self.t.stop, "decoded-proposal cap")
        self.assertLess(self.t.online.rows, 80)
        self.t.second(False)
        self.assertEqual(self.t.ledger.attempts, 2)

    def test_poll_cursor_random_direction(self):
        c = self.candidate(a=0.7, b=0.4)
        a = self.t.aps
        a.begin(c)
        while a.pending.kind != "refinement":
            a.finish(None)
        self.t.stop = "test"
        t = self.recover(encode(self.t))
        self.assertEqual(t.aps.pending, a.pending)
        self.assertEqual(next(t.aps.directions), next(a.directions))

    def test_frozen_prefix_and_two_branches(self):
        t = self.t
        t.first()
        reference = Search(
            self.ds,
            self.x,
            self.fresh().oracle.request,
            self.refs,
            self.cfg,
            t.components._replace(restoration=True),
            1,
            False,
        )
        reference.initialize(self.refs.training, float("inf"))
        while not reference.exhausted():
            reference.step()
        for e in ("ranking", "decisions"):
            self.assertEqual(
                getattr(reference.evaluator, e).hexdigest(),
                getattr(t.evaluator, e).hexdigest(),
            )
        self.assertEqual(reference.population, t.population)
        a = self.recover(encode(t))
        b = self.recover(encode(t))
        self.assertEqual(a.ledger.cache, b.ledger.cache)
        self.assertEqual(a.controller.credits, b.controller.credits)
        self.assertEqual(a.aps.pending, b.aps.pending)
        self.assertEqual(a.aps.retired, b.aps.retired)
        a.second(True)
        b.second(False)
        self.assertFalse(b.evaluator.proposals["restoration"])
        self.assertLessEqual(a.online.rows, 100)
        self.assertEqual(b.online.rows, 100)
        self.assertEqual(t.online.rows, 80)

    def test_schedule_and_determinism(self):
        for method in (PEN, FA, NO):
            t = self.fresh(method)
            coef = []

            def observe(x, leaders, a, rng):
                q = t.online.rows
                self.assertAlmostEqual(
                    a, 2 * (1 - (q if q < 80 else q - 80) / (80 if q < 80 else 20))
                )
                self.assertTrue(0 <= a <= 2)
                coef.append((q, a))
                return move(x, leaders, a, rng)

            with patch("src.algorithms.weighted.search.move", observe):
                t.first()
                t.second(False)
            self.assertTrue(any(q >= 80 for q, a in coef))
            replay = self.fresh(method)
            replay.first()
            replay.second(False)
            self.assertEqual(
                t.evaluator.decisions.digest(), replay.evaluator.decisions.digest()
            )
            self.assertEqual(t.evaluator.best, replay.evaluator.best)
            self.assertEqual(t.ledger.attempt_limit, 10000)

    def test_statistical_contract(self):
        import pandas as pd
        from experiments.controlled.analysis import FAMILIES, MEASURES, matched_values

        self.assertEqual(FAMILIES, dict(prefix=12, final=12, direct=6, allocation=6))
        self.assertEqual(len(MEASURES), 12)
        a = pd.DataFrame(
            dict(
                instance_id=["a", "a", "b"],
                method=[NO] * 3,
                seed=[1, 2, 1],
                changed=[1, 2, None],
            )
        )
        b = a.assign(method=FA, changed=[2, None, 4])
        paired = matched_values(a, b, "changed")
        self.assertEqual(paired.index.tolist(), ["a"])
        self.assertEqual(paired.iloc[0].tolist(), [1, 2])

    def test_binding(self):
        self.t.first()
        payload = encode(self.t)
        self.job["seed"] = 2
        with self.assertRaises(ValueError):
            self.recover(payload)


if __name__ == "__main__":
    unittest.main()
