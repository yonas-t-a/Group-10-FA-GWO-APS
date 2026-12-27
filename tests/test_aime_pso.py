"""Synthetic checks for the adapted swarm and predictive budget."""

from unittest import TestCase
import numpy as np
from experiments import additional as p7
from src.baselines import aime_pso as swarm
from src.evaluation.blackbox import Oracle
from src.utils.query_budget import PhaseLimit
from tests.test_blackbox import toy


class PaperEquations(TestCase):
    def test_inverse_and_instance_guidance(self):
        x = np.array([[1.0, 0.0], [0.0, 3.0], [2.0, 1.0]])
        p = np.array([0.0, 1.0, 0.5])
        y = np.column_stack([1 - p, p])
        ridge = p7.OPTIONS["ridge"]
        operator = swarm.inverse_operator(x, p, ridge)
        design = np.vstack([y, np.eye(2) * np.sqrt(ridge)])
        target = np.vstack([x, np.zeros((2, 2))])
        np.testing.assert_allclose(
            operator, np.linalg.lstsq(design, target, rcond=None)[0].T
        )
        np.testing.assert_allclose(
            swarm.inverse_operator(x, p, 0), (np.linalg.pinv(y) @ x).T
        )
        self.assertFalse(np.allclose(operator @ [0.8, 0.2], operator @ [0.6, 0.4]))
        singular = swarm.inverse_operator(x, np.full(3, 0.5), ridge)
        self.assertTrue(np.isfinite(singular).all())

    def test_inverse_distance_and_hinge(self):
        values = swarm.objective(
            np.eye(2),
            np.zeros(2),
            np.array([2.0, 0.0]),
            np.array([0.25, 0.5]),
            0.5,
            p7.OPTIONS,
        )
        np.testing.assert_allclose(values, [8.500001, 1000000.000001], rtol=1e-13)

    def test_mixed_projection(self):
        ds = toy()
        ds.g.specs["d"]["direction"] = "increase_only"
        ds.g.specs["c"]["transitions"] = {"a": ["b"]}
        x = dict(a=2, b=0, c="a", d=3)
        space = swarm.Space(ds.g, x)
        self.assertEqual(space.repair(space.anchor), x)
        self.assertEqual(space.repair(np.array([-1, 3, 0, 0.1, 0.9, 1, 0.3, 0.2])), x)
        self.assertEqual(
            space.repair(np.array([2, 1, 0.2, 0.7, 0.2, 0.1, 0.3, 0.6])),
            dict(a=4, b=0, c="b", d=5),
        )

    def test_particles_and_velocity(self):
        x, rep = np.array([0.2, 0.1]), np.array([0.5, 0.6])
        swarm_x, v = swarm.initialize(x, rep, np.random.default_rng(1), p7.OPTIONS)
        np.testing.assert_equal(swarm_x[:2], np.vstack((x, rep)))
        self.assertEqual(v.shape, (40, 2))
        rng = np.random.default_rng(1)
        np.testing.assert_allclose(swarm_x[2:], x + rng.normal(0, 0.1, (38, 2)))
        np.testing.assert_allclose(v, rng.normal(0, 0.05, (40, 2)))
        u, w = np.random.default_rng(5).random((2, 2))
        expected = 0.9 * v[0] + 1.7 * u * (rep - x) + 1.7 * w * (1 - x)
        new, speed = swarm.move(
            x, v[0], rep, np.ones(2), 0.9, np.random.default_rng(5), p7.OPTIONS
        )
        np.testing.assert_allclose(speed, expected)
        np.testing.assert_allclose(new, x + expected)

    def exercise(self, cap, **changes):
        ds = toy(cap)
        charged = []
        x = dict(a=0, b=0, c="a", d=1)

        def model(rows):
            charged.extend(rows)
            return np.array([r["a"] / 4 for r in rows]), None

        oracle = Oracle(ds, model)
        log = {}
        result = swarm.search(ds, oracle.request, x, 1, p7.OPTIONS | changes, log)
        return result, log, oracle.report(len(charged))

    def test_atomic_budget_and_cache(self):
        result, log, ledger = self.exercise(5)
        self.assertEqual(ledger["queries"], 5)
        self.assertEqual(ledger["query_phases"]["inverse"], 4)
        self.assertGreaterEqual(ledger["cache_hits"], 1)
        self.assertEqual(log["stop"], "batch_refused")
        self.assertEqual(ledger["refused_rows"], 40)
        with self.assertRaises(PhaseLimit):
            self.exercise(2)

    def test_restart_and_stopping(self):
        result, log, ledger = self.exercise(7500, collapse_tolerance=10, iterations=6)
        self.assertEqual(log["restarts"], 2)
        self.assertEqual(log["iterations"], 6)
        self.assertEqual(len(result), 1)
        self.assertTrue(np.all(np.diff([t[1] for t in log["improvements"]]) < 0))

    def test_leader_survives_budget_refusal(self):
        ds = toy(7500)

        def score(rows):
            return np.array([row["a"] / 4 for row in rows]), None

        oracle = Oracle(ds, score)

        def predict(rows, stage):
            if stage == "search":
                raise PhaseLimit(stage)
            return oracle.request(rows, stage)

        log = {}
        output = swarm.search(
            ds, predict, dict(a=0, b=0, c="a", d=1), 1, p7.OPTIONS, log
        )
        self.assertEqual(log["stop"], "batch_refused")
        self.assertEqual(log["iterations"], 0)
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0]["values"]["a"] / 4, log["improvements"][-1][2])
