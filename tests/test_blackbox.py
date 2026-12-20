import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd


from experiments.task2 import OPTIONS
from src.baselines import strict, wachter
from src.evaluation.actionability import violations
from src.evaluation.blackbox import Oracle
from src.evaluation.mad import MadDistance
from src.evaluation.metrics import run_attempt
from src.evaluation.prediction import Geometry, Protocol, Reference
from src.preprocessing.benchmarks import ROOT
from src.utils.query_budget import PhaseLimit


def toy(budget=4):
    train = pd.DataFrame(
        dict(
            a=[0, 1, 2, 3, 4],
            b=[0, 0, 0, 0, 5],
            c=["a", "a", "b", "b", "c"],
            d=[1, 3, 5, 3, 1],
        )
    )
    specs = dict(
        a=dict(bounds=(0, 4), precision=0, direction="increase_only"),
        b=dict(bounds=(0, 5), precision=0),
        c=dict(levels=["a", "b", "c"]),
        d=dict(levels=[1, 3, 5], ordinal=True),
    )
    for n, s in specs.items():
        s.update(tol=0, immutable=n == "b")
    g = Geometry(specs, train)
    labels = train.a.ge(2).astype(int)
    cfg = Protocol(budget=budget, knn=2, lof=2, local_samples=2)
    return SimpleNamespace(
        g=g,
        train=train,
        train_labels=labels,
        cfg=cfg,
        config=None,
        name="toy",
        constraints=lambda x, z: violations(g, x, z),
        causal=lambda *args: ("not_applicable", None),
        ref=Reference(g, train, labels, cfg),
    )


class ToyModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        p = frame.a.to_numpy() / 4
        return np.column_stack([1 - p, p])


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ds = toy()
        self.data = self.ds.train.to_dict("records")
        self.seen = []

        def evaluate(rows):
            self.seen.extend(rows)
            return np.array([z["a"] / 4 for z in rows]), None

        self.oracle = Oracle(self.ds, evaluate)
        self.predict = self.oracle.request

    def test_row_batch_cache_and_exact_exhaustion(self):
        self.predict(self.data[0], "initialization")
        self.predict(self.data[:3] + [self.data[2]])
        self.predict(dict(reversed(self.data[3].items())))
        self.predict(self.data[1])
        report = self.oracle.report(len(self.seen))
        self.assertEqual(report["initialization_rows"], 1)
        self.assertEqual(report["queries"], 4)
        self.assertEqual(report["cache_hits"], 3)
        self.assertEqual(report["model_calls"], 3)
        self.assertTrue(report["exhausted"])
        self.assertEqual(self.seen, self.data[:4])
        with self.assertRaises(PhaseLimit):
            self.predict(self.data[4])

    def test_oversize_is_atomic(self):
        self.predict(self.data[0])
        with self.assertRaises(PhaseLimit):
            self.predict(self.data)
        report = self.oracle.report(1)
        self.assertEqual(report["refused_rows"], 5)
        self.assertEqual(report["remaining"], 3)
        self.assertEqual(self.seen, self.data[:1])

    def test_categorical_integer_ordinal_schema(self):
        for field, bad in [
            ("a", 1.1),
            ("c", "unknown"),
            ("d", 2),
            ("extra", 0),
            ("a", np.inf),
        ]:
            with self.assertRaises(ValueError):
                self.predict([self.data[0], self.data[1] | {field: bad}])
        self.assertFalse(self.seen)

    def test_model_not_exposed(self):
        for attr in (
            "_model",
            "coef_",
            "coefs_",
            "predict_proba",
            "__self__",
            "ledger",
            "model",
        ):
            self.assertFalse(hasattr(self.predict, attr))
        self.assertEqual(len(self.predict(self.data[0])), 2)

    def test_syntax_is_separate_from_direction_and_immutability(self):
        x = self.data[1]
        z = x | dict(a=0, b=1)
        self.predict(z)
        self.assertEqual(
            {v["category"] for v in self.ds.constraints(x, z)},
            {"immutable", "direction"},
        )

    def test_mad_gower_sparsity_objective(self):
        x, z = self.data[0], self.data[4]
        distance = MadDistance(self.ds.g, self.ds.train)
        self.assertEqual(distance.scales["b"], 5)
        self.assertEqual(distance(x, z), 6)
        self.assertEqual(distance(x, self.data[2]), 5)
        self.assertEqual(len(self.ds.g.changed(x, z)), 3)
        self.assertAlmostEqual(self.ds.g.distance(x, z), 0.75)
        self.assertEqual(wachter.objective(0.5, distance(x, z), 4, 1), 7)
        self.assertEqual(wachter.adjust(1, 0, None, False, 10), (10, 1, None))
        self.assertEqual(wachter.adjust(10, 1, None, True, 10), (5.5, 1, 10))

    def test_wachter_probes_are_charged_and_legal(self):
        log = {}
        out = wachter.search(
            self.ds,
            self.data[1],
            1,
            self.predict,
            OPTIONS["Wachter"],
            log,
            MadDistance(self.ds.g, self.ds.train),
        )
        self.assertEqual(self.oracle.counts["gradient"], 1)
        self.assertTrue(log["interrupted"])
        self.assertTrue(
            all(not self.ds.constraints(self.data[1], r) for r in self.seen)
        )
        self.assertTrue(out)

    def test_wachter_no_target(self):
        log = {}
        oracle = Oracle(self.ds, lambda rows: (np.zeros(len(rows)), None))
        out = wachter.search(
            self.ds,
            self.data[0],
            1,
            oracle.request,
            OPTIONS["Wachter"],
            log,
            MadDistance(self.ds.g, self.ds.train),
        )
        self.assertFalse(out)
        self.assertTrue(log["interrupted"])

    def test_knn_and_lof_orientation(self):
        x = self.data[2]
        knn, lof = self.ds.ref.scores(x)
        # Target references are rows 2, 3, 4. The first two distances are 0 and 3/16.
        self.assertAlmostEqual(knn, 3 / 32)
        point = self.ds.g.encode(pd.DataFrame([x])) / 4
        self.assertAlmostEqual(lof, -self.ds.ref.lof.score_samples(point)[0])
        self.assertGreater(lof, 0)

    def test_independent_audit_and_minimality(self):
        def attempt(z):
            def search(predict, *args):
                predict([z])
                return [{"values": z}]

            return run_attempt(
                self.ds, "lr", ToyModel(), 0, self.data[0], "toy", search, seed=1
            )

        minimal = attempt(self.data[0] | dict(a=2))
        redundant = attempt(self.data[0] | dict(a=2, c="b"))
        violation = attempt(self.data[0] | dict(a=2, b=1))
        self.assertEqual(minimal["metrics"]["minimal_pct"], 100)
        self.assertEqual(redundant["metrics"]["minimal_pct"], 0)
        self.assertEqual(redundant["feature_deletion"]["restorations"], 2)
        self.assertEqual(redundant["metrics"]["queries"], 1)
        self.assertGreater(redundant["queries_by_phase"]["evaluate"]["rows"], 2)
        self.assertEqual(violation["metrics"]["validity"], 1)
        self.assertEqual(violation["metrics"]["actionable"], 0)
        self.assertIsNone(violation["metrics"]["changed"])

    @unittest.skipUnless((ROOT / ".upstream/NICE").is_dir(), "Run setup for NICE")
    def test_nice_native_neighbor_and_substitution(self):
        from src.baselines.nice import NiceSparsity

        ds = toy(20)
        oracle = Oracle(ds, lambda rows: (np.array([z["a"] / 4 for z in rows]), None))
        state = NiceSparsity(ds).prepare(oracle.request)
        x = np.array([list(self.data[0].values())], dtype=object)
        state.data.fit_to_X(x, [0])
        nearest = state.nearest_neighbour.find_neighbour(x)
        self.assertEqual(nearest[0, 0], 2)
        self.assertEqual(state.distance_metric.measure(x, nearest)[0], 2.5)
        cf = state.explain(x, target_class=[0])
        self.assertEqual(list(cf[0]), [2, 0, "a", 1])

    @unittest.skipUnless((ROOT / ".upstream/NICE").is_dir(), "Run setup for NICE")
    def test_nice_no_reference(self):
        log = {}
        oracle = Oracle(self.ds, lambda rows: (np.zeros(len(rows)), None))
        self.assertFalse(
            strict.nice(
                strict.reference(self.ds),
                oracle.request,
                self.data[0],
                OPTIONS["NICE"],
                log,
            )
        )
        self.assertEqual(log["stop"], "no_justified_neighbor")
