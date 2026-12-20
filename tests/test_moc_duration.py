"""MOC input-compatibility checks using synthetic values and the native R worker."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from experiments import moc_duration as adapter
from experiments.phase5 import ROOT, configuration
from src.baselines import moc
from src.evaluation.actionability import violations


class DurationTest(unittest.TestCase):
    def setUp(self):
        train = pd.DataFrame(
            dict(
                laufzeit=[4, 6, 9, 12, 22, 30, 38, 40, 50, 58, 59, 60],
                amount=range(1, 13),
            )
        )
        specs = {
            n: dict(
                immutable=False,
                precision=0,
                bounds=[int(train[n].min()), int(train[n].max())],
            )
            for n in train
        }
        self.ref = SimpleNamespace(
            name="german_credit",
            train=train,
            train_labels=train.amount.ge(5).astype(int),
            g=SimpleNamespace(
                specs=specs, names=list(train), ranges=dict(laufzeit=56, amount=11)
            ),
            cfg=SimpleNamespace(threshold=0.5),
        )
        self.x = dict(laufzeit=72, amount=1)

    @unittest.skipUnless((ROOT / ".upstream/R").is_dir(), "Run setup for MOC")
    def test_native_integer_worker(self):
        def predict(rows, stage):
            return [row["amount"] / 13 for row in rows], None

        options = configuration("MOC")["parameters"] | {"n_generations": 3}
        args = self.ref, self.x, 19, predict, options
        with self.assertRaisesRegex(RuntimeError, r"laufzeit.*60\.5"):
            moc.search(*args, {})
        log = {}
        output = adapter.search(*args, log)
        self.assertEqual(log["completed"], 60)
        self.assertTrue(output and log["archive"])
        self.assertTrue(all(k in log["archive"][0] for k in moc.OBJECTIVES))
        self.assertEqual(log["factual_bound_correction"]["native"], [4, 72])
        self.assertEqual(self.ref.g.specs["laufzeit"]["bounds"], [4, 60])
        self.assertEqual(self.x["laufzeit"], 72)

    def test_unchanged_evaluator(self):
        accepted = [
            i
            for i in range(3, 74)
            if not violations(self.ref.g, self.x, self.x | dict(laufzeit=i))
        ]
        self.assertEqual(accepted, [*range(4, 61), 72])

    def test_scope_and_restoration(self):
        job = dict(method="MOC", dataset="german_credit", instance_id="german-720")
        with patch.object(adapter, "execute", side_effect=lambda *args: moc.search):
            self.assertIs(adapter.execute_job(job, "demo"), adapter.search)
            for other in (
                dict(method="NICE"),
                dict(dataset="adult"),
                dict(instance_id="german-721"),
            ):
                self.assertIs(
                    adapter.execute_job(job | other, "demo"), adapter.native_search
                )
        with patch.object(adapter, "execute", side_effect=ValueError):
            with self.assertRaises(ValueError):
                adapter.execute_job(job, "demo")
        self.assertIs(moc.search, adapter.native_search)
