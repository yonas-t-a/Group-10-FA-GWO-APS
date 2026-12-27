"""Local replay checks with synthetic inputs and archived timing rows."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments import additional
from experiments.controlled import runner
from experiments.controlled.engine import NO, FULL
from experiments.report_data import assignment, RESULTS
from experiments.runtime.statistics import verify
from experiments.runtime.run import schedule
from tests.test_blackbox import toy, ToyModel
from src.algorithms.weighted.config import Settings


def fixture(cap):
    ds = toy(budget=cap)
    ds.name = "adult"
    ds.facts = ds.train.iloc[:1].rename(index={0: "fixture"})
    ds.models = {"lr": ToyModel()}
    return ds


class LocalRelease(unittest.TestCase):
    def test_shared_checkpoint(self):
        ds = fixture(100)
        cfg = Settings.load(generation_budget=100)
        with TemporaryDirectory() as tmp, patch.object(
            runner, "LOCAL", Path(tmp)
        ), patch.object(runner.Settings, "load", return_value=cfg):
            first = runner.run_case(ds, "lr", "fixture", NO, 1)
            self.assertEqual(set(first["ends"]), {FULL, NO})
            with patch.object(runner, "execute", side_effect=AssertionError):
                self.assertEqual(first, runner.run_case(ds, "lr", "fixture", NO, 1))

    def test_swarm_runner(self):
        ds = fixture(7500)
        job = assignment("adult", "lr", "fixture", 0, additional.AIME, 1)
        with patch.object(additional.phase5, "dataset", return_value=ds):
            result = additional.execute(job, "synthetic")
        self.assertLessEqual(result["row"]["queries"], 7500)

    @unittest.skipUnless(
        (RESULTS.parent / ".upstream/mccepy").is_dir(), "Run setup for native MCCE"
    )
    def test_mcce_runner(self):
        from src.evaluation.prediction import Protocol

        ds = fixture(7500)
        ds.cfg = Protocol(budget=7500)
        job = assignment("adult", "lr", "fixture", 0, "MCCE", 1)
        with patch.object(additional.phase5, "dataset", return_value=ds):
            result = additional.execute(job, "synthetic")
        self.assertTrue(0 < result["row"]["queries"] <= 7500)

    def test_timing_repetitions(self):
        keys = ["dataset", "classifier", "instance_id", "method"]
        first, second = [verify(RESULTS, s) for s in (1, 2)]
        self.assertEqual(len(first.merge(second, on=keys, validate="1:1")), 560)
        for seed in (1, 2):
            jobs = list(schedule(seed))
            self.assertEqual(len(jobs), 560)
            self.assertEqual(sum(j["seed"] == "" for j in jobs), 80)
