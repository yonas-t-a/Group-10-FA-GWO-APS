"""Local execution, deterministic scheduling and matched inference checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from experiments import run
from experiments.full import plan
from experiments.report_data import FULL, assignment, blocks, filename
from experiments.reporting.portable_stats import matched_values, signed_ranks
from experiments.verify import verify


class ReleaseTests(unittest.TestCase):
    def test_freeze(self):
        verify()

    def test_plan(self):
        self.assertEqual(plan(), {"main": (37752, 0), "ablation": (18720, 4680)})
        paths = {
            filename(stage, *b) for stage in ("main", "ablation") for b in blocks(stage)
        }
        self.assertEqual(len(paths), 1448)
        self.assertEqual(sum("nice-deterministic" in p.name for p in paths), 8)

    def test_seed_policy(self):
        base = ("adult", "lr", "fixture", 0)
        for method, seed in [("NICE", 1), ("MOC", 31), ("FA-GWO", 16)]:
            with self.assertRaises(ValueError):
                assignment(*base, method, seed)
        full = assignment(*base, FULL, 1)
        reduced = assignment(*base, "FA-GWO", 1)
        self.assertNotEqual(full["trial_id"], reduced["trial_id"])
        self.assertEqual(full["budget"], reduced["budget"])

    def test_resume_uses_validated_checkpoint(self):
        job = assignment("adult", "mlp", "fixture", 0, FULL, 1)
        with TemporaryDirectory() as directory, patch.object(
            run, "ROOT", Path(directory)
        ), patch.object(
            run.moc_duration, "execute_job", return_value={"row": {"queries": 2}}
        ) as execute, patch.object(
            run.phase5, "verify_record"
        ) as validate:
            self.assertEqual(run.checkpoint(job), run.checkpoint(job))
            execute.assert_called_once()
            validate.assert_called_once()
            validate.side_effect = ValueError("corrupt")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                run.checkpoint(job)
            execute.assert_called_once()

    def test_pairing_uses_people(self):
        control = pd.DataFrame(
            dict(
                instance_id=["a", "a", "b", "b"],
                seed=[1, 2, 1, 2],
                method=FULL,
                queries=[0, 2, 3, 5],
            )
        )
        nice = pd.DataFrame(dict(instance_id=["a", "b"], method="NICE", queries=[2, 6]))
        paired = matched_values(control, nice, "queries")
        result = signed_ranks(paired.queries_full - paired.queries_other, -1)
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["rank_biserial"], 1)
