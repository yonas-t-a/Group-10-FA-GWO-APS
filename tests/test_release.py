"""Local execution, deterministic scheduling and matched inference checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from experiments import import_snapshot, report_data, run
from experiments.prepare_benchmarks import validation_scores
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

    def test_publication_requires_consistent_files(self):
        block = ("adult", "lr", FULL, 1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(import_snapshot, "RESULTS", root),
                patch.object(report_data, "RESULTS", root),
                patch.object(import_snapshot, "blocks", return_value=[block]),
            ):
                (root / "statistics").mkdir()
                files = []
                for stage, name in report_data.NAMES.items():
                    (root / stage).mkdir()
                    files.extend([filename(stage, *block), root / "statistics" / name])
                main, combined, ablation, _ = files
                (root / "tables").mkdir()
                files.extend(
                    root / "tables" / name
                    for name in ("Datasets.csv", "Predictive_models.csv")
                )
                for path in files:
                    path.write_text("published")
                (root / "SHA256SUMS").write_text(
                    "".join(
                        f"{import_snapshot.digest(path)}  {path.relative_to(root)}\n"
                        for path in files
                    )
                )
                self.assertTrue(import_snapshot.published_snapshot())
                combined.write_text("modified")
                with self.assertRaisesRegex(ValueError, "publication table"):
                    import_snapshot.published_snapshot()
                combined.write_text("published")
                main.write_text("local")
                with self.assertRaisesRegex(ValueError, "Mixed"):
                    import_snapshot.published_snapshot()
                ablation.write_text("local")
                self.assertFalse(import_snapshot.published_snapshot())
                ablation.unlink()
                with self.assertRaisesRegex(ValueError, "Missing results"):
                    import_snapshot.published_snapshot()

    def test_validation_precision(self):
        saved = pd.read_csv(
            Path(__file__).resolve().parents[1]
            / "configs/publication/validation_probabilities.csv",
            float_precision="round_trip",
        )
        scores = saved.loc[saved.dataset.eq("adult")].drop(columns="dataset")
        self.assertTrue(
            (validation_scores("adult", scores + 1e-16) == scores.values).all()
        )
        with self.assertRaises(AssertionError):
            validation_scores("adult", scores + 1e-6)
        with self.assertRaisesRegex(ValueError, "cohort size"):
            validation_scores("adult", scores.iloc[:-1])
