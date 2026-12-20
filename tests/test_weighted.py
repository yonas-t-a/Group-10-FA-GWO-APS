import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from src.ablation.variants import WEIGHTED_VARIANTS
from src.algorithms.weighted.config import Settings
from src.algorithms.weighted.controller import Controller, leaders, move
from src.algorithms.weighted.evaluator import Evaluator
from src.algorithms.weighted.objective import Objective, References
from src.algorithms.weighted.pattern_search import PatternSearch, poll, sufficient
from src.algorithms.weighted.representation import Domain
from src.algorithms.weighted.restoration import restore
from src.algorithms.weighted.search import Search, generator
from src.evaluation.actionability import project
from src.evaluation.prediction import Dataset, Geometry, Protocol
from src.utils.query_budget import PhaseLimit, QueryLedger


def fixture():
    ds = Dataset.__new__(Dataset)
    ds.name = "fixture"
    ds.cfg = Protocol()
    ds.declared_rules = True
    ds.train = pd.DataFrame(
        dict(
            a=[0.0, 1.0, 0.5],
            b=[0.0, 1.0, 0.5],
            i=[1, 3, 2],
            o=[1, 8, 3],
            n=["A", "B", "C"],
            fixed=[1, 2, 1],
            constant=[7, 7, 7],
        )
    )
    ds.train_labels = pd.Series([0, 1, 1])
    specs = {
        k: dict(immutable=k == "fixed", precision=5 if k in ("a", "b") else 0, tol=1e-4)
        for k in ds.train
    }
    for k in ("a", "b", "i", "fixed", "constant"):
        specs[k]["bounds"] = (ds.train[k].min(), ds.train[k].max())
    specs["o"].update(ordinal=True, levels=[1, 3, 8])
    specs["n"].update(levels=["A", "B", "C"], transitions={"A": ["B"]})
    ds.g = Geometry(specs, ds.train)
    return ds, ds.train.iloc[0].to_dict()


def predict(rows):
    p = np.array([0.1 + 0.6 * z["a"] + 0.2 * z["b"] for z in rows])
    return p, p >= 0.5


class Weighted(unittest.TestCase):
    def setUp(self):
        self.ds, self.x = fixture()
        self.g = self.ds.g
        self.refs = References.observed(self.ds)
        self.cfg = Settings.load(generation_budget=60)
        self.domain = Domain(self.g, self.x)
        self.rng = np.random.default_rng(4)

    def evaluator(self, fn=predict, variant="FA-GWO-APS", **kw):
        return Evaluator(
            self.ds,
            self.x,
            fn,
            self.refs,
            replace(self.cfg, **kw),
            WEIGHTED_VARIANTS[variant],
        )

    def test_configuration(self):
        for key, value in dict(
            knn_k=0,
            population_size=2,
            random_seed=-1,
            threshold=2,
            generation_budget=1.5,
            mesh_contraction_factor=0.6,
            lambda_man=float("nan"),
            minimum_mesh=0.3,
            credit_learning_rate=0,
            restart_probability=1,
            proposal_limit_multiplier=0,
        ).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(self.cfg, **{key: value})

    def test_gower(self):
        obj = Objective(self.refs, self.x, self.cfg)
        for name, v, distance in [
            ("a", 0.1, 0.1),
            ("i", 2, 0.5),
            ("o", 3, 0.5),
            ("n", "B", 1),
            ("constant", 9, 0),
        ]:
            self.assertAlmostEqual(obj(self.x | {name: v}).proximity, distance / 7)
        self.assertEqual(obj(self.x | dict(a=0.00001)).sparsity, 0)
        self.assertEqual(obj(self.x | dict(a=0.1, n="B")).sparsity, 2)

    def test_exact_knn_weights(self):
        for k in (1, 5):
            obj = Objective(self.refs, self.x, replace(self.cfg, knn_k=k))
            z = self.x | dict(a=0.4, b=0.8, i=2)
            score = obj(z)
            distances = sorted(
                self.g.distance(z, row)
                for row in self.ds.train.iloc[1:].to_dict("records")
            )
            self.assertAlmostEqual(score.manifold, np.mean(distances[:k]))
            self.assertAlmostEqual(
                score.total, self.g.distance(self.x, z) + 0.25 * score.manifold + 0.75
            )

    def test_empty_and_observed(self):
        self.assertEqual(self.refs.matrix.shape, (7, 2))
        self.ds.train_labels[:] = 0
        with self.assertRaises(ValueError):
            References.observed(self.ds)

    def test_incremental(self):
        opt = Objective(self.refs, self.x, self.cfg)
        ref = Objective(self.refs, self.x, self.cfg, reference=True)
        for z in [
            self.x | dict(a=0.37),
            self.x | dict(o=8),
            self.x | dict(n="B"),
            self.x | dict(a=0.3, i=2),
        ]:
            np.testing.assert_allclose(opt(z, self.x), ref(z), atol=1e-14)
        self.assertEqual(opt.incremental, 3)

    def test_projection(self):
        x = self.x | dict(a=0.4, b=0.6, o=3)
        self.g.specs["a"]["direction"] = "increase_only"
        self.g.specs["b"]["direction"] = "decrease_only"
        self.g.specs["o"]["direction"] = "increase_only"
        raw = x | dict(a=0.1, b=0.8, i=6.8, o=1, n="C", fixed=2, constant=9)
        z = project(self.g, x, raw)
        self.assertEqual(z, x | dict(i=3))
        self.assertEqual(project(self.g, x, z), z)
        self.assertFalse(self.ds.constraints(x, z))
        self.assertTrue(self.ds.constraints(x, raw))
        self.assertEqual(
            project(self.g, x, x | dict(a=0.51234567, i=1.7, n="unknown")),
            x | dict(a=0.51235, i=2),
        )
        self.assertEqual(project(self.g, x, x | dict(o=98))["o"], 3)

    def test_coupling(self):
        self.ds.coupled_checks = [
            lambda x, z: [dict(category="coupled")] if z["a"] > z["b"] else []
        ]
        ev = self.evaluator()
        self.assertEqual(ev.evaluate(self.x | dict(a=1), "gwo").rank[0], 2)
        self.assertEqual(sum(ev.ledger.rows.values()), 0)
        self.assertEqual(ev.rejected, 1)

    def test_penalty(self):
        ev = self.evaluator(variant="Penalty-GWO")
        trial = ev.evaluate(self.x | dict(a=1, n="C"), "gwo")
        self.assertEqual(trial.violations, 1)
        self.assertAlmostEqual(trial.rank[-1], trial.score.total + 10)
        self.assertIsNone(ev.best)
        self.assertAlmostEqual(
            ev.evaluate(self.x, "gwo").rank[-1],
            ev.cache[tuple(self.x.values())].score.total + 4,
        )

    def test_representation(self):
        self.assertEqual(set(self.domain.fields), {"a", "b", "i", "o", "n"})
        for z in [self.x, self.x | dict(a=0.22, i=3, n="B", o=8)]:
            vector = self.domain.encode(z)
            self.assertTrue(((0 <= vector) & (vector <= 1)).all())
            self.assertEqual(self.domain.decode(vector), z)
        self.assertEqual(self.domain.decode(np.zeros(self.domain.size)), self.x)

    def test_move(self):
        wolf = np.array([0.3, 0.7])
        guides = np.array([[0.2, 0.6], [0.4, 0.9], [0.8, 0.1]])
        draws = np.random.default_rng(4).random((3, 2, 2))
        expected = []
        for j in range(2):
            total = 0
            for i in range(3):
                u, v = draws[i, j]
                total += guides[i, j] - (4 * u - 2) * abs(
                    2 * v * guides[i, j] - wolf[j]
                )
            expected.append(max(0, min(1, total / 3)))
        np.testing.assert_allclose(move(wolf, guides, 2, self.rng), expected)

    def test_feasibility_rank_archive_and_ties(self):
        ev = self.evaluator(
            lambda rows: ([0.75], None), lambda_spar=0.001, lambda_man=0
        )
        one = ev.evaluate(self.x | dict(a=1), "gwo")
        two = ev.evaluate(self.x | dict(a=0.1, b=0.1), "aps")
        self.assertLess(two.rank, one.rank)
        self.assertEqual(leaders([one, two, one, two]), [1, 3, 0])
        ev.evaluate(one.values, "restart")
        self.assertIs(ev.best, two)
        ev = self.evaluator()
        a = ev.evaluate(self.x, "initialization")
        b = ev.evaluate(self.x | dict(a=0.2), "aps")
        c = ev.evaluate(self.x | dict(a=1), "gwo")
        self.assertLess(c.rank, b.rank)
        self.assertLess(b.rank, a.rank)
        self.assertTrue(sufficient(b, a, "continuous", 0.1, self.cfg))

    def test_credits(self):
        controller = Controller(self.cfg)
        self.assertAlmostEqual(sum(controller.probabilities()), 1)
        controller.update("aps", True)
        controller.update("gwo", False)
        self.assertAlmostEqual(controller.credits["aps"], 0.55)
        self.assertAlmostEqual(
            controller.probabilities()[1], 0.95 * (0.2 + 0.6 * 0.55 / (1 + 1e-12))
        )
        self.assertEqual(controller.probabilities(False)[1], 0)

    def test_directions(self):
        anchor = self.x | dict(a=0.4, b=0.4, i=2)
        moves = list(poll(self.domain, anchor, 0.1, self.rng))
        self.assertIn(anchor | dict(i=3), [m.values for m in moves])
        self.assertIn(anchor | dict(i=1), [m.values for m in moves])
        self.assertEqual({m.values["o"] for m in moves if m.kind == "ordinal"}, {3, 8})
        self.assertEqual([m.values["n"] for m in moves if m.kind == "nominal"], ["B"])
        np.testing.assert_allclose([m.values["a"] for m in moves[:3]], [0, 0.3, 0.5])
        extra = [m.values for m in moves if m.kind == "refinement"]
        self.assertEqual(len(extra), 2)
        for z in extra:
            self.assertAlmostEqual(np.linalg.norm([z["a"] - 0.4, z["b"] - 0.4]), 0.1)
            self.assertEqual(self.g.changed(self.x, z), self.g.changed(self.x, anchor))
            self.assertFalse(self.ds.constraints(self.x, project(self.g, self.x, z)))

    def test_refinement_rejects_support_change(self):
        ev = self.evaluator()
        a = ev.evaluate(self.x | dict(a=0.4, b=0.4), "gwo")
        z = ev.evaluate(a.values | dict(a=0), "aps", a, fixed_support=True)
        self.assertEqual(z.rank[0], 2)
        self.assertEqual(sum(ev.ledger.rows.values()), 1)

    def test_poll_completion_retirement(self):
        ev = self.evaluator(lambda rows: ([0.8], None), lambda_man=0)
        aps = PatternSearch(self.domain, self.cfg, self.rng)
        anchor = ev.evaluate(self.x, "gwo")
        aps.begin(anchor)
        aps.advance(ev)
        self.assertEqual(aps.mesh, 0.1)
        while aps.anchor:
            aps.advance(ev)
            self.assertEqual(aps.mesh, 0.1 / 2 ** aps.counts["unsuccessful"])
        self.assertIn(anchor.key, aps.retired)
        self.assertEqual(aps.counts["contractions"], 5)

    def test_incomplete_and_expansion(self):
        ev = self.evaluator()
        aps = PatternSearch(self.domain, self.cfg, self.rng)
        aps.mesh = 0.025
        aps.begin(ev.evaluate(self.x, "gwo"))
        aps.advance(ev)
        self.assertEqual(aps.stop("search_budget")["incomplete"], 1)
        self.assertEqual(aps.mesh, 0.025)
        aps.advance(ev)
        self.assertEqual(aps.mesh, 0.05)

    def test_sufficient_decrease(self):
        ev = self.evaluator(lambda rows: ([0.8], None), lambda_man=0)
        a = ev.evaluate(self.x | dict(a=0.5), "gwo")
        b = ev.evaluate(self.x | dict(a=0.49999), "aps")
        cfg = replace(self.cfg, sufficient_decrease_coefficient=0.01)
        self.assertFalse(sufficient(b, a, "continuous", 0.1, cfg))
        self.assertTrue(sufficient(b, a, "integer", 0.1, cfg))

    def test_restoration(self):
        ev = self.evaluator()
        start = ev.evaluate(self.x | dict(a=1, b=0.5), "initialization")
        info = restore(ev)
        self.assertTrue(info["certified"])
        self.assertEqual(info["accepted"], 1)
        self.assertLess(ev.best.score.total, start.score.total)
        self.assertEqual(ev.best.values, self.x | dict(a=1))
        self.assertEqual(ev.ledger.rows["refine"], 3)

    def test_valid_but_costlier_deletion(self):
        ev = self.evaluator(
            lambda rows: ([0.9], None), lambda_man=10, lambda_spar=0, knn_k=1
        )
        anchor = ev.evaluate(self.x | dict(a=0.5, b=0.5, i=2, o=3), "gwo")
        info = restore(ev)
        self.assertTrue(info["complete"])
        self.assertFalse(info["certified"])
        self.assertIs(anchor, ev.best)

    def test_refinement_exhaustion(self):
        ev = self.evaluator(generation_budget=5)
        ev.evaluate(self.x | dict(a=1, b=0.5), "gwo")
        info = restore(ev)
        self.assertFalse(info["complete"])
        self.assertIsNone(info["certified"])
        self.assertEqual(ev.ledger.rows["refine"], 1)

    def test_row_accounting(self):
        ledger = QueryLedger(predict, self.g.names, dict(search=2, refine=1))
        ledger.probabilities([self.x, self.x, self.x | dict(a=1)], "search")
        self.assertEqual(
            (ledger.rows["search"], ledger.calls["search"], ledger.hits["search"]),
            (2, 1, 1),
        )
        ledger.probabilities([self.x], "refine")
        self.assertEqual(ledger.hits["refine"], 1)
        with self.assertRaises(PhaseLimit):
            ledger.probabilities([self.x | dict(a=0.2), self.x | dict(a=0.4)], "refine")
        self.assertEqual(ledger.rows["refine"], 0)

    def test_all_variants_and_replay(self):
        for variant, components in WEIGHTED_VARIANTS.items():
            runs = []
            for reference in (True, False, False):
                log = {}
                outputs = generator(
                    self.ds, log, cfg=self.cfg, variant=variant, reference=reference
                )(predict, None, self.x, 1, 42)
                self.assertLessEqual(sum(log["rows"].values()), 60)
                self.assertEqual(
                    log["rows"]["search"], 48 if components.restoration else 60
                )
                self.assertEqual("aps" in log["operators"], components.aps)
                self.assertEqual(
                    log["restoration"]["reason"] == "disabled",
                    not components.restoration,
                )
                runs.append((outputs, log["decisions"], log["rows"]))
            self.assertEqual(runs[0], runs[1])
            self.assertEqual(runs[1], runs[2])

    def test_initialization_limit_and_failure(self):
        for budget in (1, 3):
            log = {}
            output = generator(
                self.ds, log, cfg=replace(self.cfg, generation_budget=budget)
            )(lambda rows: ([0.1], None), None, self.x, 1, 42)
            self.assertFalse(output)
            self.assertEqual(log["search_stop"], "initialization_budget")
            self.assertEqual(sum(log["rows"].values()), int(0.8 * budget))

    def test_proposal_cap(self):
        log = {}
        cfg = replace(self.cfg, generation_budget=5, proposal_limit_multiplier=1)
        self.ds.coupled_checks = [
            lambda x, z: [dict(category="coupled")] if z != x else []
        ]
        generator(self.ds, log, cfg=cfg)(predict, None, self.x, 1, 7)
        self.assertEqual(log["attempts"], 5)
        self.assertEqual(log["search_stop"], "decoded-proposal cap")

    def test_restoration_rejects_coupled_violation(self):
        self.ds.coupled_checks = [
            lambda x, z: [dict(category="coupled")] if z["a"] > z["b"] else []
        ]
        ev = self.evaluator()
        initial = ev.evaluate(self.x | dict(a=1, b=1), "gwo")
        result = restore(ev)
        self.assertTrue(result["certified"])
        self.assertIs(ev.best, initial)
        self.assertEqual(ev.ledger.rows["refine"], 1)
        self.assertEqual(ev.rejected, 1)

    def test_search_cache_and_refinement_share_probabilities(self):
        ev = self.evaluator()
        ev.evaluate(self.x, "initialization")
        ev.evaluate(self.x | dict(a=1), "restart")
        self.assertTrue(restore(ev)["certified"])
        self.assertEqual(ev.ledger.requested["refine"], 1)
        self.assertEqual(ev.ledger.hits["refine"], 1)
        self.assertEqual(sum(ev.ledger.rows.values()), 2)

    def test_factual_precision_and_bounds(self):
        self.g.specs["a"]["bounds"] = (0.07, 0.94)
        self.g.specs["a"]["precision"] = 2
        x = self.x | dict(a=0.345678912)
        self.assertEqual(project(self.g, x, x), x)
        for value in [0.07, 0.23, 0.94]:
            z = x | dict(a=value)
            self.assertEqual(project(self.g, x, z), z)

    def test_projected_direction_legality(self):
        self.g.specs["a"]["direction"] = "increase_only"
        ev = self.evaluator()
        anchor = ev.evaluate(self.x | dict(a=0.93, b=0.82), "gwo")
        for direction in poll(self.domain, anchor.values, 0.1, self.rng):
            if direction.kind == "refinement":
                trial = ev.evaluate(direction.values, "aps", anchor, fixed_support=True)
                self.assertFalse(self.ds.constraints(self.x, trial.values))
                self.assertEqual(self.g.changed(self.x, trial.values), ["a", "b"])
                self.assertNotEqual(trial.values, anchor.values)

    def test_shared_latent_initialization(self):
        self.g.specs["n"].pop("transitions")
        starts = []
        for name in ("Penalty-GWO", "FA-GWO"):
            search = Search(
                self.ds,
                self.x,
                predict,
                self.refs,
                self.cfg,
                WEIGHTED_VARIANTS[name],
                3,
                False,
            )
            search.initialize(self.refs.training, float("inf"))
            self.assertNotIn("fixed", search.domain.fields)
            self.assertTrue(
                all(c.values["fixed"] == self.x["fixed"] for c in search.population)
            )
            starts.append(search)
        a, b = starts
        np.testing.assert_array_equal(a.positions, b.positions)
        self.assertEqual([c.key for c in a.population], [c.key for c in b.population])
        self.assertEqual(a.ledger.rows, b.ledger.rows)

    def test_penalty_counts_remaining_violations(self):
        self.ds.coupled_checks = [
            lambda x, z: [dict(category="coupled")] if z["a"] > z["b"] else []
        ]
        raw = self.x | dict(n="C", a=1)
        penalty = self.evaluator(variant="Penalty-GWO")
        hard = self.evaluator(variant="FA-GWO")
        scored = penalty.evaluate(raw, "gwo")
        rejected = hard.evaluate(raw, "gwo")
        self.assertEqual(scored.violations, 2)
        self.assertAlmostEqual(scored.rank[-1], scored.score.total + 20)
        self.assertIsNone(penalty.best)
        self.assertEqual(penalty.ledger.rows["search"], 1)
        self.assertEqual(rejected.values["n"], self.x["n"])
        self.assertIsNone(rejected.score)
        self.assertEqual(hard.ledger.rows["search"], 0)

    def test_continuous_restoration_margin(self):
        ev = self.evaluator(lambda rows: ([0.8], None), lambda_man=0, lambda_spar=0)
        anchor = ev.evaluate(self.x | dict(a=0.1), "gwo")
        moves = list(poll(self.domain, anchor.values, 0.1, self.rng))
        home = [m for m in moves if m.values == self.x]
        self.assertEqual(len(home), 1)
        candidate = ev.evaluate(home[0].values, "aps", anchor)
        cfg = replace(self.cfg, sufficient_decrease_coefficient=2)
        self.assertFalse(sufficient(candidate, anchor, home[0].kind, 0.1, cfg))
        self.assertTrue(sufficient(candidate, anchor, home[0].kind, 0.05, cfg))

    def test_accepted_retired_record_is_not_polled_again(self):
        ev = self.evaluator(lambda rows: ([0.8], None))
        aps = PatternSearch(self.domain, self.cfg, self.rng)
        retired = ev.evaluate(self.x, "gwo")
        aps.retired.add(retired.key)
        aps.begin(ev.evaluate(self.x | dict(a=0.4), "gwo"))
        self.assertIs(aps.advance(ev), retired)
        self.assertIsNone(aps.pending)
        self.assertIsNone(aps.anchor)
        self.assertEqual(aps.reason, "already_retired")

    def test_normalized_refinement_pair(self):
        self.g.specs["b"]["bounds"] = (0, 10)
        anchor = self.x | dict(a=0.5, b=5)
        moves = [
            m.values
            for m in poll(self.domain, anchor, 0.05, self.rng)
            if m.kind == "refinement"
        ]
        offsets = np.array([[z["a"] - 0.5, (z["b"] - 5) / 10] for z in moves])
        np.testing.assert_allclose(offsets[0], -offsets[1], atol=1e-15)
        self.assertAlmostEqual(np.linalg.norm(offsets[0]), 0.05)
        self.assertFalse(any(self.g.changed(anchor, z)[2:] for z in moves))

    def test_default_ablation_limits(self):
        cfg = Settings.load()
        expected = {
            "Penalty-GWO": (True, False, False),
            "FA-GWO": (False, False, False),
            "FA-GWO-APS-NoPrune": (False, True, False),
            "FA-GWO-APS": (False, True, True),
        }
        self.assertEqual(WEIGHTED_VARIANTS, expected)
        for name, components in WEIGHTED_VARIANTS.items():
            limits = cfg.limits(components.restoration)
            self.assertEqual(limits["search"], 6000 if name == "FA-GWO-APS" else 7500)
            self.assertEqual(sum(limits.values()), 7500)

    def test_interruption_preserves_pending_poll(self):
        ev = self.evaluator(generation_budget=3)
        aps = PatternSearch(self.domain, self.cfg, self.rng)
        aps.begin(ev.evaluate(self.x | dict(a=0.5), "gwo"))
        aps.advance(ev)  # Restoration uses the final uncached search row.
        self.assertEqual(ev.ledger.rows["search"], 2)
        pending = aps.pending
        with self.assertRaises(PhaseLimit):
            aps.advance(ev)
        status = aps.stop("search_budget")
        self.assertEqual(status["incomplete"], 1)
        self.assertIs(aps.pending, pending)
        self.assertEqual(aps.counts["contractions"], 0)
        self.assertEqual(aps.mesh, self.cfg.initial_mesh)
