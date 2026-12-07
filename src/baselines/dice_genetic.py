"""Official DiCE genetic search with the shared, metered sklearn prediction interface."""

from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".upstream/dice"))
import dice_ml
from dice_ml.explainer_interfaces.dice_genetic import DiceGenetic

REVISION = "8a3aea404f857fa599bfa7da663d94823b674688"
CONFIG_ID = f"dice-ml-0.12-{REVISION[:12]}-genetic"
MISSING = "__DICE_MISSING__"


class SemanticClassifier:
    classes_ = np.array([0, 1])

    def __init__(self, adapter, predict):
        self.adapter = adapter
        self.callback = predict

    def predict_proba(self, frame):
        p, _ = self.callback(self.adapter.decode(frame))
        return np.column_stack([1 - p, p])

    def predict(self, frame):
        return self.callback(self.adapter.decode(frame))[1]


class DiceGeneticAdapter:
    def __init__(self, dataset):
        self.ds = dataset
        self.names = dataset.g.names
        self.levels = {
            n: {str(v): v for v in s["levels"]}
            for n, s in dataset.g.specs.items()
            if s.get("levels")
        }
        self.numeric = [n for n in self.names if n not in self.levels]
        self.mutable = [n for n, s in dataset.g.specs.items() if not s["immutable"]]

    def encode(self, frame):
        df = frame[self.names].copy()
        for n in self.levels:
            if self.ds.name == "loan_scm" and n == "gender":
                # SCM replay can represent the same binary code as 1.0 or 0.0.
                if not df[n].isin([0, 1]).all():
                    raise ValueError("Unknown Loan SCM gender code")
                df[n] = df[n].astype(int)
            df[n] = df[n].astype("string").fillna(MISSING).astype(object)
        return df

    def decode(self, frame):
        df = frame[self.names].copy()
        for n, levels in self.levels.items():
            values = df[n].astype(object)
            if not values.isin([*levels, MISSING]).all():
                raise ValueError(f"Unknown DiCE category in {n}")
            df[n] = values.map(levels)
        return df

    def explainer(self, predict):
        train = self.encode(self.ds.train)
        train["target"] = self.ds.train_labels
        precision = {n: self.ds.g.specs[n]["precision"] for n in self.numeric}
        data = dice_ml.Data(
            dataframe=train,
            continuous_features=self.numeric,
            continuous_features_precision=precision,
            outcome_name="target",
        )
        model = dice_ml.Model(
            model=SemanticClassifier(self, predict), backend="sklearn"
        )
        engine = dice_ml.Dice(data, model, method="genetic")
        if not isinstance(engine, DiceGenetic):
            raise TypeError("Expected official genetic explainer")
        return engine

    def prepare(self, predict):
        engine = self.explainer(predict)
        # This native initializer depends only on training data, model and target class.
        # Charge its actual model calls to preparation, outside the factual search budget.
        donors = engine.build_KD_tree(
            engine.data_interface.data_df.copy(), None, 1, engine.predicted_outcome_name
        )

        def prepared_tree(data, desired_range, desired_class, outcome):
            if (
                desired_class != 1
                or desired_range is not None
                or outcome != engine.predicted_outcome_name
            ):
                raise ValueError("Prepared donor tree is specific to favorable class 1")
            return donors

        engine.build_KD_tree = prepared_tree
        return engine

    def arguments(self, engine, factual, requested):
        ranges = {}
        for n, s in self.ds.g.specs.items():
            if n in self.levels:
                observed = set(engine.labelencoder[n].classes_)
                allowed = s["levels"]
                if s.get("transitions"):
                    allowed = [factual[n], *s["transitions"].get(factual[n], [])]
                ranges[n] = [str(v) for v in allowed if str(v) in observed]
                if pd.isna(factual[n]) and n not in self.mutable:
                    ranges[n] = [MISSING]
            else:
                ranges[n] = list(s["bounds"])
        return dict(
            desired_class=1,
            total_CFs=requested,
            features_to_vary=self.mutable,
            permitted_range=ranges,
            stopping_threshold=self.ds.cfg.threshold,
        )

    def generate(self, predict, state, factual, requested, seed):
        state.model.model.callback = predict
        py_state, np_state = random.getstate(), np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            result = state.generate_counterfactuals(
                self.encode(pd.DataFrame([factual])),
                **self.arguments(state, factual, requested),
            )
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
        frame = result.cf_examples_list[0].final_cfs_df
        if frame is not None:
            for row in self.decode(frame).to_dict("records"):
                yield {"values": row}
