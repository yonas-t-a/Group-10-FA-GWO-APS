"""Adapter to the official NICEx sparsity search on original semantic columns."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

REVISION = "0122ec374f388bce2f3556e0afa185ba603722e3"
CONFIG = dict(
    optimization="sparsity",
    justified_cf=True,
    distance_metric="HEOM",
    num_normalization="minmax",
)
CONFIG_ID = f"NICEx-{REVISION[:12]}-sparsity-justified-minmax"


def official_nice():
    # Upstream setup.py requires older pandas/numpy. Import the exact source
    # checkout to preserve the environment that serialized the six pipelines.
    checkout = Path(__file__).resolve().parents[2] / ".upstream" / "NICE"
    if not checkout.is_dir():
        raise RuntimeError(
            "Run ./reproduce.sh setup to install the pinned NICE checkout"
        )

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(checkout), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != REVISION or git(
        "status", "--porcelain", "--", "nice"
    ):
        raise RuntimeError("Expected unmodified NICE source at " + REVISION)
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    import nice

    if Path(nice.__file__).resolve().parent != checkout / "nice":
        raise RuntimeError("Another nice package was imported before the pinned source")
    return nice.NICE


class NiceSparsity:
    def __init__(self, dataset):
        self.train = dataset.train
        self.labels = dataset.train_labels
        self.names = dataset.g.names
        self.categorical = [
            i for i, n in enumerate(self.names) if dataset.g.specs[n].get("levels")
        ]
        self.numeric = [i for i in range(len(self.names)) if i not in self.categorical]

    def probabilities(self, predict):
        def callback(rows: np.ndarray) -> np.ndarray:
            frame = pd.DataFrame(rows, columns=self.names).infer_objects()
            favorable, _ = predict(frame)
            # Upstream argmax chooses the first class at ties.
            return np.column_stack([favorable, 1 - favorable])

        return callback

    def prepare(self, predict):
        return official_nice()(
            predict_fn=self.probabilities(predict),
            X_train=self.train.to_numpy(dtype=object, copy=True),
            y_train=1 - self.labels.to_numpy(),
            cat_feat=self.categorical,
            num_feat=self.numeric,
            **CONFIG,
        )

    def generate(self, predict, state, factual: dict, requested: int, seed: int):
        # NICE is deterministic and produces one alternative per explanation.
        state.data.predict_fn = self.probabilities(predict)
        x = np.array([[factual[n] for n in self.names]], dtype=object)
        cf = state.explain(x, target_class=[0])
        yield {"values": dict(zip(self.names, cf[0], strict=True))}
