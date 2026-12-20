"""Names used by the frozen ablation checkpoints and FA-GWO-APS implementation."""

from typing import NamedTuple

VARIANT_LABELS = {
    "fixed": "Fixed operator probabilities",
    "aps": "Pattern search only",
    "random": "Random restart search",
    "no_prune": "Without deletion cleanup",
}


class Components(NamedTuple):
    penalty: bool
    aps: bool
    restoration: bool


WEIGHTED_VARIANTS = {
    "Penalty-GWO": Components(True, False, False),
    "FA-GWO": Components(False, False, False),
    "FA-GWO-APS-NoPrune": Components(False, True, False),
    "FA-GWO-APS": Components(False, True, True),
}
