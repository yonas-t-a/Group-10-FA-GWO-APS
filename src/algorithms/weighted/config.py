import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULTS = Path(__file__).resolve().parents[3] / "configs/fa_gwo_aps.json"


@dataclass(frozen=True)
class Settings:
    lambda_man: float
    lambda_spar: float
    knn_k: int
    threshold: float
    population_size: int
    initial_a: float
    restart_probability: float
    initial_operator_credit: float
    minimum_operator_probability: float
    credit_learning_rate: float
    credit_epsilon: float
    initial_mesh: float
    maximum_mesh: float
    minimum_mesh: float
    mesh_expansion_factor: float
    mesh_contraction_factor: float
    sufficient_decrease_coefficient: float
    discrete_acceptance_tolerance: float
    generation_budget: int
    search_budget_fraction: float
    proposal_limit_multiplier: int
    reference_initialization_count: int
    maximum_initialization_attempts: int
    random_seed: int
    constraint_penalty: float
    validity_penalty: float

    @classmethod
    def load(cls, path: Path = DEFAULTS, **overrides):
        return cls(**(json.loads(path.read_text()) | overrides))

    def __post_init__(self):
        for field in fields(self):
            v = getattr(self, field.name)
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError(field.name)
            if field.type is int and type(v) is not int:
                raise ValueError(field.name)
        if (
            self.population_size < 3
            or min(
                self.knn_k,
                self.generation_budget,
                self.proposal_limit_multiplier,
                self.maximum_initialization_attempts,
            )
            < 1
        ):
            raise ValueError("Invalid count or budget")
        if self.reference_initialization_count > self.maximum_initialization_attempts:
            raise ValueError("Reference attempts exceed initialization limit")
        if not (
            0 < self.threshold <= 1
            and self.restart_probability < 1
            and self.minimum_operator_probability <= 0.5
            and 0 < self.credit_learning_rate <= 1
            and 0 < self.initial_operator_credit <= 1
            and 0 < self.search_budget_fraction < 1
        ):
            raise ValueError("Invalid threshold, credit, probability or allocation")
        if not (
            0 < self.minimum_mesh <= self.initial_mesh <= self.maximum_mesh <= 1
            and self.mesh_expansion_factor > 1
            and self.mesh_contraction_factor == 0.5
        ):
            raise ValueError("Invalid mesh schedule")
        if (
            min(
                self.initial_a,
                self.credit_epsilon,
                self.sufficient_decrease_coefficient,
                self.constraint_penalty,
                self.validity_penalty,
            )
            <= 0
        ):
            raise ValueError("Coefficients and penalties must be positive")

    def limits(self, prune: bool) -> dict[str, int]:
        search = (
            math.floor(self.search_budget_fraction * self.generation_budget)
            if prune
            else self.generation_budget
        )
        return {"search": search, "refine": self.generation_budget - search}
