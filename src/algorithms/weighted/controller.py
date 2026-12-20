"""Asynchronous three-leader proposals and adaptive operator credits."""

from collections import Counter
from heapq import nsmallest

import numpy as np

from .config import Settings


def leaders(population: list) -> list[int]:
    return nsmallest(3, range(len(population)), key=lambda i: (population[i].rank, i))


def move(wolf: np.ndarray, guides: np.ndarray, a: float, rng) -> np.ndarray:
    draws = rng.random((3, len(wolf), 2))
    A = 2 * a * draws[:, :, 0] - a
    C = 2 * draws[:, :, 1]
    return (guides - A * np.abs(C * guides - wolf)).mean(axis=0).clip(0, 1)


class Controller:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.updates = Counter()
        self.accepted = Counter()
        self.path = []
        self.credits = dict.fromkeys(("aps", "gwo"), cfg.initial_operator_credit)

    def probabilities(self, aps: bool = True) -> tuple[float, float, float]:
        c = self.cfg
        floor = c.minimum_operator_probability
        local = (
            floor
            + (1 - 2 * floor)
            * self.credits["aps"]
            / (sum(self.credits.values()) + c.credit_epsilon)
            if aps
            else 0.0
        )
        return (
            c.restart_probability,
            (1 - c.restart_probability) * local,
            (1 - c.restart_probability) * (1 - local),
        )

    def choose(self, rng, aps: bool) -> str:
        restart, local, _ = self.probabilities(aps)
        draw = rng.random()
        if draw < restart:
            return "restart"
        return "aps" if draw < restart + local else "gwo"

    def update(self, operator: str, accepted: bool):
        if operator in self.credits:
            gamma = self.cfg.credit_learning_rate
            self.credits[operator] = (1 - gamma) * self.credits[operator] + gamma * int(
                accepted
            )

        self.updates[operator] += 1
        self.accepted[operator] += int(accepted)
        count = self.updates.total()
        if count == 1 or count % 50 == 0:
            self.path.append((count, self.credits["gwo"], self.credits["aps"]))
