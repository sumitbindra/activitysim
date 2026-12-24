"""Rules out the coefficients that can't work, and picks the next ones to try.

A meta-model (a smooth surface through the runs) estimates what the model would give
anywhere between the limits, and how far off that estimate could be. A combination is
ruled out only when the estimate is on the wrong side of a limit by more than the
meta-model's own error can explain, so a rough meta-model rules out little. Each
round adds runs in what is left, where the next meta-model is then closer. What one
run is off by chance isn't part of that error: a limit is for what the model gives,
and an average of many runs would be close to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from ..sensitivity.meta_model import _Formula
from .combinations import Combination, Limit
from .settings import SearchConfig

SURE = 3.0  # ruled out: this many times the meta-model's error beyond a limit
POINTS = 20_000
ENOUGH = 2_000  # with fewer points left, look again inside the box that they are in


class Ranges:
    """The coefficients' ranges, as 0 to 1. For one that multiplies what the model has, half as much is as large
    a step as twice as much."""

    def __init__(self, config: SearchConfig):
        self.names = list(config.coefficients)
        self.factors = np.array([c.is_factor for c in config.coefficients.values()])
        self.low = self._even(np.array([[c.min for c in config.coefficients.values()]], dtype=float))[0]
        self.high = self._even(np.array([[c.max for c in config.coefficients.values()]], dtype=float))[0]

    def _even(self, values: np.ndarray) -> np.ndarray:
        """On the scale on which the steps are equal."""
        return np.where(self.factors, np.log(np.where(self.factors, values, 1.0)), values)

    def shares(self, coefficients: list[dict]) -> np.ndarray:
        values = np.array([[c[n] for n in self.names] for c in coefficients], dtype=float).reshape(-1, len(self.names))
        return (self._even(values) - self.low) / (self.high - self.low)

    def table(self, shares: np.ndarray) -> np.ndarray:
        rows = self.low + shares * (self.high - self.low)
        return np.where(self.factors, np.exp(np.where(self.factors, rows, 0.0)), rows)

    def values(self, shares: np.ndarray) -> list[dict]:
        return [{n: float(f"{v:.4g}") for n, v in zip(self.names, row, strict=True)} for row in self.table(shares)]


@dataclass
class Left:
    """What hasn't been ruled out: points spread evenly over it, and its share of the start."""

    points: np.ndarray
    share: float
    against: dict[str, float]
    """By limit, the share of the start that it alone rules out."""


class Narrowing:
    def __init__(self, config: SearchConfig, limits: list[Limit]):
        self.config, self.limits, self.ranges = config, limits, Ranges(config)
        self.formulas: dict[str, _Formula | None] = {}

    def learn(self, tried: list[Combination]) -> None:
        """Make the meta-model again, from every combination so far."""
        ran = [c for c in tried if not c.problem]
        x = self.ranges.shares([c.coefficients for c in ran])
        for limit in self.limits:
            y = np.array([c.measured[limit.name] for c in ran])
            known = np.isfinite(y)
            usable = known.sum() >= 2 * x.shape[1] and np.ptp(y[known]) > 0
            self.formulas[limit.name] = _Formula(x[known], y[known], self.config.random_seed) if usable else None

    def estimate(self, points: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        return self.formulas[name].with_error(points)

    def _against(self, points: np.ndarray) -> np.ndarray:
        """For each point and limit, how far it is on the wrong side, in errors of the meta-model."""
        out = np.zeros((len(points), len(self.limits)))
        for k, limit in enumerate(self.limits):
            if self.formulas[limit.name] is not None:
                y, error = self.estimate(points, limit.name)
                out[:, k] = np.maximum(np.maximum(limit.low - y, y - limit.high), 0) / np.maximum(error, 1e-12)
        return out

    def left(self) -> Left:
        d = len(self.ranges.names)
        low, high, first = np.zeros(d), np.ones(d), None
        for again in range(8):
            draw = qmc.LatinHypercube(d, seed=self.config.random_seed + again).random(POINTS)
            points = low + draw * (high - low)
            against = self._against(points)
            if first is None:
                first = {limit.name: float((against[:, k] > SURE).mean()) for k, limit in enumerate(self.limits)}
            keep = (against <= SURE).all(axis=1)
            share = float(np.prod(high - low) * keep.mean())
            if not keep.any() or keep.sum() >= ENOUGH:
                break
            edge = 0.05 * (high - low)
            low, high = (np.maximum(points[keep].min(axis=0) - edge, 0),
                         np.minimum(points[keep].max(axis=0) + edge, 1))
        return Left(points[keep], share, first)

    def spread(self, points: np.ndarray, n: int, tried: np.ndarray) -> list[dict]:
        """n of the points, each as far as can be from the others and from those tried already."""
        far = np.full(len(points), np.inf)
        for t in tried:
            far = np.minimum(far, np.linalg.norm(points - t, axis=1))
        if not len(tried):
            far = -np.linalg.norm(points - points.mean(axis=0), axis=1)  # the first one in the middle
        chosen = []
        for _ in range(min(n, len(points))):
            k = int(np.argmax(far))
            chosen.append(points[k])
            distance = np.linalg.norm(points - points[k], axis=1)
            far = np.minimum(far, distance) if len(tried) or len(chosen) > 1 else distance
        return self.ranges.values(np.array(chosen))

    def first(self, n: int) -> list[dict]:
        """The first round: spread evenly over the whole ranges."""
        return self.ranges.values(qmc.LatinHypercube(len(self.ranges.names), seed=self.config.random_seed,
                                                     optimization="random-cd").random(n))

    def constants(self, tried: list[Combination], wanted: list[dict]) -> list[dict]:
        """Where to start each constant: as the combinations so far had them once they matched today."""
        done = [c for c in tried if c.matches and not c.problem]
        names = list(self.config.constants)
        if len(done) < 2 * len(self.ranges.names) + 2 or not names:
            return [dict.fromkeys(names, 0.0) for _ in wanted]
        x, new = self.ranges.shares([c.coefficients for c in done]), self.ranges.shares(wanted)
        columns = {}
        for name in names:
            y = np.array([c.constants[name] for c in done])
            columns[name] = (_Formula(x, y, self.config.random_seed)(new) if np.ptp(y) > 0
                             else np.full(len(new), y[0]))
        return [{n: round(float(columns[n][k]), 4) for n in names} for k in range(len(wanted))]
