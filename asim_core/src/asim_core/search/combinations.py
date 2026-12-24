"""One combination of coefficients: does the model respond as it should with it?

The coefficients can't be judged with the constants as they are. With other
coefficients the model gives other mode shares, and how much a mode's share changes
depends on how large it is. So for every combination the constants are reset first,
until the model gives today's shares again, as a calibration does. Then each change
that a rule is about is made, alone, with the constants left where they are.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..sensitivity.execution import Runner
from ..sensitivity.settings import SensitivityExpectation
from .settings import FURTHEST, SearchConfig


@dataclass
class Limit:
    """What the model is judged by: a number that one combination gives, and where it has to be."""

    name: str
    low: float
    high: float

    def __str__(self) -> str:
        if np.isinf(self.low) or np.isinf(self.high):
            return f"below {self.high:g}" if np.isinf(self.low) else f"above {self.low:g}"
        return f"{self.low:g} to {self.high:g}"

    def holds(self, value: float) -> bool:
        return self.low <= value <= self.high


def steps(config: SearchConfig, rule: SensitivityExpectation) -> list[tuple[str, float, float, bool]]:
    """What a rule is judged by: a name, from how many times today's value, to how many, and if its size counts.
    The size is from today to each change. With several changes the direction also has to hold from each to the
    next, or a response that turns around halfway would pass."""
    name, times = f"{rule.then} with {rule.when}", config.changes[rule.when].times
    if len(times) == 1:
        return [(name, 1.0, times[0], True)]
    return ([(f"{name} x{t:g}", 1.0, t, True) for t in times]
            + [(f"{name} x{a:g} to x{b:g}", a, b, False) for a, b in itertools.pairwise(times)])


def limits(config: SearchConfig) -> list[Limit]:
    """The size of each response, in percent for each percent, and today's outputs that no constant moves."""
    found, moved = [], {c.moves for c in config.constants.values()}
    for e in config.expect:
        way = (-np.inf, 0) if e.goes in ("down", "not up") else (0, np.inf)
        found += [Limit(name, *(e.elasticity or way if size_counts else way))
                  for name, _, _, size_counts in steps(config, e)]
    return found + [Limit(name, t.value - t.within, t.value + t.within)
                    for name, t in config.today.items() if name not in moved]


@dataclass
class Combination:
    coefficients: dict[str, float]
    constants: dict[str, float]
    today: dict[str, float] = field(default_factory=dict)
    """Every output, with the constants as they were left."""
    measured: dict[str, float] = field(default_factory=dict)
    """By the name of each limit."""
    folder: str = ""
    """The run with these coefficients and constants, and nothing changed: its files are the model's."""
    resets: int = 0
    matches: bool = False
    """Whether every constant's output is close enough to today's."""
    problem: str = ""


class _Resets:
    """How far to move each constant. A logit model's own arithmetic says: by the log of how many times too low
    its share is, next to the share of everything that no constant moves. But that is for one group of people who
    are all alike. With many groups a share moves less than that, so the second time each constant goes further,
    by as much as it fell short the first time."""

    def __init__(self, config: SearchConfig):
        self.moves = {name: c.moves for name, c in config.constants.items()}
        groups = np.array([c.group for c in config.constants.values()])
        self.together = groups[:, None] == groups  # by constant, those whose shares are of the same whole
        self.wanted = self._levels({m: config.today[m].value for m in self.moves.values()})
        self.last: tuple[np.ndarray, np.ndarray] | None = None

    def _levels(self, values: dict[str, float]) -> np.ndarray:
        shares = np.maximum([values[m] for m in self.moves.values()], 1e-6)
        return np.log(shares / np.maximum(1 - self.together @ shares, 1e-6))

    def next(self, constants: dict[str, float], values: dict[str, float]) -> dict[str, float]:
        now, at = self._levels(values), np.array([constants[n] for n in self.moves])
        effect = np.ones(len(at))  # of 1 more of each constant
        if self.last is not None:
            moved = at - self.last[0]
            far = np.abs(moved) > 0.02  # less than that, and the rest is chance
            effect[far] = np.clip((now - self.last[1])[far] / moved[far], 0.3, 1.5)
        self.last = at, now
        to = np.clip(at + (self.wanted - now) / effect, -FURTHEST, FURTHEST)
        return {n: round(float(v), 4) for n, v in zip(self.moves, to, strict=True)}


def raised(inputs: dict, name: str, times: float) -> float:
    """The value of what a rule is about, once it is changed."""
    return float(f"{inputs[name].default * times:.6g}")


def try_out(config: SearchConfig, runner: Runner, coefficients: dict, constants: dict) -> Combination:
    """Reset the constants, from these on, and make each change."""
    inputs = runner.config.inputs
    as_is = {name: inputs[name].default for name in config.changes}
    c, resets = Combination(coefficients, dict(constants)), _Resets(config)
    for c.resets in range(config.runs.resets + 1):
        run = runner.measure({**coefficients, **c.constants, **as_is})
        c.today, c.folder, c.problem = run["values"], run["folder"], run["problem"]
        if c.problem:
            return c
        off = [abs(c.today[k.moves] - config.today[k.moves].value) / config.today[k.moves].within
               for k in config.constants.values()]
        c.matches = max(off, default=0) <= 1
        if c.matches or c.resets == config.runs.resets:
            break
        c.constants = resets.next(c.constants, c.today)
    changed = {}
    for name in dict.fromkeys(e.when for e in config.expect):
        changed[name, 1.0] = c.today
        for times in config.changes[name].times:
            run = runner.measure({**coefficients, **c.constants, **as_is, name: raised(inputs, name, times)})
            if run["problem"]:
                c.problem = run["problem"]
                return c
            changed[name, times] = run["values"]
    for e in config.expect:
        for name, a, b, _ in steps(config, e):
            now, then = (changed[e.when, times].get(e.then, 0.0) for times in (a, b))
            c.measured[name] = float(np.log(then / now) / np.log(b / a)) if now > 0 and then > 0 else np.nan
    c.measured |= {limit.name: c.today[limit.name] for limit in limits(config) if limit.name not in c.measured}
    return c
