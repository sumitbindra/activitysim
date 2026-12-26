"""Whether the model responds the way sensitivity.yaml's ``expect`` says it should.

A rule is judged by the runs in which only its input changes. A model can match today's
numbers and still go the wrong way when an input changes, so calibration alone can't tell.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .report import Curves, movement
from .settings import SensitivityConfig, SensitivityExpectation

AS_EXPECTED, WRONG_WAY, BOTH_WAYS = "as expected", "wrong way", "both ways"
NO_RESPONSE, NOT_KNOWN = "no response", "not known"
LEAST = 0.01  # a smaller change, as a share of today's value, counts as no response
WANTED = {"up": "rises", "not down": "rises", "down": "falls", "not up": "falls"}


@dataclass
class Verdict:
    """What came of one rule."""

    rule: SensitivityExpectation
    output: str
    result: str
    does: str = ""
    """rises, falls, or one after the other."""
    ends: tuple[float, float] | None = None
    """The output at the input's lowest and highest value."""
    size: float | None = None
    """The elasticity, if the rule has a range for it."""
    look_at: list = field(default_factory=list)
    """The steps, with their coefficients that this input has to do with (formulas.py)."""

    @property
    def key(self) -> tuple[str, str, str]:
        """What tells it from the other rules."""
        return self.rule.when, self.output, self.rule.goes

    @property
    def holds(self) -> bool:
        return self.result == AS_EXPECTED

    @property
    def size_fits(self) -> bool | None:
        if self.rule.elasticity is None or self.size is None:
            return None
        low, high = self.rule.elasticity
        return low <= self.size <= high

    def __str__(self) -> str:
        r = self.rule
        text = f"as {r.when} goes up, expected: {r.says(self.output)}. {self.result.capitalize()}"
        if self.ends:
            text += f" ({self.ends[0]:.4g} to {self.ends[1]:.4g})"
        if self.size_fits is False:
            text += f", and its size, {self.size:.2f}, is outside {r.elasticity[0]:g} to {r.elasticity[1]:g}"
        return text


def judge(config: SensitivityConfig, plan: pd.DataFrame, results: pd.DataFrame) -> list[Verdict]:
    """Every rule, for each number that its output gives."""
    curves, found = Curves(config, plan, results), []
    for rule in config.expect:
        outputs = [c for c in results if c == rule.then or c.startswith(f"{rule.then}: ")]
        found += [_one(rule, o, curves) for o in outputs]
        if not outputs:  # one group of several, that no run has
            found.append(Verdict(rule, rule.then, NOT_KNOWN))
    return found


def _one(rule: SensitivityExpectation, output: str, curves: Curves) -> Verdict:
    x, y = curves.get(rule.when, output)
    today, size = curves.config.inputs[rule.when].default, None
    if len(y) < 2 or today not in x:
        return Verdict(rule, output, NOT_KNOWN)
    now, does = y[x.index(today)], movement(y)
    if np.ptp(y) <= LEAST * abs(now):
        result = AS_EXPECTED if rule.goes.startswith("not ") else NO_RESPONSE
    elif does == WANTED[rule.goes]:
        result = AS_EXPECTED
    else:
        result = BOTH_WAYS if "then" in does else WRONG_WAY
    if rule.elasticity is not None:
        near = curves.config.inputs[rule.when].near_today()
        if near in x and now > 0 and y[x.index(near)] > 0:
            size = float(np.log(y[x.index(near)] / now) / np.log(near / today))
    return Verdict(rule, output, result, does, (float(y[0]), float(y[-1])), size)


def table(verdicts: list[Verdict]) -> pd.DataFrame:
    """expectations.csv."""
    return pd.DataFrame(
        [
            {
                "when": v.rule.when,
                "then": v.output,
                "goes": v.rule.goes,
                "result": v.result,
                "at_lowest": v.ends[0] if v.ends else None,
                "at_highest": v.ends[1] if v.ends else None,
                "elasticity": v.size,
                "elasticity_from": v.rule.elasticity[0] if v.rule.elasticity else None,
                "elasticity_to": v.rule.elasticity[1] if v.rule.elasticity else None,
            }
            for v in verdicts
        ]
    )
