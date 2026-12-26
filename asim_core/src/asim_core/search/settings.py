"""The settings in search.yaml.

An address, an output and a rule are written as in sensitivity.yaml. The row of an
address can stand for several, with ``*``: ``walk_ASC_*``.
"""

from __future__ import annotations

import csv
import fnmatch
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError, field_validator, model_validator

from ..sensitivity.inputs import NOTHING
from ..sensitivity.settings import (
    NEAR,
    SensitivityAddress,
    SensitivityConfig,
    SensitivityExpectation,
    SensitivityInput,
    SensitivityOutput,
    SensitivityRunSettings,
    SensitivityScope,
    _Settings,
)
from ..spec.legacy import find_config_file, read_settings

SEARCH_SETTINGS_FILE_NAME = "search.yaml"
FURTHEST = 50.0  # no constant moves further than this: beyond it, a mode is chosen always or never


class SearchRunSettings(_Settings):
    """How many times to run the model, and how."""

    rounds: int = Field(default=3, ge=1)
    combinations: int | None = Field(default=None, ge=4)
    """Combinations of coefficients in each round. If not given, 8 for each coefficient."""

    resets: int = Field(default=5, ge=0)
    """The most times that the constants are reset for one combination."""

    at_once: int = Field(default=1, ge=1)
    """Combinations at the same time. Each needs the memory of a normal run."""

    start_after: str | None = None
    """A step that comes before everything that the coefficients and constants change. The
    model runs up to it once, and once with each of the changes, and every run starts there.
    The search first checks that they change nothing up to it, and stops if they do."""


class _Addressed(_Settings):
    address: SensitivityAddress | list[SensitivityAddress]
    desc: str = ""

    @field_validator("address", mode="after")
    @classmethod
    def always_a_list(cls, v):
        return v if isinstance(v, list) else [v]


class SearchCoefficient(_Addressed):
    """A coefficient to look for, or several that move together. What the model has is
    multiplied by a number from min to max. With ``change: set`` in the address the number
    is the coefficient itself, and with ``change: add`` it is added, so it can change sign."""

    min: float
    max: float

    @property
    def change(self) -> str:
        return self.address[0].change

    @property
    def is_factor(self) -> bool:
        """Half as much is then as large a step as twice as much."""
        return self.change in ("multiply", "divide")

    def furthest_from(self, value: float) -> float:
        """The end of the range that is the largest step from this value."""
        if self.is_factor:
            return self.max if self.max * self.min > value**2 else self.min
        return self.max if self.max + self.min > 2 * value else self.min

    @field_validator("address", mode="before")
    @classmethod
    def multiplied_if_not_said(cls, v):
        return [{"change": "multiply", **a} if isinstance(a, dict) else a for a in (v if isinstance(v, list) else [v])]

    @model_validator(mode="after")
    def check_range(self):
        if len({a.change for a in self.address}) > 1:
            raise ValueError("its addresses need the same change")
        if not self.min < self.max:
            raise ValueError("min must be below max")
        if self.is_factor and self.min <= 0:
            raise ValueError("min must be above 0. For a coefficient that can change sign, give change: set")
        own = NOTHING.get(self.change)  # for set, it is looked up in the model's file
        if own is not None and not self.min <= own <= self.max:
            raise ValueError(f"the range has to include {own:g}, the value the model has")
        return self


class SearchConstant(_Addressed):
    """A constant, or several that move together, that is reset for every combination so
    that an output matches its value today. The number is added to what the model has."""

    moves: str
    """The output: the share of a mode or group. It goes up with the constant."""

    group: str = ""
    """Shares of another whole than the others need a name here: the modes of work tours,
    say, next to those of school tours."""


class SearchChange(_Addressed):
    """What a rule is about."""

    times: float | list[float] = Field(default_factory=lambda: [1 + NEAR])
    """What today's value is multiplied by. An elasticity is then between the two. With
    several, a rule has to hold at each, and from each to the next."""

    @field_validator("times", mode="after")
    @classmethod
    def check_times(cls, v):
        v = v if isinstance(v, list) else [v]
        if 1 in v:
            raise ValueError("1 changes nothing")
        if not v or min(v) <= 0 or len(set(v)) < len(v):
            raise ValueError("needs numbers above 0, each different")
        if min(v) < 1 < max(v):
            raise ValueError("give either numbers above 1 or numbers below 1: a rule is followed away from today")
        return sorted(v, key=lambda t: abs(t - 1))


class SearchToday(_Settings):
    """What an output has to be with the model as it is."""

    value: float
    within: float = Field(gt=0)
    """How close is close enough: about the error of the survey that value is from."""


class SearchConfig(_Settings):
    """Top-level settings of the search."""

    enable: bool = False
    scope: SensitivityScope = SensitivityScope(name="Search")
    settings: dict[str, Any] = {}
    """Settings for every run, on top of the model's settings.yaml, such as a smaller
    households_sample_size."""

    runs: SearchRunSettings = SearchRunSettings()
    random_seed: int = 1234
    coefficients: dict[str, SearchCoefficient] = {}
    constants: dict[str, SearchConstant] = {}
    changes: dict[str, SearchChange] = {}
    """What the rules are about: each is made alone."""

    outputs: dict[str, SensitivityOutput] = {}
    today: dict[str, SearchToday] = {}
    expect: list[SensitivityExpectation] = []

    @property
    def each_round(self) -> int:
        return self.runs.combinations or 8 * len(self.coefficients)

    @model_validator(mode="after")
    def check_names(self):
        if not self.enable:
            return self
        if not self.coefficients:
            raise ValueError("needs at least one of coefficients")
        moved = [c.moves for c in self.constants.values()]
        if not self.expect and not set(self.today) - set(moved):
            raise ValueError("nothing to judge the coefficients by: it needs expect, or an output in today "
                             "that no constant moves")
        names = [*self.coefficients, *self.constants, *self.changes, *self.outputs]
        if both := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"the same name twice: {both}")
        for name in self.today:
            if name.split(": ")[0] not in self.outputs:
                raise ValueError(f"today: there is no output {name}")
        for name, c in self.constants.items():
            if c.moves not in self.today:
                raise ValueError(f"{name} moves {c.moves}, which has no value in today")
            if moved.count(c.moves) > 1:
                raise ValueError(f"two constants move {c.moves}: put their addresses in one")
            if not 0 < self.today[c.moves].value < 1:
                raise ValueError(f"{name} moves {c.moves}, which has to be a share, between 0 and 1")
        for group in {c.group for c in self.constants.values()}:
            if sum(self.today[c.moves].value for c in self.constants.values() if c.group == group) >= 1:
                raise ValueError(f"the shares that the constants{f' of {group}' if group else ''} move add up to 1 or "
                                 "more: leave one out, as the one that the others are measured against, or give "
                                 "shares of different wholes a group")
        for e in self.expect:
            if e.when not in self.changes:
                raise ValueError(f"expect: there is no {e.when} in changes")
            if e.then.split(": ")[0] not in self.outputs:
                raise ValueError(f"expect: there is no output {e.then}")
        return self

    def as_inputs(self, model) -> SensitivityConfig:
        """The same, as inputs and outputs of the sensitivity tests, whose runs these are."""
        inputs = {}
        for name, c in self.coefficients.items():
            # what the model has now can be outside the limits, when it is what is wrong
            inputs[name] = _input(model, c, None, **({"min": -1e12, "max": 1e12} if c.change == "set"
                                                     else {"min": c.min, "max": c.max}))
        for name, c in self.constants.items():
            inputs[name] = _input(model, c, "add", min=-FURTHEST, max=FURTHEST)
        for name, c in self.changes.items():
            inputs[name] = _input(model, c, None, min=-1e12, max=1e12)
        return SensitivityConfig(enable=True, scope=self.scope, settings=self.settings, inputs=inputs,
                                 outputs=self.outputs, random_seed=self.random_seed,
                                 runs=SensitivityRunSettings(at_once=self.runs.at_once))


def _input(model, wanted: _Addressed, change: str | None, **limits) -> SensitivityInput:
    """``change``: what the number does; None: as the address says."""
    addresses = []
    for a in wanted.address:
        for row in _rows(model, a) if isinstance(a.row, str) and "*" in a.row else [a.row]:
            addresses.append(a.model_copy(update={"row": row, "change": change or a.change}))
    return SensitivityInput(ptype="lever", address=addresses, desc=wanted.desc, **limits)


def _rows(model, a: SensitivityAddress) -> list[str]:
    """The names of the rows that a pattern stands for."""
    with open(find_config_file(model.configs, a.file), newline="", encoding="utf-8-sig") as f:
        names = [r[0].strip() for r in csv.reader(f) if r and not r[0].lstrip().startswith("#")]
    found = fnmatch.filter(names[1:], a.row)
    if not found:
        raise RuntimeError(f"{a.file} has no row {a.row}")
    return found


def read_search_settings(configs: Sequence[str | Path]) -> SearchConfig | None:
    """The run's search; None without a search.yaml, or with ``enable: False``."""
    raw = read_settings(configs, SEARCH_SETTINGS_FILE_NAME, mandatory=False)
    if not raw.get("enable"):
        return None
    try:
        return SearchConfig.model_validate(raw)
    except ValidationError as err:
        said = [f"{'.'.join(map(str, e['loc']))}: {e['msg'].removeprefix('Value error, ')}".removeprefix(": ")
                for e in err.errors()]
        raise RuntimeError(f"{SEARCH_SETTINGS_FILE_NAME}: " + "; ".join(said)) from None
