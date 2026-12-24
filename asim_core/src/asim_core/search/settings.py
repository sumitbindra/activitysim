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

from ..sensitivity.settings import (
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
    """A step that comes before everything that the search changes. The model runs up to
    it once, and every run starts there."""


class _Addressed(_Settings):
    address: SensitivityAddress | list[SensitivityAddress]
    desc: str = ""

    @field_validator("address", mode="after")
    @classmethod
    def always_a_list(cls, v):
        return v if isinstance(v, list) else [v]


class SearchCoefficient(_Addressed):
    """A coefficient to look for, or several that move together: what the model has is
    multiplied by a number from min to max."""

    min: float = Field(gt=0)
    max: float

    @model_validator(mode="after")
    def check_range(self):
        if not self.min < self.max:
            raise ValueError("min must be below max")
        if not self.min <= 1 <= self.max:
            raise ValueError("the range has to include 1, the value the model has")
        return self


class SearchConstant(_Addressed):
    """A constant, or several that move together, that is reset for every combination so
    that an output matches its value today. The number is added to what the model has."""

    moves: str
    """The output: the share of a mode or group. It goes up with the constant."""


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
    changes: dict[str, _Addressed] = {}
    """What the rules are about: each is raised by 10%, one at a time."""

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
        if sum(self.today[m].value for m in moved) >= 1:
            raise ValueError("the shares that the constants move add up to 1 or more: leave one out, "
                             "as the one that the others are measured against")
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
            inputs[name] = _input(model, c, "multiply", min=c.min, max=c.max)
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
