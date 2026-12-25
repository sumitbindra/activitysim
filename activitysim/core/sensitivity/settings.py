# ActivitySim
# See full license in LICENSE.txt.
"""The settings in sensitivity.yaml: which inputs to vary, over which ranges, and
which outputs to report.

The ``scope``, ``inputs`` and ``outputs`` sections follow the scope file of TMIP-EMAT,
which leaves ``address`` to each model. Here it says where in the model an input is
(inputs.py), or how an output is worked out from the final tables (outputs.py).
"""
from __future__ import annotations

import operator
import re
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from activitysim.core import workflow
from activitysim.core.configuration import PydanticReadable
from activitysim.core.configuration.base import PydanticBase

SENSITIVITY_SETTINGS_FILE_NAME = "sensitivity.yaml"

# columns of results.csv that aren't an input or an output
OWN_COLUMNS = {"run", "kind", "input", "folder", "problem"}
NEAR = 0.1  # an elasticity is measured with the input this share above today's value
SIDES = {"<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}


class SensitivityScope(PydanticBase, extra="forbid"):
    """What the tests are called in the report."""

    name: str = "Sensitivity tests"
    desc: str = ""


class SensitivityRunSettings(PydanticBase, extra="forbid"):
    """How many times to run the model, and how."""

    one_at_a_time: int = Field(default=4, ge=0)
    """For each input, runs at this many values from its lowest to its highest, with
    the others as they are today."""

    together: int | None = Field(default=None, ge=0)
    """Runs with every input varied at once. If not given, 10 for each input."""

    checks: int = Field(default=6, ge=0)
    """More runs with every input varied, to test the meta-model with."""

    at_once: int = Field(default=1, ge=1)
    """Runs at the same time. Each needs the memory of a normal run."""

    only_steps: list[str] = []
    """Run only these steps, on the homes and people of the finished run in the output
    folder. It takes little time, so it can follow every estimation or calibration of a
    step. Without a number for together, only one input changes at a time."""

    keep_outputs: bool = False
    """Keep every run's output folder, instead of only the outputs reported."""

    @model_validator(mode="after")
    def check_numbers(self):
        if self.one_at_a_time == 1:
            raise ValueError(
                "one_at_a_time must be 0, or 2 or more to cover min and max"
            )
        if self.one_at_a_time == self.together == 0:
            raise ValueError("one_at_a_time and together are both 0: nothing to run")
        return self


class SensitivityAddress(PydanticBase, extra="forbid"):
    """Where an input is in the model's files, and what its value does there."""

    file: str
    setting: str | None = None
    """A setting in a YAML file. A dot leads into a group: CONSTANTS.costPerMile."""

    row: str | int | None = None
    """The first cell of a row in a CSV config file, such as a coefficient's name.
    The value changed is in the column named value, or in the one that column names."""

    column: str | None = None
    """A column of numbers in a data table."""

    where: str | None = None
    """Only these rows of the column, as a pandas query: ``TAZ < 50``."""

    matrix: str | list[str] | None = None
    """Matrices in an OMX file, by name. ``*`` stands for any text."""

    change: Literal["set", "multiply", "divide", "add"] | None = None
    """What the input's value does. If not given, a setting or row is set to it, and a
    column or matrix is multiplied by it."""

    @property
    def kind(self) -> str:
        return next(k for k in ("setting", "row", "matrix", "column") if self.name(k))

    @property
    def target(self) -> str:
        """The setting, row, column or matrices, in words."""
        name = self.name(self.kind)
        return ", ".join(name) if isinstance(name, list) else str(name)

    def name(self, kind: str):
        return getattr(self, kind)

    @model_validator(mode="after")
    def check_address(self):
        given = {k for k in ("setting", "row", "column", "matrix") if self.name(k)}
        if given not in (
            {"setting"},
            {"row"},
            {"row", "column"},
            {"column"},
            {"matrix"},
        ):
            raise ValueError("needs one of setting, row, column or matrix")
        if self.where and self.kind != "column":
            raise ValueError("where goes with a column of a data table")
        if self.kind == "setting" and not self.file.lower().endswith(".yaml"):
            self.file += ".yaml"  # as the model reads it
        if self.change is None:
            whole = self.kind in ("column", "matrix")
            self.change = "multiply" if whole else "set"
        if self.kind == "column" and self.change == "set":
            raise ValueError("a column can be multiplied, divided or added to, not set")
        if self.kind == "matrix" and self.change not in ("multiply", "divide"):
            raise ValueError(
                "a matrix can only be multiplied or divided: 0 in it means no route"
            )
        return self


class SensitivityDistribution(PydanticBase, extra="forbid"):
    """Which values are more likely in the runs with every input varied."""

    name: Literal["uniform", "pert", "triangle"] = "uniform"
    peak: float | None = None
    """The likeliest value. If not given, the middle of the range."""


class SensitivityInput(PydanticBase, extra="forbid"):
    """One input to vary."""

    ptype: Literal["lever", "uncertainty"]
    """lever: something policy sets. uncertainty: something nobody controls."""

    address: SensitivityAddress | list[SensitivityAddress]
    desc: str = ""
    dtype: Literal["float", "int", "bool", "cat"] = "float"
    min: float | None = None
    max: float | None = None
    values: list[Any] = []
    """For dtype cat: every value to try."""

    default: Any = None
    """Today's value. It is read from the model, so it can be left out."""

    dist: SensitivityDistribution = SensitivityDistribution()
    corr: dict[str, float] = {}
    """Other inputs that this one goes up with (to 1) or down with (to -1)."""

    @field_validator("dist", mode="before")
    @classmethod
    def name_only(cls, v):
        return {"name": v} if isinstance(v, str) else v

    @field_validator("address", mode="after")
    @classmethod
    def always_a_list(cls, v):
        return v if isinstance(v, list) else [v]

    @model_validator(mode="after")
    def check_range(self):
        if self.dtype == "bool":
            self.values = [False, True]
        if self.dtype == "cat" and len(self.values) < 2:
            raise ValueError("dtype cat needs values, a list")
        if not self.values:
            if self.min is None or self.max is None or not self.min < self.max:
                raise ValueError("needs min and max, two numbers with min below max")
            peak = self.dist.peak
            if peak is not None and not self.min <= peak <= self.max:
                raise ValueError("the peak of dist must be from min to max")
        if any(not -1 < r < 1 for r in self.corr.values()):
            raise ValueError("each number in corr must be between -1 and 1")
        return self

    def near_today(self) -> float | None:
        """10% above today's value, or below it where that is outside the range."""
        for share in (1 + NEAR, 1 - NEAR):
            value = float(f"{self.default * share:.6g}")
            if value != self.default and self.min <= value <= self.max:
                return value
        return None


class SensitivityOutput(PydanticBase, extra="forbid"):
    """One output to report."""

    address: str
    """A pandas expression with the model's final tables, that gives one number, or
    several with a name each: ``households.auto_ownership.mean()``."""

    step: str | None = None
    """The step that it comes from. With only_steps, an output of another step is left
    out, with its rules, so one file serves the whole model and each of its steps."""

    desc: str = ""
    kind: str = "info"
    """Not used here. TMIP-EMAT's scope files have it."""


class SensitivityExpectation(PydanticBase, extra="forbid"):
    """How an output should respond when only one input goes up. The report says whether
    it does."""

    when: str
    """The input."""

    then: str
    """The output."""

    goes: Literal["up", "down", "not up", "not down"]
    """not up: it falls, or stays as it is."""

    elasticity: tuple[float, float] | None = None
    """How large the response should be, where there is evidence for it: from and to, in
    percent for each percent that the input goes up. It takes one more run, with the
    input 10% above today's. A size outside the range is something to look at, not a
    failure."""

    source: str = ""
    """Where the rule or its range is from, for the report."""

    def says(self, output: str) -> str:
        """What should happen, in words."""
        if self.goes.startswith("not "):
            return f"{output} doesn't go {self.goes[4:]}"
        return f"{output} goes {self.goes}"

    @model_validator(mode="after")
    def check_range(self):
        if self.elasticity is not None:
            low, high = self.elasticity
            if not low < high:
                raise ValueError("elasticity needs two numbers, the lower one first")
            if low >= 0 if self.goes in ("down", "not up") else high <= 0:
                raise ValueError(
                    f"goes: {self.goes} doesn't fit an elasticity from {low:g} to "
                    f"{high:g}"
                )
        return self


class Question:
    """A result to find the causes of, such as ``transit tours < 0.25``."""

    def __init__(self, text: str):
        parts = re.fullmatch(r"(.+?)\s*(<=|>=|<|>)\s*([-+.\deE]+)", text.strip())
        try:
            self.output, self.side, self.limit = parts[1], parts[2], float(parts[3])
        except (TypeError, ValueError):
            raise ValueError(
                f"what_leads_to: {text}: expected an output, < or >, and a number"
            ) from None

    def __str__(self) -> str:
        return f"{self.output} {self.side} {self.limit:g}"

    def yes(self, values):
        return SIDES[self.side](values, self.limit)


class SensitivityConfig(PydanticReadable, extra="forbid"):
    """Top-level sensitivity testing configuration."""

    enable: bool = False
    scope: SensitivityScope = SensitivityScope()
    settings: dict[str, Any] = {}
    """Settings for every test, on top of the model's settings.yaml, such as a smaller
    households_sample_size."""

    runs: SensitivityRunSettings = SensitivityRunSettings()
    random_seed: int = 1234
    inputs: dict[str, SensitivityInput] = {}
    outputs: dict[str, SensitivityOutput] = {}
    expect: list[SensitivityExpectation] = []
    """How the outputs should respond, for the report to check."""

    what_leads_to: list[str | dict[str, Any]] = []
    """Results to find the causes of, such as ``transit tours < 0.25``."""

    @property
    def questions(self) -> list[Question]:
        # without quotes, YAML reads "tours by mode: WALK > 0.5" as a name and a value
        return [
            Question(q if isinstance(q, str) else ": ".join(map(str, *q.items())))
            for q in self.what_leads_to
        ]

    @property
    def together(self) -> int:
        n = self.runs.together
        if n is None:
            return 0 if self.runs.only_steps else 10 * len(self.inputs)
        return n

    @model_validator(mode="after")
    def check_names(self):
        if not self.enable:
            return self
        if not self.inputs or not self.outputs:
            raise ValueError("needs at least one input and one output")
        for name, i in self.inputs.items():
            if unknown := set(i.corr) - (set(self.inputs) - {name}):
                raise ValueError(f"{name}: corr: no other input {sorted(unknown)}")
        names = [*self.inputs, *self.outputs]
        if both := {n for n in names if names.count(n) > 1}:
            raise ValueError(f"the same name is an input and an output: {sorted(both)}")
        if taken := OWN_COLUMNS & set(names):
            raise ValueError(f"results.csv has a column named {sorted(taken)} already")
        for q in self.questions:
            if q.output.split(": ")[0] not in self.outputs:
                raise ValueError(f"what_leads_to: {q}: there is no output {q.output}")
        for e in self.expect:
            if e.when not in self.inputs:
                raise ValueError(f"expect: there is no input {e.when}")
            if e.then.split(": ")[0] not in self.outputs:
                raise ValueError(f"expect: there is no output {e.then}")
            dtype = self.inputs[e.when].dtype
            if dtype == "cat" or (dtype != "float" and e.elasticity):
                raise ValueError(
                    f"expect: {e.when} has dtype {dtype}, which can't go up by a share"
                )
        if self.expect and not self.runs.one_at_a_time:
            raise ValueError(
                "expect needs the runs with one input changed: one_at_a_time is 0"
            )
        if self.runs.only_steps:
            self._leave_out_other_steps()
        return self

    def _leave_out_other_steps(self) -> None:
        """Keep what only_steps can show: its outputs, their rules, and the inputs that
        those are about."""
        steps = {None, *self.runs.only_steps}
        self.outputs = {n: o for n, o in self.outputs.items() if o.step in steps}
        if not self.outputs:
            raise ValueError(f"no output has a step of {self.runs.only_steps}")
        rules = [e for e in self.expect if e.then.split(": ")[0] in self.outputs]
        if self.expect:
            used = {e.when for e in rules}
            self.inputs = {n: i for n, i in self.inputs.items() if n in used}
            if not used:
                raise ValueError(f"no rule is about {', '.join(self.outputs)}")
            for i in self.inputs.values():
                i.corr = {n: r for n, r in i.corr.items() if n in used}
        self.expect = rules
        self.what_leads_to = [
            text
            for text, q in zip(self.what_leads_to, self.questions)
            if q.output.split(": ")[0] in self.outputs
        ]


def read_sensitivity_settings(state: workflow.State) -> SensitivityConfig | None:
    """Read and validate sensitivity settings if sensitivity.yaml exists."""
    return SensitivityConfig.read_settings_file(
        state.filesystem, SENSITIVITY_SETTINGS_FILE_NAME, mandatory=False
    )


def sensitivity_enabled(state: workflow.State) -> bool:
    """Return True when sensitivity.yaml exists and is enabled."""
    settings = read_sensitivity_settings(state)
    return bool(settings and settings.enable)


def needs_finished_run(state: workflow.State) -> bool:
    """Return True when the tests use the run that is in the output folder."""
    settings = read_sensitivity_settings(state)
    return bool(settings and settings.enable and settings.runs.only_steps)
