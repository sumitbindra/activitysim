"""``calibration.yaml``, with 1.x's settings, defaults and checks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..spec.legacy import read_settings

FILE_NAME = "calibration.yaml"


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())  # a misspelt setting is an error, as in 1.x


class RunSettings(_Settings):
    calibrate_models: list[str]  # the steps to calibrate
    global_iterations: int = Field(default=1, ge=1)  # rounds over all of them
    complete_steps: bool = False  # whether every round runs the model to its end, not only the last
    # the whole model once more at the end, with the last coefficients, and before it, rounds that begin with the first
    # step that uses them; False: 1.x's order, which has neither
    final_run: bool = True
    invalidate_tables: list[str] | None = None  # 1.x: no longer used; accepted

    @model_validator(mode="after")
    def _check(self):
        if not self.calibrate_models:
            raise ValueError("calibrate_models must name at least one step")
        twice = sorted({m for m in self.calibrate_models if self.calibrate_models.count(m) > 1})
        if twice:
            raise ValueError(f"calibrate_models names a step more than once: {twice}")
        return self


class ReportsSettings(_Settings):
    generic: bool = True
    bespoke: str | None = None  # a function of the helper module, called after every iteration


class ComponentSettings(_Settings):
    """How one step is calibrated."""

    calibration_spec: str  # its targets (CSV)
    model_settings_file: str | None = None  # default: the step's name without _simulate, .yaml
    helper_module: str | None = None  # a .py file of the configs folders, or a module's import name
    submodel_max_iterations: int = Field(default=1, ge=1)
    reports: ReportsSettings = ReportsSettings()

    def settings_file(self, step: str) -> str:
        return self.model_settings_file or f"{step.removesuffix('_simulate')}.yaml"


class CalibrationConfig(_Settings):
    enable: bool = False
    run: RunSettings
    model_settings: dict[str, ComponentSettings] = {}

    @model_validator(mode="after")
    def _check(self):
        for step in self.run.calibrate_models:
            if step not in self.model_settings:
                raise ValueError(f"calibrate_models names '{step}', which model_settings has no settings for")
        return self


def read_calibration_settings(configs: Sequence[str | Path]) -> CalibrationConfig | None:
    """The run's calibration settings; None without a ``calibration.yaml``, or with ``enable: False``."""
    raw = read_settings(configs, FILE_NAME, mandatory=False)
    if not raw.get("enable"):
        return None
    try:
        return CalibrationConfig.model_validate(raw)
    except ValidationError as err:
        problems = [f"{'.'.join(map(str, e['loc'])) or 'the file'}: {e['msg']}" for e in err.errors()]
        raise ValueError(f"{FILE_NAME}: " + "; ".join(problems)) from None
