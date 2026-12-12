"""
SANDAG's household and vehicle steps (its ``extensions`` folder), written for asim_core:

* ``av_ownership``: whether each household owns an autonomous vehicle. A
  simple choice by 1.x's ``households_merged`` (the households with their
  home zone's land use and accessibility), with an optional preprocessor;
  ``households.av_ownership`` is True where the chosen alternative is
  ``AV_OWNERSHIP_ALT`` (default 0). With ``AV_OWNERSHIP_TARGET_PERCENT``,
  the model runs up to ``AV_OWNERSHIP_ITERATIONS`` times towards that share
  (``simple_choice.TargetShare``; SANDAG's target of 0 sets the constant to
  -inf after the first run, so no household owns one).
* ``transponder_ownership``: whether each household owns a toll transponder,
  the same way; ``households.transponder_ownership`` is True where the chosen
  alternative is ``TRANSPONDER_OWNERSHIP_ALT``.
* ``adjust_auto_operating_cost``: the vehicles' ``auto_operating_cost``
  scaled so that its mean is the ``costPerMile`` constant.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from asim_core.component import Component, StepContext
from asim_core.spec.legacy import load_choice_model, load_global_constants, load_top_settings, read_settings
from asim_core.components.annotate import load_preprocessor
from asim_core.components.auto_ownership import VIEW as HOUSEHOLDS_MERGED
from asim_core.components.runtime import plain
from asim_core.components.simple_choice import ChoiceOutput, TargetShare, simple_choice_component
from asim_core.extension import ExtensionModel, step


def _household_choice(configs_dirs, settings_file: str, step: str):
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    for key in ("annotate_households", "annotate_persons"):
        if settings.get(key):
            raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
    definition = load_choice_model(configs_dirs, settings_file, name=step, handled=["preprocessor"])
    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    pre_spec, pre_tables = load_preprocessor(configs_dirs, settings.get("preprocessor"), constants, top, step,
                                              "preprocessor")
    common = dict(definition=definition, step=step, view=HOUSEHOLDS_MERGED, random_channel="households",
                  shift_utilities=not top.get("skip_failed_choices", True),
                  preprocessor=None if pre_spec is None else (pre_spec, pre_tables))
    return settings, definition, common


def _alternative(settings, key, definition, settings_file, default=None) -> int:
    value = settings.get(key, default)
    if value is None:
        raise ValueError(f"{settings_file}: {key} is required")
    if not 0 <= int(value) < len(definition.alternatives):
        raise ValueError(f"{settings_file}: {key} {value} is not an alternative's position "
                         f"(alternatives: {definition.alternatives})")
    return int(value)


def av_ownership(configs_dirs: Sequence[str | Path], settings_file: str = "av_ownership.yaml") -> Component:
    step = "av_ownership"
    settings, definition, common = _household_choice(configs_dirs, settings_file, step)
    alt = _alternative(settings, "AV_OWNERSHIP_ALT", definition, settings_file, default=0)
    # SANDAG's AVOwnershipSettings defaults
    iterations = settings.get("AV_OWNERSHIP_ITERATIONS", 1)
    target = settings.get("AV_OWNERSHIP_TARGET_PERCENT", 0.0)
    tolerance = settings.get("AV_OWNERSHIP_TARGET_PERCENT_TOLERANCE", 0.01)
    coefficient = settings.get("AV_OWNERSHIP_COEFFICIENT_CONSTANT", "coef_av_target_share")
    if iterations is None:
        raise ValueError(f"{settings_file}: AV_OWNERSHIP_ITERATIONS must be a number")
    share = None
    if target is not None:
        if tolerance is None or coefficient is None:
            raise ValueError(f"{settings_file}: AV_OWNERSHIP_TARGET_PERCENT needs its tolerance and coefficient")
        share = TargetShare(int(iterations), alt, float(target), float(tolerance), str(coefficient))
    elif int(iterations) != 1:
        raise NotImplementedError(f"{settings_file}: iterations without a target share are not supported")
    return simple_choice_component(
        **common, output_column="av_ownership", target_share=share,
        output=ChoiceOutput(lambda choices: choices == alt, fill=False, dtype=np.bool_),
    )


def transponder_ownership(configs_dirs: Sequence[str | Path],
                          settings_file: str = "transponder_ownership.yaml") -> Component:
    step = "transponder_ownership"
    settings, definition, common = _household_choice(configs_dirs, settings_file, step)
    alt = _alternative(settings, "TRANSPONDER_OWNERSHIP_ALT", definition, settings_file)
    return simple_choice_component(
        **common, output_column="transponder_ownership",
        output=ChoiceOutput(lambda choices: choices == alt, fill=False, dtype=np.bool_),
    )


def adjust_auto_operating_cost(configs_dirs: Sequence[str | Path]) -> Component:
    step = "adjust_auto_operating_cost"
    constants = load_global_constants([Path(d) for d in configs_dirs])
    if "costPerMile" not in constants:
        raise ValueError(f"{step}: needs the costPerMile constant (constants.yaml)")
    target = constants["costPerMile"]

    def run(ctx: StepContext):
        cost = pd.Series(np.asarray(plain(ctx.column("vehicles", "auto_operating_cost"))))
        factor = target / cost.mean()  # SANDAG: vehicles["auto_operating_cost"] *= factor
        return {"vehicles": {"auto_operating_cost": (cost * factor).to_numpy()}}

    return Component(step, run, needs={"vehicles": ["auto_operating_cost"]},
                     provides={"vehicles": ["auto_operating_cost"]},
                     description=f"vehicles' auto operating costs scaled to average {target}")


@step("av_ownership")
def _av_ownership(model: ExtensionModel) -> Component:
    return av_ownership(model.configs)


@step("transponder_ownership")
def _transponder_ownership(model: ExtensionModel) -> Component:
    return transponder_ownership(model.configs)


@step("adjust_auto_operating_cost")
def _adjust_auto_operating_cost(model: ExtensionModel) -> Component:
    return adjust_auto_operating_cost(model.configs)
