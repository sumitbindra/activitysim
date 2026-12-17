"""
Auto ownership: how many cars each household owns.

Reads 1.x's auto_ownership.yaml / .csv / _coefficients.csv. Choosers are
households, seeing land_use and accessibility columns through their home
zone, as in ActivitySim 1.x's ``households_merged``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..component import Component
from ..spec.legacy import (
    find_config_file,
    load_choice_model,
    load_global_constants,
    load_top_settings,
    read_yaml,
)
from . import annotate
from .simple_choice import ChooserView, simple_choice_component

STEP = "auto_ownership_simulate"  # 1.x step name: random streams are seeded from it
VIEW = ChooserView("households", joins=[("land_use", "home_zone_id"), ("accessibility", "home_zone_id")])


def auto_ownership(
    configs_dirs: Sequence[str | Path],
    settings_file: str = "auto_ownership.yaml",
) -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    definition = load_choice_model(configs_dirs, settings_file, name="auto_ownership",
                                   handled=["preprocessor", "annotate_households", "annotate_persons"])
    top = load_top_settings(configs_dirs)
    settings = read_yaml(find_config_file(configs_dirs, settings_file))
    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    # the preprocessor (SANDAG: household means of the persons' accessibilities) and annotations
    pre_spec, pre_tables = annotate.load_preprocessor(configs_dirs, settings.get("preprocessor"), constants, top,
                                                      STEP, "preprocessor")
    # 1.x skips overflow protection when skip_failed_choices is on (its default)
    shift = not top.get("skip_failed_choices", True)
    return simple_choice_component(
        definition, step=STEP, view=VIEW, output_column="auto_ownership",
        random_channel="households", shift_utilities=shift,
        preprocessor=None if pre_spec is None else (pre_spec, pre_tables),
        annotations=annotate.legacy_annotations(configs_dirs, settings, top, STEP),
    )
