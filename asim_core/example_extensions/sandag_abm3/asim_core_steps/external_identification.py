"""
SANDAG's external identification, written for asim_core: whether a worker's workplace, or a tour, is
outside the region (SANDAG's ``extensions/external_identification.py``:
``external_worker_identification``, ``external_non_mandatory_identification``,
``external_joint_tour_identification``).

As SANDAG's code: each chooser gets its home zone's closest external
station (a land use zone with ``external_MAZ`` > 0, by the ``DIST`` skim;
the first of equally close ones) and the distance to it
(``closest_external_zone``, ``dist_to_external_zone``); then the
preprocessor; then a simple choice, whose first alternative is "external".

* workers (``persons_merged``, the persons whose ``CHOOSER_FILTER_COLUMN_NAME``
  is true): ``EXTERNAL_COL_NAME`` True for those choosing external, False for
  everyone else; ``INTERNAL_COL_NAME`` the filter column and not external;
* tours (``tours_merged``, the non-mandatory or joint tours): ``EXTERNAL_COL_NAME``
  True for those choosing external, ``INTERNAL_COL_NAME`` True for the others
  (and for tours that don't choose).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from asim_core.component import SKIMS, Component, MissingInputError, StepContext
from asim_core.spec.legacy import load_choice_model, load_global_constants, load_top_settings, read_settings
from asim_core.components.annotate import load_preprocessor
from asim_core.components.runtime import plain
from asim_core.components.simple_choice import (PERSONS_MERGED, TOURS_MERGED, ChoiceOutput, ChooserView, Choosers,
                                                 Computed, simple_choice_component)
from asim_core.extension import ExtensionModel, step

ORIGIN = "home_zone_id"  # SANDAG's determine_closest_external_station: origin_col
CLOSEST, DISTANCE = "closest_external_zone", "dist_to_external_zone"


def closest_external_station(ctx: StepContext, origins) -> dict:
    """
    SANDAG's determine_closest_external_station: for each origin zone, the
    external zone (land use ``external_MAZ`` > 0, in land use order) with the
    smallest ``DIST`` (the first of equal ones), and that distance.
    """
    zones = np.asarray(ctx.ids("land_use"))
    ext = zones[np.asarray(plain(ctx.column("land_use", "external_MAZ"))) > 0]
    origins = np.asarray(origins)
    if not len(ext):
        raise ValueError("external identification: no land use zone has external_MAZ > 0")
    uniq, inverse = np.unique(origins, return_inverse=True)
    o = np.repeat(ctx.skim_positions(uniq), len(ext))
    d = np.tile(ctx.skim_positions(ext), len(uniq))
    dist = np.asarray(ctx.skim("DIST", o, d)).reshape(len(uniq), len(ext))
    best = np.argmin(dist, axis=1)
    closest = ext[best].astype(np.int64)
    # 1.x: a 0.0 column, each origin's float32 distance written into it
    distance = dist[np.arange(len(uniq)), best].astype(np.float64)
    return {CLOSEST: closest[inverse], DISTANCE: distance[inverse]}


def _station_needs(available: Mapping[str, set[str]]) -> dict:
    if "external_MAZ" not in available.get("land_use", set()):
        raise MissingInputError("land_use lacks external_MAZ (the external stations)")
    return {"land_use": {"external_MAZ"}, SKIMS: {"DIST"}}


STATIONS = Computed(columns=[CLOSEST, DISTANCE], reads=[ORIGIN], needs=_station_needs,
                    function=lambda ctx, cols, ids: closest_external_station(ctx, cols[ORIGIN]))


def _common(configs_dirs, settings_file: str, step: str, view: ChooserView, channel: str):
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    if settings.get("annotate_tours"):
        raise NotImplementedError(f"{settings_file}: annotate_tours is not supported yet")
    definition = load_choice_model(configs_dirs, settings_file, name=step, handled=["preprocessor"])
    if len(definition.alternatives) != 2:
        raise ValueError(f"{settings_file}: two alternatives (external, internal) expected, "
                         f"not {definition.alternatives}")
    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    pre_spec, pre_tables = load_preprocessor(configs_dirs, settings.get("preprocessor"), constants, top, step,
                                              "preprocessor")
    common = dict(definition=definition, step=step, view=view, random_channel=channel,
                  shift_utilities=not top.get("skip_failed_choices", True),
                  preprocessor=None if pre_spec is None else (pre_spec, pre_tables), computed=STATIONS)
    return settings, common


def external_worker_identification(configs_dirs: Sequence[str | Path],
                                   settings_file: str = "external_worker_identification.yaml") -> Component:
    step = "external_worker_identification"
    settings, common = _common(configs_dirs, settings_file, step, PERSONS_MERGED, "persons")
    filter_col = settings.get("CHOOSER_FILTER_COLUMN_NAME")
    external, internal = settings.get("EXTERNAL_COL_NAME"), settings.get("INTERNAL_COL_NAME")
    if not external:
        raise NotImplementedError(f"{settings_file}: EXTERNAL_COL_NAME is required")
    if internal and not filter_col:
        raise ValueError(f"{settings_file}: INTERNAL_COL_NAME needs CHOOSER_FILTER_COLUMN_NAME (SANDAG's code)")
    base = simple_choice_component(
        **common, output_column=external,
        choosers=(Choosers(filter_col, lambda v: np.asarray(v, dtype=bool), f"persons with {filter_col}")
                  if filter_col else None),
        output=ChoiceOutput(lambda choices: choices == 0, fill=False, dtype=np.bool_),
    )
    if not internal:
        return base

    def resolve_needs(available):
        needs = {t: set(c) for t, c in base.needs_given(available).items()}
        needs.setdefault("persons", set()).add(filter_col)
        return needs

    def run(ctx: StepContext):
        out = base.run(ctx)
        ext = np.asarray(out["persons"][external], dtype=bool)
        out["persons"][internal] = np.asarray(plain(ctx.column("persons", filter_col)), dtype=bool) & ~ext
        return out

    return Component(step, run, provides={"persons": [external, internal]}, resolve_needs=resolve_needs,
                     description=base.description, info=base.info)


def _tour_identification(configs_dirs, settings_file: str, step: str, category: str) -> Component:
    settings, common = _common(configs_dirs, settings_file, step, TOURS_MERGED, "tours")
    external, internal = settings.get("EXTERNAL_COL_NAME"), settings.get("INTERNAL_COL_NAME")
    if not external or not internal:
        raise NotImplementedError(f"{settings_file}: EXTERNAL_COL_NAME and INTERNAL_COL_NAME are required")
    base = simple_choice_component(
        **common, output_column=external,
        choosers=Choosers("tour_category", lambda v: np.asarray(v, dtype=object) == category, f"{category} tours"),
        output=ChoiceOutput(lambda choices: choices == 0, fill=False, dtype=np.bool_),
    )

    def run(ctx: StepContext):
        out = base.run(ctx)
        # SANDAG: (choices == 1) for the tours that chose, True for the others; with two alternatives,
        # not external
        out["tours"][internal] = ~np.asarray(out["tours"][external], dtype=bool)
        return out

    return Component(step, run, provides={"tours": [external, internal]}, resolve_needs=base.needs_given,
                     description=base.description, info=base.info)


def external_non_mandatory_identification(
        configs_dirs: Sequence[str | Path],
        settings_file: str = "external_non_mandatory_identification.yaml") -> Component:
    return _tour_identification(configs_dirs, settings_file, "external_non_mandatory_identification",
                                "non_mandatory")


def external_joint_tour_identification(
        configs_dirs: Sequence[str | Path],
        settings_file: str = "external_joint_tour_identification.yaml") -> Component:
    return _tour_identification(configs_dirs, settings_file, "external_joint_tour_identification", "joint")



@step("external_worker_identification")
def _external_worker_identification(model: ExtensionModel) -> Component:
    return external_worker_identification(model.configs)


@step("external_non_mandatory_identification")
def _external_non_mandatory_identification(model: ExtensionModel) -> Component:
    return external_non_mandatory_identification(model.configs)


@step("external_joint_tour_identification")
def _external_joint_tour_identification(model: ExtensionModel) -> Component:
    return external_joint_tour_identification(model.configs)
