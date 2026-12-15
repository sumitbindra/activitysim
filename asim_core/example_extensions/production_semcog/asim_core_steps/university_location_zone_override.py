"""
SEMCOG's university_location_zone_override and trip_destination_univ_zone_override
(extensions/university_location_zone_override.py), for asim_core.

As SEMCOG's code: university students' school zones, and their university trips'
destinations, are sampled again among the university's zones by enrollment, and the
original zone is kept (ORIGINAL_ZONE_COL_NAME). Note: SEMCOG's code writes the sampled
zone to a column it then drops (``univ_parking_zone_id`` of the choosers), so the school
zones and destinations themselves stay as they were; the random draws, the original
zone column and the tour mode override still happen. This version does the same, so
its results are 1.x's.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from asim_core.component import Component
from asim_core.extension import ExtensionModel, step
from asim_core.store import Table

from ._common import adding, make_choices, whole_tables

logger = logging.getLogger(__name__)


def resample_school_zones(ctx, channel, choosers, land_use, settings, col_to_override="school_zone_id"):
    original_zone_col_name = settings["ORIGINAL_ZONE_COL_NAME"]
    univ_enrollment_col_name = settings["LANDUSE_UNIV_ENROL_COL_NAME"]
    landuse_univ_code_col_name = settings["LANDUSE_UNIV_CODE_COL_NAME"]
    if original_zone_col_name is not None:
        choosers[original_zone_col_name] = pd.NA
    for univ_code in settings["UNIV_CODES_TO_OVERRIDE"]:
        univ_land_use = land_use[land_use[landuse_univ_code_col_name] == univ_code].reset_index()
        if len(univ_land_use) == 0:
            logger.info("No zones found for university code: %s", univ_code)
            continue
        to_override = choosers[col_to_override].isin(univ_land_use.zone_id)
        n = to_override.sum()
        if original_zone_col_name is not None:
            choosers.loc[to_override, original_zone_col_name] = choosers.loc[to_override, col_to_override]
        probs = (univ_land_use[univ_enrollment_col_name] / univ_land_use[univ_enrollment_col_name].sum()).to_frame()
        probs.set_index(univ_land_use.zone_id, inplace=True)
        probs = probs.T
        probs = probs.loc[np.repeat(probs.index, n)]
        probs.set_index(choosers[to_override].index, inplace=True)
        choices = make_choices(ctx, channel, probs).map(pd.Series(probs.columns))
        choosers.loc[to_override, "univ_parking_zone_id"] = choices  # as SEMCOG's code (see the module's notes)
    return choosers


@step("university_location_zone_override")
def university_location_zone_override(model: ExtensionModel) -> Component:
    settings = model.settings("university_location_zone_override.yaml")
    univ_school_seg = model.settings("constants.yaml")["SCHOOL_SEGMENT_UNIV"]
    original = settings["ORIGINAL_ZONE_COL_NAME"]

    def run(ctx):
        persons = ctx.table_frame("persons")
        land_use = ctx.table_frame("land_use")
        choosers = persons[(persons.school_zone_id > -1) & (persons.school_segment == univ_school_seg)]
        choosers = resample_school_zones(ctx, "persons", choosers, land_use, settings, "school_zone_id")
        persons.loc[persons.index.isin(choosers.index), "school_zone_id"] = choosers["school_zone_id"].astype(int)
        if original is not None:
            persons.loc[persons.index.isin(choosers.index), original] = choosers[original]
        return {"persons": Table.from_pandas("persons", persons)}

    return Component(name="university_location_zone_override", run=run,
                     resolve_needs=whole_tables("persons", "land_use"),
                     resolve_provides=adding({"persons": [c for c in ["school_zone_id", original] if c]}),
                     replaces=("persons",),
                     description="SEMCOG: university students' school zones sampled again by enrollment")


@step("trip_destination_univ_zone_override")
def trip_destination_univ_zone_override(model: ExtensionModel) -> Component:
    settings = model.settings("university_location_zone_override.yaml")
    univ_purpose = settings["TRIP_UNIVERSITY_PURPOSE"]
    tour_mode_override = settings["TOUR_MODE_OVERRIDE_DICT"]
    original = settings["ORIGINAL_ZONE_COL_NAME"]

    def run(ctx):
        trips = ctx.table_frame("trips")
        tours = ctx.table_frame("tours")
        land_use = ctx.table_frame("land_use")
        choosers = trips.copy()
        choosers["is_primary_trip"] = np.where(
            (choosers["outbound"] == True) & (choosers["outbound"].shift(-1) == False), True, False)  # noqa: E712
        choosers = choosers[~(choosers["is_primary_trip"]) & (choosers["purpose"] == univ_purpose)]
        if tour_mode_override is not None:
            for orig_mode, new_mode in tour_mode_override.items():
                overrides = (tours.index.isin(choosers.tour_id)) & (tours["tour_mode"] == orig_mode)
                tours.loc[overrides, "tour_mode"] = new_mode
        choosers = resample_school_zones(ctx, "trips", choosers, land_use, settings, "destination")
        trips.loc[trips.index.isin(choosers.index), "destination"] = choosers["destination"].astype(int)
        trips["last_destination"] = trips.groupby("tour_id")["destination"].transform("shift")
        trips["origin"] = np.where(
            trips["last_destination"].notna() & (trips["last_destination"] != trips["origin"]),
            trips["last_destination"], trips["origin"])
        trips.drop(columns="last_destination", inplace=True)
        if original is not None:
            trips.loc[trips.index.isin(choosers.index), original] = choosers[original]
        return {"trips": Table.from_pandas("trips", trips), "tours": Table.from_pandas("tours", tours)}

    return Component(name="trip_destination_univ_zone_override", run=run,
                     resolve_needs=whole_tables("trips", "tours", "land_use"),
                     resolve_provides=adding({"trips": [c for c in ["destination", "origin", original] if c],
                                              "tours": ["tour_mode"]}),
                     replaces=("trips", "tours"),
                     description="SEMCOG: university trips' destinations sampled again by enrollment")
