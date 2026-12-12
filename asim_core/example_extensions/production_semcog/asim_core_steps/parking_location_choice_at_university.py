"""
SEMCOG's parking_location_choice_at_university (extensions/parking_location_choice_at_university.py),
for asim_core.

As SEMCOG's code: tours by car with a trip to a university's zones get a parking zone
(``tours.univ_parking_zone_id``) sampled by the university's parking spaces, or, for the
purposes in TOUR_PURPOSES_TO_NEAREST_LOT, the lot nearest their destination (by ``DIST``,
the first of equally near ones); their trips on campus are ``parked_at_university``.
The nearest lots are found for every university zone at once from the run's skims.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from asim_core.component import SKIMS, Component
from asim_core.extension import ExtensionModel, step
from asim_core.store import Table

from ._common import adding, make_choices

logger = logging.getLogger(__name__)


def closest_parking_zone_xwalk(ctx, univ_zones: pd.Index, parking_zones: pd.Index) -> pd.DataFrame:
    """Each university zone's nearest parking zone (itself if it has parking), as SEMCOG's code finds it."""
    univ = univ_zones.to_numpy()
    lots = parking_zones.to_numpy()
    o = np.repeat(ctx.skim_positions(univ), len(lots))
    d = np.tile(ctx.skim_positions(lots), len(univ))
    dist = np.asarray(ctx.skim("DIST", o, d)).reshape(len(univ), len(lots))
    nearest = lots[np.argmin(dist, axis=1)] if len(lots) else np.array([], dtype=lots.dtype)
    closest = np.where(np.isin(univ, lots), univ, nearest)
    return pd.DataFrame({"univ_zone": univ_zones, "closest_parking_zone": list(closest)}).set_index("univ_zone")


@step("parking_location_choice_at_university")
def parking_location_choice_at_university(model: ExtensionModel) -> Component:
    s = model.settings("parking_location_choice_at_university.yaml")
    univ_codes_col = s["LANDUSE_UNIV_CODE_COL_NAME"]
    univ_codes = s["UNIV_CODES_THAT_REQUIRE_PARKING"]
    parking_spaces_col = s["LANDUSE_PARKING_SPACES_COL_NAME"]
    parking_univ_code_col = s["LANDUSE_PARKING_UNIV_CODE_COL_NAME"]
    parking_tour_modes = s["TOUR_MODES_THAT_REQUIRE_PARKING"]
    nearest_lot_tour_purposes = s["TOUR_PURPOSES_TO_NEAREST_LOT"]

    def needs(available):
        return {"trips": sorted(available["trips"]), "tours": sorted(available["tours"]),
                "land_use": sorted({univ_codes_col, parking_spaces_col, parking_univ_code_col}), SKIMS: ["DIST"]}

    def run(ctx):
        trips = ctx.table_frame("trips")
        tours = ctx.table_frame("tours")
        land_use = ctx.table_frame("land_use")
        trips["parked_at_university"] = False
        tours["univ_parking_zone_id"] = pd.NA
        all_univ_zones = land_use[land_use[univ_codes_col].isin(univ_codes)].index
        all_parking_zones = land_use[land_use[parking_spaces_col] > 0].index
        trip_choosers = trips[trips["destination"].isin(all_univ_zones)]
        tour_choosers = tours[tours.index.isin(trip_choosers["tour_id"]) & tours.tour_mode.isin(parking_tour_modes)]
        trip_choosers = trip_choosers[trip_choosers.tour_id.isin(tour_choosers.index)]
        trip_choosers.loc[trip_choosers["purpose"] != "Home", "parked_at_university"] = True
        closest_parking_df = closest_parking_zone_xwalk(ctx, all_univ_zones, all_parking_zones)
        for univ_code in univ_codes:
            univ_zones = land_use[land_use[univ_codes_col] == univ_code].reset_index()
            parking_univ_zones = land_use[land_use[parking_univ_code_col] == univ_code].reset_index()
            if len(univ_zones) == 0 or len(parking_univ_zones) == 0 or parking_univ_zones[parking_spaces_col].sum() == 0:
                logger.info("No zones or no parking for university code: %s", univ_code)
                continue
            univ_trip_choosers = trip_choosers[trip_choosers["destination"].isin(univ_zones.zone_id)]
            parking_tours = tour_choosers.index.isin(univ_trip_choosers.tour_id)
            probs = (parking_univ_zones[parking_spaces_col] / parking_univ_zones[parking_spaces_col].sum()).to_frame()
            probs.set_index(parking_univ_zones.zone_id, inplace=True)
            probs = probs.T
            probs = probs.loc[np.repeat(probs.index, parking_tours.sum())]
            probs.set_index(tour_choosers[parking_tours].index, inplace=True)
            choices = make_choices(ctx, "tours", probs).map(pd.Series(probs.columns))
            tour_choosers.loc[parking_tours, "univ_parking_zone_id"] = choices
            if nearest_lot_tour_purposes is not None:
                nearest = (tour_choosers.primary_purpose.isin(nearest_lot_tour_purposes)
                           & tour_choosers.destination.isin(all_univ_zones))
                tour_choosers.loc[nearest, "univ_parking_zone_id"] = tour_choosers.loc[nearest, "destination"].map(
                    closest_parking_df["closest_parking_zone"])
        trips.loc[trips.index.isin(trip_choosers.index), "parked_at_university"] = trip_choosers["parked_at_university"]
        tours.loc[tours.index.isin(tour_choosers.index), "univ_parking_zone_id"] = tour_choosers["univ_parking_zone_id"]
        return {"trips": Table.from_pandas("trips", trips), "tours": Table.from_pandas("tours", tours)}

    return Component(name="parking_location_choice_at_university", run=run, resolve_needs=needs,
                     resolve_provides=adding({"trips": ["parked_at_university"], "tours": ["univ_parking_zone_id"]}),
                     replaces=("trips", "tours"),
                     description="SEMCOG: parking zones for car tours to a university")
