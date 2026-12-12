"""
SEMCOG's stop_frequency_university_parking (extensions/stop_frequency_university_parking.py),
for asim_core.

As SEMCOG's code: on tours with a university parking zone, a parking trip is added
before the first trip parked on campus and after the last, the trips are numbered again
(``trip_id`` from the tour, outbound and trip number, up to 8 trips per leg), and the old
ID is kept (``trip_id_pre_parking``). The trips' random numbers then follow the new IDs,
as in 1.x (which starts the trips' channel again with them).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from asim_core.component import Component
from asim_core.extension import ExtensionModel, step
from asim_core.store import Table

from ._common import adding, whole_tables

logger = logging.getLogger(__name__)

MAX_TRIPS_PER_LEG = 8  # 4 trips per leg, and a parking trip to and from each of 2 on campus


def add_parking_trips(trips: pd.DataFrame, tours: pd.DataFrame, parking_name: str) -> pd.DataFrame:
    """SEMCOG's code, on whole tables: the trips with parking trips added and new IDs."""
    tours_with_parking = tours[tours["univ_parking_zone_id"].notna()]
    trip_choosers = trips[trips.tour_id.isin(tours_with_parking.index)]
    trips_without_parking = trips[~trips.tour_id.isin(tours_with_parking.index)]
    if len(trip_choosers) > 0:
        trip_choosers = pd.merge(trip_choosers.reset_index(),
                                 tours_with_parking["univ_parking_zone_id"].reset_index(), how="left", on="tour_id")
        trip_choosers.set_index("trip_id", inplace=True, verify_integrity=True)
        trip_choosers["duplicates_needed"] = 1
        trip_choosers["park_before"] = False
        trip_choosers["park_after"] = False
        trips_grouped = trip_choosers.groupby(["tour_id"])["parked_at_university"]
        trip_choosers.loc[(trip_choosers["parked_at_university"] == True)  # noqa: E712
                          & (trips_grouped.transform("shift", 1).fillna(False) == False), "park_before"] = True  # noqa: E712
        trip_choosers.loc[(trip_choosers["parked_at_university"] == False)  # noqa: E712
                          & (trips_grouped.transform("shift", 1).fillna(False) == True), "park_after"] = True  # noqa: E712
        trip_choosers.loc[trip_choosers["park_before"] | trip_choosers["park_after"], "duplicates_needed"] = 2
        parked_atwork_subtour_ids = trip_choosers.loc[
            (trip_choosers["purpose"] == "Work") & (trip_choosers["primary_purpose"] == "atwork")
            & (trip_choosers["parked_at_university"] == True), "tour_id"]  # noqa: E712
        parked_atwork_trips = trip_choosers["tour_id"].isin(parked_atwork_subtour_ids)
        trip_choosers.loc[parked_atwork_trips, "park_before"] = False
        trip_choosers.loc[parked_atwork_trips, "park_after"] = False
        trip_choosers.loc[parked_atwork_trips, "duplicates_needed"] = 1
        trip_choosers = trip_choosers.reset_index()
        trip_choosers = trip_choosers.take(np.repeat(trip_choosers.index.values,
                                                     trip_choosers.duplicates_needed.values))
        trip_choosers = trip_choosers.reset_index(drop=True)
        grouped = trip_choosers.groupby(["tour_id", "outbound"])
        trip_choosers["trip_num"] = grouped.cumcount() + 1
        trip_choosers["trip_count"] = trip_choosers["trip_num"] + grouped.cumcount(ascending=False)
        park_to_campus = (trip_choosers["park_before"] == True) & (trip_choosers["park_before"].shift(-1) == True)  # noqa: E712
        park_from_campus = (trip_choosers["park_after"] == True) & (trip_choosers["park_after"].shift(1) == False)  # noqa: E712
        park_trips = park_to_campus | park_from_campus
        if parking_name not in trip_choosers.purpose.cat.categories:
            trip_choosers.purpose = trip_choosers.purpose.cat.add_categories([parking_name])
        trip_choosers.loc[park_trips, "purpose"] = parking_name
        trip_choosers.loc[park_trips, "destination_logsum"] = pd.NA
        trip_choosers.loc[park_trips, "destination"] = trip_choosers.loc[park_trips, "univ_parking_zone_id"]
        trip_choosers.loc[park_trips, "original_school_taz"] = pd.NA
        trip_choosers["last_destination"] = trip_choosers.groupby("tour_id")["destination"].transform("shift")
        trip_choosers["origin"] = np.where(
            trip_choosers["last_destination"].notna() & (trip_choosers["last_destination"] != trip_choosers["origin"]),
            trip_choosers["last_destination"], trip_choosers["origin"])
        trip_choosers.drop(columns="last_destination", inplace=True)
        trip_choosers["parked_at_university"] = (
            trip_choosers.groupby("tour_id")["parked_at_university"].transform("shift").fillna(False))
        trip_choosers.loc[trip_choosers["tour_id"].isin(parked_atwork_subtour_ids), "parked_at_university"] = True
        trips = pd.concat([trip_choosers[trips.reset_index().columns], trips_without_parking.reset_index()],
                          ignore_index=True)
    else:
        trips = trips.reset_index()
    trips["origin"] = trips["origin"].astype(int)
    trips["destination"] = trips["destination"].astype(int)
    trips["tour_includes_parking"] = np.where(trips["tour_id"].isin(tours_with_parking.index), 1, 0)
    trips["trip_id_pre_parking"] = trips["trip_id"]
    canonical_trip_num = (~trips.outbound * MAX_TRIPS_PER_LEG) + trips.trip_num
    trips["trip_id"] = trips.tour_id * (2 * MAX_TRIPS_PER_LEG) + canonical_trip_num
    trips.sort_values(by="trip_id", inplace=True)
    trips.set_index("trip_id", inplace=True, verify_integrity=True)
    return trips


@step("stop_frequency_university_parking")
def stop_frequency_university_parking(model: ExtensionModel) -> Component:
    parking_name = model.settings("stop_frequency_university_parking.yaml")["PARKING_TRIP_NAME"]

    def run(ctx):
        trips = add_parking_trips(ctx.table_frame("trips"), ctx.table_frame("tours"), parking_name)
        return {"trips": Table.from_pandas("trips", trips)}

    return Component(name="stop_frequency_university_parking", run=run,
                     resolve_needs=whole_tables("trips", "tours"),
                     resolve_provides=adding({"trips": ["tour_includes_parking", "trip_id_pre_parking"]}),
                     replaces=("trips",),
                     description="SEMCOG: parking trips added on tours parked at a university")
