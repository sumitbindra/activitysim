"""
Trip purpose and destination, again for failed trips (1.x:
``abm/models/trip_purpose_and_destination.py``).

1.x runs this step after trip destination (with ``CLEANUP: False`` there)
to choose again the trips that failed. As 1.x:

1. No ``failed`` column (trip destination cleaned up): nothing to do. No
   trip failed: the column is dropped.
2. Otherwise the failed trips' direction's other trips (leg mates) are
   marked failed too, and those trips are chosen again, up to
   ``MAX_ITERATIONS`` times. Each time: their purposes (trip purpose's
   rules and draws), then their destinations (trip destination's rounds,
   each trip starting from its half-tour's origin and destination again).
   Trips that failed and their leg mates go round again; the others are
   done. After the last time, failed trips stay failed.
3. The trips chosen again get their new purpose, destination, origin and
   ``failed`` (their destination logsum stays trip destination's); then the
   trips still failed are dropped and their leg mates renumbered (1.x's
   ``cleanup_failed_trips``), and ``failed`` is dropped.

With 1.x's ``testing_fail_trip_destination``, the first time round marks
trips failed if none did (as trip destination does), so that the loop is
exercised. Random draws continue each trip's streams in the step: its
purpose draw, then its destination draws, each time round.

School escort trips are not set apart here (1.x doesn't): a failed trip's
leg mates are chosen again whatever made them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import Component, MissingInputError, StepContext
from ..spec.legacy import load_top_settings, read_settings
from ..store import Table
from .tours import assign_in_place
from .trip_destination import cleanup_failed_trips, failed_trip_cohorts, testing_failures, trip_destination_model
from .trip_purpose import trip_purpose_model

STEP = "trip_purpose_and_destination"
RESULT_COLUMNS = ["purpose", "destination", "origin", "failed"]  # 1.x's TRIP_RESULT_COLUMNS


def trip_purpose_and_destination(configs_dirs: Sequence[str | Path],
                                 settings_file: str = "trip_purpose_and_destination.yaml",
                                 purpose_settings: str = "trip_purpose.yaml",
                                 destination_settings: str = "trip_destination.yaml",
                                 max_rows: int = 1_000_000) -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    max_iterations = int(settings.get("MAX_ITERATIONS", 5))
    if max_iterations < 1:
        raise ValueError(f"{settings_file}: MAX_ITERATIONS must be at least 1")
    testing_fail = bool(load_top_settings(configs_dirs).get("testing_fail_trip_destination"))
    purpose_model = trip_purpose_model(configs_dirs, purpose_settings)
    destination_model = trip_destination_model(configs_dirs, destination_settings, max_rows)
    resolved: dict = {}

    def resolve_needs(available):
        cols = set(available.get("trips", set()))
        if "destination" not in cols:
            raise NotImplementedError(f"{STEP} without trip_destination first is not supported yet")
        needs: dict[str, set[str]] = {"trips": set(cols)}  # the table is rewritten whole (one column fewer)
        resolved["retry"] = "failed" in cols
        if resolved["retry"]:  # what choosing trips again reads
            tour_cols = set(available.get("tours", set()))
            if not {"origin", "destination"} <= tour_cols:
                raise MissingInputError("tours lack origin or destination (1.x: from tours_merged)")
            needs["tours"] = {"origin", "destination"}
            # 1.x chooses purposes with the result columns deleted, destinations with them made again
            without = dict(available, trips=cols - set(RESULT_COLUMNS))
            for part, given in ((purpose_model.component, without), (destination_model.component, available)):
                for t, c in part.needs_given(given).items():
                    needs.setdefault(t, set()).update(c)
        return {t: sorted(c) for t, c in needs.items()}

    def resolve_provides(available):
        return {"trips": [c for c in available.get("trips", []) if c != "failed"]}

    def run(ctx: StepContext):
        trips = ctx.table_frame("trips")
        if "failed" not in trips.columns:
            return {}  # 1.x: trip destination cleaned up its failed trips
        stats = info["stats"] = {"iterations": 0, "retried": 0, "failed": 0}
        if trips.failed.any():
            trips = retry_failed(ctx, trips, stats)
        trips = trips.drop(columns="failed")
        table = Table.from_pandas("trips", trips)
        ctx.create_table(table)
        return {"trips": table}

    def retry_failed(ctx: StepContext, trips: pd.DataFrame, stats: dict) -> pd.DataFrame:
        """1.x's loop, then its cleanup (the trips, ``failed`` among them)."""
        tour_ids = ctx.ids("tours")
        tour_destination = pd.Series(np.asarray(ctx.column("tours", "destination")), index=tour_ids)
        tour_origin = pd.Series(np.asarray(ctx.column("tours", "origin")), index=tour_ids)
        flag_leg_mates(trips, "failed")
        trips_df = trips[trips.failed]
        stats["retried"] = len(trips_df)
        processed = []
        i = 0
        while True:
            i += 1
            trips_df = trips_df.drop(columns=[c for c in RESULT_COLUMNS if c in trips_df.columns])
            trips_df["purpose"] = purpose_model.purposes(ctx, trips_df)
            # 1.x's run_trip_destination in this step: sorted by ID, each trip from its half-tour's ends again
            trips_df = trips_df.sort_index()
            outbound = trips_df.outbound.to_numpy().astype(bool)
            to_dest = tour_destination.reindex(trips_df.tour_id).to_numpy().astype(np.int64)
            from_orig = tour_origin.reindex(trips_df.tour_id).to_numpy().astype(np.int64)
            destination, origin, failed, _ = destination_model.choose(
                ctx, trips_df, np.where(outbound, to_dest, from_orig), np.where(outbound, from_orig, to_dest),
                np.zeros(len(trips_df), dtype=bool))
            if testing_fail and i == 1 and not failed.any():
                failed = testing_failures(trips_df.trip_num.to_numpy(), trips_df.trip_count.to_numpy(), origin)
            trips_df["destination"], trips_df["origin"], trips_df["failed"] = destination, origin, failed
            stats["iterations"] = i
            if not failed.any():
                processed.append(trips_df[RESULT_COLUMNS])
                break
            if i >= max_iterations:  # give up, before failing leg mates: the legs stay whole
                processed.append(trips_df[RESULT_COLUMNS])
                break
            flag_leg_mates(trips_df, "failed")
            processed.append(trips_df[~trips_df.failed][RESULT_COLUMNS])
            trips_df = trips_df[trips_df.failed]

        processed = pd.concat(processed)
        stats["failed"] = int(processed.failed.sum())
        assign_in_place(trips, processed)
        if trips.failed.any():
            trips = cleanup_failed_trips(trips)
        return trips

    info: dict = {"trace_table": "trips"}
    return Component(STEP, run, provides={"trips": []}, resolve_needs=resolve_needs,
                     resolve_provides=resolve_provides, replaces=("trips",),
                     description=f"failed trips' purposes and destinations chosen again (at most {max_iterations} "
                                 f"times), then the trips still failed dropped",
                     info=info)


def flag_leg_mates(trips: pd.DataFrame, column: str) -> None:
    """1.x's flag_failed_trip_leg_mates: the failed trips' direction's other trips get ``column`` True (in place)."""
    leg_mates = failed_trip_cohorts(trips, trips.failed) & ~trips.failed
    trips.loc[leg_mates, column] = True
