"""
Late trips leave later (day_state.yaml, LATE_TRIPS_LEAVE_LATER).

1.x fixes the hour each trip leaves in before anyone knows how long the trips
before it take, so some can't leave in theirs: the person is still travelling. After
the run's last trip step, this follows each person through their day, and such a trip
leaves in the first hour it can. The trips after it follow only if they have to, and
a tour starts and ends when its first and last trips now do. Nothing is chosen again:
the tours, stops, modes and cars stay as they are.

People who travel together leave together, when the last of them can: a joint tour's
people, and escorted children with the parent who takes them to school. A trip that
could only leave after the last hour of 1.x's scheduling options leaves in that hour,
and is counted as still late.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import day_state
from .day_state import BIG, DayState, day_sequence
from .store import Store

# the steps that set trips' hours or modes: the last of them in the models list is where late trips are moved
STEPS = {"trip_scheduling", "trip_scheduling_choice", "trip_departure_choice", "trip_mode_choice",
         "household_vehicle_tracking_trips"}
TRIPS = ["person_id", "tour_id", "outbound", "trip_num", "depart", "origin", "destination", "trip_mode"]
TOURS = ["person_id", "tour_category", "start", "end", "duration", "tdd", "parent_tour_id"]


def last_step(models) -> str | None:
    """The step of the models list after which late trips are moved (None: it has no trip steps)."""
    return next((step for step in reversed(models) if step in STEPS), None)


def leave_later(ctx, day: DayState, store: Store) -> tuple[dict, dict]:
    """The store's trips and tours at the hours they can leave in: {table: {column: values}} for the tables that
    change, and the counts."""
    trips = store["trips"].to_pandas(TRIPS)
    tours = store["tours"].to_pandas([c for c in TOURS if c in store["tours"].column_names])
    members = (store["joint_tour_participants"].to_pandas(["tour_id", "person_id"])
               if "joint_tour_participants" in store else None)
    trips.index.name = "trip_id"
    seq = day_sequence(trips, tours, members)
    o, d = (ctx.skim_positions(seq[c].to_numpy().astype(np.int64)) for c in ("origin", "destination"))
    modes, out, tt = seq.trip_mode.astype(object).to_numpy(), seq.outbound.to_numpy(dtype=bool), day.travel

    def minutes(rows, hours):
        return tt.minutes(ctx, modes[rows], o[rows], d[rows], tt.hour_label[hours.astype(int)], out[rows])

    planned = seq.depart.to_numpy(dtype=np.float64)
    together = _with_the_driver(store, trips).reindex(seq.trip_id.to_numpy()).to_numpy()
    hours, late = first_hours(seq.person_id.to_numpy(), planned, together, minutes, float(day_state.PERIOD),
                              day.dwell, float(day.schedules.end.max()))

    before = trips.depart.to_numpy(dtype=np.float64)
    now = before.copy()
    now[trips.index.get_indexer(seq.trip_id.to_numpy())] = hours
    moved = now != before
    counts = {"trips": int(moved.sum()), "tours with other hours": 0, "still late": int(late.sum())}
    if not moved.any():
        return {}, counts
    # a tour's hours: its first and last trips', where those moved
    ends = pd.DataFrame({"tour": trips.tour_id.to_numpy(), "was": before, "now": now}).groupby("tour").agg(["min", "max"])
    ends = ends.reindex(tours.index)
    start, end = (np.where((ends["now", which] != ends["was", which]) & ends["now", which].notna(),
                           ends["now", which], tours[c]) for c, which in (("start", "min"), ("end", "max")))
    changed = (start != tours.start.to_numpy()) | (end != tours.end.to_numpy())
    changed &= tours.start.notna().to_numpy()
    counts["tours with other hours"] = int(changed.sum())
    option = pd.Series(day.schedules.index, index=pd.MultiIndex.from_frame(day.schedules[["start", "end"]]))
    option = option.reindex(pd.MultiIndex.from_arrays([start, end])).to_numpy()
    new = {"start": start, "end": end, "duration": end - start, "tdd": option}
    tour_columns = {}
    for c, values in new.items():
        if c in tours:
            v = np.where(changed & ~np.isnan(values), values, tours[c])
            tour_columns[c] = v.astype(tours[c].dtype)
    return {"trips": {"depart": now.astype(trips.depart.dtype)}, "tours": tour_columns}, counts


def first_hours(person, planned, together, minutes, period, dwell, last) -> tuple[np.ndarray, np.ndarray]:
    """For trips in the order of each person's day: the first hour from its own (``planned``) each can leave in, at
    most ``last``, and whether it can't leave in that one either. Trips with the same ``together`` leave in the same
    hour. ``minutes(rows, hours)``: how long trips take in given hours."""
    n = len(person)
    first = np.r_[True, person[1:] != person[:-1]][:n]
    pos = np.arange(n) - np.maximum.accumulate(np.where(first, np.arange(n), 0))
    nth = [np.flatnonzero(pos == k) for k in range(int(pos.max()) + 1 if n else 0)]
    hours, took = planned.copy(), minutes(np.arange(n), planned)
    while True:
        now, leave = hours.copy(), np.empty(n)
        for k, r in enumerate(nth):
            ready = leave[r - 1] + took[r - 1] + dwell if k else np.full(len(r), -BIG)
            now[r] = np.minimum(np.maximum(hours[r], np.ceil((ready + 1) / period) - 1), last)  # gone by its hour's end
            moved = now[r] != hours[r]
            if moved.any():
                took[r[moved]] = minutes(r[moved], now[r[moved]])
            leave[r] = np.maximum(now[r] * period, ready)
        now = pd.Series(now).groupby(together).transform("max").to_numpy()
        if (now == hours).all():
            return hours, leave > (hours + 1) * period - 1
        waits = now != hours
        took[waits] = minutes(np.flatnonzero(waits), now[waits])
        hours = now


def _with_the_driver(store: Store, trips: pd.DataFrame) -> pd.Series:
    """By trip, the trip it leaves with: an escorted child's, the parent's; any other, itself."""
    ids = trips.index.to_numpy()
    if "school_escort_trips" not in store:
        return pd.Series(ids, index=ids)
    from .components.household_vehicle_trips import ESCORT_KEYS, chauffeur_trip_modes

    keys = store["trips"].to_pandas([*ESCORT_KEYS, "tour_id"])
    chauffeurs = store["school_escort_trips"].to_pandas(["chauf_tour_id"]).chauf_tour_id
    return pd.Series(chauffeur_trip_modes(keys, chauffeurs, ids, ids).astype(np.int64), index=ids)
