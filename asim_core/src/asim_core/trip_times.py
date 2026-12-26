"""
The time of day of every trip (day_state.yaml, TRIP_TIMES).

1.x gives a trip the hour, or half hour, it leaves in, and no more. After the run's last trip step, this gives each
trip the second it leaves (``depart_seconds``) and the second it arrives (``arrive_seconds``: with the travel time of
its mode), both after midnight, past 86400 the next day. Nothing the model chose changes. The seconds are for the
programs that read them, such as traffic simulations: the time within the period is a random draw.

A trip leaves in its own period, at a random time among those that work for everyone:

- a person leaves after arriving from the trip before, and in time for the trips after;
- people who travel together leave together: a joint tour's, an escorted child and the parent, and a household's
  shared rides in one car (household_vehicle_tracking's ``carpool``);
- a household car leaves on its next tour after it is back from the one before.

Where no time does all of that, the car's rules give way first and the period next: nobody is in two places at once.
The run's log says how often.

Trips that share the same spare time are spread evenly over it. The random numbers are the trips' own, so a trip whose
household a scenario doesn't touch leaves at the same second in the base and the scenario, in one process or several.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from . import day_state
from .day_state import DayState, day_sequence
from .leave_later import with_the_driver
from .store import Store

TRIPS = ["person_id", "tour_id", "outbound", "trip_num", "depart", "origin", "destination", "trip_mode"]
TOURS = ["household_id", "person_id", "tour_category", "start", "end", "parent_tour_id", "tour_mode", "vehicle_id",
         "vehicle_tracking"]
EPS = 1e-6


class Links(NamedTuple):
    """Trip ``after`` (its row) leaves at least ``wait`` minutes after trip ``before`` does."""

    before: np.ndarray
    after: np.ndarray
    wait: np.ndarray

    def where(self, which) -> Links:
        return Links(*(a[which] for a in self))

    def and_(self, more: Links) -> Links:
        return Links(*map(np.concatenate, zip(self, more, strict=True)))


def trip_times(ctx, day: DayState, store: Store) -> tuple[dict, dict]:
    """The store's trips' ``depart_seconds`` and ``arrive_seconds``: {table: {column: values}}, and the counts."""
    trips = store["trips"].to_pandas(TRIPS)
    trips.index.name = "trip_id"
    tours = store["tours"].to_pandas([c for c in TOURS if c in store["tours"].column_names])
    members = (store["joint_tour_participants"].to_pandas(["tour_id", "person_id"])
               if "joint_tour_participants" in store else None)
    depart, tt, period = trips.depart.to_numpy().astype(np.int64), day.travel, float(day_state.PERIOD)
    o, d = (ctx.skim_positions(trips[c].to_numpy().astype(np.int64)) for c in ("origin", "destination"))
    took = tt.minutes(ctx, trips.trip_mode.astype(object).to_numpy(), o, d, tt.hour_label[depart],
                      trips.outbound.to_numpy(dtype=bool))

    seq = day_sequence(trips, tours, members)
    row, person = trips.index.get_indexer(seq.trip_id.to_numpy()), seq.person_id.to_numpy()
    then = np.flatnonzero(person[1:] == person[:-1])
    people = Links(row[then], row[then + 1], took[row[then]] + day.dwell)
    leader = trips.index.get_indexer(with_the_driver(store, trips).to_numpy())
    leader = np.where(depart[leader] == depart, leader, np.arange(len(trips)))
    cars = _car_tours(trips, tours, day) if day.vehicles is not None and "vehicle_id" in tours else None
    leave, counts = leave_minutes(depart * period, period, people, leader, took,
                                  ctx.random.uniform("trips", trips.index.to_numpy())[:, 0],
                                  tours.household_id.reindex(trips.tour_id.to_numpy()).to_numpy(), cars)
    # the day state's times are a period's number times its length, in minutes
    from_midnight = 60 * (day.first_minute - day_state.PERIOD)
    return {"trips": {name: (np.floor(at * 60) + from_midnight).astype(np.int32) for name, at in (
        ("depart_seconds", leave), ("arrive_seconds", leave + took))}}, counts


def leave_minutes(opens, period, people: Links, leader, took, draw, household, cars: pd.DataFrame | None = None
                  ) -> tuple[np.ndarray, dict[str, int]]:
    """
    The minute each trip leaves, and the counts. By trip: ``opens``, its period's first minute; ``leader``, the row of
    the trip it leaves with (itself: none); ``took``, its travel; ``draw``, a random number in [0, 1); ``household``.
    ``people``: each person's trips, one after another. ``cars``: the tours with a household car (``_car_tours``).
    """
    closes = opens + period - 1e-3
    first, last = _bounds(people, leader, opens, closes)
    children = np.flatnonzero(leader != np.arange(len(leader)))
    parents, links = leader[children], people
    if np.isnan(first).any():  # the child is dropped off and picked up in one hour, the parent the other way round
        apart = np.isin(household, household[np.isnan(first)])
        leader = np.where(apart, np.arange(len(leader)), leader)
        first, last = _bounds(people, leader, opens, closes)
    if cars is not None:
        rules, shared = _car_rules(cars, first[leader], took, opens)
        links, leader, last = _with_cars(people, rules, shared, leader, first, last, opens, closes, household)
    leave = _spread(links, leader, opens, last, draw)
    counts = {"trips": len(opens), "leaving after their period": int((leave > closes + EPS).sum())}
    if len(children):
        counts["children leaving without their parent"] = int((leave[children] != leave[parents]).sum())
    if cars is not None:
        counts["cars not back in time"] = int((leave[rules.before] + rules.wait > leave[rules.after] + EPS).sum())
        counts["shared cars leaving at two times"] = int((leave[shared[0]] != leave[shared[1]]).sum())
    return leave, counts


def _car_tours(trips: pd.DataFrame, tours: pd.DataFrame, day: DayState) -> pd.DataFrame:
    """The tours that take a household car: the car, the person, whether the tour is a shared ride and whether it joined
    another's (carpool), and the rows of its first and last trips."""
    order = np.lexsort([trips.trip_num.to_numpy(), ~trips.outbound.to_numpy(dtype=bool), trips.tour_id.to_numpy()])
    ends = pd.Series(order).groupby(trips.tour_id.to_numpy()[order]).agg(["first", "last"])
    t = tours[(tours.vehicle_id >= 0) & (tours.tour_category.astype(str) != "atwork")]
    t = t[t.index.isin(ends.index)]
    return pd.DataFrame({"car": t.vehicle_id, "person": t.person_id,
                         "shared": t.tour_mode.astype(object).isin(day.vehicles.SHARED_RIDE_MODES),
                         "joined": t.vehicle_tracking.astype(object) == "carpool"}).join(ends)


def _car_rules(cars: pd.DataFrame, first, took, opens) -> tuple[Links, tuple[np.ndarray, np.ndarray]]:
    """The cars' rules: each tour of a car leaves after the tours before it are back; and different people's shared
    rides in one car leave together (the rows of the first trips of two such tours)."""
    c = cars.assign(leaves=first[cars["first"].to_numpy()], opens=opens[cars["first"].to_numpy()]).reset_index()
    c = c.sort_values(["car", "leaves", "opens", c.columns[0]], kind="stable")
    was = c.shift()
    with_it = (c.car == was.car) & (c.opens == was.opens) & c.shared & (was.shared == True)  # noqa: E712 (NaN: False)
    with_it &= (c.joined | (was.joined == True)) & ~c.duplicated(["car", "opens", "person"])  # noqa: E712
    c["out"] = (~with_it).cumsum()  # one outing of a car
    lead = c.groupby("out")["first"].transform("first").to_numpy()
    rides = with_it.to_numpy()
    pairs = c.assign(out=c.out + 1).merge(c, on=["out", "car"], suffixes=("", "_next"))
    back = pairs["last"].to_numpy()
    return Links(back, pairs["first_next"].to_numpy(), took[back]), (lead[rides], c["first"].to_numpy()[rides])


def _with_cars(people: Links, rules: Links, shared, leader, first, last, opens, closes, household):
    """The cars' rules that can be kept with everyone's day in order: the links, each trip's leader and latest minute.
    In a household that can't keep them all, one at a time is left out."""
    late = ~(first <= last + EPS)  # trips that can't leave in their period, or make others late, whatever the cars do
    rules = rules.where(first[leader[rules.before]] + rules.wait <= last[leader[rules.after]] + EPS)
    left = np.isin(household, household[np.r_[rules.after, shared[1]]])  # the households to settle
    now, last = leader, last.copy()
    while left.any():
        together = np.arange(len(leader))
        together[leader[shared[1]]] = leader[shared[0]]
        now = np.where(left, together[leader], now)
        a, z = _bounds(people.where(left[people.before]).and_(rules.where(left[rules.before])), now, opens, closes)
        last[left] = z[left]
        left = np.isin(household, household[left & ~late & ~(a <= z + EPS)])
        # the last car that isn't back; where every car is, the shared rides
        wrong = np.flatnonzero(left[rules.after] & ~(a[now[rules.before]] + rules.wait <= z[now[rules.after]] + EPS))
        out = pd.Series(wrong).groupby(household[rules.after[wrong]]).last()
        rules = rules.where(~np.isin(np.arange(len(rules.before)), out.to_numpy()))
        apart = left[shared[1]] & ~np.isin(household[shared[1]], out.index.to_numpy())
        left &= np.isin(household, np.r_[out.index.to_numpy(), household[shared[1][apart]]])
        shared = tuple(s[~apart] for s in shared)
    return people.and_(rules), now, last


def _levels(links: Links, leader) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray, np.ndarray]:
    """The trips that have links, in an order that takes each after all it waits for: [(trips, the links from them)],
    the links' ends (their leaders), and the trips that wait for themselves."""
    before, after = leader[links.before], leader[links.after]
    trips, at = np.unique(np.r_[before, after], return_inverse=True)
    a, b = at[: len(before)], at[len(before):]
    by = np.argsort(a, kind="stable")
    start = np.searchsorted(a[by], np.arange(len(trips) + 1))
    waits = np.bincount(b[a != b], minlength=len(trips))
    now, levels = np.flatnonzero(waits == 0), []
    while len(now):
        many = start[now + 1] - start[now]
        out = by[np.repeat(start[now] - np.r_[0, np.cumsum(many)[:-1]], many) + np.arange(many.sum())]
        out = out[a[out] != b[out]]
        levels.append((trips[now], out))
        reached, times = np.unique(b[out], return_counts=True)
        waits[reached] -= times
        now = reached[waits[reached] == 0]
    return levels, before, after, trips[waits > 0]


def _bounds(links: Links, leader, opens, closes) -> tuple[np.ndarray, np.ndarray]:
    """By leader, the first minute it can leave and the last (NaN: it waits for itself)."""
    levels, before, after, stuck = _levels(links, leader)
    first, last = opens.copy(), closes.copy()
    for _, out in levels:
        np.maximum.at(first, after[out], first[before[out]] + links.wait[out])
    for _, out in reversed(levels):
        np.minimum.at(last, before[out], last[after[out]] - links.wait[out])
    first[stuck] = np.nan
    return first, last


def _spread(links: Links, leader, opens, last, draw) -> np.ndarray:
    """The minute each trip leaves: between the first it can, after the trips it waits for, and ``last``. ``k`` trips in
    a row in the same period share their spare time evenly: the first takes the least of ``k`` random parts of it."""
    levels, before, after, _ = _levels(links, leader)
    k = np.ones(len(opens))
    for _, out in reversed(levels):
        same = out[opens[before[out]] == opens[after[out]]]
        np.maximum.at(k, before[same], k[after[same]] + 1)
    part = 1 - (1 - draw) ** (1 / k)
    leave = opens + part * np.maximum(last - opens, 0)  # the trips without links; the others follow
    ready = opens.copy()
    for trips, out in levels:
        leave[trips] = ready[trips] + part[trips] * np.maximum(last[trips] - ready[trips], 0)
        np.maximum.at(ready, after[out], leave[before[out]] + links.wait[out])
    return leave[leader]
