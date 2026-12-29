"""
FEASIBLE_ONLY where the time is chosen by splitting a tour (trip scheduling choice, trip departure choice) and in
tour mode choice, and the household's shared cars (SHARED_CAR_DETOUR_MINUTES): the rules on made-up days.
"""

import numpy as np
import pandas as pd
import pytest

from asim_core import day_state, day_state_settings
from asim_core.components.trip_departure_choice import build_patterns, patterns_fit
from asim_core.components.trip_scheduling_choice import (
    HAS_IB, HAS_OB, IB, MAIN, OB, get_time_windows, leg_travel, only_what_fits, schedule_alternatives, split_fits)
from asim_core.skims import TimePeriods


@pytest.fixture(autouse=True)
def half_hours(monkeypatch):
    monkeypatch.setattr(day_state, "PERIOD", 30)
    monkeypatch.setattr(day_state, "HOURS", 49)


class Ctx:
    """Zones 0, 1, 2, ... on a line, a mile apart; a mode's skim is its minutes a mile."""

    step = "step"

    def __init__(self, **tables):
        self.tables = tables

    def skim_positions(self, z):
        return np.asarray(z, dtype=np.int64)

    def skim(self, name, o, d, by_period=None):
        return {"D": 1.0, "W": 20.0}[name] * np.abs(np.asarray(o) - np.asarray(d))

    def declared(self, table):
        return list(self.tables[table].reset_index().columns)

    def has(self, table):
        return table in self.tables

    def table_frame(self, table, columns=None):
        return self.tables[table][columns].copy()

    def column(self, table, name):
        return self.tables[table][name].to_numpy()


def _day(**vehicles):
    settings = {"TRAVEL_TIME": {"DRIVE": {"skims": ["D"]}, "RIDE": {"skims": ["D"]}, "WALK": {"skims": ["W"]}},
                "SKIMS_WITHOUT_PERIODS": ["D", "W"], "DEFAULT_MODE": "DRIVE"}
    periods = TimePeriods(periods=[0, 48], labels=["ALL"])
    v = day_state_settings.Vehicles(
        MODES_NEEDING_A_HOUSEHOLD_CAR=["DRIVE"], SHARED_RIDE_MODES=["RIDE"], TRIP_MODES_DRIVING_THE_CAR=["DRIVE"],
        TRIP_MODES_DRIVING_TO_TRANSIT=[], **vehicles)
    return day_state.DayState(True, True, 0.0, day_state.TravelTimes(day_state_settings.parse(settings), periods), v)


def _tours(rows, columns=("tour_id", "person_id", "tour_category", "destination", "start", "end", "tour_mode")):
    t = pd.DataFrame(rows, columns=list(columns)).set_index("tour_id")
    return t.assign(origin=0, duration=t.end - t.start)


def _trips(tour, stops):
    """A tour's trips through ``stops`` (zones, the tour's destination marked by None before the way back)."""
    k = stops.index(None)
    rows = []
    for out, way in ((True, stops[:k]), (False, stops[k - 1:k] + stops[k + 1:])):
        for i, (a, b) in enumerate(zip(way[:-1], way[1:])):
            rows.append((tour, out, i + 1, len(way) - 1, a, b))
    t = pd.DataFrame(rows, columns=["tour_id", "outbound", "trip_num", "trip_count", "origin", "destination"])
    t.index = pd.Index(tour * 10 + 1 + np.arange(len(t)), name="trip_id")
    return t


# ------------------------------------------------------------------ how a tour's time is split between its legs

def _splits(tours, trips):
    indirect = tours.assign(**{HAS_OB: True, HAS_IB: False})
    schedules = schedule_alternatives(indirect.loc[[1]])
    travel = leg_travel(Ctx(), _day(), tours, trips).loc[[1]].iloc[np.zeros(len(schedules), dtype=int)]
    fits = split_fits(schedules, np.full(len(schedules), tours.duration[1] * 1.0), travel)
    return {(int(o), int(m)) for o, m in schedules.loc[fits, [OB, MAIN]].to_numpy()}


def test_a_split_leaves_time_for_the_trips_of_its_legs():
    # out from 8:00 (period 16) by a stop 40 minutes away, home in period 20 (10:00): the trip on from the stop
    # can't leave in the first half hour; then 40 minutes to the destination, so it leaves by period 19
    tours = _tours([(1, 1, "non_mandatory", 80, 16, 20, "DRIVE")])
    trips = _trips(1, [0, 40, 80, None, 0])
    assert _splits(tours, trips) == {(1, 3), (2, 2), (3, 1)}
    # walking, 40 miles don't fit at all
    assert _splits(tours.assign(tour_mode="WALK"), trips) == set()


def test_a_split_keeps_the_person_at_work_during_a_subtour():
    tours = _tours([(1, 1, "mandatory", 10, 16, 24, "DRIVE"), (2, 1, "atwork", 12, 18, 20, "WALK")])
    tours["parent_tour_id"] = [np.nan, 1]
    tours.loc[2, "origin"] = 10
    trips = pd.concat([_trips(1, [0, 5, 10, None, 0]), _trips(2, [10, 12, None, 10])])
    # at work by period 18, when the subtour leaves; back from it 40 minutes into period 20: not home before 21
    assert _splits(tours, trips) == {(0, 8), (1, 7), (2, 6)}
    assert _splits(tours.loc[[1]], trips.iloc[:3]) == {(k, 8 - k) for k in range(9)}
    trips = _trips(1, [0, 10, None, 5, 0])
    trips = pd.concat([trips, _trips(2, [10, 12, None, 10])])
    schedules = schedule_alternatives(tours.loc[[1]].assign(**{HAS_OB: False, HAS_IB: True}))
    travel = leg_travel(Ctx(), _day(), tours, trips).loc[[1]].iloc[np.zeros(len(schedules), dtype=int)]
    fits = split_fits(schedules, np.full(len(schedules), 8.0), travel)
    assert sorted(schedules.loc[fits, IB]) == [0, 1, 2, 3]  # home from period 21 on


def test_what_does_not_fit_is_ruled_out_unless_nothing_usable_fits():
    day = _day()
    padded = np.array([[0.0, 1.0, -999.0], [0.0, 1.0, -999.0]])
    rows, cols = np.repeat([0, 1], 3), np.tile([0, 1, 2], 2)
    only_what_fits(day, "step", padded, rows, cols, np.array([True, False, True, False, False, True]))
    assert padded.tolist() == [[0.0, -999.0, -999.0], [0.0, 1.0, -999.0]]  # the second: only an unusable one fits
    assert day.counts["step"] == {"choosers": 2, "options": 6, "ruled_out": 1, "nothing_fits": 1}


# ------------------------------------------------------------------ when a leg's trips in between leave

def _patterns(trips, start, end, out, back, outbound, chosen=()):
    """The stop times (trips in between, by trip number) that fit."""
    ctx, day = Ctx(), _day()
    tours = _tours([(1, 1, "non_mandatory", 30, start, end, "DRIVE")])
    minutes = pd.Series(day_state.leg_minutes(ctx, day, trips, tours), index=trips.index)
    first, last, o = trips.trip_num == 1, trips.trip_num == trips.trip_count, trips.outbound
    trips = trips.assign(start=start, end=end, trip_duration=np.where(o, out, back), depart=-1)
    trips.loc[first & o, "depart"], trips.loc[last & o, "depart"] = start, start + out
    trips.loc[first & ~o, "depart"], trips.loc[last & ~o, "depart"] = end - back, end
    segment = trips[(o == outbound) & ~first & ~last]
    windows = get_time_windows(segment.trip_duration.max(), segment.trip_count.max() - 1)
    patterns = build_patterns(segment, windows)
    fits = patterns_fit(patterns, trips, minutes, outbound, list(chosen))
    p = patterns.reset_index().sort_values(["pattern_id", "trip_num"])
    found = p.groupby(["tour_leg_id", "pattern_id"])["stop_time_duration"].apply(tuple)
    return set(found[fits.reindex(found.index).to_numpy()])


def test_each_trip_leaves_after_the_one_before_it_arrives():
    # 0 -> 20 -> 40 -> 45, from period 16, the last trip in period 18: the second leaves at 8:20 (period 16) or
    # later; leaving in 18 (9:00), it arrives at 9:20, still in time for the last one
    trips = _trips(1, [0, 20, 40, 45, None, 0])
    assert _patterns(trips, 16, 24, 2, 0, True) == {(0,), (1,), (2,)}
    trips = _trips(1, [0, 35, 60, 65, None, 0])  # the first trip takes 35 minutes
    assert _patterns(trips, 16, 24, 2, 0, True) == {(1,), (2,)}
    assert _patterns(trips, 16, 24, 1, 0, True) == set()  # there at 9:00, too late for the last trip at 8:30-8:59


def test_the_way_back_leaves_after_the_outbound_trips_arrive():
    trips = _trips(1, [0, 25, 50, 75, None, 50, 25, 0])
    way_out = trips[trips.outbound & (trips.trip_num == 2)].index[0]
    # out in periods 16, 16 or 17, 17: there by 9:15 at the earliest; back in period 18 (9:00), then 25 a trip
    chosen = [pd.DataFrame({"trip_id": [way_out], "stop_time_duration": [0]})]
    assert _patterns(trips, 16, 20, 1, 2, False, chosen) == {(1,), (2,)}


# ------------------------------------------------------------------ tours' modes

def test_tours_are_offered_the_modes_that_fit_their_hours():
    tours = _tours([(1, 1, "non_mandatory", 1, 16, 18, "DRIVE"),    # a mile: 20 minutes' walk
                    (2, 1, "non_mandatory", 5, 18, 20, "DRIVE"),    # 100 minutes' walk: not there by 10:29
                    (3, 2, "non_mandatory", 2, 30, 32, "DRIVE"),    # 40 minutes' walk: home at 16:40 ...
                    (4, 2, "non_mandatory", 2, 33, 36, "DRIVE")])   # ... in time for the next
    fit = day_state.TourModeFit(Ctx(tours=tours), _day(), atwork=False)
    alts = ["DRIVE", "WALK", "OTHER"]  # (a mode without a TRAVEL_TIME is never taken away)
    assert fit.fits(np.arange(4), alts).tolist() == [[True, True, True], [True, False, True], [True, True, True],
                                                     [True, True, True]]
    tours.loc[4, "start"] = 32  # the next leaves by 16:29
    fit = day_state.TourModeFit(Ctx(tours=tours), _day(), atwork=False)
    assert fit.fits(np.array([2]), alts).tolist() == [[True, False, True]]


def test_a_joint_tours_mode_suits_every_participant():
    tours = _tours([(1, 1, "joint", 2, 30, 32, "DRIVE"), (2, 2, "non_mandatory", 2, 32, 36, "DRIVE")])
    both = pd.DataFrame({"tour_id": [1, 1], "person_id": [1, 2]})
    alone = day_state.TourModeFit(Ctx(tours=tours), _day(), atwork=False)
    together = day_state.TourModeFit(Ctx(tours=tours, joint_tour_participants=both), _day(), atwork=False)
    assert alone.fits(np.array([0]), ["WALK"]).tolist() == [[True]]
    assert together.fits(np.array([0]), ["WALK"]).tolist() == [[False]]  # the second leaves again by 16:29


def test_a_subtours_mode_fits_the_work_day():
    tours = _tours([(1, 1, "mandatory", 10, 16, 24, "DRIVE"), (2, 1, "atwork", 12, 23, 24, None)])
    tours["parent_tour_id"] = [np.nan, 1]
    tours.loc[2, "origin"] = 10
    fit = day_state.TourModeFit(Ctx(tours=tours), _day(), atwork=True)
    # there at 12:10 on foot, back at work at 12:50: after the last minute to leave for home
    assert fit.fits(np.array([1]), ["DRIVE", "WALK"]).tolist() == [[True, False]]


# ------------------------------------------------------------------ one car, two places

SHARED = {"SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR": True}


def _pairs(most, *destinations):
    tours = _tours([(k + 1, k + 1, "non_mandatory", d, 16, 20, "RIDE") for k, d in enumerate(destinations)])
    day = _day(**SHARED, SHARED_CAR_DETOUR_MINUTES=most)
    return day_state.shared_car_pairs(Ctx(), day, tours.assign(household_id=9))


def test_tours_share_a_car_only_on_the_way():
    assert _pairs(None, 10, 30) is None  # without the setting, any two
    assert _pairs(5, 10, 30) == {(1, 2), (2, 1)}  # 10 is on the way to 30
    assert _pairs(0, 10, 10) == {(1, 2), (2, 1)}


def test_a_car_does_not_go_to_two_places_at_once(monkeypatch):
    # places in opposite directions: 10 miles each way, 20 apart
    monkeypatch.setattr(Ctx, "skim", lambda self, name, o, d, by_period=None: np.where(
        (o == 0) | (d == 0), 10.0, np.where(o == d, 0.0, 20.0)))
    assert _pairs(5, 1, 2) == set()
    assert _pairs(20, 1, 2) == {(1, 2), (2, 1)}

    from asim_core.components.household_vehicle_tracking import track_vehicles

    tours = _tours([(1, 1, "non_mandatory", 1, 16, 20, "RIDE"), (2, 2, "non_mandatory", 2, 16, 22, "RIDE"),
                    (3, 3, "non_mandatory", 1, 16, 18, "RIDE")]).assign(household_id=9, selected_vehicle="car")
    cars = pd.DataFrame({"household_id": 9, "vehicle_type": "car", "vehicle_num": 1}, index=pd.Index([90], name="vehicle_id"))

    def tracked(pairs):
        return track_vehicles(tours, cars, shared_ride_modes=["RIDE"], non_household="none",
                              carpool_together=True, pairs=pairs).vehicle_tracking.tolist()

    assert tracked(None) == ["kept", "carpool", "carpool"]
    assert tracked(day_state.shared_car_pairs(Ctx(), _day(**SHARED, SHARED_CAR_DETOUR_MINUTES=5), tours)) == [
        "kept", "no_car", "carpool"]


def test_the_detour_setting_needs_the_sharing_and_the_minutes():
    for wrong in ({}, {**SHARED, "TIMES": "hours"}):  # (sharing is off unless set)
        with pytest.raises(ValueError, match="SHARED_CAR_DETOUR_MINUTES needs"):
            _day(SHARED_CAR_DETOUR_MINUTES=5, **wrong)
