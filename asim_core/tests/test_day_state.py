"""Each person's day (day_state.py, a prototype): the time between tours, tours that fit, late trips."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from asim_core.day_state import end_earlier, fallback_cars, free_time, late_trips, load, tour_fits


def test_free_time_between_tours():
    # a work tour from 8 to 17, 40 minutes each way: back at 17:40 at the earliest; must leave by 8:59
    free_from, leave_by = free_time(1, np.array([0]), np.array([8]), np.array([17]), np.array([40.0]),
                                    np.array([40.0]), 0)
    assert free_from[0, 16] < 0 and free_from[0, 17] == 17 * 60 + 40 and free_from[0, 23] == 17 * 60 + 40
    assert leave_by[0, 8] == 8 * 60 + 59 and leave_by[0, 9] > 24 * 60


def test_tours_that_fit():
    free_from, leave_by = free_time(1, np.array([0]), np.array([8]), np.array([17]), np.array([40.0]),
                                    np.array([40.0]), 0)
    start, end = np.array([17, 17, 18, 6, 7]), np.array([17, 18, 19, 7, 8])
    ok = tour_fits(free_from, leave_by, np.zeros(5, dtype=int), start, end, np.full(5, 30.0), np.full(5, 30.0), 0)
    # 17-17: home 17:40, there 18:10, can't leave back in hour 17; 7-8: home by 8:30, in time to leave for
    # work by 8:59
    assert ok.tolist() == [False, True, True, True, True]
    # half an hour at every stop, home included: 6-7 fits (home 7:30, free 8:00, work by 8:59); 7-8 doesn't
    # (there 7:30, free 8:00, home 8:30, free 9:00: too late to leave for work)
    ok = tour_fits(free_from, leave_by, np.zeros(2, dtype=int), np.array([6, 7]), np.array([7, 8]),
                   np.full(2, 30.0), np.full(2, 30.0), 30)
    assert ok.tolist() == [True, False]


def test_late_trips_follow_the_day():
    person = np.array([1, 1, 1, 2, 2])
    depart = np.array([8.0, 8, 9, 8, 8])
    minutes = np.array([50.0, 30, 10, 70, 5])
    # person 1: 8:00 + 50 -> 8:50 leaves in 8, + 30 -> 9:20 leaves in 9; person 2: 8:00 + 70 -> 9:10, not in 8
    assert late_trips(person, depart, minutes, 0).tolist() == [False, False, False, False, True]


def test_off_without_the_settings_file(tmp_path):
    assert load([tmp_path]) is None
    (tmp_path / "day_state.yaml").write_text("FEASIBLE_ONLY: False\nCHECKS: False\n")
    assert load([tmp_path]) is None


@pytest.mark.parametrize("name", ["day_state.yaml", "day_state_arc.yaml", "day_state_mwcog.yaml"])
def test_the_example_files_choose_trip_modes_together_and_stops_that_fit(name):
    s = yaml.safe_load((Path(__file__).parents[1] / "docs" / name).read_text(encoding="utf-8"))
    assert s["FEASIBLE_ONLY"] is True and s["VEHICLES"]["TRIP_MODES_TOGETHER"] is True
    # minutes for the default mode (every mode without its own takes them), and only for modes the file knows
    assert s["DEFAULT_MODE"] in s["MINUTES_PER_STOP"] and set(s["MINUTES_PER_STOP"]) <= set(s["TRAVEL_TIME"])
    # run on one region only
    assert "SCHOOL_DROP_OFFS_BY_CAR" not in s["VEHICLES"]


def test_an_earlier_tour_gives_way():
    # work 8-16 (leaves home at 8:00, 40 minutes there, 45 back); a child's lesson tour in hour 16, 20 minutes
    # each way: home from work at 16:45 at the earliest, lesson at 17:05, back out of hour 16: doesn't fit.
    # Leaving work in hour 15 instead (home 15:45), it does: one hour earlier, the work tour ends at 15.
    back = np.full((2, 25), 45.0)
    hours, new_end = end_earlier(np.array([8, 8]), np.array([16, 16]), np.array([480.0, 480]), np.array([40.0, 40]),
                                 back, np.array([4.0, 8.0]), 2, np.array([16, 16]), np.array([16, 16]),
                                 np.array([20.0, 20]), np.array([20.0, 20]), np.array([1e9, 1e9]), 0)
    # the second work tour must last 8 hours: it can't end earlier
    assert hours.tolist() == [1, 0] and new_end[0] == 15


def test_free_time_gives_each_tour_its_times():
    _, _, each = free_time(1, np.array([0, 0]), np.array([13, 8]), np.array([15, 12]), np.array([30.0, 40]),
                           np.array([30.0, 40]), 0, leaves=True)
    # in the order given: the 13-15 tour can leave at 13:00 (back from work at 12:40), is back at 15:30 and
    # must leave by 13:59; work leaves at 8:00, is back at 12:40 and must leave by 8:59
    assert each["leave"].tolist() == [13 * 60, 8 * 60]
    assert each["back"].tolist() == [15 * 60 + 30, 12 * 60 + 40]
    assert each["latest"].tolist() == [13 * 60 + 59, 8 * 60 + 59]


def test_cars_from_auto_ownership():
    # no vehicle models: each household's auto ownership as interchangeable cars; a car for the car-mode tours
    owned = pd.Series([2, 0, 1], index=pd.Index([10, 11, 12], name="household_id"))
    modes = pd.Series(["DRIVEALONE", "WALK", "SHARED2", "PNR_MR"], index=pd.Index([1, 2, 3, 4], name="tour_id"))
    cars, selected = fallback_cars(owned, modes, {"MODES_NEEDING_A_HOUSEHOLD_CAR": ["DRIVEALONE", "PNR_MR"],
                                                  "SHARED_RIDE_MODES": ["SHARED2"]})
    assert cars.household_id.tolist() == [10, 10, 12] and cars.vehicle_num.tolist() == [1, 2, 1]
    assert cars.index.tolist() == [1001, 1002, 1201] and (cars.vehicle_type == "car").all()
    assert selected.tolist() == ["car", None, "car", "car"]


def _trip_fit_day():
    """A person's four trips in hours 8, 8, 8 and 9: driving takes 10 minutes, walking 40."""
    from asim_core.day_state import DayState, TravelTimes, TripFit
    from asim_core.skims import TimePeriods

    settings = {"TRAVEL_TIME": {"DRIVE": {"skims": ["T"]}, "WALK": {"skims": ["W"]}},
                "SKIMS_WITHOUT_PERIODS": ["T", "W"], "DEFAULT_MODE": "DRIVE"}
    day = DayState(True, True, 0.0, TravelTimes(settings, TimePeriods(periods=[0, 24], labels=["ALL"])))

    class Ctx:
        def skim_positions(self, z):
            return np.asarray(z, dtype=np.int64)

        def skim(self, name, o, d, by_period=None):
            return np.full(len(o), 10.0 if name == "T" else 40.0)

    trips = pd.DataFrame({"person_id": 1, "tour_id": 7, "outbound": [True, True, False, False],
                          "trip_num": [1, 2, 1, 2], "depart": [8, 8, 8, 9], "origin": 0, "destination": 1},
                         index=pd.Index([71, 72, 73, 74], name="trip_id"))
    tours = pd.DataFrame({"person_id": [1], "tour_category": ["non_mandatory"], "start": [8], "end": [9]},
                         index=pd.Index([7], name="tour_id"))
    return TripFit(Ctx(), day, trips, tours)


class _Engine:  # multinomial logit, enough for the rule
    @staticmethod
    def nested_probabilities(u, alternatives, nests):
        e = np.where(u <= -999, 0.0, np.exp(np.minimum(u, 50)))
        s = e.sum(axis=1)
        with np.errstate(invalid="ignore"):
            p = e / s[:, None]
        bad = s == 0
        p[bad] = 0
        return p, bad, np.log(np.where(bad, 1, s))

    @staticmethod
    def choose(p, r):
        return (np.cumsum(p, axis=1) < np.asarray(r).reshape(-1, 1)).sum(axis=1)


def test_modes_after_scheduling_reach_the_next_trip_in_time():
    # FEASIBLE_ONLY, trip mode choice: everyone would walk. The first walk (8:00-8:40) fits before the second
    # trip leaves in hour 8; the second, leaving at 8:40, would arrive at 9:20, too late for the third in hour 8,
    # so it drives (to 8:50); the third, from 8:50, can walk to 9:30 before the fourth in hour 9; the last
    # has no limit.
    fit = _trip_fit_day()
    alts = ["DRIVE", "WALK"]
    utils = np.tile([0.0, 5.0], (4, 1))
    probs, bad, logsums = _Engine.nested_probabilities(utils, alts, None)
    choices, _, narrowed = fit.choose(_Engine, utils, probs, bad, logsums, np.full(4, 0.5),
                                      np.array(["shop"] * 4, dtype=object), lambda p: None, alts)
    assert [alts[c] for c in choices] == ["WALK", "DRIVE", "WALK", "WALK"] and narrowed == 1
    # leaving at the start of its hour, as a check of one trip at a time would assume, the second trip
    # could walk: it's the day so far that leaves it no room
    assert fit.rooms(fit.minutes_by(["WALK", "DRIVE", "WALK", "WALK"]))[1] == 19
    # a trip whose only usable mode doesn't fit keeps 1.x's options
    utils[1] = [-999.0, 5.0]
    probs, bad, logsums = _Engine.nested_probabilities(utils, alts, None)
    choices, _, _ = fit.choose(_Engine, utils, probs, bad, logsums, np.full(4, 0.5),
                               np.array(["shop"] * 4, dtype=object), lambda p: None, alts)
    assert alts[choices[1]] == "WALK"
