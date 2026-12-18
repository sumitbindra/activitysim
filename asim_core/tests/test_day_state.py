"""Each person's day (day_state.py, a prototype): the time between tours, tours that fit, late trips."""

import numpy as np

import pandas as pd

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
