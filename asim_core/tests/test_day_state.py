"""Each person's day (day_state.py, a prototype): the time between tours, tours that fit, late trips."""

import numpy as np

from asim_core.day_state import free_time, late_trips, load, tour_fits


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
