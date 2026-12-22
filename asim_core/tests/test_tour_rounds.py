"""A person's day built tour by tour (tour_rounds.py; day_state.yaml TOUR_BY_TOUR)."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from asim_core import tour_rounds
from asim_core.components.household_vehicle_tracking import CAR_COLUMNS, _wait, track_vehicles
from asim_core.day_state_settings import parse

HERE = Path(__file__).resolve().parent
MWCOG = HERE.parents[1] / "activitysim" / "examples" / "prototype_mwcog"
DAY_STATE = HERE.parent / "docs" / "day_state_mwcog.yaml"
BEFORE = ["mandatory_tour_scheduling", "joint_tour_scheduling", "non_mandatory_tour_scheduling"]
ROUNDS = ["tour_mode_choice_simulate", "stop_frequency", "trip_scheduling", "trip_mode_choice"]


def test_off_unless_set():
    times = {"DEFAULT_MODE": "DRIVE", "TRAVEL_TIME": {"DRIVE": {"skims": ["T"]}}}
    assert not parse({**times, "CHECKS": True}).TOUR_BY_TOUR
    assert parse({**times, "TOUR_BY_TOUR": True}).on


def _block(*names):
    return tour_rounds.block([(n, None) for n in names])


def test_the_steps_after_tour_scheduling_run_in_rounds():
    assert _block(*BEFORE, *ROUNDS, "write_tables") == (3, 6)
    assert _block("initialize_landuse", "write_tables") is None


@pytest.mark.parametrize("names, said", [
    ((*BEFORE, *ROUNDS[:2], "a_regions_own_step", *ROUNDS[2:]), "it can't run: a_regions_own_step"),
    ((*BEFORE[:2], ROUNDS[0], BEFORE[2], *ROUNDS[1:]), "after them: non_mandatory_tour_scheduling"),
    ((*BEFORE, *ROUNDS[:2], ROUNDS[3]), "missing: trip_scheduling"),
])
def test_other_step_orders_are_refused_and_named(names, said):
    with pytest.raises(NotImplementedError, match=said):
        _block(*names)


def test_the_nearest_hours_come_first_the_whole_tour_before_a_shorter_one():
    m = list(tour_rounds.moves(2))
    assert m[:2] == [(1, 1), (-1, -1)]
    assert set(m[2:5]) == {(0, -1), (1, 0), (1, -1)}
    assert m[5:7] == [(2, 2), (-2, -2)]
    assert all(e <= s for s, e in m)  # never longer
    assert len(set(m)) == len(m)


def test_a_tour_stays_in_the_hours_of_1x_scheduling_options():
    from types import SimpleNamespace as Any

    rounds = Any(first_hour=5, last_hour=23, period=60.0, dwell=0.0, ctx=Any(skim_positions=np.asarray),
                 day=Any(travel=Any(hour_label=np.zeros(25, dtype=int), fastest=lambda ctx, o, *_: np.zeros(len(o)))),
                 _near=lambda tours: None, _set_hours=lambda tours, s, e: tours.update({"start": s, "end": e}))
    rounds.time_there = lambda rows, s, e: ((s >= 24) | (e <= 4), np.zeros(len(rows)), np.full(len(rows), 1e9))
    tours = pd.DataFrame({"origin": [1], "destination": [1], "start": [22.0], "end": [22.0]})
    now, count = tour_rounds.Rounds.place(rounds, tours)
    assert count["no room"] == 1 and now.start[0] == now.end[0] == 22  # only hours 4 and 24 are free: it stays


def test_the_earliest_and_latest_each_trip_can_leave():
    # person 1: 8:00, half an hour; 8:00, an hour; 9:00, 10 minutes. Person 2 starts afresh
    leave, latest = tour_rounds.both_ways(np.array([1, 1, 1, 2]), np.array([8.0, 8, 9, 8]),
                                          np.array([30.0, 60, 10, 5]), 60.0, 0.0)
    assert list(leave) == [480, 510, 570, 480]
    assert list(latest) == [8 * 60 + 59 - 30, 8 * 60 + 59, 599, 539]


def test_a_tour_waits_for_the_car_or_goes_before_it_is_needed():
    out = [(480.0, 600.0)]  # the car is out 8:00 to 10:00
    assert _wait(out, 420, 479, 470) == 0  # back before it is needed
    assert _wait(out, 570, 629, 700) == 30  # waits half an hour
    assert _wait(out, 500, 559, 700) is None  # it isn't back in time
    assert _wait([*out, (630.0, 700.0)], 570, 629, 640) is None  # nor is there time before its next use


def _track(rows, **more):
    """rows: (tour_id, start, leave, latest, back), of a household with one car"""
    t = pd.DataFrame(rows, columns=["tour_id", "start", "leave", "latest", "back"]).set_index("tour_id")
    tours = pd.DataFrame({"household_id": 1, "tour_category": "non_mandatory", "start": t.start, "end": t.start,
                          "tour_mode": "DRIVEALONE", "selected_vehicle": "car"}, index=t.index)
    cars = pd.DataFrame({"household_id": [1], "vehicle_num": [1], "vehicle_type": ["car"]},
                        index=pd.Index([101], name="vehicle_id"))
    return track_vehicles(tours, cars, shared_ride_modes=[], non_household="none", minutes=t, **more).vehicle_id


def test_a_car_a_settled_tour_has_is_taken_before_or_after_it():
    in_use = pd.DataFrame([(101, 480.0, 600.0)], columns=CAR_COLUMNS)
    assert list(_track([(1, 10, 600, 659, 700)], in_use=in_use)) == [101]
    assert list(_track([(1, 9, 540, 599, 700)], in_use=in_use)) == [-1]


def test_the_day_check_lets_the_tour_that_must_leave_first_have_the_car():
    # one can leave at 14:00 but has until 14:59; the other must be gone by 14:20 and is back by 14:40
    rows = [(1, 14, 840, 899, 911), (2, 14, 845, 860, 880)]
    assert list(_track(rows)) == [101, -1]
    assert list(_track(rows, first="latest")) == [101, 101]


def test_stacked_tables_keep_categories_and_fill_what_one_lacks():
    a = pd.DataFrame({"mode": pd.Categorical(["WALK"]), "n": [1]}, index=[1])
    b = pd.DataFrame({"mode": pd.Categorical(["BIKE"]), "x": [2.5]}, index=[2])
    s = tour_rounds.stack([a, b])
    assert list(s["mode"].astype(str)) == ["WALK", "BIKE"] and list(s.index) == [1, 2]
    assert np.isnan(s.n[2]) and np.isnan(s.x[1])
    kept = tour_rounds.stack([a, b], keep_types=True)
    assert list(kept.columns) == ["mode", "n"] and kept.n.dtype == a.n.dtype


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """MWCOG's example, 3,000 households, its car steps on: without the option and with it."""
    models = yaml.safe_load((MWCOG / "configs" / "settings.yaml").read_text(encoding="utf-8"))["models"]
    for step, car_step in (("tour_mode_choice_simulate", "household_vehicle_tracking"),
                           ("trip_mode_choice", "household_vehicle_tracking_trips")):
        models.insert(models.index(step) + 1, car_step)

    def one(on):
        w = tmp_path_factory.mktemp("rounds" if on else "as_1x")
        (w / "overlay").mkdir()
        (w / "overlay" / "settings.yaml").write_text(yaml.safe_dump(
            {"inherit_settings": True, "households_sample_size": 3000, "multiprocess": False, "models": models},
            sort_keys=False), encoding="utf-8")
        day = {**yaml.safe_load(DAY_STATE.read_text(encoding="utf-8")), "TOUR_BY_TOUR": on}
        (w / "overlay" / "day_state.yaml").write_text(yaml.safe_dump(day, sort_keys=False), encoding="utf-8")
        run = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(w), "-c", str(w / "overlay"),
                              "-c", str(MWCOG / "configs"), "-d", str(MWCOG / "data"), "-o", str(w / "out")],
                             capture_output=True, text=True)
        assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
        checks = pd.read_csv(w / "out" / "asim_core" / "day_checks.csv")
        return (pd.read_csv(w / "out" / "final_tours.csv", index_col="tour_id"),
                pd.read_csv(w / "out" / "final_trips.csv", index_col="trip_id"),
                checks.groupby("check")["count"].last(), w / "out" / "asim_core")

    with ThreadPoolExecutor(2) as pool:
        return tuple(pool.map(one, (False, True)))


def test_in_rounds_the_days_fit(runs):
    (_, _, as_1x, _), (_, _, rounds, out) = runs
    assert as_1x["trips_late"] > 20  # what there is to fix
    # what's left is one person's: a tour from the day's first half hour to its last, and three more
    assert rounds["trips_late"] <= 5
    assert not rounds.drop(["trips_late"]).any(), rounds
    report = pd.read_csv(out / "tour_rounds.csv")
    assert list(report["round"][:2]) == ["mandatory 1", "mandatory 2"]


def test_in_rounds_only_tours_that_had_to_move_change(runs):
    (was, was_trips, _, _), (now, trips, _, _) = runs
    planned = was.index[was.tour_category != "atwork"]
    assert planned.isin(now.index).all() and len(now) == pytest.approx(len(was), rel=0.002)
    assert list(now.columns) == list(was.columns) and list(trips.columns) == list(was_trips.columns)
    now, was = now.loc[planned], was.loc[planned]
    assert ((now.start == was.start) & (now.end == was.end)).mean() > 0.97
    assert (now.tour_mode == was.tour_mode).mean() > 0.99
    assert (now.destination == was.destination).all()


def test_in_rounds_a_tours_hours_are_its_trips(runs):
    tours, trips, _, _ = runs[1]
    hours = trips.groupby("tour_id").depart.agg(["min", "max"]).reindex(tours.index)
    assert (hours["min"] == tours.start).all() and (hours["max"] == tours.end).all()
    assert (tours.duration == tours.end - tours.start).all()
