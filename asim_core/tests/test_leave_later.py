"""Late trips leave later (leave_later.py; day_state.yaml LATE_TRIPS_LEAVE_LATER)."""

import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from asim_core import day_state
from asim_core.day_state import DayState, TravelTimes
from asim_core.day_state_settings import CAR_STEPS, parse
from asim_core.leave_later import first_hours, last_step, leave_later
from asim_core.skims import TimePeriods
from asim_core.store import Store, Table

HERE = Path(__file__).resolve().parent
MWCOG = HERE.parents[1] / "activitysim" / "examples" / "prototype_mwcog"
DAY_STATE = HERE.parent / "docs" / "day_state_mwcog.yaml"
TIMES = {"DEFAULT_MODE": "DRIVE", "TRAVEL_TIME": {"DRIVE": {"skims": ["T"]}}, "SKIMS_WITHOUT_PERIODS": ["T"]}


def test_off_unless_set():
    assert not parse({**TIMES, "CHECKS": True}).LATE_TRIPS_LEAVE_LATER
    assert parse({**TIMES, "LATE_TRIPS_LEAVE_LATER": True}).on


def test_late_trips_are_moved_after_the_last_trip_step():
    assert last_step(["trip_scheduling", "trip_mode_choice", "write_tables"]) == "trip_mode_choice"
    assert (last_step(["trip_mode_choice", "trip_scheduling", "household_vehicle_tracking_trips", "write_tables"])
            == "household_vehicle_tracking_trips")
    assert last_step(["initialize_landuse", "write_tables"]) is None


def _hours(rows, minutes, together=None, dwell=0.0, last=23):
    """rows: (person, hour), in the order of their days; ``minutes``: each trip's, or a function of rows and hours"""
    person, planned = (np.array(c) for c in zip(*rows, strict=True))
    took = minutes if callable(minutes) else lambda r, h: np.array(minutes, dtype=float)[r]
    hours, late = first_hours(person, planned.astype(float), np.arange(len(rows)) if together is None else
                              np.array(together), took, 60.0, dwell, last)
    return list(hours), list(late)


def test_a_trip_leaves_in_the_first_hour_it_can():
    # 17:00, 40 minutes; 17:00, 40 minutes; the next can leave at 18:20; the next person's day is their own
    assert _hours([(1, 17), (1, 17), (1, 17), (2, 17)], [40, 40, 5, 5]) == ([17, 17, 18, 17], [False] * 4)


def test_trips_that_can_leave_in_their_hour_stay():
    assert _hours([(1, 8), (1, 8), (1, 12)], [59, 100, 5])[0] == [8, 8, 12]  # ready at 8:59, the hour's last minute
    assert _hours([(1, 8), (1, 8), (1, 12)], [59, 100, 5], dwell=1)[0] == [8, 9, 12]


def test_the_trips_after_follow_only_if_they_have_to():
    assert _hours([(1, 8), (1, 8), (1, 9), (1, 12)], [130, 60, 5, 5])[0] == [8, 10, 11, 12]


def test_people_travelling_together_leave_when_the_last_can():
    # person 2 is only back at 19:10 for the trip both make; person 1's next trip then waits too
    rows = [(1, 17), (1, 18), (2, 17), (2, 17)]
    assert _hours(rows, [30, 20, 130, 30], together=[0, 1, 2, 0]) == ([19, 19, 17, 19], [False] * 4)


def test_travel_times_are_those_of_the_hour_a_trip_leaves_in():
    def minutes(rows, hours):  # an hour and a half at 17:00, five minutes after that
        return np.where(hours == 17, 90.0, 5.0)

    assert _hours([(1, 17), (1, 17), (1, 18)], minutes)[0] == [17, 18, 18]


def test_past_the_last_hour_a_trip_is_still_late():
    assert _hours([(1, 23), (1, 23)], [90, 5]) == ([23, 23], [False, True])


class Ctx:
    """Zones are minutes apart on a line."""

    def skim_positions(self, z):
        return np.asarray(z, dtype=np.int64)

    def skim(self, name, o, d, by_period=None):
        return np.abs(np.asarray(o) - np.asarray(d)).astype(float)


def _run(monkeypatch, tours, trips, **tables):
    """tours: (tour, person, category, start, end, parent); trips: (trip, person, tour, outbound, number, hour, from,
    to), columns as 1.x has them."""
    monkeypatch.setattr(day_state, "PERIOD", 60)
    options = pd.DataFrame([(s, e) for s, e in itertools.product(range(5, 24), repeat=2) if s <= e],
                           columns=["start", "end"])
    day = DayState(False, False, 0.0, TravelTimes(parse(TIMES), TimePeriods(periods=[0, 24], labels=["ALL"])),
                   schedules=options)
    t = pd.DataFrame(tours, columns=["tour_id", "person_id", "tour_category", "start", "end", "parent_tour_id"])
    t = t.astype({"start": np.int8, "end": np.int8}).set_index("tour_id")
    t["duration"] = t.end - t.start
    t["tdd"] = [options.index[(options.start == s) & (options.end == e)][0] for s, e in zip(t.start, t.end, strict=True)]
    x = pd.DataFrame(trips, columns=["trip_id", "person_id", "tour_id", "outbound", "trip_num", "depart", "origin",
                                     "destination"]).set_index("trip_id").assign(trip_mode="DRIVE")
    x["escort_participants"] = "3"
    store = Store([Table.from_pandas("tours", t), Table.from_pandas("trips", x),
                   *(Table.from_pandas(name, df) for name, df in tables.items())])
    changed, counts = leave_later(Ctx(), day, store)
    for name, frame in (("tours", t), ("trips", x)):
        for c, v in changed.get(name, {}).items():
            assert v.dtype == frame[c].dtype
            frame[c] = v
    assert (t.duration == t.end - t.start).all()
    assert (options.loc[t.tdd, ["start", "end"]].to_numpy() == t[["start", "end"]].to_numpy()).all()
    return t, x, counts


def test_a_tours_hours_follow_its_trips(monkeypatch):
    # work, home at 17:00 + 100 minutes; then shopping, planned for 17:00
    t, x, counts = _run(monkeypatch, [(1, 1, "mandatory", 8, 17, np.nan), (2, 1, "non_mandatory", 17, 19, np.nan)],
                        [(11, 1, 1, True, 1, 8, 0, 100), (12, 1, 1, False, 1, 17, 100, 0),
                         (21, 1, 2, True, 1, 17, 0, 10), (22, 1, 2, False, 1, 19, 10, 0)])
    assert list(x.depart) == [8, 17, 18, 19]
    assert t.loc[2, ["start", "end"]].tolist() == [18, 19] and t.loc[1, ["start", "end"]].tolist() == [8, 17]
    assert counts == {"trips": 1, "tours with other hours": 1, "still late": 0}


def test_nothing_changes_when_nothing_is_late(monkeypatch):
    t, x, counts = _run(monkeypatch, [(1, 1, "mandatory", 8, 17, np.nan)],
                        [(11, 1, 1, True, 1, 8, 0, 100), (12, 1, 1, False, 1, 17, 100, 0)])
    assert counts == {"trips": 0, "tours with other hours": 0, "still late": 0}


def test_an_escorted_child_leaves_with_the_parent(monkeypatch):
    # the parent (person 1) is back from an early tour at 8:40 + 80 minutes, then takes the child (2) to school
    t, x, _ = _run(monkeypatch,
                   [(1, 1, "non_mandatory", 6, 8, np.nan), (2, 1, "mandatory", 8, 17, np.nan),
                    (3, 2, "mandatory", 8, 15, np.nan)],
                   [(11, 1, 1, True, 1, 6, 0, 80), (12, 1, 1, False, 1, 8, 80, 0), (21, 1, 2, True, 1, 8, 0, 5),
                    (22, 1, 2, True, 2, 9, 5, 30), (23, 1, 2, False, 1, 17, 30, 0), (31, 2, 3, True, 1, 8, 0, 5),
                    (32, 2, 3, False, 1, 15, 5, 0)],
                   school_escort_trips=pd.DataFrame({"chauf_tour_id": [2, 2]}, index=pd.Index([21, 31], name="trip_id")))
    assert x.depart[21] == x.depart[31] == 9
    assert t.start[2] == t.start[3] == 9 and t.end[3] == 15


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """MWCOG's example, 3,000 households, 1.x's own steps: without the option and with it."""
    def one(on):
        w = tmp_path_factory.mktemp("later" if on else "as_1x")
        (w / "overlay").mkdir()
        (w / "overlay" / "settings.yaml").write_text(
            "inherit_settings: True\nhouseholds_sample_size: 3000\nmultiprocess: False\n", encoding="utf-8")
        day = {**yaml.safe_load(DAY_STATE.read_text(encoding="utf-8")), "FEASIBLE_ONLY": False,
               "LATE_TRIPS_LEAVE_LATER": on}
        del day["VEHICLES"], day["MINUTES_PER_STOP"]
        (w / "overlay" / "day_state.yaml").write_text(yaml.safe_dump(day, sort_keys=False), encoding="utf-8")
        run = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(w), "-c", str(w / "overlay"),
                              "-c", str(MWCOG / "configs"), "-d", str(MWCOG / "data"), "-o", str(w / "out")],
                             capture_output=True, text=True)
        assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
        checks = pd.read_csv(w / "out" / "asim_core" / "day_checks.csv")
        return (pd.read_csv(w / "out" / "final_tours.csv", index_col="tour_id"),
                pd.read_csv(w / "out" / "final_trips.csv", index_col="trip_id"),
                checks.groupby("check")["count"].last())

    tmp_path_factory.getbasetemp()  # (made once, before both runs ask for it)
    with ThreadPoolExecutor(2) as pool:
        return tuple(pool.map(one, (False, True)))


def test_a_run_moves_its_late_trips(runs):
    (_, _, before), (_, _, after) = runs
    assert before["trips_late"] > 200
    # one person's: a tour from the day's first half hour to its last, and three more
    assert after["trips_late"] <= 5
    assert not after.drop("trips_late").any(), after


def test_a_run_changes_only_times(runs):
    (tours, trips, _), (tours_now, trips_now, _) = runs
    times = ["start", "end", "duration", "tdd"]
    pd.testing.assert_frame_equal(tours.drop(columns=times), tours_now.drop(columns=times))
    pd.testing.assert_frame_equal(trips.drop(columns="depart"), trips_now.drop(columns="depart"))
    assert (trips_now.depart >= trips.depart).all()
    hours = trips_now.groupby("tour_id").depart.agg(["min", "max"]).reindex(tours_now.index)
    assert (hours["min"] == tours_now.start).all() and (hours["max"] == tours_now.end).all()


def test_a_calibration_gives_the_same_day(tmp_path):
    """MWCOG's example with everything in its day_state.yaml on, run in one stretch, and again step by step as a
    calibration does, whose coefficients are held, without its final run and with it: the same day. Late trips move
    once in each, after the last trip step. In two processes too: the day checks count the households of both."""
    models = yaml.safe_load((MWCOG / "configs" / "settings.yaml").read_text(encoding="utf-8"))["models"]
    for step, after in CAR_STEPS.items():
        models.insert(models.index(after) + 1, step)
    held = {"auto_ownership_simulate": ("auto_ownership_coeffs.csv", "coef_cars1_asc"),
            "trip_mode_choice": ("trip_mode_choice_coefficients.csv", "coef_bike_ASC_walk_eatout")}

    def run(name):
        w = tmp_path / name
        w.mkdir()
        (w / "settings.yaml").write_text(yaml.safe_dump({
            "inherit_settings": True, "households_sample_size": 1500, "models": models,
            "multiprocess": name == "two processes", "num_processes": 2, "multiprocess_steps": [
                {"name": "mp_initialize", "begin": models[0]},
                {"name": "mp_households", "begin": "school_location", "slice": {"tables": ["households", "persons"]}},
                {"name": "mp_summarize", "begin": "write_data_dictionary"}]}, sort_keys=False), encoding="utf-8")
        (w / "day_state.yaml").write_bytes(DAY_STATE.read_bytes())
        if name != "whole":
            for step, (file, coefficient) in held.items():
                (w / file).write_bytes((MWCOG / "configs" / file).read_bytes())
                (w / f"{step}_targets.csv").write_text(
                    "description,coefficient,model_value,target_value,hold_fast,min,max,damping,method,tolerance\n"
                    f"held,{coefficient},len(households),1,TRUE,,,1,log_ratio,0.1\n", encoding="utf-8")
            (w / "calibration.yaml").write_text(yaml.safe_dump({
                "enable": True, "run": {"calibrate_models": list(held), "final_run": name != "calibrated"},
                "model_settings": {step: {"calibration_spec": f"{step}_targets.csv", "submodel_max_iterations": 2}
                                   for step in held}}), encoding="utf-8")
        done = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(w), "-c", str(w), "-c",
                               str(MWCOG / "configs"), "-d", str(MWCOG / "data"), "-o", str(w / "out")],
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        return w / "out", done.stdout + done.stderr

    with ThreadPoolExecutor(3) as pool:
        (whole, _), *calibrated, (split, _) = pool.map(run, ("whole", "calibrated", "final run", "two processes"))
    for (out, log), times in zip(calibrated, (1, 2), strict=True):
        assert log.count("late trips leave later") == times and "household_vehicle_tracking_trips: late trips" in log
        for file in ("final_households.csv", "final_persons.csv", "final_tours.csv", "final_trips.csv"):
            assert (whole / file).read_bytes() == (out / file).read_bytes(), file
        pd.testing.assert_frame_equal(*(pd.read_csv(o / "asim_core" / "day_checks.csv") for o in (whole, out)))
    # (the rows are in the split's order, process by process)
    pd.testing.assert_frame_equal(*(pd.read_csv(o / "final_trips.csv").set_index("trip_id").sort_index()
                                    for o in (whole, split)))
    checks = [pd.read_csv(o / "asim_core" / "day_checks.csv") for o in (whole, split)]
    pd.testing.assert_frame_equal(*checks)
    assert checks[0]["count"].sum() > 0
