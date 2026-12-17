"""Tests for the time-space example extension (example_extensions/time_space)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent / "example_extensions" / "time_space"
STEP_FILE = EXAMPLE / "asim_core_steps" / "time_space.py"


def _module():
    spec = importlib.util.spec_from_file_location("time_space_example", STEP_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TS = _module()
HOURS = {h: 0 for h in range(1, 24)}  # one time period: travel minutes in column 0


def _tours(rows):
    """rows: (tour_id, household_id, person_id, category, start, end[, parent_tour_id])"""
    df = pd.DataFrame([r if len(r) == 7 else (*r, np.nan) for r in rows],
                      columns=["tour_id", "household_id", "person_id", "tour_category", "start", "end", "parent_tour_id"])
    df["tour_mode"] = "DRIVEALONEFREE"
    return df.set_index("tour_id")


def _trips(rows, tours):
    """rows: (trip_id, tour_id, outbound, trip_num, depart)"""
    df = pd.DataFrame(rows, columns=["trip_id", "tour_id", "outbound", "trip_num", "depart"]).set_index("trip_id")
    df["household_id"] = tours["household_id"].reindex(df["tour_id"]).to_numpy()
    df["person_id"] = tours["person_id"].reindex(df["tour_id"]).to_numpy()
    df["origin"], df["destination"] = 1, 2
    return df


def _run(trips, tours, minutes, *, move=True, participants=None, fixed_trips=(), dwell=0.0, last_hour=23):
    """The rules on made-up trips, each taking ``minutes`` ({trip_id: minutes}, default 10)."""
    seq, persons = TS.day_sequence(trips, tours, participants)
    travel = np.array([[minutes.get(t, 10.0)] for t in seq["trip_id"]])
    fixed = seq["trip_id"].isin(list(fixed_trips)).to_numpy()
    new, late, status = TS.propagate(seq, persons, travel, HOURS, move=move, fixed=fixed, dwell=dwell,
                                     last_hour=last_hour)
    return pd.DataFrame({"depart": new, "late": late, "status": status}, index=seq["trip_id"].to_numpy()), seq


ONE = _tours([(1, 10, 100, "non_mandatory", 9, 12)])


def test_trips_that_fit_keep_their_hours():
    trips = _trips([(11, 1, True, 1, 9), (12, 1, True, 2, 10), (16, 1, False, 1, 12)], ONE)
    r, _ = _run(trips, ONE, {11: 50, 12: 40, 16: 30})
    assert r["depart"].tolist() == [9, 10, 12] and (r["status"] == "").all() and (r["late"] == 0).all()


def test_trips_packed_into_one_hour_move_to_the_first_hours_they_can_leave():
    # three 40-minute trips all scheduled at 9: the second can't leave before 9:40 + ..., the third before 10:20
    tours = _tours([(1, 10, 100, "non_mandatory", 9, 9)])
    trips = _trips([(11, 1, True, 1, 9), (12, 1, True, 2, 9), (16, 1, False, 1, 9)], tours)
    r, seq = _run(trips, tours, {11: 40, 12: 40, 16: 40})
    assert r["depart"].tolist() == [9, 9, 10]  # leaves at 9:00, 9:40, 10:20
    assert r["status"].tolist() == ["", "", "moved"]
    upd = TS.updated_tours(tours, seq, r["depart"].to_numpy(), r["status"].to_numpy())
    assert upd.loc[1, ["start", "end", "status"]].tolist() == [9, 10, "moved"]


def test_a_check_moves_nothing_and_says_how_late():
    tours = _tours([(1, 10, 100, "non_mandatory", 9, 9)])
    trips = _trips([(11, 1, True, 1, 9), (16, 1, False, 1, 9)], tours)
    r, _ = _run(trips, tours, {11: 75, 16: 10}, move=False)
    assert r["depart"].tolist() == [9, 9]
    assert r.loc[16, "late"] == pytest.approx(15, abs=0.01)  # could leave at 10:15, 15 minutes after its hour


def test_a_late_tour_pushes_the_same_persons_next_tour_not_anothers():
    tours = _tours([(1, 10, 100, "non_mandatory", 9, 9), (2, 10, 100, "non_mandatory", 10, 12),
                    (3, 10, 101, "non_mandatory", 10, 12)])
    trips = _trips([(11, 1, True, 1, 9), (16, 1, False, 1, 9), (21, 2, True, 1, 10), (26, 2, False, 1, 12),
                    (31, 3, True, 1, 10), (36, 3, False, 1, 12)], tours)
    r, seq = _run(trips, tours, {11: 50, 16: 50})  # home at 10:40 at the earliest
    assert r.loc[16, "depart"] == 9 and r.loc[16, "status"] == ""  # leaves at 9:50: still its hour
    assert r.loc[21, "depart"] == 10                                 # leaves at 10:40: still 10
    tours2 = _tours([(1, 10, 100, "non_mandatory", 9, 9), (2, 10, 100, "non_mandatory", 10, 12),
                     (3, 10, 101, "non_mandatory", 10, 12)])
    r, seq = _run(trips, tours2, {11: 50, 16: 80})  # home at 11:10
    assert r.loc[21, "depart"] == 11 and r.loc[21, "status"] == "moved"
    assert r.loc[31, "depart"] == 10 and r.loc[31, "status"] == ""  # someone else's tour isn't moved
    upd = TS.updated_tours(tours2, seq, r["depart"].to_numpy(), r["status"].to_numpy())
    assert upd.loc[2, ["start", "end"]].tolist() == [11, 12]


def test_a_joint_tour_waits_for_every_participant():
    tours = _tours([(1, 10, 100, "non_mandatory", 9, 9), (5, 10, 101, "joint", 10, 12)])
    trips = _trips([(11, 1, True, 1, 9), (16, 1, False, 1, 9), (51, 5, True, 1, 10), (56, 5, False, 1, 12)], tours)
    participants = pd.DataFrame({"tour_id": [5, 5], "person_id": [100, 101]})
    r, _ = _run(trips, tours, {11: 60, 16: 30}, participants=participants)  # person 100 is home at 10:30... at 10:30
    assert r.loc[51, "depart"] == 10  # 10:30 is still hour 10
    r, _ = _run(trips, tours, {11: 60, 16: 70}, participants=participants)  # home at 11:10
    assert r.loc[51, "depart"] == 11 and r.loc[51, "status"] == "moved"


def test_at_work_subtours_sit_inside_their_work_tour():
    tours = _tours([(1, 10, 100, "mandatory", 8, 17), (2, 10, 100, "atwork", 12, 12, 1)])
    trips = _trips([(11, 1, True, 1, 8), (16, 1, False, 1, 17), (21, 2, True, 1, 12), (26, 2, False, 1, 12)], tours)
    seq, persons = TS.day_sequence(trips, tours)
    assert seq["trip_id"].tolist() == [11, 21, 26, 16]
    assert persons == {1: [100]}
    r, _ = _run(trips, tours, {21: 45, 26: 45})  # back at work at 13:30
    assert r.loc[26, "depart"] == 12 and r.loc[16, "depart"] == 17


def test_no_trip_leaves_after_the_last_hour():
    tours = _tours([(1, 10, 100, "non_mandatory", 22, 22)])
    trips = _trips([(11, 1, True, 1, 22), (16, 1, False, 1, 22)], tours)
    r, _ = _run(trips, tours, {11: 150}, last_hour=23)  # could leave at 0:30
    assert r.loc[16, "depart"] == 23 and r.loc[16, "status"] == "no_time"
    assert r.loc[16, "late"] == pytest.approx(30, abs=0.01)


def test_fixed_trips_keep_their_hour_and_nothing_passes_them():
    tours = _tours([(1, 10, 100, "non_mandatory", 14, 14)])
    trips = _trips([(11, 1, True, 1, 14), (12, 1, True, 2, 14), (16, 1, False, 1, 14)], tours)
    r, _ = _run(trips, tours, {11: 50, 12: 30}, fixed_trips=[16])
    assert r["depart"].tolist() == [14, 14, 14]
    assert r.loc[12, "status"] == "" and r.loc[16, "status"] == "kept_late"
    r, _ = _run(trips, tours, {11: 70, 12: 30}, fixed_trips=[16])  # trip 12 can't leave before 15:10
    assert r.loc[12, "depart"] == 14 and r.loc[12, "status"] == "no_time"  # not past the fixed trip at 14


def test_minutes_at_a_stop_count():
    tours = _tours([(1, 10, 100, "non_mandatory", 9, 9)])
    trips = _trips([(11, 1, True, 1, 9), (12, 1, True, 2, 9)], tours)
    assert _run(trips, tours, {11: 55})[0].loc[12, "depart"] == 9
    assert _run(trips, tours, {11: 55}, dwell=10)[0].loc[12, "depart"] == 10


# --- the whole model: MTC extended, 500 households -------------------------------------------------------------

REPO = HERE.parents[1]
MTC_EXT = REPO / "activitysim" / "examples" / "prototype_mtc_extended"
MTC = REPO / "activitysim" / "examples" / "prototype_mtc"


@pytest.mark.skipif(not (MTC_EXT / "configs" / "settings.yaml").exists(), reason="no MTC extended example")
def test_mtc_extended_with_time_space_feasibility(tmp_path):
    import shutil
    import subprocess
    import sys

    import yaml

    models = yaml.safe_load((MTC_EXT / "configs" / "settings.yaml").read_text(encoding="utf-8"))["models"]
    i = models.index("trip_mode_choice") + 1
    models = models[:i] + ["time_space_feasibility", "time_space_check"] + models[i:]
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text("inherit_settings: True\nhouseholds_sample_size: 500\n"
                                           + yaml.safe_dump({"models": models}, sort_keys=False), encoding="utf-8")
    shutil.copy(EXAMPLE / "configs" / "time_space.yaml", overlay)
    ext = tmp_path / "extensions"
    ext.mkdir()
    (ext / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(EXAMPLE / "asim_core_steps", ext / "asim_core_steps")
    out = tmp_path / "output"
    run = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(tmp_path), "-c", str(overlay),
                          "-c", str(MTC_EXT / "configs"), "-c", str(MTC / "configs"), "-d", str(MTC / "data"),
                          "-e", str(ext), "-o", str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    log = run.stdout + run.stderr
    assert "time_space_feasibility: moves each trip that can't leave in its hour" in log
    assert "travel times by each trip's mode" in log
    trips = pd.read_csv(out / "final_trips.csv").set_index("trip_id")
    tours = pd.read_csv(out / "final_tours.csv").set_index("tour_id")
    status = trips["time_space"].fillna("")
    assert (status == "moved").any()
    moved = trips[status == "moved"]
    assert (moved["depart"] > moved["depart_before_time_space"]).all()
    assert (trips.loc[status == "", "depart"] == trips.loc[status == "", "depart_before_time_space"]).all()
    # after the repair, only the trips it reports still late are late, by the check after it
    late = trips["time_space_late"] > 0
    assert set(trips.index[late]) <= set(trips.index[status.isin(["no_time", "kept_late"])])
    # trips in order; moved tours start and end with their trips, later only, inside the day
    r = trips.sort_values(["tour_id", "outbound", "trip_num"], ascending=[True, False, True])
    assert not (r.groupby("tour_id")["depart"].diff() < 0).any()
    mt = tours[tours["time_space"].fillna("") != ""]
    assert len(mt) and (mt["start"] >= mt["start_before_time_space"]).all() and (mt["end"] >= mt["end_before_time_space"]).all()
    assert (mt["start"] == r.groupby("tour_id")["depart"].first().reindex(mt.index)).all()
    assert (mt["end"] == r.groupby("tour_id")["depart"].last().reindex(mt.index)).all()
    assert (tours["end"] <= 23).all() and (tours["duration"] == tours["end"] - tours["start"]).all()
    # no person on two tours at once
    ind = tours[~tours["tour_category"].isin(["atwork", "joint"])][["person_id", "start", "end"]]
    iv = ind.sort_values(["person_id", "start", "end"])
    assert not (iv["start"] < iv.groupby("person_id")["end"].shift()).any()
