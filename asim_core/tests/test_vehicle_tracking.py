"""
The household vehicle tracking example (example_extensions/vehicle_tracking): its rules
on made-up households, one rule per test.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

HERE = Path(__file__).resolve().parent
STEP_FILE = HERE.parent / "example_extensions" / "vehicle_tracking" / "asim_core_steps" / "household_vehicle_tracking.py"
SHARED = ["SHARED2FREE", "SHARED2PAY", "SHARED3FREE", "SHARED3PAY"]
NON_HH = "non_hh_veh"


def _module():
    spec = importlib.util.spec_from_file_location("household_vehicle_tracking_example", STEP_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TRACK = _module().track_vehicles


def _tours(rows):
    """rows: (tour_id, household_id, category, start, end, mode, selected_vehicle[, parent_tour_id])"""
    df = pd.DataFrame([r if len(r) == 8 else (*r, np.nan) for r in rows],
                      columns=["tour_id", "household_id", "tour_category", "start", "end", "tour_mode",
                               "selected_vehicle", "parent_tour_id"]).set_index("tour_id")
    return df


def _vehicles(rows):
    """rows: (vehicle_id, household_id, vehicle_type, vehicle_num)"""
    return pd.DataFrame(rows, columns=["vehicle_id", "household_id", "vehicle_type", "vehicle_num"]).set_index("vehicle_id")


def _track(tours, vehicles, carpool=True):
    return TRACK(tours, vehicles, shared_ride_modes=SHARED, non_household=NON_HH, carpool_together=carpool)


def test_one_car_two_drivers_at_once_the_first_to_leave_keeps_it():
    t = _tours([(1, 10, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A"),
                (2, 10, "non_mandatory", 9, 12, "DRIVEALONEFREE", "Car_A")])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1)]))
    assert r.loc[1].tolist() == [100, "kept", "Car_A"]
    assert r.loc[2].tolist() == [-1, "no_car", NON_HH]


def test_a_tour_whose_car_is_out_takes_another_free_household_car():
    t = _tours([(1, 10, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A"),
                (2, 10, "non_mandatory", 9, 12, "DRIVEALONEFREE", "Car_A")])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1), (101, 10, "Car_B", 2)]))
    assert r.loc[2].tolist() == [101, "other_car", "Car_B"]


def test_two_cars_of_one_type_are_two_cars():
    t = _tours([(1, 10, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A"),
                (2, 10, "mandatory", 8, 16, "DRIVEALONEFREE", "Car_A")])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1), (101, 10, "Car_A", 2)]))
    assert r["vehicle_id"].tolist() == [100, 101]
    assert r["vehicle_tracking"].tolist() == ["kept", "kept"]


def test_a_car_back_in_the_period_another_tour_leaves_can_take_it():
    t = _tours([(1, 10, "non_mandatory", 7, 9, "DRIVEALONEFREE", "Car_A"),
                (2, 10, "non_mandatory", 9, 12, "DRIVEALONEFREE", "Car_A")])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1)]))
    assert r["vehicle_tracking"].tolist() == ["kept", "kept"]
    assert r["vehicle_id"].tolist() == [100, 100]


def test_shared_rides_leaving_together_share_the_car_until_the_later_one_is_back():
    t = _tours([(1, 10, "mandatory", 7, 13, "SHARED2FREE", "Car_A"),
                (2, 10, "mandatory", 7, 15, "SHARED2FREE", "Car_A"),
                (3, 10, "non_mandatory", 14, 16, "DRIVEALONEFREE", "Car_A")])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1)]))
    assert r["vehicle_tracking"].tolist() == ["kept", "carpool", "no_car"]
    assert r["vehicle_id"].tolist() == [100, 100, -1]


def test_without_carpools_each_shared_ride_needs_a_car_of_its_own():
    t = _tours([(1, 10, "mandatory", 7, 13, "SHARED2FREE", "Car_A"),
                (2, 10, "mandatory", 7, 15, "SHARED2FREE", "Car_A")])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1)]), carpool=False)
    assert r["vehicle_tracking"].tolist() == ["kept", "no_car"]


def test_a_drive_alone_tour_is_not_a_carpool():
    t = _tours([(1, 10, "mandatory", 7, 13, "DRIVEALONEFREE", "Car_A"),
                (2, 10, "mandatory", 7, 15, "SHARED2FREE", "Car_A")])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1)]))
    assert r["vehicle_tracking"].tolist() == ["kept", "no_car"]


def test_at_the_same_period_a_mandatory_tour_keeps_the_car():
    t = _tours([(1, 10, "non_mandatory", 7, 9, "DRIVEALONEFREE", "Car_A"),
                (2, 10, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A")])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1)]))
    assert r.loc[2, "vehicle_tracking"] == "kept"
    assert r.loc[1, "vehicle_tracking"] == "no_car"


def test_at_work_subtours_use_their_parent_tours_car():
    t = _tours([(1, 10, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A"),
                (2, 10, "mandatory", 8, 16, "DRIVEALONEFREE", "Car_A"),
                (3, 10, "atwork", 12, 13, "DRIVEALONEFREE", "Car_A", 1),
                (4, 10, "atwork", 12, 13, "DRIVEALONEFREE", "Car_A", 2)])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1)]))
    assert r.loc[3].tolist() == [100, "parent_car", "Car_A"]
    assert r.loc[4].tolist() == [-1, "parent_car", NON_HH]  # its parent tour found no household car


def test_tours_without_a_household_car_are_left_as_they_are():
    t = _tours([(1, 10, "mandatory", 7, 17, "WALK_LOC", np.nan),
                (2, 10, "non_mandatory", 9, 12, "TNC_SINGLE", np.nan),
                (3, 10, "non_mandatory", 9, 12, "DRIVEALONEFREE", NON_HH),
                (4, 11, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A")])  # household 11 owns no car
    r = _track(t, _vehicles([(100, 10, "Car_A", 1)]))
    assert r.loc[[1, 2, 3], "vehicle_tracking"].tolist() == ["", "", ""]
    assert pd.isna(r.loc[1, "selected_vehicle"]) and r.loc[3, "selected_vehicle"] == NON_HH
    assert r.loc[4].tolist() == [-1, "no_car", NON_HH]


def test_households_are_tracked_apart():
    t = _tours([(1, 10, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A"),
                (2, 11, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A")])
    r = _track(t, _vehicles([(100, 10, "Car_A", 1), (200, 11, "Car_A", 1)]))
    assert r["vehicle_id"].tolist() == [100, 200]
    assert r.attrs["vehicle_uses"] == {100: 1, 200: 1}


def test_tours_without_a_household_car_get_a_car_from_outside_it_only_for_car_modes():
    vehicle_for_mode = _module().vehicle_for_mode
    v = vehicle_for_mode(["WALK", "SHARED2FREE", "TNC_SINGLE", "DRIVEALONEFREE"], car_modes=["DRIVEALONEFREE"],
                         shared_ride_modes=SHARED, non_household=NON_HH)
    assert v.tolist() == [None, NON_HH, None, NON_HH]


# --- the whole model: MTC extended, with the step after tour mode choice -----------------------------

REPO = HERE.parents[1]
MTC_EXT = REPO / "activitysim" / "examples" / "prototype_mtc_extended"
MTC = REPO / "activitysim" / "examples" / "prototype_mtc"


CAR_MODES = ["DRIVEALONEFREE", "DRIVEALONEPAY", "DRIVE_LOC", "DRIVE_LRF", "DRIVE_EXP", "DRIVE_HVY", "DRIVE_COM"]
TRACED_HH = 703041  # in the 500-household sample, a household with a tour that chooses again


def _run_mtc_extended(tmp_path, car_modes_setting: str):
    """MTC extended, 500 households, the step after tour mode choice, household TRACED_HH traced."""
    import shutil
    import subprocess
    import sys

    import yaml

    models = yaml.safe_load((MTC_EXT / "configs" / "settings.yaml").read_text(encoding="utf-8"))["models"]
    i = models.index("tour_mode_choice_simulate") + 1
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text(
        f"inherit_settings: True\nhouseholds_sample_size: 500\ntrace_hh_id: {TRACED_HH}\n"
        + yaml.safe_dump({"models": models[:i] + ["household_vehicle_tracking"] + models[i:]}, sort_keys=False),
        encoding="utf-8")
    example = STEP_FILE.parents[1]
    settings = (example / "configs" / "household_vehicle_tracking.yaml").read_text(encoding="utf-8")
    assert "CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR: unavailable" in settings
    (overlay / "household_vehicle_tracking.yaml").write_text(
        settings.replace("CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR: unavailable",
                         f"CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR: {car_modes_setting}"), encoding="utf-8")
    ext = tmp_path / "extensions"
    ext.mkdir()
    (ext / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(example / "asim_core_steps", ext / "asim_core_steps")
    out = tmp_path / "output"
    run = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(tmp_path), "-c", str(overlay),
                          "-c", str(MTC_EXT / "configs"), "-c", str(MTC / "configs"), "-d", str(MTC / "data"),
                          "-e", str(ext), "-o", str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    return out, run.stdout + run.stderr


def _trace(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / "asim_core" / "trace" / f"household_vehicle_tracking.{name}.csv")


@pytest.mark.skipif(not (MTC_EXT / "configs" / "settings.yaml").exists(), reason="no MTC extended example")
def test_mtc_extended_with_vehicle_tracking(tmp_path):
    out, log = _run_mtc_extended(tmp_path, "unavailable")
    tours = pd.read_csv(out / "final_tours.csv").set_index("tour_id")
    status = tours["vehicle_tracking"].fillna("")
    assert {"kept", "no_car", "chose_again"} <= set(status)
    # tours that chose again have no mode that needs a household car, and no household car
    again = tours[status == "chose_again"]
    assert not again["tour_mode"].isin(CAR_MODES).any()
    assert (again["tour_mode"] != again["tour_mode_before_tracking"]).all()
    assert (again["vehicle_id"] == -1).all()
    # the tracked car is the tour's selected_vehicle at the end of the run (after at-work subtour mode choice)
    vehicles = pd.read_csv(out / "final_vehicles.csv").set_index("vehicle_id")
    with_car = tours[tours["vehicle_id"] >= 0]
    assert (with_car["selected_vehicle"].to_numpy() == vehicles.loc[with_car["vehicle_id"].astype(int), "vehicle_type"].to_numpy()).all()
    assert (tours.loc[status == "no_car", "selected_vehicle"] == NON_HH).all()
    # no household car on two car trips at once (shared rides leaving together are one car trip)
    car = tours[(tours["vehicle_id"] >= 0) & (tours["tour_category"] != "atwork")]
    for period in range(int(tours["start"].min()), int(tours["end"].max()) + 1):
        away = car[(car["start"] <= period) & (car["end"] > period)]
        trip = np.where(away["tour_mode"].isin(SHARED), away["vehicle_id"].astype(str) + "|" + away["start"].astype(str),
                        away.index.astype(str))
        assert (pd.Series(trip, index=away.index).groupby(away["vehicle_id"]).nunique() <= 1).all(), period
    # the rule is in the run's log
    assert "choose their tour mode again with tour mode choice's own model and spec, without DRIVEALONEFREE" in log
    # the traced household: its tracking, and its re-chosen tour's utilities with the car modes at -999
    tracking = _trace(out, "tracking")
    assert set(tracking["tour_id"]) == set(tours.index[tours["household_id"] == TRACED_HH]) - set(
        tours.index[tours["tour_category"] == "atwork"])
    traced_again = tracking.loc[tracking["vehicle_tracking"] == "chose_again", "tour_id"].tolist()
    assert traced_again
    choices = pd.concat([pd.read_csv(f) for f in (out / "asim_core" / "trace").glob(
        "household_vehicle_tracking.choose_again.*.choices.csv")]).set_index("tour_id")
    assert set(traced_again) <= set(choices.index)
    assert (choices.loc[traced_again, [f"utility_{m}" for m in CAR_MODES]] == -999).all().all()
    assert (choices.loc[traced_again, "choice"] == tours.loc[traced_again, "tour_mode"]).all()


@pytest.mark.skipif(not (MTC_EXT / "configs" / "settings.yaml").exists(), reason="no MTC extended example")
def test_mtc_extended_with_a_penalty_on_the_car_modes(tmp_path):
    out, log = _run_mtc_extended(tmp_path, "-2.0")
    assert "with -2 added to the utility of DRIVEALONEFREE" in log
    tours = pd.read_csv(out / "final_tours.csv").set_index("tour_id")
    again = tours[tours["vehicle_tracking"] == "chose_again"]
    assert len(again)
    # a tour that still chooses a car mode drives a car from outside the household
    still = again[again["tour_mode"].isin(CAR_MODES)]
    assert (still["selected_vehicle"] == NON_HH).all() and (still["vehicle_id"] == -1).all()
    # in the trace, the car modes are penalised, not taken away
    choices = pd.concat([pd.read_csv(f) for f in (out / "asim_core" / "trace").glob(
        "household_vehicle_tracking.choose_again.*.choices.csv")])
    assert len(choices)
    assert (choices[[f"utility_{m}" for m in ["DRIVEALONEFREE"]]] > -100).all().all()
