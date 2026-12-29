"""
Household vehicle tracking (components/household_vehicle_tracking.py and household_vehicle_trips.py, the
day state's cars): their rules on made-up households, one rule per test, and MTC extended runs.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import yaml
import pandas as pd

HERE = Path(__file__).resolve().parent
DAY_STATE = HERE.parent / "docs" / "day_state.yaml"  # the MTC examples' settings, VEHICLES among them
SHARED = ["SHARED2FREE", "SHARED2PAY", "SHARED3FREE", "SHARED3PAY"]
NON_HH = "non_hh_veh"


from asim_core.components.household_vehicle_tracking import (  # noqa: E402
    chauffeur_tours, track_vehicles as TRACK, vehicle_for_mode)
from asim_core.day_state import passenger_tours  # noqa: E402
from asim_core.day_state_settings import Vehicles  # noqa: E402


def _tours(rows):
    """rows: (tour_id, household_id, category, start, end, mode, selected_vehicle[, parent_tour_id])"""
    df = pd.DataFrame([r if len(r) == 8 else (*r, np.nan) for r in rows],
                      columns=["tour_id", "household_id", "tour_category", "start", "end", "tour_mode",
                               "selected_vehicle", "parent_tour_id"]).set_index("tour_id")
    return df


def _vehicles(rows):
    """rows: (vehicle_id, household_id, vehicle_type, vehicle_num)"""
    return pd.DataFrame(rows, columns=["vehicle_id", "household_id", "vehicle_type", "vehicle_num"]).set_index("vehicle_id")


def _settings(**given) -> Vehicles:
    """VEHICLES settings with the MTC examples' modes."""
    modes = {k: v for k, v in yaml.safe_load(DAY_STATE.read_text(encoding="utf-8"))["VEHICLES"].items()
             if isinstance(v, list)}
    return Vehicles(**{**modes, **given})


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


def test_on_the_day_states_timeline_a_car_back_too_late_is_not_free():
    # both tours in the 17:00 hour by 1.x's hours (free by hours); in minutes, the car is back at 17:40, the
    # second tour must leave by 17:30 (it has a car only in the first case), or by 17:50 (it waits for the car)
    t = _tours([(1, 10, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A"),
                (2, 10, "non_mandatory", 17, 19, "DRIVEALONEFREE", "Car_A")])
    v = _vehicles([(100, 10, "Car_A", 1)])
    by_hours = _track(t, v)
    assert by_hours.loc[2, "vehicle_id"] == 100
    for latest, has_car in ((17 * 60 + 30, False), (17 * 60 + 50, True)):
        minutes = pd.DataFrame({"leave": [7 * 60, 17 * 60], "latest": [7 * 60 + 59, latest],
                                "back": [17 * 60 + 40, 19 * 60 + 20]}, index=pd.Index([1, 2], name="tour_id"))
        r = TRACK(t, v, shared_ride_modes=SHARED, non_household=NON_HH, minutes=minutes)
        assert (r.loc[2, "vehicle_id"] == 100) == has_car, latest


def test_a_childs_ride_to_school_does_not_hold_the_car_all_day():
    # two cars: one parent drives to work, a 7-year-old rides to school (someone drops the child off), and the
    # other parent drives to work after them: with the ride holding the second car, no car was left
    t = _tours([(1, 10, "mandatory", 7, 17, "DRIVEALONEFREE", "Car_A"),
                (2, 10, "mandatory", 8, 15, "SHARED2FREE", "Car_A"),
                (3, 10, "mandatory", 9, 17, "DRIVEALONEFREE", "Car_A")]).assign(person_id=[1, 2, 3])
    v = _vehicles([(100, 10, "Car_A", 1), (101, 10, "Car_A", 2)])
    assert _track(t, v).loc[3, "vehicle_tracking"] == "no_car"
    ages = pd.Series({1: 31, 2: 7, 3: 43})
    riders = passenger_tours(t, ages, _settings())
    r = TRACK(t, v, shared_ride_modes=SHARED, non_household=NON_HH, passengers=riders)
    assert r["vehicle_tracking"].tolist() == ["kept", "passenger", "kept"]
    assert r["vehicle_id"].tolist() == [100, -1, 101]
    assert r.loc[2, "selected_vehicle"] == "Car_A"  # as 1.x allocated it: only the household's car isn't held


def test_a_shared_ride_is_a_passengers_only_if_no_one_on_it_can_drive():
    t = _tours([(1, 10, "mandatory", 8, 15, "SHARED2FREE", "Car_A"),       # a 15-year-old
                (2, 10, "mandatory", 8, 15, "SHARED2FREE", "Car_A"),       # a 16-year-old may drive
                (3, 10, "mandatory", 8, 15, "DRIVEALONEFREE", "Car_A"),    # drives, whatever the age says
                (4, 10, "joint", 17, 19, "SHARED3FREE", "Car_A"),          # booked by the child, a parent along
                (5, 10, "joint", 17, 19, "SHARED3FREE", "Car_A"),          # two children
                (6, 10, "non_mandatory", 17, 19, "SHARED2FREE", "Car_A"),  # age not known: may drive
                ]).assign(person_id=[1, 2, 1, 1, 1, 9])
    ages = pd.Series({1: 15, 2: 16, 3: 40, 4: 8})
    members = pd.DataFrame({"tour_id": [4, 4, 5, 5], "person_id": [1, 3, 1, 4]})
    assert passenger_tours(t, ages, _settings(), members).tolist() == [True, False, False, False, True, False]
    assert not passenger_tours(t, ages, _settings(MINIMUM_DRIVING_AGE=0), members).any()  # off
    assert passenger_tours(t, ages, _settings(MINIMUM_DRIVING_AGE=17), members).tolist()[1]
    for wrong in ("sixteen", True, -1, None):
        with pytest.raises(ValueError, match="MINIMUM_DRIVING_AGE"):
            _settings(MINIMUM_DRIVING_AGE=wrong)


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


def test_an_escorted_childs_school_tour_takes_no_car_and_rides_with_the_chauffeur():
    # the parent drives the child to school at 6, is home at 8, and picks the child up at 14
    t = _tours([(1, 10, "mandatory", 6, 15, "SHARED2FREE", "Car_A"),       # the child's school tour
                (2, 10, "non_mandatory", 6, 8, "SHARED2FREE", "Car_A"),    # drop-off
                (3, 10, "non_mandatory", 14, 15, "SHARED2FREE", "Car_A")])  # pick-up
    cars = _vehicles([(100, 10, "Car_A", 1)])
    # without school escorting known, the child's tour holds the car all day and the pick-up has none
    r = _track(t, cars)
    assert r.loc[1, "vehicle_tracking"] == "kept" and r.loc[3, "vehicle_tracking"] == "no_car"
    # with it, the child rides in the chauffeur's car, and the car is home between the two
    escorted = chauffeur_tours(["1", "1"], [2, 3])
    assert escorted == {1: 3}  # escorted both ways: the later bundle's chauffeur, as 1.x's tour mode choice
    r = TRACK(t, cars, shared_ride_modes=SHARED, non_household=NON_HH, escorted=escorted)
    assert r.loc[1].tolist() == [-1, "with_chauffeur", "Car_A"]
    assert r.loc[2].tolist() == [100, "kept", "Car_A"] and r.loc[3].tolist() == [100, "kept", "Car_A"]


def test_an_escorted_child_whose_chauffeur_has_no_household_car_rides_in_a_car_from_outside_it():
    t = _tours([(1, 10, "mandatory", 6, 15, "SHARED2FREE", "Car_A"),
                (2, 10, "mandatory", 6, 18, "DRIVEALONEFREE", "Car_A"),
                (3, 10, "non_mandatory", 6, 8, "SHARED2FREE", "Car_A")])
    r = TRACK(t, _vehicles([(100, 10, "Car_A", 1)]), shared_ride_modes=SHARED, non_household=NON_HH,
              escorted={1: 3})
    assert r.loc[3, "vehicle_tracking"] == "no_car"
    assert r.loc[1].tolist() == [-1, "with_chauffeur", NON_HH]


def test_tours_without_a_household_car_get_a_car_from_outside_it_only_for_car_modes():

    v = vehicle_for_mode(["WALK", "SHARED2FREE", "TNC_SINGLE", "DRIVEALONEFREE"], car_modes=["DRIVEALONEFREE"],
                         shared_ride_modes=SHARED, non_household=NON_HH)
    assert v.tolist() == [None, NON_HH, None, NON_HH]


# --- the whole model: MTC extended, with the step after tour mode choice -----------------------------

REPO = HERE.parents[1]
MTC_EXT = REPO / "activitysim" / "examples" / "prototype_mtc_extended"
MTC = REPO / "activitysim" / "examples" / "prototype_mtc"


CAR_MODES = ["DRIVEALONEFREE", "DRIVEALONEPAY", "DRIVE_LOC", "DRIVE_LRF", "DRIVE_EXP", "DRIVE_HVY", "DRIVE_COM"]
TRACED_HH = 703041  # in the 500-household sample, a household with a tour that chooses again


def _run_mtc_extended(tmp_path, car_modes_setting: str | float, traced_hh: int = TRACED_HH,
                      times: str = "hours", together: bool = False, feasible: bool = False,
                      minutes_per_stop=None, drop_offs=None):
    """MTC extended, 500 households, with the two car steps, household ``traced_hh`` traced, and the example's
    escortee count corrected (finding 37: as shipped, its trip mode choice never offers drive alone). ``together``:
    TRIP_MODES_TOGETHER; ``feasible``: FEASIBLE_ONLY; ``minutes_per_stop``: MINUTES_PER_STOP;
    ``drop_offs``: SCHOOL_DROP_OFFS_BY_CAR."""
    import subprocess
    import sys

    import yaml

    models = yaml.safe_load((MTC_EXT / "configs" / "settings.yaml").read_text(encoding="utf-8"))["models"]
    i = models.index("tour_mode_choice_simulate") + 1
    models = models[:i] + ["household_vehicle_tracking"] + models[i:]
    j = models.index("trip_mode_choice") + 1
    models = models[:j] + ["household_vehicle_tracking_trips"] + models[j:]
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text(
        f"inherit_settings: True\nhouseholds_sample_size: 500\ntrace_hh_id: {traced_hh}\n"
        + yaml.safe_dump({"models": models}, sort_keys=False), encoding="utf-8")
    name = "trip_mode_choice_annotate_trips_preprocessor.csv"
    text = (MTC_EXT / "configs" / name).read_text(encoding="utf-8")
    wrong = "apply(lambda x: len(x.split('_')))"
    if wrong in text:
        (overlay / name).write_text(text.replace(wrong, "apply(lambda x: len(x.split('_')) if x else 0)"),
                                    encoding="utf-8")
    # the day state's settings: only VEHICLES (1.x's hours, as these tests were written for; nothing else on)
    settings = yaml.safe_load(DAY_STATE.read_text(encoding="utf-8"))
    vehicles = dict(settings["VEHICLES"], TIMES=times, CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR=car_modes_setting,
                    TRIP_MODES_TOGETHER=together)
    vehicles.pop("SCHOOL_DROP_OFFS_BY_CAR")
    if drop_offs:
        vehicles["SCHOOL_DROP_OFFS_BY_CAR"] = drop_offs
        # park and ride liked far more for work, so that a sample this small has parents who use it
        name, liked = "tour_mode_choice_coefficients.csv", re.compile(r"^(drive_transit_ASC_auto_\w+_work),([^,]+),", re.M)
        text, n = liked.subn(lambda m: f"{m[1]},{float(m[2]) + 5},", (MTC / "configs" / name).read_text(encoding="utf-8"))
        assert n == 2
        (overlay / name).write_text(text, encoding="utf-8")
    day = {k: v for k, v in settings.items() if k != "MINUTES_PER_STOP"}
    if minutes_per_stop is not None:
        day["MINUTES_PER_STOP"] = minutes_per_stop
    day.update(FEASIBLE_ONLY=feasible, CHECKS=False, LATE_TRIPS_LEAVE_LATER=False, VEHICLES=vehicles)
    (overlay / "day_state.yaml").write_text(yaml.safe_dump(day, sort_keys=False), encoding="utf-8")
    out = tmp_path / "output"
    run = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(tmp_path), "-c", str(overlay),
                          "-c", str(MTC_EXT / "configs"), "-c", str(MTC / "configs"), "-d", str(MTC / "data"),
                          "-o", str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    return out, run.stdout + run.stderr


def _trace(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / "asim_core" / "trace" / f"household_vehicle_tracking.{name}.csv")


@pytest.mark.skipif(not (MTC_EXT / "configs" / "settings.yaml").exists(), reason="no MTC extended example")
def test_mtc_extended_with_vehicle_tracking(tmp_path):
    out, log = _run_mtc_extended(tmp_path, "unavailable")
    tours = pd.read_csv(out / "final_tours.csv").set_index("tour_id")
    status = tours["vehicle_tracking"].fillna("")
    # (in this sample every shared ride finds a car: the tours that found none were escorted children's, which
    # now ride with their chauffeur)
    assert {"kept", "chose_again", "with_chauffeur"} <= set(status)
    # tours that chose again have no mode that needs a household car, and no household car
    again = tours[status == "chose_again"]
    assert not again["tour_mode"].isin(CAR_MODES).any()
    assert (again["tour_mode"] != again["tour_mode_before_tracking"]).all()
    assert (again["vehicle_id"] == -1).all()
    # no one under 16 holds a household car on a shared ride of their own (the default MINIMUM_DRIVING_AGE)
    age = pd.read_csv(out / "final_persons.csv").set_index("person_id")["age"].reindex(tours["person_id"]).to_numpy()
    own_ride = (age < 16) & (tours["tour_category"] != "joint") & tours["tour_mode"].isin(SHARED)
    assert own_ride.any() and (tours.loc[own_ride, "vehicle_id"] == -1).all()
    assert (tours.loc[status == "passenger", "tour_mode"].isin(SHARED)).all() and (status == "passenger").any()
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
    out, log = _run_mtc_extended(tmp_path, -2.0)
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


# --- trip by trip (components/household_vehicle_trips.py) ----------------------------------------

import asim_core.components.household_vehicle_trips as TRIPS  # noqa: E402
DA = ["DRIVEALONEFREE", "DRIVEALONEPAY"]
DT = ["DRIVE_LOC"]
ALL = DA + SHARED + DT + ["WALK", "WALK_LOC", "TNC_SINGLE"]


def _trip_tours(rows):
    """rows: (tour_id, household_id, category, origin, start, vehicle_id[, parent_tour_id])"""
    return pd.DataFrame([r if len(r) == 7 else (*r, np.nan) for r in rows],
                        columns=["tour_id", "household_id", "tour_category", "origin", "start", "vehicle_id",
                                 "parent_tour_id"]).set_index("tour_id")


def _trips(rows):
    """rows: (trip_id, tour_id, trip_num, outbound, origin, destination, mode)"""
    df = pd.DataFrame(rows, columns=["trip_id", "tour_id", "trip_num", "outbound", "origin", "destination", "trip_mode"])
    df["household_id"], df["depart"] = 10, 8
    return df.set_index("trip_id")


def _follow(trips, tours, wants=None, car_not_there=None, car_left_behind=None):
    """The rules, with a stand-in for trip mode choice: a trip choosing again takes the mode it ``wants`` if that
    is allowed (any mode under a penalty), else the first mode of ALL still allowed. Returns the result, the
    chains' 'car home at the end' and the re-choices asked for (trip ID -> modes taken away, or penalised)."""
    asked = {}

    def rechoose(ids, unavailable=None, penalties=None):
        out = []
        for i, tid in enumerate(ids.tolist()):
            gone = set(unavailable[i])
            asked[tid] = sorted(gone | set(penalties[i]))
            want = (wants or {}).get(tid)
            out.append(want if want is not None and want not in gone else next(m for m in ALL if m not in gone))
        return np.array(out, dtype=object)

    seq = TRIPS.tour_sequences(trips, tours)
    result, home = TRIPS.follow_cars(seq, rechoose, drive_modes=DA, shared_modes=SHARED, transit_drive_modes=DT,
                                     all_modes=ALL, car_not_there=car_not_there, car_left_behind=car_left_behind)
    return result, home, asked


ONE_TOUR = _trip_tours([(1, 10, "non_mandatory", 100, 8, 500)])


def test_a_trip_driving_from_where_the_car_isnt_chooses_again_without_the_car_modes():
    trips = _trips([(11, 1, 1, True, 100, 200, "WALK"), (12, 1, 1, False, 200, 100, "DRIVEALONEFREE")])
    result, home, asked = _follow(trips, ONE_TOUR)
    assert set(asked[12]) == set(DA + DT)  # the car is at home, not at 200
    assert result.loc[12, ["mode", "status", "drives"]].tolist() == ["SHARED2FREE", "chose_again", False]
    assert home.loc[1]


def test_a_trip_leaving_the_car_at_a_stop_chooses_again_and_brings_it_home():
    trips = _trips([(11, 1, 1, True, 100, 200, "DRIVEALONEFREE"), (12, 1, 1, False, 200, 100, "WALK")])
    result, home, asked = _follow(trips, ONE_TOUR, wants={12: "DRIVEALONEFREE"})
    assert set(asked[12]) == set(ALL) - set(DA + SHARED)  # only the modes that take the car are left
    assert result.loc[11, "status"] == "drove"
    assert result.loc[12, ["mode", "status", "drives"]].tolist() == ["DRIVEALONEFREE", "chose_again", True]
    assert home.loc[1]


def test_a_car_left_at_a_stop_and_picked_up_later_is_fine():
    trips = _trips([(11, 1, 1, True, 100, 200, "DRIVEALONEFREE"), (12, 1, 2, True, 200, 300, "WALK"),
                    (13, 1, 1, False, 300, 200, "WALK"), (14, 1, 2, False, 200, 100, "DRIVEALONEFREE")])
    result, home, asked = _follow(trips, ONE_TOUR)
    assert not asked
    assert result["status"].tolist() == ["drove", "", "", "drove"] and home.loc[1]


def test_a_car_that_stays_at_home_is_not_left_behind():
    trips = _trips([(11, 1, 1, True, 100, 200, "WALK"), (12, 1, 1, False, 200, 100, "WALK")])
    result, home, asked = _follow(trips, ONE_TOUR)
    assert not asked and home.loc[1] and not result["drives"].any()


def test_drive_to_transit_leaves_the_car_at_the_lot_and_the_last_trip_takes_it_back():
    ok = _trips([(11, 1, 1, True, 100, 200, "DRIVE_LOC"), (12, 1, 1, False, 200, 100, "DRIVE_LOC")])
    result, home, asked = _follow(ok, ONE_TOUR)
    assert not asked and result["status"].tolist() == ["drove", "drove"] and home.loc[1]
    # the last trip home by walk to transit would leave the car at the lot: only drive to transit is left
    stranded = _trips([(11, 1, 1, True, 100, 200, "DRIVE_LOC"), (12, 1, 1, False, 200, 100, "WALK_LOC")])
    result, home, asked = _follow(stranded, ONE_TOUR)
    assert set(ALL) - set(asked[12]) == set(DT)
    assert result.loc[12, ["mode", "status"]].tolist() == ["DRIVE_LOC", "chose_again"] and home.loc[1]


def test_a_drive_to_transit_trip_home_with_the_car_at_its_start_chooses_again_under_both_rules():
    # out by drive to transit (car to the lot), back by drive to transit to a stop (car from the lot to the
    # stop), then drive to transit again from the stop home: the car isn't at a lot (rule 1), and it would be
    # left at the stop (rule 2). It chooses once, with both: it drives the car home.
    trips = _trips([(11, 1, 1, True, 100, 200, "DRIVE_LOC"), (16, 1, 1, False, 200, 300, "DRIVE_LOC"),
                    (17, 1, 2, False, 300, 100, "DRIVE_LOC")])
    result, home, asked = _follow(trips, ONE_TOUR, wants={17: "DRIVEALONEFREE"})
    assert set(asked) == {17}
    assert "DRIVE_LOC" in asked[17] and "WALK" in asked[17] and "DRIVEALONEFREE" not in asked[17]
    assert result.loc[17, ["mode", "status", "drives"]].tolist() == ["DRIVEALONEFREE", "chose_again", True]
    assert home.loc[1]


def test_with_no_mode_left_under_both_rules_a_trip_keeps_to_rule_1_and_leaves_the_car():
    # as above, but trip mode choice offers this drive-to-transit trip no mode that drives (stand-in: every mode
    # that takes the car is gone): it doesn't drive a car that isn't there; the car stays at the stop
    trips = _trips([(11, 1, 1, True, 100, 200, "DRIVE_LOC"), (16, 1, 1, False, 200, 300, "DRIVE_LOC"),
                    (17, 1, 2, False, 300, 100, "DRIVE_LOC")])
    calls = []

    def rechoose(ids, unavailable=None, penalties=None):
        calls.append(sorted(unavailable[0]))
        allowed = [m for m in ["DRIVE_LOC", "TNC_SINGLE"] if m not in unavailable[0]]
        return np.array([allowed[0] if allowed else None], dtype=object)

    seq = TRIPS.tour_sequences(trips, ONE_TOUR)
    result, home = TRIPS.follow_cars(seq, rechoose, drive_modes=DA, shared_modes=SHARED, transit_drive_modes=DT,
                                     all_modes=ALL)
    assert len(calls) == 2 and "TNC_SINGLE" in calls[0] and calls[1] == DT  # both rules, then rule 1 alone
    assert result.loc[17, ["mode", "status", "drives"]].tolist() == ["TNC_SINGLE", "left_behind", False]
    assert not home.loc[1]


def test_a_shared_ride_takes_the_car_only_from_where_it_is():
    trips = _trips([(11, 1, 1, True, 100, 200, "SHARED2FREE"), (12, 1, 2, True, 200, 300, "WALK"),
                    (13, 1, 1, False, 300, 200, "SHARED2FREE"), (14, 1, 2, False, 200, 100, "SHARED2FREE")])
    result, home, asked = _follow(trips, ONE_TOUR)
    # the car goes to 200; from 300 the person rides in someone else's car; from 200 they drive it home
    assert result["status"].tolist() == ["drove", "", "rode", "drove"] and not asked and home.loc[1]


def test_an_at_work_subtour_finds_the_car_where_its_tour_left_it():
    tours = _trip_tours([(1, 10, "mandatory", 100, 7, 500), (2, 10, "atwork", 400, 12, 500, 1)])
    drove = _trips([(11, 1, 1, True, 100, 400, "DRIVEALONEFREE"), (21, 2, 1, True, 400, 450, "DRIVEALONEFREE"),
                    (22, 2, 1, False, 450, 400, "DRIVEALONEFREE"), (12, 1, 1, False, 400, 100, "DRIVEALONEFREE")])
    result, home, asked = _follow(drove, tours)
    assert not asked and (result["status"] == "drove").all() and home.loc[1]
    # the tour walked to work: the subtour can't drive the household car from there
    walked = _trips([(11, 1, 1, True, 100, 400, "WALK"), (21, 2, 1, True, 400, 450, "DRIVEALONEFREE"),
                     (22, 2, 1, False, 450, 400, "WALK"), (12, 1, 1, False, 400, 100, "WALK")])
    result, home, asked = _follow(walked, tours)
    assert set(asked[21]) == set(DA + DT) and result.loc[21, "status"] == "chose_again"


def test_a_subtour_to_the_home_zone_does_not_leave_the_car_there_for_the_drive_home():
    # drove to work; a lunch subtour home in the car, walking back: the car would be at home while the trip home
    # from work drives it (rule 2 takes the walk back, as for any stop)
    tours = _trip_tours([(1, 10, "mandatory", 100, 7, 500), (2, 10, "atwork", 400, 12, 500, 1)])
    trips = _trips([(11, 1, 1, True, 100, 400, "DRIVEALONEFREE"), (21, 2, 1, True, 400, 100, "SHARED2FREE"),
                    (22, 2, 1, False, 100, 400, "WALK"), (12, 1, 1, False, 400, 100, "DRIVEALONEFREE")])
    result, home, asked = _follow(trips, tours, wants={22: "DRIVEALONEFREE"})
    assert set(asked) == {22} and set(asked[22]) == set(ALL) - set(DA + SHARED)
    assert result["status"].tolist() == ["drove", "drove", "chose_again", "drove"] and home.loc[1]
    # walking home from work instead, the car at home stays there: nothing to do
    walks = trips.assign(trip_mode=["DRIVEALONEFREE", "SHARED2FREE", "WALK", "WALK"])
    result, home, asked = _follow(walks, tours)
    assert not asked and home.loc[1]


def test_with_penalties_a_trip_can_still_drive_another_car_or_leave_the_car():
    trips = _trips([(11, 1, 1, True, 100, 200, "WALK"), (12, 1, 1, False, 200, 100, "DRIVEALONEFREE")])
    result, home, asked = _follow(trips, ONE_TOUR, wants={12: "DRIVEALONEFREE"}, car_not_there=-2.0)
    assert result.loc[12, ["mode", "status", "drives"]].tolist() == ["DRIVEALONEFREE", "other_car", False]
    trips = _trips([(11, 1, 1, True, 100, 200, "DRIVEALONEFREE"), (12, 1, 1, False, 200, 100, "WALK")])
    result, home, asked = _follow(trips, ONE_TOUR, wants={12: "WALK"}, car_left_behind=-2.0)
    assert result.loc[12, ["mode", "status"]].tolist() == ["WALK", "left_behind"] and not home.loc[1]


def test_trips_of_tours_without_a_household_car_are_not_followed():
    tours = _trip_tours([(1, 10, "non_mandatory", 100, 8, -1)])
    trips = _trips([(11, 1, 1, True, 100, 200, "WALK"), (12, 1, 1, False, 200, 100, "DRIVEALONEFREE")])
    result, home, asked = _follow(trips, tours)
    assert result.empty and not asked


def _escort_trips():
    """A chauffeur's pick-up trip (tour 1) and the escorted child's trip home (tour 2): the same leg."""
    trips = pd.DataFrame({"trip_id": [16, 26], "tour_id": [1, 2], "origin": [300, 300], "destination": [100, 100],
                          "depart": [15, 15], "escort_participants": ["7", "7"]}).set_index("trip_id")
    return trips, pd.Series([1, 1], index=pd.Index([16, 26]))  # school escorting's chauffeur tour of each trip


def test_an_escorted_childs_trip_takes_the_mode_of_the_chauffeurs_trip():
    trips, chauf = _escort_trips()
    modes = TRIPS.chauffeur_trip_modes(trips, chauf, ["SHARED2FREE", "WALK_LOC"], chauffeur_trips=[16])
    assert modes.tolist() == ["SHARED2FREE", "SHARED2FREE"]  # the chauffeur's trip keeps its mode
    # a chauffeur's trip this step didn't follow: neither changes
    modes = TRIPS.chauffeur_trip_modes(trips, chauf, ["SHARED2FREE", "WALK_LOC"], chauffeur_trips=[])
    assert modes.tolist() == ["SHARED2FREE", "WALK_LOC"]


def test_1x_escortee_matching_gives_the_chauffeur_the_childs_mode():
    """1.x's force_escortee_trip_modes_to_match_chauffeur (asim_core matches it) merges on the trip's own tour,
    so the chauffeur's trip takes the child's mode and the child's is unchanged: why this step matches itself."""
    from asim_core.components.trip_mode_choice import match_chauffeur_modes

    trips, chauf = _escort_trips()
    modes = match_chauffeur_modes(trips.assign(trip_mode=["SHARED2FREE", "WALK_LOC"]), chauf)
    assert modes.tolist() == ["WALK_LOC", "WALK_LOC"]


def _who_drives(trips, rides_on, members=(), ages=None, least_age=16):
    """trips: (trip_id, person_id, tour_id, vehicle_id); members: (tour_id, person_id)"""
    trips = pd.DataFrame(trips, columns=["trip_id", "person_id", "tour_id", "vehicle_id"]).set_index("trip_id")
    members = pd.DataFrame(list(members), columns=["tour_id", "person_id"])
    r = TRIPS.who_drives(trips, rides_on, members, pd.Series(ages, dtype=float), least_age)
    return [tuple(x) for x in r[["driver_trip_id", "driver_person_id"]].to_numpy().tolist()]


def test_an_escorted_child_rides_with_the_parent_who_drives_a_household_car():
    trips = [(16, 7, 1, 100), (26, 8, 2, -1)]  # the parent's trip, and the child's that goes with it
    assert _who_drives(trips, [16, 16]) == [(16, 7), (16, 7)]
    # the parent takes the child in no household car (on foot, by taxi, in someone else's): no driver is known
    assert _who_drives([(16, 7, 1, -1), (26, 8, 2, -1)], [16, 16]) == [(-1, -1)] * 2
    # the child's trip the other way, with no parent on it
    assert _who_drives(trips, [16, 26]) == [(16, 7), (-1, -1)]


def test_on_a_joint_tour_someone_old_enough_drives():
    trips = [(16, 7, 1, 100), (17, 7, 1, -1)]  # a trip in the car, and one on foot
    members = [(1, 7), (1, 8), (1, 9), (1, 10)]
    ages = {7: 12, 8: 41, 9: 41, 10: 17}
    assert _who_drives(trips, [16, 17], members, {**ages, 7: 17}) == [(16, 7), (-1, -1)]  # the row's own person
    assert _who_drives(trips, [16, 17], members, ages) == [(16, 8), (-1, -1)]  # a child: the oldest
    assert _who_drives(trips, [16, 17], members, ages, least_age=0) == [(16, 7), (-1, -1)]  # the age rule is off


def _car_path_problems(trips: pd.DataFrame, tours: pd.DataFrame) -> dict:
    """An independent check of the final trips: each followed tour's car, trip by trip (subtours inside their
    tour), driven only from where it is, and home at the end. Counts the tours that break each rule."""
    seq = TRIPS.tour_sequences(trips, tours)
    modes = trips["trip_mode"].astype(object)
    problems = {"driven where it isn't": 0, "not home at the end": 0}
    for chain, g in seq.groupby("chain"):
        car, bad = g["home"].iloc[0], False
        for r in g.itertuples(index=False):
            m = modes.loc[r.trip_id]
            if m in DA:
                bad |= car != r.origin
                car = r.destination
            elif m.startswith("DRIVE_"):
                bad |= car != (r.origin if r.outbound else "lot")
                car = "lot" if r.outbound else r.destination
            elif m in SHARED and car == r.origin:
                car = r.destination
        problems["driven where it isn't"] += bad
        problems["not home at the end"] += (not bad) and car != g["home"].iloc[0]
    return problems


def _check_who_drives(out: Path, trips: pd.DataFrame) -> int:
    """Who drives, against the final trips: a trip that has a household car, its own person (on a joint tour, someone on
    it old enough); a child on a leg with a parent who does, the parent; nobody else has a driver. The number of
    children's trips with a parent who drives."""
    age = pd.read_csv(out / "final_persons.csv").set_index("person_id")["age"]
    people = pd.read_csv(out / "final_joint_tour_participants.csv").groupby("tour_id")["person_id"].agg(set)
    drives = trips[trips["vehicle_id"] >= 0]
    joint = drives["tour_id"].isin(people.index)
    assert len(drives) and (drives["driver_trip_id"] == drives.index).all()
    assert (drives["driver_person_id"] == drives["person_id"])[~joint].all()
    assert all(d in people[t] and age[d] >= 16
               for t, d in drives.loc[joint, ["tour_id", "driver_person_id"]].itertuples(index=False))
    legs = ["household_id", "origin", "destination", "depart", "escort_participants"]
    escort = trips[trips["escort_participants"].notna()].reset_index()
    child = escort.apply(lambda r: str(r["person_id"]) in str(r["escort_participants"]).split("_"), axis=1)
    parents = escort[~child & (escort["vehicle_id"] >= 0)]
    riders = escort[child].merge(parents[[*legs, "trip_id", "person_id"]], on=legs, suffixes=("", "_parent"))
    riders = riders.set_index("trip_id")
    assert riders.index.is_unique and (riders["driver_trip_id"] == riders["trip_id_parent"]).all()
    assert (riders["driver_person_id"] == riders["person_id_parent"]).all()
    nobody = trips.index.difference(drives.index).difference(riders.index)
    assert (trips.loc[nobody, ["driver_trip_id", "driver_person_id"]] == -1).all().all()
    return len(riders)


TRACED_TRIPS_HH = 824558  # in the 500-household sample, its drive-alone trips leave from stops the car never reached


@pytest.mark.skipif(not (MTC_EXT / "configs" / "settings.yaml").exists(), reason="no MTC extended example")
def test_mtc_extended_trips_follow_the_car(tmp_path):
    out, log = _run_mtc_extended(tmp_path, "unavailable", traced_hh=TRACED_TRIPS_HH)
    trips = pd.read_csv(out / "final_trips.csv").set_index("trip_id")
    tours = pd.read_csv(out / "final_tours.csv").set_index("tour_id")
    status = trips["vehicle_tracking"].fillna("")
    assert {"drove", "chose_again"} <= set(status)
    # trip mode choice's own choices broke the car's path; after the step, no tour does
    before = trips.assign(trip_mode=trips["trip_mode_before_tracking"])
    assert sum(_car_path_problems(before, tours).values()) > 0
    assert _car_path_problems(trips, tours) == {"driven where it isn't": 0, "not home at the end": 0}
    followed = tours["vehicle_back_home"] >= 0
    assert followed.any() and (tours.loc[followed, "vehicle_back_home"] == 1).all()
    # a trip that drives the car is a trip of a tour with that car
    drives = trips[trips["vehicle_id"] >= 0]
    assert set(status[drives.index]) <= {"drove", "chose_again"}
    # escorted children take no car from home; on a leg with their chauffeur whose tour has a household car,
    # the child's trip has the chauffeur's trip's mode (the chauffeur's trip keeps the car's)
    escorted = tours[tours["vehicle_tracking"] == "with_chauffeur"]
    assert len(escorted) and (escorted["vehicle_id"] == -1).all()
    se = trips[trips["escort_participants"].notna()]
    is_rider = pd.Series([str(p) in str(e).split("_") for p, e in zip(se["person_id"], se["escort_participants"])],
                         index=se.index)
    riders, drivers = se[is_rider], se[~is_rider]
    assert (status[riders.index[riders["vehicle_id"] >= 0]].size == 0)
    assert not (status[drivers.index] == "with_chauffeur").any()
    legs = ["household_id", "origin", "destination", "depart", "escort_participants"]
    pairs = riders.reset_index().merge(drivers.reset_index()[legs + ["tour_id", "trip_mode"]], on=legs,
                                       suffixes=("", "_chauffeur"))
    pairs = pairs[tours.loc[pairs["tour_id_chauffeur"], "vehicle_id"].to_numpy() >= 0]
    assert len(pairs) and (pairs["trip_mode"] == pairs["trip_mode_chauffeur"]).all()
    _check_who_drives(out, trips)
    # the rule is in the log; the traced household's re-chosen trips have the car modes at -999 in the trace
    assert "a trip whose mode needs the car where it isn't" in log and "chooses its mode again" in log
    trace = out / "asim_core" / "trace"
    traced = pd.read_csv(trace / "household_vehicle_tracking_trips.trips.csv")
    again = traced.loc[traced["vehicle_tracking"] == "chose_again", "trip_id"].tolist()
    assert again
    choices = pd.concat([pd.read_csv(f) for f in trace.glob(
        "household_vehicle_tracking_trips.choose_again.*.choices.csv")]).set_index("trip_id")
    assert set(again) <= set(choices.index)
    walked = [t for t in again if trips.loc[t, "trip_mode_before_tracking"] in DA]
    assert walked and (choices.loc[walked, [f"utility_{m}" for m in DA]] == -999).all().all()
    assert (choices.loc[again, "choice"] == trips.loc[again, "trip_mode"]).all()


@pytest.mark.skipif(not (MTC_EXT / "configs" / "settings.yaml").exists(), reason="no MTC extended example")
@pytest.mark.parametrize("feasible", [False, True], ids=["cars only", "with FEASIBLE_ONLY"])
def test_mtc_extended_trip_modes_chosen_together(tmp_path, feasible):
    """TRIP_MODES_TOGETHER: trip mode choice's own choices work for every car, so the trip step only records."""
    out, log = _run_mtc_extended(tmp_path, "unavailable", traced_hh=TRACED_TRIPS_HH, times="minutes",
                                 together=True, feasible=feasible)
    trips = pd.read_csv(out / "final_trips.csv").set_index("trip_id")
    tours = pd.read_csv(out / "final_tours.csv").set_index("tour_id")
    before = trips.assign(trip_mode=trips["trip_mode_before_tracking"])
    assert _car_path_problems(before, tours) == {"driven where it isn't": 0, "not home at the end": 0}
    status = trips["vehicle_tracking"].fillna("")
    assert (status == "drove").any() and set(status) <= {"", "drove", "rode", "with_chauffeur"}
    assert (trips["trip_mode"] == trips["trip_mode_before_tracking"]).all()
    # every tour that holds a household car uses it (a chauffeur's too), itself or on an at-work subtour
    chain = trips["tour_id"].map(tours["parent_tour_id"].where(tours["tour_category"] == "atwork")).fillna(trips["tour_id"])
    holds = tours.index[(tours["vehicle_id"] >= 0) & (tours["tour_category"] != "atwork")]
    assert set(holds) == set(chain[status == "drove"])
    # and leaves home with it and comes back with it
    car = trips["trip_mode"].isin([*CAR_MODES, *SHARED])
    ends = trips[~trips["tour_id"].isin(tours.index[tours["tour_category"] == "atwork"])]
    leaves = ends["outbound"] & (ends["trip_num"] == 1)
    returns = ~ends["outbound"] & (ends["trip_num"] == ends["trip_count"])
    assert car[ends.index[(leaves | returns) & ends["tour_id"].isin(holds)]].all()
    # no one drives alone on a tour without a car (a tour whose own mode drives has one, from outside the household)
    alone = chain[trips["trip_mode"].isin(CAR_MODES)].unique()
    assert ((tours.loc[alone, "vehicle_id"] >= 0) | tours.loc[alone, "tour_mode"].isin(CAR_MODES)).all()
    assert "TRIP_MODES_TOGETHER: of " in log and "chose again as a set" in log
    traced = pd.read_csv(out / "asim_core" / "trace" / "trip_mode_choice.together.csv").set_index("trip_id")
    assert set(trips.loc[traced.index, "household_id"]) == {TRACED_TRIPS_HH}
    assert (traced["trip_mode"] == trips.loc[traced.index, "trip_mode"]).all()
    assert (traced["trip_mode"] != traced["first_choice"]).any()


@pytest.mark.skipif(not (MTC_EXT / "configs" / "settings.yaml").exists(), reason="no MTC extended example")
def test_mtc_extended_stops_in_time(tmp_path):
    """MINUTES_PER_STOP: tours change only to numbers of stops that take less time, school escorting's stay."""
    per_stop = {"DRIVEALONEFREE": 6, "WALK": 14, "WALK_LOC": 18}
    (tmp_path / "with").mkdir()
    (tmp_path / "without").mkdir()
    out, log = _run_mtc_extended(tmp_path / "with", "unavailable", feasible=True, minutes_per_stop=per_stop)
    before, plain_log = _run_mtc_extended(tmp_path / "without", "unavailable", feasible=True)
    assert "MINUTES_PER_STOP: of " in log and "MINUTES_PER_STOP" not in plain_log
    a, b = (pd.read_csv(o / "final_tours.csv").set_index("tour_id") for o in (out, before))
    assert (a.index == b.index).all() and (a["tour_mode"].fillna("") == b["tour_mode"].fillna("")).all()
    assert (a["stop_frequency"] != b["stop_frequency"]).any()
    stops = [t["stop_frequency"].str.extract(r"(\d+)out_(\d+)in").astype(int) for t in (a, b)]
    assert stops[0].to_numpy().sum() < stops[1].to_numpy().sum()
    # a tour of one hour, 6 minutes a stop: no time for as many stops as in a day
    short = (a["start"] == a["end"]) & (a["tour_category"] != "atwork") & a["school_esc_outbound"].isna() & (
        a["school_esc_inbound"].isna()) & a["tour_mode"].isin(["DRIVEALONEFREE", "WALK"])
    minutes = stops[0].sum(axis=1) * a["tour_mode"].map(per_stop)
    assert short.any() and (minutes[short & (stops[0].sum(axis=1) > 0)] <= 59).all()
    # the escorted ways' stops are the escort trips', as without the setting
    for way, col in (("school_esc_outbound", 0), ("school_esc_inbound", 1)):
        escorted = a[way].isin(["pure_escort", "ride_share"])
        assert escorted.any() and (stops[0][col][escorted] == stops[1][col][escorted]).all()
    trips = pd.read_csv(out / "final_trips.csv")
    count = trips.groupby("tour_id").size().reindex(a.index)
    assert (count == stops[0].sum(axis=1) + 2).all()


DROP_OFFS = {2: "SHARED2FREE", 3: "SHARED3FREE"}


def test_school_drop_offs_go_by_the_people_in_the_car():
    from asim_core.day_state import DropOffs

    on = {"SCHOOL_DROP_OFFS_BY_CAR": DROP_OFFS, "TRIP_MODES_TOGETHER": True}
    d = DropOffs.of(_settings(**on))
    assert d.children(["12_15", "9", None, np.nan, "", 7]).tolist() == [2, 1, 0, 0, 0, 1]
    assert d.mode([1, 2, 3]).tolist() == ["SHARED2FREE", "SHARED3FREE", "SHARED3FREE"]
    # tours 1 (the adult's), 2 and 3 (their children's), 4 (a child walked to school)
    modes = d.child_tours(["DRIVE_LOC", "DRIVE_LOC", "DRIVE_LOC", "WALK"], [1, 2, 3, 4], ["2_3", "4"])
    assert modes.tolist() == ["DRIVE_LOC", "SHARED3FREE", "SHARED3FREE", "WALK"]
    assert DropOffs.of(_settings()) is None and DropOffs.of(None) is None
    with pytest.raises(ValueError, match="TRIP_MODES_TOGETHER"):
        _settings(**dict(on, TRIP_MODES_TOGETHER=False))
    with pytest.raises(ValueError, match="CHOOSE_MODE_AGAIN"):
        _settings(**on, CHOOSE_MODE_AGAIN=False)
    with pytest.raises(ValueError, match="WALK"):
        _settings(**dict(on, SCHOOL_DROP_OFFS_BY_CAR={2: "WALK"}))


@pytest.mark.skipif(not (MTC_EXT / "configs" / "settings.yaml").exists(), reason="no MTC extended example")
def test_mtc_extended_school_drop_offs_by_car(tmp_path):
    """SCHOOL_DROP_OFFS_BY_CAR: with a child aboard, a park-and-ride tour's trips are shared rides in its car."""
    out, log = _run_mtc_extended(tmp_path, "unavailable", times="minutes", together=True, feasible=True,
                                 drop_offs=DROP_OFFS)
    trips = pd.read_csv(out / "final_trips.csv").set_index("trip_id")
    tours = pd.read_csv(out / "final_tours.csv").set_index("tour_id")
    transit = [m for m in CAR_MODES if m.startswith("DRIVE_")]
    # no child has a drive-to-transit tour, and the ones who had one have a shared ride
    escorted = tours["vehicle_tracking"] == "with_chauffeur"
    assert not tours.loc[escorted, "tour_mode"].isin(transit).any()
    had = escorted & tours["tour_mode_before_tracking"].isin(transit)
    assert had.any() and tours.loc[had, "tour_mode"].isin(DROP_OFFS.values()).all()
    # with a child aboard: a shared ride, for the adult in the tour's car, and for the child
    aboard = trips["escort_participants"].notna() & trips["tour_id"].map(tours["tour_mode"]).isin(transit)
    assert aboard.any() and trips.loc[aboard, "trip_mode"].isin(SHARED).all()
    assert (trips.loc[aboard, "vehicle_tracking"] == "drove").all()
    legs = ["household_id", "origin", "destination", "depart", "escort_participants"]
    child = trips[trips["tour_id"].isin(tours.index[had]) & trips["escort_participants"].notna()]
    both = child.merge(trips[aboard][legs + ["trip_mode", "depart_seconds"]], on=legs, suffixes=("", "_adult"))
    assert len(both) and (both["trip_mode"] == both["trip_mode_adult"]).all()
    assert (both["depart_seconds"] == both["depart_seconds_adult"]).all()  # they leave together (TRIP_TIMES)
    assert _check_who_drives(out, trips) >= len(both)  # and the adult is the child's driver
    # the adult goes on by park and ride, and every car's day works
    rest = trips[trips["tour_id"].isin(trips.loc[aboard, "tour_id"]) & ~aboard]
    assert rest["trip_mode"].isin(transit).any()
    assert _car_path_problems(trips, tours) == {"driven where it isn't": 0, "not home at the end": 0}
    assert (trips["trip_mode"] == trips["trip_mode_before_tracking"]).all()
    # where there's no park and ride on from the school, the adult drives all the way
    by_tour = trips[trips["tour_id"].isin(trips.loc[aboard, "tour_id"])].groupby("tour_id")["trip_mode"]
    on = by_tour.agg(lambda m: m.isin(transit).any())
    stuck = re.search(r"SCHOOL_DROP_OFFS_BY_CAR: (\d+) tours can't go on", log)
    assert stuck and int(stuck[1]) <= (~on).sum() < len(on)
    assert re.search(r"(\d+) have no set that works", log)[1] == "0"
