"""day_state.yaml's data model: what is wrong with the file is said, by the checker and before a run starts."""

import copy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from asim_core.day_state_settings import CAR_STEPS, SettingsError, last_to_change, mode_problems, parse, step_problems

HERE = Path(__file__).resolve().parent
FILE = HERE.parent / "docs" / "day_state_mwcog.yaml"
MWCOG = HERE.parents[1] / "activitysim" / "examples" / "prototype_mwcog"
CAR = "TRIP_MODES_DRIVING_THE_CAR"


def _changed(change) -> dict:
    settings = copy.deepcopy(yaml.safe_load(FILE.read_text(encoding="utf-8")))
    change(settings)
    return settings


def _vehicles(**given):
    return lambda s: s["VEHICLES"].update(given)


def _renamed(s, old, new):
    s[new] = s.pop(old)


@pytest.mark.parametrize("change, said", [
    (lambda s: s["VEHICLES"].pop(CAR), [f"VEHICLES.{CAR}: missing: the trip modes in which"]),
    (lambda s: _renamed(s["VEHICLES"], CAR, CAR + "S"), [f"VEHICLES.{CAR}: missing",
                                                         f"VEHICLES.{CAR}S: not a setting; did you mean {CAR}?"]),
    (lambda s: _renamed(s, "FEASIBLE_ONLY", "FEASABLE_ONLY"), ["FEASABLE_ONLY: not a setting; did you mean FEASIBLE"]),
    (lambda s: s.update(ROUNDING=5), ["ROUNDING: not a setting (settings: FEASIBLE_ONLY, CHECKS"]),
    (lambda s: s.update(DWELL_MINUTES="ten"), ["DWELL_MINUTES: Input should be a valid number, not 'ten'"]),
    (lambda s: s.update(CHECKS="yes please"), ["CHECKS: Input should be a valid boolean, not 'yes please'"]),
    (_vehicles(**{CAR: []}), [f"VEHICLES.{CAR}: List should have at least 1 item"]),
    (_vehicles(SHARED_RIDE_MODES="SHARED2"), ["VEHICLES.SHARED_RIDE_MODES: Input should be a valid list"]),
    (_vehicles(TIMES="hour"), ["VEHICLES.TIMES: Input should be 'minutes' or 'hours', not 'hour'"]),
    (_vehicles(TRIP_CAR_NOT_THERE="never"), ["VEHICLES.TRIP_CAR_NOT_THERE: is 'unavailable' or a number"]),
    (_vehicles(CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR="-2.0"),  # a number in quotes is text
     ["VEHICLES.CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR: is 'unavailable' or a number (a utility penalty), not '-2.0'"]),
    (_vehicles(SCHOOL_DROP_OFFS_BY_CAR={2: "SHARED2"}, TRIP_MODES_TOGETHER=False),
     ["VEHICLES: SCHOOL_DROP_OFFS_BY_CAR needs TRIP_MODES_TOGETHER: True"]),
    (lambda s: s.update(FEASIBLE_ONLY=False, TRIP_TIMES=True, MINUTES_PER_STOP=None),
     ["TRIP_TIMES: needs FEASIBLE_ONLY: True"]),
    (lambda s: s.update(PERIOD_1_STARTS=3), ['PERIOD_1_STARTS: is a time of day, such as "03:00", not 3']),
    (lambda s: s.pop("DEFAULT_MODE"), ["DEFAULT_MODE: missing"]),
    (lambda s: s["TRAVEL_TIME"].pop("WALK"), ["TRAVEL_TIME: missing for WALK (DEFAULT_MODE, FASTEST_MODES)"]),
    (lambda s: s["TRAVEL_TIME"].update(BIKE={"skim": ["DISTBIKE"]}),
     ["TRAVEL_TIME.BIKE.skim: not a setting; did you mean skims?"]),
    (lambda s: s["TRAVEL_TIME"].update(PNR_AB={"outbound": ["DR_AB_WK_TOTTT"]}),
     ["TRAVEL_TIME.PNR_AB: takes skims, or both outbound and inbound"]),
    (lambda s: s.update(FEASIBLE_ONLY=False), ["MINUTES_PER_STOP: needs FEASIBLE_ONLY: True"]),
    (lambda s: s["MINUTES_PER_STOP"].pop("DRIVEALONE"), ["MINUTES_PER_STOP: missing for DEFAULT_MODE (DRIVEALONE)"]),
    (lambda s: s["MINUTES_PER_STOP"].update(WALK=-1), ["MINUTES_PER_STOP.WALK: Input should be greater than or equal"]),
    (lambda s: s.update(MINUTES_PER_STOP="two"), ["MINUTES_PER_STOP: is minutes, or minutes by tour mode, not 'two'"]),
])
def test_what_is_wrong_is_said(change, said):
    with pytest.raises(SettingsError) as err:
        parse(_changed(change))
    first, *lines = str(err.value).splitlines()
    assert first == "day_state.yaml:" and len(lines) == len(said), lines
    for text in said:
        assert any(line.startswith(f"  {text}") for line in lines), (text, lines)


def test_numbers_and_defaults():
    s = parse(_changed(lambda s: (s.update(MINUTES_PER_STOP=5), _vehicles(TRIP_CAR_NOT_THERE=-2)(s),
                                  s["VEHICLES"].pop("TIMES"))))
    assert s.on and s.MINUTES_PER_STOP == 5
    assert s.VEHICLES.TRIP_CAR_NOT_THERE == -2 and s.VEHICLES.TIMES == "minutes"
    assert not s.VEHICLES.USE_VEHICLE_MODELS and s.VEHICLES.SCHOOL_DROP_OFFS_BY_CAR is None
    assert not parse({"FEASIBLE_ONLY": False, "VEHICLES": None}).on


def test_modes_are_the_regions_own():
    s = parse(_changed(lambda s: None))
    modes = list(s.TRAVEL_TIME)
    assert mode_problems(s, modes, modes) == ([], [])
    errors, _ = mode_problems(parse(_changed(_vehicles(**{CAR: ["DRIVEALONEFREE"]}))), modes, modes)
    assert errors == [f"VEHICLES.{CAR}: DRIVEALONEFREE isn't a mode of the region's trip mode choice; "
                      "did you mean DRIVEALONE?"]
    # a mode the region has and the file leaves out: a note
    errors, notes = mode_problems(s, [*modes, "SCOOTER"], modes)
    assert not errors and notes == ["no TRAVEL_TIME for SCOOTER: DEFAULT_MODE's minutes (DRIVEALONE) stand in"]
    s = parse(_changed(lambda s: s["VEHICLES"]["TRIP_MODES_DRIVING_TO_TRANSIT"].remove("PNR_CR")))
    errors, notes = mode_problems(s, modes, modes)
    assert not errors and len(notes) == 1 and notes[0].endswith("so their trips move no car: PNR_CR")
    # mode choice with 1.x's code: its modes aren't known
    errors, notes = mode_problems(s, None, modes)
    assert not errors and any("not all checked" in n for n in notes)


def test_a_models_list_that_ends_early_needs_only_the_car_steps_it_reaches():
    tours, trips = CAR_STEPS
    settings = parse(_changed(lambda s: None))
    whole = ["cdap_simulate", CAR_STEPS[tours], tours, "stop_frequency", CAR_STEPS[trips], trips, "write_tables"]
    assert [whole[last_to_change(s, whole)] for s in (*CAR_STEPS.values(), "stop_frequency")] == [
        tours, trips, "stop_frequency"]
    for end in (1, 3, 4, 6):
        assert step_problems(settings, whole[:end]) == []
    assert len(step_problems(settings, whole[:2])) == 1 and len(step_problems(settings, whole[:5])) == 1


@pytest.mark.skipif(not (MWCOG / "configs" / "settings.yaml").exists(), reason="no MWCOG example")
@pytest.mark.parametrize("change, car_steps, status, said", [
    (lambda s: None, CAR_STEPS, 0, "Each household's day (day_state.yaml):\n  no problems\n"),
    (lambda s: s["VEHICLES"].pop(CAR), CAR_STEPS, 1, f"VEHICLES.{CAR}: missing"),
    (_vehicles(**{CAR: ["DRIVEALONEFREE"]}), CAR_STEPS, 1, "did you mean DRIVEALONE?"),
    (lambda s: s.pop("VEHICLES"), CAR_STEPS, 1,
     "the household vehicle steps (household_vehicle_tracking) need its VEHICLES"),
    (lambda s: None, [], 1, "VEHICLES: the settings' models list needs household_vehicle_tracking, after "
                            "tour_mode_choice_simulate\n  VEHICLES: the settings' models list needs "
                            "household_vehicle_tracking_trips, after trip_mode_choice\n"),
    (None, CAR_STEPS, 1, "there is none in the configs folders ("),
    (None, [], 1, "To run without it on purpose, as ActivitySim 1.x, put in a day_state.yaml that says "
                  "FEASIBLE_ONLY: False"),
    (lambda s: (s.clear(), s.update(FEASIBLE_ONLY=False)), [], 0,
     "note: turns nothing on: the results are ActivitySim 1.x's"),
], ids=["a good file", "a list missing", "a wrong mode", "car steps without VEHICLES", "VEHICLES without car steps",
        "no file, with the car steps", "no file", "a file that turns nothing on"])
def test_check_says_it_and_a_run_stops_before_its_first_step(tmp_path, change, car_steps, status, said):
    """``change`` to the file (None: there is no file); ``car_steps``: those the models list has."""
    models = yaml.safe_load((MWCOG / "configs" / "settings.yaml").read_text(encoding="utf-8"))["models"]
    for step in car_steps:
        models.insert(models.index(CAR_STEPS[step]) + 1, step)
    (tmp_path / "settings.yaml").write_text(yaml.safe_dump({"inherit_settings": True, "models": models}))
    if change is not None:
        (tmp_path / "day_state.yaml").write_text(yaml.safe_dump(_changed(change), sort_keys=False))
    for command in ["check", "run"] if status else ["check"]:
        extra = ["--no-input-checks"] if command == "check" else ["-o", tmp_path / "output"]
        done = subprocess.run([sys.executable, "-m", "asim_core", command, "-w", *map(str, [
            tmp_path, "-c", tmp_path, "-c", MWCOG / "configs", "-d", MWCOG / "data", *extra])],
            capture_output=True, text=True)
        text = done.stdout + done.stderr
        assert done.returncode == status and said in text, text[-3000:]
        assert "Traceback" not in text
        assert not (tmp_path / "output" / "asim_core").exists()  # where a run puts its steps
