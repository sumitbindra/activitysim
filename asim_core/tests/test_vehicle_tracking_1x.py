"""
Household vehicle tracking as an ActivitySim 1.x extension (example_extensions/vehicle_tracking_1x): 1.x's own run
with the extension gives the same households, persons, tours and trips as asim_core with its vehicle tracking steps.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
EXTENSION = REPO / "asim_core" / "example_extensions" / "vehicle_tracking_1x"
SANDAG = REPO / "activitysim" / "examples" / "placeholder_sandag"  # one zone system, MTC's specs
MTC = REPO / "activitysim" / "examples" / "prototype_mtc"


def _day_state(folder: Path, vehicles: dict | None = None, **settings) -> None:
    s = yaml.safe_load((REPO / "asim_core" / "docs" / "day_state.yaml").read_text(encoding="utf-8"))
    s.pop("GIVE_WAY")
    s.update({"FEASIBLE_ONLY": False, "CHECKS": False, **settings})
    s["VEHICLES"].update({"USE_VEHICLE_MODELS": False, **(vehicles or {})})
    (folder / "day_state.yaml").write_text(yaml.safe_dump(s, sort_keys=False), encoding="utf-8")


def _every_tour_mode() -> list:
    return pd.read_csv(MTC / "configs" / "tour_mode_choice.csv", nrows=0).columns.drop(
        ["Label", "Description", "Expression"], errors="ignore").tolist()


@pytest.mark.parametrize("vehicles, tours_choose, trips_choose", [
    ({}, True, True),
    # every mode needs a household car: a tour without one has no mode left, and keeps its own; trips with penalties
    ({"MODES_NEEDING_A_HOUSEHOLD_CAR": _every_tour_mode(), "TRIP_CAR_NOT_THERE": -2.0, "TRIP_CAR_LEFT_BEHIND": -2.0},
     False, True),
], ids=["modes taken away", "no mode left, and penalties"])
def test_1x_with_the_extension_gives_asim_cores_results(vehicles, tours_choose, trips_choose, tmp_path):
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    models = yaml.safe_load((SANDAG / "configs_1_zone" / "settings.yaml").read_text(encoding="utf-8"))["models"]
    models = [m for m in models if m not in ("write_trip_matrices", "write_data_dictionary", "track_skim_usage")]
    models.insert(models.index("tour_mode_choice_simulate") + 1, "household_vehicle_tracking")
    models.insert(models.index("trip_mode_choice") + 1, "household_vehicle_tracking_trips")
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text(yaml.safe_dump(
        {"inherit_settings": True, "households_sample_size": 400, "multiprocess": False, "models": models},
        sort_keys=False), encoding="utf-8")
    _day_state(overlay, vehicles)
    common = ["-w", str(tmp_path), "-c", str(overlay), "-c", str(SANDAG / "configs_1_zone"),
              "-c", str(MTC / "configs"), "-d", str(SANDAG / "data_1")]
    runs = {name: subprocess.Popen([sys.executable, "-m", *program, *common, "-o", str(tmp_path / name)],
                                   stdout=(tmp_path / f"{name}.log").open("w"), stderr=subprocess.STDOUT)
            for name, program in (("asim_core", ["asim_core", "run"]),
                                  ("asim1", ["activitysim", "run", "-e", str(EXTENSION)]))}
    for name, run in runs.items():
        assert run.wait() == 0, (tmp_path / f"{name}.log").read_text(encoding="utf-8")[-4000:]

    for table, key in (("households", "household_id"), ("persons", "person_id"), ("tours", "tour_id"),
                       ("trips", "trip_id")):
        files = [tmp_path / name / f"final_{table}.csv" for name in ("asim_core", "asim1")]
        ours, theirs = (pd.read_csv(f, low_memory=False).set_index(key).sort_index() for f in files)
        pd.testing.assert_frame_equal(ours, theirs, check_like=True, check_dtype=False, rtol=1e-6)
        if table in ("tours", "trips"):
            statuses = set(theirs.vehicle_tracking.dropna())
            assert ("chose_again" in statuses) == (tours_choose if table == "tours" else trips_choose), statuses


@pytest.mark.parametrize("vehicles, settings, error_terms, message", [
    ({}, {"FEASIBLE_ONLY": True}, False, "FEASIBLE_ONLY"),
    ({"USE_VEHICLE_MODELS": True}, {}, False, "USE_VEHICLE_MODELS"),
    ({"TIMES": "hours"}, {}, False, "TIMES: hours"),
    ({"CHOOSE_MODE_AGAIN": False}, {}, False, "CHOOSE_MODE_AGAIN"),
    ({}, {}, True, "use_explicit_error_terms"),
])
def test_settings_the_extension_does_not_support_stop_the_run(vehicles, settings, error_terms, message, tmp_path,
                                                               monkeypatch):
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    monkeypatch.syspath_prepend(str(EXTENSION.parent))
    from vehicle_tracking_1x.household_vehicles import _settings

    _day_state(tmp_path, vehicles, **settings)
    state = SimpleNamespace(filesystem=SimpleNamespace(get_configs_dir=lambda: [tmp_path, MTC / "configs"]),
                            settings=SimpleNamespace(use_explicit_error_terms=error_terms))
    with pytest.raises(ValueError, match=message):
        _settings(state)
