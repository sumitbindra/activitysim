from __future__ import annotations

import pandas as pd
import pytest
import yaml

from activitysim.core import workflow
from activitysim.core.sensitivity import inputs
from activitysim.core.sensitivity.finished_run import FinishedRun
from activitysim.core.sensitivity.settings import SensitivityConfig
from activitysim.core.workflow.checkpoint import HdfStore, ParquetStore

SETTINGS = {
    "input_table_list": [
        {
            "tablename": "land_use",
            "filename": "land_use.csv",
            "rename_columns": {"TAZ": "zone_id", "HH": "homes"},
        },
    ],
    "models": ["zones", "people", "work", "cars", "parking", "tours"],
}
# by step, the tables that it writes: homes per acre, and cars that go with them
ZONES = pd.DataFrame(
    {"_original_zone_id": [7, 9], "homes": [10, 20], "density": [1.0, 2.0]},
    index=pd.Index([0, 1], name="zone_id"),
)
HOMES = pd.DataFrame({"zone": [0, 1]}, index=pd.Index([1, 2], name="household_id"))
STEPS = {
    "init": {},
    "zones": {"land_use": ZONES},
    "people": {"households": HOMES},
    "work": {"households": HOMES.assign(works=1)},
    "cars": {"households": HOMES.assign(works=1, cars=2)},
    "parking": {"households": HOMES.assign(works=1, cars=2, parks=0)},
    "tours": {"tours": pd.DataFrame({"home": [1]})},
}


@pytest.fixture(params=["parquet", "hdf"])
def state(tmp_path, request) -> workflow.State:
    """A model with a finished run in its output folder."""
    for folder in ("configs", "data", "output"):
        (tmp_path / folder).mkdir()
    settings = {**SETTINGS, "checkpoint_format": request.param}
    (tmp_path / "configs" / "settings.yaml").write_text(yaml.safe_dump(settings))
    (tmp_path / "configs" / "network_los.yaml").write_text("{name: net}")
    (tmp_path / "data" / "land_use.csv").write_text("TAZ,HH,acres\n9,20,10\n7,10,10\n")
    state = workflow.State.make_default(tmp_path).load_settings()
    path = state.filesystem.get_pipeline_filepath()
    store = HdfStore(path) if request.param == "hdf" else ParquetStore(path)
    history, last = [], {}
    for n, (step, tables) in enumerate(STEPS.items()):
        for t, table in tables.items():
            store.put(t, table, checkpoint_name=step)
            last[t] = step
        when = pd.Timestamp(2026, 1, 1, n)
        history.append({**last, "checkpoint_name": step, "timestamp": when})
    store.put("checkpoints", pd.DataFrame(history).fillna(""))
    store.close()
    return state


@pytest.mark.parametrize(
    ("steps", "start", "earlier"),
    [
        (["cars"], "work", []),
        (["cars", "parking"], "work", []),
        (["zones", "cars"], "work", ["zones"]),
        (["zones", "people", "cars"], "work", ["zones", "people"]),
        (["people", "work"], "zones", []),
    ],
)
def test_where_it_starts(state, steps, start, earlier):
    run = FinishedRun(state, steps)
    assert (run.start, run.earlier) == (start, earlier)
    for t, table in run.tables.items():  # as they were then, not as they ended
        written = [s for s in STEPS if t in STEPS[s]]
        ran = list(STEPS)[: list(STEPS).index(start) + 1]
        expected = STEPS[[s for s in written if s in ran][-1]][t]
        pd.testing.assert_frame_equal(table, expected)
    first, last = run.settings(run.earlier), run.settings(run.last)
    assert (first["models"], first["resume_after"]) == (earlier, None)
    assert [*first["models"], *last["models"]] == [*steps, "write_tables"]
    assert last["resume_after"] == start


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        (["swim"], "no checkpoint of .*swim"),
        (["cars", "zones"], "the model's order is zones, cars"),
        (["zones", "people"], "the model's first step"),
    ],
)
def test_steps_that_it_cannot_run(state, steps, message):
    with pytest.raises(RuntimeError, match=message):
        FinishedRun(state, steps)


def test_after_a_calibration(state):
    """It leaves a checkpoint of each try, and can add one of the step before again."""
    path = state.filesystem.get_pipeline_filepath()
    hdf = state.settings.checkpoint_format == "hdf"
    store = HdfStore(path) if hdf else ParquetStore(path)
    history = store.get_dataframe("checkpoints")
    work, cars = (history[history.checkpoint_name == s] for s in ("work", "cars"))
    tries = [cars.assign(checkpoint_name=f"cars.c_i{n};g_i1") for n in (1, 2)]
    start = history.iloc[:1].assign(checkpoint_name="zones")  # without any table yet
    again = [history.iloc[:1], start, history.iloc[1:4], work, *tries]
    store.put("checkpoints", pd.concat(again))
    store.close()
    run = FinishedRun(state, ["zones", "cars"])
    assert (run.start, run.earlier) == ("work", ["zones"])
    assert "cars" not in run.tables["households"]
    assert run.after_earlier.keys() == {"land_use"}


def test_no_finished_run(tmp_path):
    for folder in ("configs", "data", "output"):
        (tmp_path / folder).mkdir()
    (tmp_path / "configs" / "settings.yaml").write_text(yaml.safe_dump(SETTINGS))
    state = workflow.State.make_default(tmp_path).load_settings()
    with pytest.raises(RuntimeError, match="needs a finished run"):
        FinishedRun(state, ["cars"])


def _written(folder) -> dict:
    """When each file of the finished run was last written."""
    files = sorted((folder / "output").glob("pipeline*"))
    files += [f for p in files for f in p.rglob("*")]
    return {f: f.stat().st_mtime_ns for f in files}


def _earlier_steps(output, zones: pd.DataFrame) -> None:
    """What a run of the step zones leaves in its output folder."""
    store = ParquetStore(output / "pipeline")
    store.put("land_use", zones, checkpoint_name="zones")
    history = {"land_use": "zones", "checkpoint_name": "zones"}
    store.put("checkpoints", pd.DataFrame([history]))


def test_only_what_an_input_changes_goes_into_the_tables(state, tmp_path):
    before, run = _written(tmp_path), FinishedRun(state, ["zones", "cars"])
    # a later step wrote another number in a column that zones makes too
    run.tables["land_use"] = ZONES.assign(homes=[10, 21])
    output = tmp_path / "run"

    _earlier_steps(output, ZONES)
    assert run.changed(output, []) == {}  # with nothing changed

    _earlier_steps(output, ZONES)
    with pytest.raises(RuntimeError, match="no column of land_use does"):
        run.changed(output, ["land_use.csv"])

    _earlier_steps(output, ZONES.assign(density=[2.0, 2.0]))
    changed = run.changed(output, ["land_use.csv"])
    assert [*changed] == ["land_use"] and [*changed["land_use"]] == ["density"]
    run.write(output, changed)
    store = ParquetStore(output / "pipeline", mode="r")
    zones = store.get_dataframe("land_use", "work")
    assert zones.density.tolist() == [2, 2] and zones.homes.tolist() == [10, 21]
    assert store.list_checkpoint_names() == ["work"]
    assert store.get_dataframe("households", "work").works.tolist() == [1, 1]
    assert _written(tmp_path) == before  # the finished run is as it was

    _earlier_steps(output, ZONES.iloc[:1])
    with pytest.raises(RuntimeError, match="land_use has other rows"):
        run.changed(output, [])


def test_a_run_neither_calibrates_nor_estimates(state, tmp_path):
    for file in ("estimation.yaml", "calibration.yaml"):
        (tmp_path / "configs" / file).write_text("{enable: True}")
    run = FinishedRun(state, ["cars"])
    files = inputs.RunFiles(state, tmp_path / "run")
    files.configs.mkdir(parents=True)
    files.run_only(run.settings(run.last), run.other_files())
    for file in ("estimation.yaml", "calibration.yaml"):
        assert not yaml.safe_load((files.configs / file).read_text())["enable"]
    settings = yaml.safe_load((files.configs / "settings.yaml").read_text())
    assert settings["resume_after"] == "work"


def test_a_table_that_no_step_reads(state):
    address = {"file": "land_use.csv", "column": "HH"}
    config = SensitivityConfig(
        enable=True,
        runs={"only_steps": ["cars"]},
        inputs={"homes": {"ptype": "lever", "min": 1, "max": 2, "address": address}},
        outputs={"cars": {"address": "households.cars.mean()"}},
    )
    with pytest.raises(
        RuntimeError, match="homes changes land_use: add initialize_landuse"
    ):
        FinishedRun(state, ["cars"]).check_inputs(config)
