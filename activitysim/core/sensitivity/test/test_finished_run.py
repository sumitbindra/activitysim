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
    ("steps", "start", "again"),
    [
        (["cars"], "work", []),
        (["cars", "parking"], "work", []),
        (["zones", "cars"], "work", ["zones"]),
        (["zones", "people", "cars"], "work", ["zones", "people"]),
        (["people", "work"], "zones", []),
    ],
)
def test_where_it_starts(state, steps, start, again):
    run = FinishedRun(state, steps)
    assert (run.start, run.again) == (start, again)
    for t, table in run.tables.items():  # as they were then, not as they ended
        written = [s for s in STEPS if t in STEPS[s]]
        ran = list(STEPS)[: list(STEPS).index(start) + 1]
        expected = STEPS[[s for s in written if s in ran][-1]][t]
        pd.testing.assert_frame_equal(table, expected)
    settings = run.settings()
    assert settings["models"] == [*steps, "write_tables"]
    assert settings["resume_after"] == start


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


def test_no_finished_run(tmp_path):
    for folder in ("configs", "data", "output"):
        (tmp_path / folder).mkdir()
    (tmp_path / "configs" / "settings.yaml").write_text(yaml.safe_dump(SETTINGS))
    state = workflow.State.make_default(tmp_path).load_settings()
    with pytest.raises(RuntimeError, match="needs a finished run"):
        FinishedRun(state, ["cars"])


def _files(state, tmp_path, **address) -> inputs.RunFiles:
    """The files of a run with twice the homes."""
    address = {"file": "land_use.csv", "column": "HH", **address}
    config = SensitivityConfig(
        enable=True,
        runs={"only_steps": ["zones", "cars"]},
        inputs={"homes": {"ptype": "lever", "min": 1, "max": 2, "address": address}},
        outputs={"cars": {"address": "households.cars.mean()"}},
    )
    inputs.set_defaults(state, config)
    finished = FinishedRun(state, config.runs.only_steps)
    files = inputs.RunFiles(state, tmp_path / "run", finished)
    files.write(config, {"homes": 2.0})
    return files


def _written(folder) -> dict:
    """When each file of the finished run was last written."""
    files = sorted((folder / "output").glob("pipeline*"))
    files += [f for p in files for f in p.rglob("*")]
    return {f: f.stat().st_mtime_ns for f in files}


@pytest.mark.parametrize("zone", ["TAZ", "zone_id"])
def test_what_a_run_starts_from(state, tmp_path, zone):
    # rename_columns can name a column that the file doesn't have
    path = tmp_path / "data" / "land_use.csv"
    path.write_text(path.read_text().replace("TAZ", zone))
    (tmp_path / "configs" / "estimation.yaml").write_text("{enable: True}")
    before = _written(tmp_path)
    files = _files(state, tmp_path)
    store = ParquetStore(files.output / "pipeline", mode="r")
    zones = store.get_dataframe("land_use", "work")
    # the file has the zones in another order, by number and under another name
    assert zones.homes.tolist() == [20, 40]
    assert zones.density.tolist() == [1, 2]  # until the step zones runs again
    assert store.list_checkpoint_names() == ["work"]
    settings = yaml.safe_load((files.configs / "settings.yaml").read_text())
    assert settings["resume_after"] == "work"
    # in estimation mode, the survey's answers would take the place of the model's
    survey = yaml.safe_load((files.configs / "estimation.yaml").read_text())
    assert survey == {"enable": False}
    assert _written(tmp_path) == before  # the finished run is as it was


def test_a_column_that_the_model_leaves_out(state, tmp_path):
    with pytest.raises(RuntimeError, match="land_use has no column acres"):
        _files(state, tmp_path, column="acres")


def test_an_earlier_step_that_gives_something_else(state, tmp_path):
    run = FinishedRun(state, ["zones", "cars"])
    store = ParquetStore(tmp_path / "again" / "pipeline")
    for homes in ([10, 20], [10, 21]):
        store.put("land_use", ZONES.assign(homes=homes), checkpoint_name="zones")
        history = {"land_use": "zones", "households": "work"}
        store.put(
            "checkpoints", pd.DataFrame([{**history, "checkpoint_name": "zones"}])
        )
        if homes == [10, 20]:
            run.check(tmp_path / "again")
    with pytest.raises(RuntimeError, match="gives other values of land_use: homes"):
        run.check(tmp_path / "again")


def test_a_warning_for_columns_that_stay_as_they_were(state):
    address = {"file": "land_use.csv", "column": "HH"}
    for steps, warned in ((["cars"], True), (["initialize_landuse", "cars"], False)):
        config = SensitivityConfig(
            enable=True,
            runs={"only_steps": steps},
            inputs={
                "homes": {"ptype": "lever", "min": 1, "max": 2, "address": address}
            },
            outputs={"cars": {"address": "households.cars.mean()"}},
        )
        said = " ".join(inputs.warnings(state, config))
        assert ("homes: initialize_landuse isn't in only_steps" in said) == warned
