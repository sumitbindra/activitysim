"""
Sensitivity testing (sensitivity/): 1.x's tests of the same modules, on asim_core's own readers and runs. The
last ones need ActivitySim 1.x with its sensitivity testing: the same runs are chosen, with the same meta-model,
and the tests of the MTC example give the same results.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("sklearn", reason="needs the sensitivity extra")
pytest.importorskip("tables", reason="needs the omx extra")

from asim_core import cli
from asim_core.omx import read_omx, write_omx
from asim_core.sensitivity import design, execution, expect, formulas, inputs, mistakes, orchestrator, outputs, report
from asim_core.sensitivity.meta_model import MetaModel, findings, number
from asim_core.sensitivity.settings import SensitivityConfig, read_sensitivity_settings
from asim_core.spec.legacy import read_settings

SETTINGS = {
    "input_table_list": [
        {"tablename": "households", "filename": "households.csv"},
        {"tablename": "land_use", "filename": "land_use.csv"},
    ],
    "output_tables": {"action": "include", "tables": ["households", "trips"]},
    "models": ["write_tables"],
}
INPUTS = {
    "cost": {
        "ptype": "uncertainty",
        "min": 10,
        "max": 40,
        "address": [
            {"file": "tour.yaml", "setting": "CONSTANTS.costPerMile"},
            {"file": "trip.yaml", "setting": "CONSTANTS.costPerMile"},
        ],
    },
    "density": {
        "ptype": "lever",
        "min": 0.5,
        "max": 5,
        "address": {
            "file": "land_use.csv",
            "column": "acres",
            "where": "zone_id > 1",
            "change": "divide",
        },
    },
    "constant": {
        "ptype": "uncertainty",
        "min": -1,
        "max": 1,
        "address": {"file": "coefficients.csv", "row": "coef_a"},
    },
    "wait": {
        "ptype": "lever",
        "min": 0,
        "max": 2,
        "address": {"file": "skims_transit.omx", "matrix": ["WAIT__*"]},
    },
}
OUTPUTS = {
    "cars": {"address": "households.cars.mean()"},
    "modes": {"address": "trips.trip_mode.value_counts(normalize=True)"},
    "miles": {"address": 'skim("DIST", trips.origin, trips.destination).sum()'},
}


def _config(**changes) -> SensitivityConfig:
    return SensitivityConfig(**{"enable": True, "inputs": INPUTS, "outputs": OUTPUTS, **changes})


@pytest.fixture
def model(tmp_path) -> inputs.Model:
    """A model with one of each kind of file."""
    configs, data = tmp_path / "configs", tmp_path / "data"
    configs.mkdir()
    data.mkdir()
    files = {
        "settings.yaml": SETTINGS,
        "network_los.yaml": {
            "name": "net",
            "zone_system": 1,
            "taz_skims": {"omx": "skims*.omx"},
        },
        "tour.yaml": {"SPEC": "tour.csv", "CONSTANTS": {"costPerMile": 18.5, "b": 2}},
        "trip.yaml": {"CONSTANTS": {"costPerMile": 18.5}},
    }
    for name, content in files.items():
        (configs / name).write_text(yaml.safe_dump(content))
    (configs / "tour.csv").write_text("Label,Description,Expression,A\nu,Cost,df.miles * costPerMile,1\n")
    (configs / "coefficients.csv").write_text("coefficient_name,value,constrain\ncoef_a,0.10,F\ncoef_b,2.50,T\n")
    (data / "households.csv").write_text("household_id,income\n1,10\n2,20\n3,30\n")
    (data / "land_use.csv").write_text("zone_id,acres,name\n1,10,007\n2,20,x\n3,,y\n")
    for file, matrices in (
        ("skims_road.omx", {"DIST": 1.0}),
        ("skims_transit.omx", {"WAIT__AM": 6.0, "WAIT__PM": 8.0, "FARE__AM": 2.0}),
    ):
        full = {name: np.full((3, 3), value, np.float32) for name, value in matrices.items()}
        write_omx(data / file, full, {"zone": [1, 2, 3]})
    return inputs.Model([configs], [data])


# --- settings ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"inputs": {}}, "at least one input"),
        ({"typo": 1}, "typo"),
        ({"runs": {"one_at_a_time": 1}}, "0, or 2 or more"),
        ({"runs": {"one_at_a_time": 0, "together": 0}}, "nothing to run"),
        ({"what_leads_to": ["speed > 3"]}, "no output speed"),
        ({"what_leads_to": ["cars"]}, "expected an output"),
        ({"outputs": {"cost": {"address": "1"}}}, "an input and an output"),
        ({"outputs": {"kind": {"address": "1"}}}, "already"),
        ({"expect": [{"when": "speed", "then": "cars", "goes": "up"}]}, "no input speed"),
        ({"expect": [{"when": "cost", "then": "speed", "goes": "up"}]}, "no output speed"),
        ({"expect": [{"when": "cost", "then": "cars", "goes": "sideways"}]}, "goes"),
        ({"expect": [{"when": "cost", "then": "cars", "goes": "up", "elasticity": [2, 1]}]}, "lower one first"),
        ({"expect": [{"when": "cost", "then": "cars", "goes": "down", "elasticity": [0.1, 1]}]}, "doesn't fit"),
        (
            {"expect": [{"when": "cost", "then": "cars", "goes": "up"}], "runs": {"one_at_a_time": 0}},
            "one_at_a_time is 0",
        ),
    ],
)
def test_mistakes_in_settings(changes, message):
    with pytest.raises(ValueError, match=message):
        _config(**changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"min": 3, "max": 3}, "min below max"),
        ({"dtype": "cat"}, "needs values"),
        ({"corr": {"speed": 0.5}}, "no other input"),
        ({"corr": {"density": 1}}, "between -1 and 1"),
        ({"dist": {"name": "pert", "peak": 90}}, "peak"),
        ({"address": {"file": "a.csv"}}, "needs one of"),
        ({"address": {"file": "a.csv", "column": "x", "change": "set"}}, "not set"),
        ({"address": {"file": "a.omx", "matrix": "x", "change": "add"}}, "no route"),
        ({"address": {"file": "a.yaml", "setting": "x", "where": "y"}}, "where"),
    ],
)
def test_mistakes_in_an_input(changes, message):
    with pytest.raises(ValueError, match=message):
        _config(inputs={**INPUTS, "cost": {**INPUTS["cost"], **changes}})


def test_enabled(tmp_path):
    assert read_sensitivity_settings([tmp_path]) is None  # there is no file
    path = tmp_path / "sensitivity.yaml"
    path.write_text("enable: False\n")
    assert read_sensitivity_settings([tmp_path]) is None
    path.write_text(yaml.safe_dump({"inputs": INPUTS, "outputs": OUTPUTS}))
    assert read_sensitivity_settings([tmp_path]) is None
    path.write_text(
        yaml.safe_dump(
            {
                "enable": True,
                "inputs": INPUTS,
                "outputs": OUTPUTS,
                "what_leads_to": [{"modes": "WALK > 0.5"}],  # as YAML reads it
            }
        )
    )
    assert str(read_sensitivity_settings([tmp_path]).questions[0]) == "modes: WALK > 0.5"
    path.write_text(yaml.safe_dump({"enable": True, "inputs": INPUTS, "outputs": OUTPUTS, "typo": 1}))
    with pytest.raises(ValueError, match="sensitivity.yaml: typo: "):
        read_sensitivity_settings([tmp_path])


# --- the model's files ------------------------------------------------------------


def test_defaults_are_read_from_the_model(model):
    config = _config()
    inputs.set_defaults(model, config)
    defaults = {name: i.default for name, i in config.inputs.items()}
    assert defaults == {"cost": 18.5, "density": 1, "constant": 0.1, "wait": 1}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"min": 20}, "outside 20 to 40"),
        ({"default": 20}, "default is 20, but the model has 18.5"),
        ({"dtype": "cat", "values": [1, 2]}, "18.5, is not one of its values"),
        ({"address": {"file": "tour.yaml", "setting": "CONSTANTS.x"}}, "no setting"),
        ({"address": {"file": "none.yaml", "setting": "x"}}, "none.yaml"),
        ({"address": {"file": "tour.yaml", "setting": "SPEC"}}, "not a number"),
        ({"address": {"file": "coefficients.csv", "row": "coef"}}, "0 rows"),
        ({"address": {"file": "land_use.csv", "column": "area"}}, "no column area"),
        (
            {"address": {"file": "skims_road.omx", "matrix": "TIME*"}},
            r"no matrix TIME\*",
        ),
        (
            {
                "address": [
                    {"file": "tour.yaml", "setting": "CONSTANTS.costPerMile"},
                    {"file": "tour.yaml", "setting": "CONSTANTS.b"},
                ]
            },
            "different values today",
        ),
    ],
)
def test_mistakes_in_an_address(model, changes, message):
    config = _config(inputs={"cost": {**INPUTS["cost"], **changes}})
    with pytest.raises(RuntimeError, match=message):
        inputs.set_defaults(model, config)


def test_files_of_a_run(model, tmp_path):
    before = {p: p.read_bytes() for d in ("configs", "data") for p in (tmp_path / d).iterdir()}
    config = _config(settings={"households_sample_size": 2})
    inputs.set_defaults(model, config)
    files = inputs.RunFiles(model, tmp_path / "run_1", tmp_path / "shared")
    files.write(config, {"cost": 30.0, "density": 4.0, "constant": -0.5, "wait": 0.5})
    run = inputs.Model([files.configs, *model.configs], [files.data, *model.data])

    # settings: only what differs is new, and the rest is still the model's own
    assert run.top["households_sample_size"] == 2
    assert run.top["models"] == ["write_tables"]
    assert run.top["checkpoints"] is False
    tour = run.settings("tour.yaml")
    assert tour["CONSTANTS"] == {"costPerMile": 30.0, "b": 2}
    assert tour["SPEC"] == "tour.csv"
    assert read_sensitivity_settings(run.configs) is None

    # tables: only the numbers asked for, and text such as 007 stays as it is
    text = (files.configs / "coefficients.csv").read_text()
    assert text.split() == ["coefficient_name,value,constrain", "coef_a,-0.5,F", "coef_b,2.50,T"]
    text = (files.data / "land_use.csv").read_text()
    assert text.split() == ["zone_id,acres,name", "1,10,007", "2,5.0,x", "3,,y"]

    # travel times: the unchanged file is still found, by its own name
    assert run.skims() == {
        "skims_road.omx": model.data[0] / "skims_road.omx",
        "skims_transit.omx": files.data / "skims_transit.omx",
    }
    matrices, *_ = read_omx(files.data / "skims_transit.omx")
    assert [matrices[m][0, 0] for m in ("WAIT__AM", "WAIT__PM", "FARE__AM")] == [3, 4, 2]
    assert run.settings("network_los.yaml")["network_cache_dir"] == str(files.output / "cache")

    assert before == {p: p.read_bytes() for p in before}


def test_runs_share_the_travel_times_that_they_do_not_change(model, tmp_path):
    config = _config()
    inputs.set_defaults(model, config)
    files = inputs.RunFiles(model, tmp_path / "run_1", tmp_path / "shared")
    files.write(config, {"cost": 30.0, "density": 1, "constant": 0.1, "wait": 1})
    los = inputs.Model([files.configs, *model.configs], model.data).settings("network_los.yaml")
    assert los["network_cache_dir"] == str(tmp_path / "shared") and los["read_skim_cache"]
    assert los["taz_skims"] == {"omx": "skims*.omx"}


def test_two_inputs_in_one_file(model, tmp_path):
    def column(where):
        address = {"file": "land_use.csv", "column": "acres", "where": where}
        return {"ptype": "lever", "min": 0, "max": 9, "address": address}

    def constant(name):
        address = {"file": "tour", "setting": f"CONSTANTS.{name}"}  # tour.yaml
        return {"ptype": "lever", "min": 0, "max": 99, "address": address}

    some = {
        "a": column("zone_id == 1"),
        "b": column("zone_id == 2"),
        "c": constant("costPerMile"),
        "d": constant("b"),
    }
    config = _config(inputs=some)
    inputs.set_defaults(model, config)
    files = inputs.RunFiles(model, tmp_path / "run_1", tmp_path / "shared")
    files.write(config, {"a": 2.0, "b": 3.0, "c": 4.0, "d": 5.0})
    table = pd.read_csv(files.data / "land_use.csv")
    assert table.acres.tolist()[:2] == [20, 60]
    tour = yaml.safe_load((files.configs / "tour.yaml").read_text())
    assert tour["CONSTANTS"] == {"costPerMile": 4.0, "b": 5.0}


def test_a_file_that_includes_another(model, tmp_path):
    """The run has the change in the file asked for, and the included one as it was."""
    (tmp_path / "configs" / "joint.yaml").write_text("include_settings: tour.yaml\n")
    address = {"file": "joint.yaml", "setting": "CONSTANTS.costPerMile"}
    config = _config(inputs={"cost": {**INPUTS["cost"], "address": address}})
    inputs.set_defaults(model, config)
    files = inputs.RunFiles(model, tmp_path / "run_1", tmp_path / "shared")
    files.write(config, {"cost": 30.0})
    run = inputs.Model([files.configs, *model.configs], model.data)
    joint = run.settings("joint.yaml")
    assert joint["CONSTANTS"] == {"costPerMile": 30.0, "b": 2}
    assert joint["SPEC"] == "tour.csv"
    assert run.settings("tour.yaml")["CONSTANTS"]["costPerMile"] == 18.5


def test_warnings(model, tmp_path):
    (tmp_path / "configs" / "tour.csv").write_text(
        "Label,Expression,A\nu,df.miles * costPerMile + skims['WAIT'] + df.acres,coef_a\n"
    )
    config = _config()
    inputs.set_defaults(model, config)
    assert mistakes.warnings(model, config, 1) == []

    (tmp_path / "data" / "old.csv").write_text("zone_id,acres\n1,0\n2,0\n")
    config = _config(
        inputs={
            "cost": {**INPUTS["cost"], "address": INPUTS["cost"]["address"][0]},
            "acres": {
                "ptype": "lever",
                "min": 0,
                "max": 2,
                "address": {"file": "old.csv", "column": "acres"},
            },
        }
    )
    inputs.set_defaults(model, config)
    config.runs.at_once = 1000
    said = "\n".join(mistakes.warnings(model, config, 2))
    assert "cost: CONSTANTS.costPerMile is also in trip.yaml (18.5 today), and stays as it is there" in said
    assert "acres: the model's settings don't name old.csv" in said
    assert "acres: acres is 0 today" in said
    assert "1000 runs at once with 2 process(es) each is more than" in said


# --- the runs ---------------------------------------------------------------------


def test_one_at_a_time(model):
    config = _config(runs={"one_at_a_time": 3})
    inputs.set_defaults(model, config)
    plan = design.one_at_a_time(config)
    assert plan.kind.tolist() == ["today"] + ["one"] * 11
    assert plan.loc[0, list(INPUTS)].tolist() == [18.5, 1, 0.1, 1]
    # every other input is as it is today, and today's value isn't run again
    assert plan[plan.input == "wait"].wait.tolist() == [0, 2]
    assert (plan[plan.input != "cost"].cost == 18.5).all()


def test_draw():
    some = {
        "a": {"ptype": "lever", "min": 0, "max": 40},
        "b": {"ptype": "lever", "min": 0, "max": 1, "corr": {"a": 0.7}},
        "c": {"ptype": "lever", "min": 0, "max": 10, "dtype": "int"},
        "d": {"ptype": "lever", "dtype": "cat", "values": ["x", "y"]},
        "e": {
            "ptype": "lever",
            "min": 0,
            "max": 1,
            "dist": {"name": "pert", "peak": 0.2},
        },
        "f": {"ptype": "lever", "min": 0, "max": 1, "dist": "triangle"},
    }
    address = {"file": "a.yaml", "setting": "x"}
    config = _config(inputs={k: {**v, "address": address} for k, v in some.items()})
    plan = design.draw(config, 40)
    # each fortieth of the range once
    assert sorted(int(v) for v in plan.a) == list(range(40))
    assert all(isinstance(v, int) and 0 <= v <= 10 for v in plan.c)
    assert plan.d.value_counts().to_dict() == {"x": 20, "y": 20}
    assert plan.e.astype(float).mean() == pytest.approx((0 + 4 * 0.2 + 1) / 6, abs=0.01)
    links = plan[["a", "b", "c", "e", "f"]].astype(float).corr("spearman")
    assert links.at["a", "b"] == pytest.approx(0.7, abs=0.1)
    links.loc["a", "b"] = links.loc["b", "a"] = 0
    assert links.where(~np.eye(5, dtype=bool)).abs().max().max() < 0.2
    pd.testing.assert_frame_equal(plan, design.draw(config, 40))


def test_links_that_cannot_hold():
    some = {
        "a": {**INPUTS["cost"], "corr": {"b": 0.9, "c": 0.9}},
        "b": {**INPUTS["cost"], "corr": {"c": -0.9}},
        "c": INPUTS["cost"],
    }
    with pytest.raises(RuntimeError, match="can't all hold"):
        design.draw(_config(inputs=some), 20)


def test_same_command(monkeypatch, caplog):
    line = "run -w here -c a --config b -d=x -o out -m 2 -e ext --households_sample_size 9"
    monkeypatch.setattr(sys, "argv", ["model.py", *line.split()])
    monkeypatch.setattr(sys, "orig_argv", ["python", "-X", "dev", *sys.argv])
    args = argparse.Namespace(config=["a", "b"], data=["x"], output="out")
    assert execution.same_command(args, {}) == [
        *(sys.executable, "-X", "dev", "model.py", "run", "-w", "here"),
        *("-m", "2", "-e", "ext", "--households_sample_size", "9"),
    ]
    # what sensitivity.yaml sets is for these runs, so it wins over the command line
    for settings, left, not_used, processes in (
        ({"households_sample_size": 5}, ["-m", "2", "-e", "ext"], "--households_sample_size 9", 2),
        ({"households_sample_size": 9, "multiprocess": False}, ["-e", "ext"], "-m 2", 1),
        ({"num_processes": 3}, ["-e", "ext", "--households_sample_size", "9", "-m"], "-m 2", 3),
        ({"num_processes": 2, "households_sample_size": 5, "multiprocess": True}, ["-e", "ext", "-m"],
         "--households_sample_size 9", 2),
        ({"multiprocess": True}, ["-m", "2", "-e", "ext", "--households_sample_size", "9"], None, 2),
    ):
        caplog.clear()
        with caplog.at_level("INFO", "asim_core"):
            command = execution.same_command(args, settings)
        assert command[7:] == left
        assert (f"not {not_used} from" in caplog.text) if not_used else not caplog.text
        assert cli._processes(argparse.Namespace(multiprocess=2), settings, settings) == processes
    args.output = "elsewhere"  # a script that sets its own folders
    with pytest.raises(RuntimeError, match="on the command line"):
        execution.same_command(args, {})


MODEL = """
import os, sys, pathlib, yaml
folder = {o: pathlib.Path(v) for o, v in reversed(list(zip(sys.argv[1::2], sys.argv[2::2])))}
trip = yaml.safe_load((folder["-c"] / "trip.yaml").read_text()) if (
    folder["-c"] / "trip.yaml").exists() else {"CONSTANTS": {"costPerMile": 18.5}}
cost = trip["CONSTANTS"]["costPerMile"]
made = pathlib.Path(__file__).with_name("made")
made.mkdir(exist_ok=True)
(made / f"{cost} {os.getpid()}").touch()  # a file each, as runs at the same time can write over each other
if cost > 35:
    raise ValueError("too dear")
(folder["-o"] / "final_households.csv").write_text(f"household_id,cars\\n1,{cost}\\n")
"""


@pytest.fixture
def runner(model, tmp_path, monkeypatch):
    """Makes a runner that starts a small script in the model's place, which leaves
    a file in made each time, named after the cost that it is started with."""
    (tmp_path / "model.py").write_text(MODEL)
    monkeypatch.setattr(
        execution,
        "same_command",
        lambda *_: [sys.executable, str(tmp_path / "model.py")],
    )
    (tmp_path / "output").mkdir()

    def make(**changes) -> execution.Runner:
        some = {
            "inputs": {"cost": INPUTS["cost"]},
            "outputs": {"cars": {"address": "households.cars.mean()"}},
            "runs": {"one_at_a_time": 2, "together": 0, "at_once": 2},
        }
        config = _config(**{**some, **changes})
        inputs.set_defaults(model, config)
        return execution.Runner(model, config, tmp_path / "output", argparse.Namespace(), str(tmp_path))

    return make


def _made(tmp_path) -> list[str]:
    """The costs of the runs made since the last time."""
    files = sorted((tmp_path / "made").glob("*"))
    for f in files:
        f.unlink()
    return [f.name.split()[0] for f in files]


def test_only_what_is_new_is_run(runner, tmp_path):
    r = runner()
    plan = design.one_at_a_time(r.config)
    results = r.run(plan, 3)
    assert results.cars.fillna(-1).tolist() == [18.5, 10, -1]
    assert results.problem.tolist()[:2] == ["", ""]
    assert "ValueError: too dear" in results.problem[2]
    assert _made(tmp_path) == ["10.0", "18.5", "40.0"]
    # what isn't needed any more is gone, but not what shows why a run failed
    kept = {n: r.folder / "runs" / f / "output" for n, f in results.folder.items()}
    assert [kept[n].exists() for n in range(3)] == [False, False, True]

    r = runner()
    pd.testing.assert_frame_equal(r.run(plan, 3), results)
    assert _made(tmp_path) == ["40.0"]  # a failed run is tried again

    (tmp_path / "configs" / "tour.csv").write_text("changed")
    runner().run(plan[:2], 2)
    assert _made(tmp_path) == ["10.0", "18.5"]


def test_the_travel_times_are_converted_once(runner, monkeypatch):
    made, prepare = [], execution.prepare_skims_from_settings
    monkeypatch.setattr(execution, "prepare_skims_from_settings", lambda *a: made.append(prepare(*a).path))
    r = runner()
    r.run(design.one_at_a_time(r.config), 3)
    assert len(made) == 1 and made[0].parent == r.shared


def test_after_ctrl_c_no_more_runs_start(runner, monkeypatch):
    r = runner(runs={"one_at_a_time": 0, "together": 20})
    plan, started = design.draw(r.config, 20), []

    def one(n, row, total):
        started.append(n)
        time.sleep(0.05)
        if n == 3:
            raise KeyboardInterrupt
        return {"problem": "", "ran": True, "values": {}, "folder": ""}

    monkeypatch.setattr(r, "_one", one)
    with pytest.raises(KeyboardInterrupt):
        r.run(plan, 20)
    assert len(started) < 10


def test_a_corrected_output_needs_no_new_run(runner, tmp_path):
    wrong = runner(outputs={"cars": {"address": "households.cras.mean()"}})
    plan = design.one_at_a_time(wrong.config)[:2]
    with pytest.raises(RuntimeError, match="households has household_id, cars"):
        wrong.run(plan, 2)
    assert _made(tmp_path) == ["18.5"]
    assert runner().run(plan, 2).cars.tolist() == [18.5, 10]
    assert _made(tmp_path) == ["10.0"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signals")
def test_a_run_that_the_system_stopped(runner, tmp_path):
    r = runner()
    (tmp_path / "model.py").write_text("import os; os.kill(os.getpid(), 9)")
    with pytest.raises(RuntimeError, match="memory ran out"):
        r.run(design.one_at_a_time(r.config)[:1], 1)


def test_a_run_that_stopped_halfway(runner, tmp_path):
    r = runner()
    plan = design.one_at_a_time(r.config)[:1]
    folder = r.folder / "runs" / r.run(plan, 1).folder[0]
    _made(tmp_path)
    (folder / "outputs.json").unlink()
    runner().run(plan, 1)
    assert _made(tmp_path) == ["18.5"]

    # a folder that isn't a run's is left alone
    (folder / "outputs.json").unlink()
    (folder / "configs").rename(folder / "mine")
    with pytest.raises(RuntimeError, match="isn't a sensitivity run"):
        runner().run(plan, 1)
    assert (folder / "mine").is_dir()


# --- the outputs ------------------------------------------------------------------


@pytest.fixture
def tables(tmp_path) -> Path:
    folder = tmp_path / "tables"
    folder.mkdir()
    (folder / "final_households.csv").write_text("household_id,cars\n1,0\n2,1\n3,2\n")
    (folder / "final_trips.csv").write_text("trip_id,trip_mode,origin,destination\n1,WALK,1,2\n2,WALK,2,3\n3,BUS,3,1\n")
    return folder


def test_outputs(model, tmp_path, tables):
    values, households = outputs.measure(model, _config().outputs, tables, tmp_path / "run_data")
    assert values == {
        "cars": 1,
        "modes: WALK": pytest.approx(2 / 3),
        "modes: BUS": pytest.approx(1 / 3),
        "miles": 3,
    }
    assert households == outputs.all_households(model) == 3


@pytest.mark.parametrize(
    ("address", "message"),
    [
        ("households.autos.mean()", "households has household_id, cars"),
        ("tours.tour_mode.mean()", "the final tables are households, trips"),
        ("trips.trip_mode", "ValueError"),
        ("len(trips", "SyntaxError"),
        ('skim("TIME", trips.origin, trips.destination).sum()', "no matrix TIME"),
    ],
)
def test_mistakes_in_an_output(model, tmp_path, tables, address, message):
    config = _config(outputs={"x": {"address": address}})
    with pytest.raises(RuntimeError, match=message):
        outputs.measure(model, config.outputs, tables, tmp_path / "run_data")


def test_zones_by_position(model, tmp_path, tables):
    top = {**SETTINGS, "recode_pipeline_columns": True}
    top["input_table_list"] = [{"tablename": "land_use", "recode_columns": {"zone_id": "zero-based"}}]
    (tmp_path / "configs" / "settings.yaml").write_text(yaml.safe_dump(top))
    with pytest.raises(RuntimeError, match="trips.* has zones by position"):
        outputs.measure(model, _config().outputs, tables, tmp_path / "run_data")


def test_a_zone_that_is_not_in_the_skims(model, tmp_path):
    skim = outputs.Skims(model, tmp_path / "run_data")
    assert np.isnan(skim("DIST", [1, 1], [2, 9])).tolist() == [False, True]


def test_a_mode_that_nobody_chose_counts_as_zero():
    runs = [{"modes: WALK": 1.0, "cars": 1.0}, {}, {"modes: BUS": 1.0, "cars": 2.0}]
    table = outputs.as_table(_config().outputs, runs)
    assert table.columns.tolist() == ["cars", "modes: WALK", "modes: BUS"]
    assert table["modes: BUS"].fillna(-1).tolist() == [0, -1, 1]


# --- the meta-model and the report ------------------------------------------------


def _made_up_runs():
    """A model whose answers are known: a mostly moves y, b a little, and c nothing."""
    some = {
        "a": {"ptype": "lever", "min": 0, "max": 10},
        "b": {"ptype": "lever", "min": 0, "max": 1},
        "c": {"ptype": "lever", "dtype": "cat", "values": ["x", "<y>"]},
    }
    address = {"file": "a.yaml", "setting": "x"}
    config = _config(
        inputs={k: {**v, "address": address} for k, v in some.items()},
        outputs={"y": {"address": "1"}, "same": {"address": "1"}},
        what_leads_to=["y > 36", "y > 900"],
    )
    for i, today in zip(config.inputs.values(), (5.0, 0.5, "x"), strict=True):
        i.default = today
    plan = design.one_at_a_time(config)
    plan = pd.concat([plan, design.draw(config, 30)], ignore_index=True)
    return config, plan


def _results(plan: pd.DataFrame) -> pd.DataFrame:
    y = plan.a.astype(float) ** 2 + 5 * plan.b.astype(float)
    return pd.DataFrame({"folder": "", "problem": "", "y": y, "same": 1.0})


def test_meta_model():
    config, plan = _made_up_runs()
    results = _results(plan)
    m = MetaModel(config, plan, results)
    checks = m.checks(6)
    assert (checks.kind == "check").all() and len(checks) == 6
    assert (checks.a.astype(float) > 6).sum() == 3  # half where it says yes
    plan = pd.concat([plan, checks], ignore_index=True)
    found = findings(m, plan, _results(plan))
    assert found.scores.loc["y", "a"] > 0.95 and found.scores.loc["y", "c"] < 0.01
    assert found.scores.loc["y"].sum() == pytest.approx(1)
    assert found.accuracy.typical["y"] < 0.02 and not found.accuracy.weak["y"]
    often, never = found.answers
    assert len(often.causes) == 1 and often.covers > 0.9
    ((name, side), limit) = next(iter(often.causes[0].limits.items()))
    assert (name, side) == ("a", "above") and 5 < limit < 6.2
    assert "almost never" in never.note

    page = report.html(config, plan, _results(plan), found, [50, 50], 100)
    assert "Each run had 50 of the model's 100 households." in page
    assert "a is above" in page and "&lt;y&gt;" in page and "<y>" not in page
    assert "<b>c</b> made no difference to any output." in page


def test_too_few_runs_for_a_meta_model():
    config, plan = _made_up_runs()
    plan = plan[:15]
    assert not MetaModel(config, plan, _results(plan)).usable
    assert "There is none" in report.html(config, plan, _results(plan))


def test_failed_runs_are_in_the_report():
    config, plan = _made_up_runs()
    results = _results(plan)
    results.loc[2, "problem"] = "it stopped"
    results.loc[2, ["y", "same"]] = np.nan
    page = report.html(config, plan, results, None, [50], None)
    assert f"1 of {len(plan)} runs failed" in page and "it stopped" in page


@pytest.mark.parametrize(
    ("values", "what"),
    [
        ([1, 2, 3], "rises"),
        ([3, 2, 1], "falls"),
        ([1, 1.0001, 1], "no change"),
        ([0, 10, 5], "rises, then falls"),
        ([0, 10, 9.5, 20], "rises"),
    ],
)
def test_movement(values, what):
    assert report.movement(np.array(values, float)) == what


# --- what should happen -----------------------------------------------------------


def _expect(rows: list[dict], y) -> list[expect.Verdict]:
    """The rules' results for an input from 10 to 40, 20 today, with ``y`` as the output."""
    config = _config(
        inputs={"cost": INPUTS["cost"]},
        outputs={"y": {"address": "1"}},
        runs={"one_at_a_time": 4, "together": 0},
        expect=[{"when": "cost", "then": "y", **r} for r in rows],
    )
    config.inputs["cost"].default = 20.0
    plan = design.one_at_a_time(config)
    results = pd.DataFrame({"folder": "", "problem": "", "y": [float(y(c)) for c in plan.cost]}, index=plan.index)
    return expect.judge(config, plan, results)


@pytest.mark.parametrize(
    ("y", "up", "down", "not_up"),
    [
        (lambda c: c, "as expected", "wrong way", "wrong way"),
        (lambda c: -c, "wrong way", "as expected", "as expected"),
        (lambda c: 100, "no response", "no response", "as expected"),
        (lambda c: 100 + c / 100, "no response", "no response", "as expected"),  # 0.3% over the whole range
        (lambda c: abs(c - 20), "both ways", "both ways", "both ways"),
        (lambda c: np.nan, "not known", "not known", "not known"),
    ],
)
def test_the_way_it_should_go(y, up, down, not_up):
    found = _expect([{"goes": "up"}, {"goes": "down"}, {"goes": "not up"}], y)
    assert [v.result for v in found] == [up, down, not_up]


def test_the_size_is_measured_close_to_today():
    # further away it is larger, as in real models
    rule = {"goes": "down", "elasticity": [-0.35, -0.15]}
    (fits,) = _expect([rule], lambda c: np.exp(-c / 100))
    assert fits.holds and fits.size == pytest.approx(-0.02 / np.log(1.1)) and fits.size_fits
    (weak,) = _expect([rule], lambda c: np.exp(-c / 1000))
    assert weak.holds and weak.size_fits is False and "outside -0.35 to -0.15" in str(weak)
    assert expect.table([fits, weak]).elasticity_from.tolist() == [-0.35, -0.35]


def test_a_size_needs_a_run_close_to_today(model):
    rule = {"then": "cars", "goes": "down", "elasticity": [-1, -0.1]}
    config = _config(runs={"one_at_a_time": 2}, expect=[{"when": "cost", **rule}])
    inputs.set_defaults(model, config)
    plan = design.one_at_a_time(config)
    assert plan[plan.input == "cost"].cost.tolist() == [10, 20.35, 40]
    assert (plan.input == "density").sum() == 2  # the others have no more runs than before
    some = {"cost": {**INPUTS["cost"], "min": 18, "max": 19}}
    config = _config(inputs=some, expect=[{"when": "cost", **rule}])
    with pytest.raises(RuntimeError, match="neither is in its range"):
        inputs.set_defaults(model, config)


def test_where_to_look(tmp_path):
    """From a land use column, through what is worked out from it, to the coefficients of the step."""
    configs, data = tmp_path / "configs", tmp_path / "data"
    configs.mkdir()
    data.mkdir()
    tables = [{"tablename": "land_use", "filename": "zones.csv", "rename_columns": {"HH": "homes"}}]
    settings = {
        "settings.yaml": {"input_table_list": tables},
        "auto_ownership.yaml": {"SPEC": "cars.csv", "COEFFICIENTS": "coeffs.csv", "LOGIT_TYPE": "MNL"},
    }
    for name, content in settings.items():
        (configs / name).write_text(yaml.safe_dump(content))
    (configs / "annotate.csv").write_text(
        "Description,Target,Expression\n,density,homes / acres\n,crowded,density > 9\n"
    )
    (configs / "cars.csv").write_text(
        "Label,Description,Expression,cars0,cars1\n"
        "a,Crowded,crowded * workers,,coef_crowded\n"
        "b,Very crowded,crowded * 2,,coef_crowded\n"
        "c,Income,income,,coef_income\n"
    )
    (configs / "coeffs.csv").write_text("coefficient_name,value,constrain\ncoef_crowded,0.2,F\ncoef_income,0.5,F\n")
    model = inputs.Model([configs], [data])
    provides = [
        ("initialize_households", {"households": {"income"}}),
        ("auto_ownership_simulate", {"households": {"auto_ownership"}}),
    ]

    def look(column):
        address = {"file": "zones.csv", "column": column}
        i = _config(inputs={"a": {"ptype": "lever", "min": 1, "max": 3, "address": address}}).inputs["a"]
        return formulas.look_at(model, "households.auto_ownership.mean()", i, provides)

    (found,) = look("HH")
    assert (found.step, found.file) == ("auto_ownership_simulate", "cars.csv")
    assert found.coefficients == {"coef_crowded": (0.2, ["Crowded", "Very crowded"])}
    (nothing,) = look("parking")
    assert nothing.coefficients == {}


def test_expected_responses_in_the_report():
    rows = [{"goes": "not up", "source": "a <guide>"}, {"goes": "down", "elasticity": [-1, -0.1]}]
    found = _expect(rows, lambda c: c)
    for v in found:
        v.look_at = [formulas.Look("cars_step", "cars.csv", {"coef_a": (0.2, ["Dense & busy"])})]
    config, plan = _made_up_runs()
    page = report.html(config, plan, _results(plan), None, [50], 100, found)
    assert "0 of 2 responses are as expected" in page and "y doesn&#x27;t go up" in page
    assert page.count("Where to look") == 1  # the same place for both
    assert "coef_a" in page and "Dense &amp; busy" in page and "a &lt;guide&gt;" in page
    assert "respond as expected" not in report.html(config, plan, _results(plan))


def test_number():
    assert [number(v) for v in (0, 0.12345, 1234.5, "x", np.nan)] == [*("0", "0.123", "1,234", "x", "–")]


# --- from start to finish, with a few steps of the MTC example --------------------

MTC = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "prototype_mtc"
AS_1X = str(Path(__file__).parent / "as_1x")  # a day_state.yaml that turns nothing on
FEW_STEPS = {
    "inherit_settings": True,
    "households_sample_size": 50,
    "models": [
        "initialize_landuse",
        "initialize_households",
        "compute_accessibility",
        "school_location",
        "workplace_location",
        "auto_ownership_simulate",
        "write_tables",
    ],
    "multiprocess_steps": [
        {"name": "start", "begin": "initialize_landuse"},
        {"name": "zones", "begin": "compute_accessibility", "slice": {"tables": ["accessibility"], "exclude": True}},
        {"name": "homes", "begin": "school_location", "slice": {"tables": ["households", "persons"]}},
        {"name": "end", "begin": "write_tables"},
    ],
    "fail_fast": True,
    "output_tables": {"action": "include", "tables": ["households", "persons", "accessibility"]},
}
TWO_INPUTS = {
    "enable": True,
    "runs": {"one_at_a_time": 2, "together": 0, "at_once": 2},
    "inputs": {
        "driving time": {
            "ptype": "lever",
            "min": 0.5,
            "max": 2,
            "address": {"file": "skims.omx", "matrix": "SOVTOLL_TIME__*"},
        },
        "one car": {
            "ptype": "uncertainty",
            "min": 0,
            "max": 3,
            "address": {"file": "auto_ownership_coefficients.csv", "row": "coef_cars1_asc"},
        },
    },
    "outputs": {
        "cars": {"address": "households.auto_ownership.mean()"},
        "shops": {"address": "accessibility.auPkRetail.mean()"},
        "miles": {"address": 'skim("DIST", persons.home_zone_id, persons.workplace_zone_id).sum()'},
    },
}


def _start(program: str, folder: Path, *more: str) -> subprocess.Popen:
    configs = folder / "configs"
    if not configs.exists():
        configs.mkdir(parents=True)
        (configs / "settings.yaml").write_text(yaml.safe_dump(FEW_STEPS, sort_keys=False))
        (configs / "sensitivity.yaml").write_text(yaml.safe_dump(TWO_INPUTS, sort_keys=False))
        (folder / "output").mkdir()
    folders = ["-c", configs, "-c", MTC / "configs", "-c", AS_1X, "-d", MTC / "data", "-o", folder / "output"]
    line = [sys.executable, "-m", program, "run", *map(str, folders), *more]
    return subprocess.Popen(line, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _results_of(run: subprocess.Popen, folder: Path) -> tuple[pd.DataFrame, str]:
    said, _ = run.communicate(timeout=600)
    assert run.returncode == 0, said[-3000:]
    table = pd.read_csv(folder / "output" / "sensitivity" / "results.csv", index_col="run")
    assert table.problem.isna().all()
    return table, said


def test_from_start_to_finish(tmp_path):
    """The same results in one process and in two; the same command again runs nothing."""
    one, two = tmp_path / "one", tmp_path / "two"
    started = [(_start("asim_core", one), one), (_start("asim_core", two, "-m", "2"), two)]
    (results, _), (in_two, _) = [_results_of(*run) for run in started]
    pd.testing.assert_frame_equal(results.drop(columns="folder"), in_two.drop(columns="folder"))
    assert results.kind.tolist() == ["today"] + ["one"] * 4
    assert results.shops[1] > results.shops[0] > results.shops[2]  # half the time, and twice
    assert results.cars[4] > results.cars[3] and results.shops[4] == results.shops[0]
    made = one / "output" / "sensitivity"
    assert "Each run had 50 of the model's 5,000 households." in (made / "report.html").read_text("utf-8")

    assert not (made / "travel_times").exists()  # the copy that the runs shared

    again, said = _results_of(_start("asim_core", one), one)
    assert said.count("done earlier") == 5
    pd.testing.assert_frame_equal(again, results)


def test_calibrated_first_then_tested(tmp_path):
    """With both files on, the model is calibrated once, and every test is of the calibrated model."""
    folder = tmp_path / "both"
    configs = folder / "configs"
    configs.mkdir(parents=True)
    (folder / "output").mkdir()
    coefficients = "auto_ownership_coefficients.csv"
    (configs / coefficients).write_text((MTC / "configs" / coefficients).read_text())
    target = "households.auto_ownership.eq(1).mean(),0.5,FALSE,-9,9,1,log_ratio,0.03"
    (configs / "targets.csv").write_text(
        "description,coefficient,model_value,target_value,hold_fast,min,max,damping,method,tolerance\n"
        f"one car,coef_cars1_asc,{target}\n"
    )
    one_input = {**TWO_INPUTS, "inputs": {"one car": TWO_INPUTS["inputs"]["one car"]}}
    one_input["inputs"]["one car"] = {**one_input["inputs"]["one car"], "min": -9, "max": 9}
    step = "auto_ownership_simulate"
    settings = {
        "settings.yaml": FEW_STEPS,
        "sensitivity.yaml": {
            **one_input,
            "outputs": {"one": {"address": "households.auto_ownership.eq(1).mean()"}},
            "expect": [{"when": "one car", "then": "one", "goes": "up"}],
        },
        "calibration.yaml": {
            "enable": True,
            "run": {"calibrate_models": [step]},
            "model_settings": {step: {"calibration_spec": "targets.csv", "submodel_max_iterations": 9}},
        },
    }
    for name, content in settings.items():
        (configs / name).write_text(yaml.safe_dump(content, sort_keys=False))
    results, said = _results_of(_start("asim_core", folder), folder)
    calibrated = pd.read_csv(configs / coefficients, index_col=0).value["coef_cars1_asc"]
    assert results["one car"][0] == pytest.approx(calibrated, rel=1e-5)
    assert calibrated != pd.read_csv(MTC / "configs" / coefficients, comment="#", index_col=0).value["coef_cars1_asc"]
    assert results.one[0] == pytest.approx(0.5, abs=0.03)
    assert said.count("calibration: done after") == 1 and "1 of 1 responses are as expected" in said
    rules = pd.read_csv(folder / "output" / "sensitivity" / "expectations.csv")
    assert rules.result.tolist() == ["as expected"]


def test_results_are_1xs(tmp_path):
    """The same sensitivity.yaml gives the same runs, results and meta-model with both programs."""
    theirs = pytest.importorskip("activitysim.core.sensitivity.meta_model", reason="needs 1.x's sensitivity tests")
    from activitysim.core.sensitivity import design as their_design

    config, plan = _made_up_runs()
    pd.testing.assert_frame_equal(plan[-30:].reset_index(drop=True), their_design.draw(config, 30)[plan.columns])
    scores = [
        findings(m(config, plan, _results(plan)), plan, _results(plan)).scores for m in (MetaModel, theirs.MetaModel)
    ]
    pd.testing.assert_frame_equal(*scores)

    started = [(_start(p, tmp_path / p), tmp_path / p) for p in ("asim_core", "activitysim")]
    ours, theirs = (_results_of(*run)[0].drop(columns="folder") for run in started)
    pd.testing.assert_frame_equal(ours, theirs, rtol=1e-12)


def _model_args(folder: Path) -> list[str]:
    return ["-c", str(folder / "configs"), "-d", str(folder / "data")]


def test_check_says_what_the_tests_are(model, tmp_path, capsys):
    path = tmp_path / "configs" / "sensitivity.yaml"
    path.write_text(yaml.safe_dump({"enable": True, "inputs": INPUTS, "outputs": OUTPUTS}))
    cli.main(["check", *_model_args(tmp_path), "--no-input-checks"])
    # today, 4 of each input (less one that is today's), 10 for each together, and 6 to check
    assert "Sensitivity tests (sensitivity.yaml) are on: up to 63 runs" in capsys.readouterr().out
    path.write_text(yaml.safe_dump({"enable": True, "inputs": INPUTS, "outputs": OUTPUTS, "typo": 1}))
    assert cli.main(["check", *_model_args(tmp_path), "--no-input-checks"]) == 1
    assert "can't run: sensitivity.yaml: typo" in capsys.readouterr().out


def test_with_calibration_on_too(model, tmp_path, capsys):
    """The runs are of the calibrated model: they don't calibrate it again."""
    configs = tmp_path / "configs"
    (configs / "calibration.yaml").write_text("enable: True\n")
    model, config = inputs.Model(model.configs, model.data), _config()
    assert model.calibrates
    orchestrator.check(model, config)
    files = inputs.RunFiles(model, tmp_path / "run", tmp_path / "shared")
    files.write(config, {name: i.default for name, i in config.inputs.items()})
    assert yaml.safe_load((files.configs / "calibration.yaml").read_text()) == {"enable": False}


def test_a_calibration_can_start_partway_but_not_the_runs(model, tmp_path):
    configs = tmp_path / "configs"
    (configs / "calibration.yaml").write_text("enable: True\n")
    with open(configs / "settings.yaml", "a") as f:
        f.write("\nresume_after: write_tables\n")
    model, config = inputs.Model(model.configs, model.data), _config()
    orchestrator.check(model, config, calibrates=True)
    with pytest.raises(RuntimeError, match="can't start partway"):
        orchestrator.check(model, config)
    files = inputs.RunFiles(model, tmp_path / "run", tmp_path / "shared")
    files.write(config, {name: i.default for name, i in config.inputs.items()})
    assert read_settings([files.configs, configs], "settings.yaml")["resume_after"] is None


def test_tests_do_not_resume(model, tmp_path, capsys):
    folder = tmp_path / "configs"
    (folder / "sensitivity.yaml").write_text(yaml.safe_dump({"enable": True, "inputs": INPUTS, "outputs": OUTPUTS}))
    run = ["run", *_model_args(tmp_path), "-o", str(tmp_path / "output")]
    with pytest.raises(SystemExit, match="can't start partway"):
        cli.main([*run, "-r", "write_tables"])
    with open(folder / "settings.yaml", "a") as f:
        f.write("\nresume_after: write_tables\n")
    with pytest.raises(SystemExit, match="can't start partway"):
        cli.main(run)


def test_verify_refuses_a_model_with_sensitivity_tests(model, tmp_path, capsys):
    (tmp_path / "configs" / "sensitivity.yaml").write_text(
        yaml.safe_dump({"enable": True, "inputs": INPUTS, "outputs": OUTPUTS})
    )
    assert cli.main(["verify", *_model_args(tmp_path), "-o", str(tmp_path / "verify")]) == 2
    assert "sensitivity.yaml is on" in capsys.readouterr().err
