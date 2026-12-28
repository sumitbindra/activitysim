"""
What finds a mistake before the long runs of sensitivity testing, and what finds the names for them: the warnings and
the short trial (sensitivity/mistakes.py), the names in the model's files (names.py) and ``asim_core find`` (find.py).
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("sklearn", reason="needs the sensitivity extra")
pytest.importorskip("tables", reason="needs the omx extra")

from test_sensitivity import AS_1X, FEW_STEPS, MTC, TWO_INPUTS

from asim_core import cli
from asim_core.omx import write_omx
from asim_core.sensitivity import execution, find, mistakes, orchestrator
from asim_core.sensitivity.inputs import Model, set_defaults
from asim_core.sensitivity.names import Names
from asim_core.sensitivity.settings import SensitivityAddress, SensitivityConfig

SETTINGS = {
    "input_table_list": [
        {"tablename": "households", "filename": "households.csv", "rename_columns": {"HINC": "income"}},
        {"tablename": "land_use", "filename": "land_use.csv", "keep_columns": ["spare"]},
    ],
    "output_tables": {"action": "include", "tables": ["households", "tours"]},
    "models": ["write_tables"],
}
FILES = {
    "settings.yaml": yaml.safe_dump(SETTINGS),
    "settings_mp.yaml": "inherit_settings: settings.yaml\nnum_processes: 4\n",
    "network_los.yaml": "name: net\nzone_system: 1\ntaz_skims: {omx: skims.omx}\n",
    # tour modes have a cost for each purpose, and trip modes the constant
    "tour.yaml": "SPEC: tour.csv\nCOEFFICIENTS: tour_coeffs.csv\nCOEFFICIENT_TEMPLATE: template.csv\n"
                 "CONSTANTS: {cost: 18.5, toll: True, spare: 1, wait: {near: 2, far: 9}}\n",
    "trip.yaml": "COEFFICIENTS: trip_coeffs.csv\nCONSTANTS: {cost: 18.5, share: 2}\n",
    "tour.csv": "Label,Description,Expression,car\n#,fuel price of old,cost * spare,1\n"
                "u1,Fuel price,@df.miles * cost * odt_skims['TIME'],coef_time\nu2,Parking fee,df.PRKCST / share,1\n"
                "u3,,toll * wait['near'] * df.income + df.zone_id,1\n",
    "tour_coeffs.csv": "coefficient_name,value,constrain\ncost_work,18.5,F\ncost_play,20,F\ncoef_time,-0.02,F\n",
    "template.csv": "coefficient_name,work,play,eat\ncost,cost_work,cost_play,cost_play\n",
    "trip_coeffs.csv": "coefficient_name,value\n# a note on coef_time,,\ncoef_time,-0.02\ncoef_old,1\n",
    "not_read_coeffs.csv": "coefficient_name,value\ncoef_time,-0.02\n",
}


@pytest.fixture
def model(tmp_path) -> Model:
    configs, data = tmp_path / "configs", tmp_path / "data"
    configs.mkdir()
    data.mkdir()
    for name, text in FILES.items():
        (configs / name).write_text(text)
    (data / "households.csv").write_text("household_id,HINC,PNUM\n1,10000,1\n2,20000,1\n3,60000,1\n")
    (data / "land_use.csv").write_text("zone_id,PRKCST,spare,fee\n1,0,1,0\n2,3,1,0\n")
    (data / "old.csv").write_text("zone_id,PRKCST\n1,0\n")
    matrices = {n: np.ones((2, 2), np.float32) for n in ("TIME__AM", "TIME__PM", "LONG_TIME__AM", "UNUSED")}
    write_omx(data / "skims.omx", matrices, {"zone": [1, 2]})
    return Model([configs], [data])


def _config(model, runs=None, **addresses) -> SensitivityConfig:
    """An input for each address, from half to twice what it is today."""
    inputs = {}
    for name, a in addresses.items():
        a = [a] if isinstance(a, dict) else a
        inputs[name] = {"ptype": "lever", "min": 0.5, "max": 2, "address": [{"change": "multiply", **x} for x in a]}
    outputs = {"cars": {"address": "households.cars.mean()"}}
    config = SensitivityConfig(enable=True, inputs=inputs, outputs=outputs, runs=runs or {})
    set_defaults(model, config)
    return config


# --- warnings ---------------------------------------------------------------------

COST = {"file": "tour.yaml", "setting": "CONSTANTS.cost"}
BY_PURPOSE = [{"file": "tour_coeffs.csv", "row": "cost_work"}, {"file": "tour_coeffs.csv", "row": "cost_play"}]
TRIP_COST = {"file": "trip.yaml", "setting": "CONSTANTS.cost"}


def test_a_constant_that_coefficients_replace(model):
    """A coefficient with a value for each purpose is used in the place of the constant with its name."""
    replaced, copy = mistakes.warnings(model, _config(model, cost=COST), 1)
    assert "don't use the CONSTANTS.cost of tour.yaml" in replaced
    assert "tour_coeffs.csv has in its place, for each purpose: list cost_work, cost_play instead" in replaced
    assert "CONSTANTS.cost is also in trip.yaml (18.5 today)" in copy
    assert mistakes.warnings(model, _config(model, cost=[*BY_PURPOSE, TRIP_COST]), 1) == []
    (one,) = mistakes.warnings(model, _config(model, cost=BY_PURPOSE[0]), 1)
    assert "cost_work is also in tour_coeffs.csv as cost_play (20 today), trip.yaml as CONSTANTS.cost (18.5" in one


def test_a_coefficient_that_several_files_have(model):
    """Only in files that the settings name."""
    address = {"file": "tour_coeffs.csv", "row": "coef_time"}
    (said,) = mistakes.warnings(model, _config(model, time=address), 1)
    assert "coef_time is also in trip_coeffs.csv (-0.02 today)" in said and "not_read" not in said
    assert mistakes.warnings(model, _config(model, time=[address, {**address, "file": "trip_coeffs.csv"}]), 1) == []


@pytest.mark.parametrize(
    ("address", "used"),
    [
        ({"file": "trip.yaml", "setting": "CONSTANTS.share"}, True),
        ({"file": "tour.yaml", "setting": "CONSTANTS.spare"}, False),  # only a formula that is commented out has it
        ({"file": "tour.yaml", "setting": "CONSTANTS.wait.near"}, True),
        ({"file": "trip_coeffs.csv", "row": "coef_old"}, False),
        ({"file": "households.csv", "column": "HINC"}, True),  # by its name in the model
        ({"file": "households.csv", "column": "PNUM"}, True),  # by asim_core's code
        ({"file": "land_use.csv", "column": "spare"}, False),  # to keep a column isn't to use it
        ({"file": "skims.omx", "matrix": "TIME__*"}, True),
        ({"file": "skims.omx", "matrix": "TIME__AM"}, True),
        ({"file": "skims.omx", "matrix": "UNUSED"}, False),
        ({"file": "settings_mp.yaml", "setting": "num_processes"}, True),
    ],
)
def test_what_the_formulas_use(model, address, used):
    assert Names(model).used(SensitivityAddress(**address)) == used


def test_an_input_that_nothing_uses(model, tmp_path):
    config = _config(model, spare={"file": "tour.yaml", "setting": "CONSTANTS.spare"})
    (said,) = mistakes.warnings(model, config, 1)
    assert said == "spare: no formula in the model's files uses CONSTANTS.spare, so it may do nothing"
    (tmp_path / "ext").mkdir()
    (tmp_path / "ext" / "own_step.py").write_text("x = settings.CONSTANTS['spare']\n")
    assert mistakes.warnings(Model(model.configs, model.data, ext=[tmp_path / "ext"]), config, 1) == []


def test_a_settings_file_that_the_run_does_not_read(model):
    address = {"file": "settings_mp.yaml", "setting": "num_processes"}
    (said,) = mistakes.warnings(model, _config(model, processes=address), 1)
    assert said == "processes: this run doesn't read settings_mp.yaml. Its settings are in settings.yaml"
    other = Model(model.configs, model.data, "settings_mp.yaml")
    assert mistakes.warnings(other, _config(other, processes=address), 1) == []


def test_a_range_and_a_number_of_runs_that_look_wrong(model):
    config = _config(model, {"together": 8}, fee={"file": "land_use.csv", "column": "PRKCST"})
    config.inputs["fee"].max = 50
    few, large = sorted(mistakes.warnings(model, config, 1), reverse=True)
    assert large == "fee: max is 50 times today's, not a value of 50. Is that meant?"
    assert "8 runs with every input varied are few for 1 input" in few and "needs 10 or more" in few


# --- find -------------------------------------------------------------------------


def _found(model, words) -> list[tuple]:
    return [([p[2] for p in m.places], m.now, m.why) for m in Names(model).find(words)]


def test_find(model):
    assert _found(model, "PRKcst") == [(["PRKCST"], "average 1.5, from 0 to 3", "")]  # and not old.csv's
    assert _found(model, "income") == [(["HINC"], "average 30,000, from 10,000 to 60,000", "")]
    assert _found(model, "coef_time") == [(["coef_time", "coef_time"], "-0.02", "")]
    assert [m[0] for m in _found(model, "time")] == [["LONG_TIME__*"], ["TIME__*"], ["coef_time", "coef_time"]]
    # a constant, and the coefficients that some formulas use in its place, before those that only have the word
    assert _found(model, "cost")[:2] == [(["cost_work", "cost_play"], "18.5, 20", ""), (["CONSTANTS.cost"], "18.5", "")]
    # by what a formula is for. A formula that is commented out is none
    assert _found(model, "fuel price") == [
        (["cost_work", "cost_play"], "18.5, 20", "Fuel price"),
        (["CONSTANTS.cost"], "18.5", "Fuel price"),
        (["TIME__*"], "2 matrices", "Fuel price"),
    ]
    assert _found(model, "parking fee") == [
        (["PRKCST"], "average 1.5, from 0 to 3", "Parking fee"), (["CONSTANTS.share"], "2", "Parking fee")]
    assert _found(model, "nothing like it") == []


def _asim_core_find(tmp_path, *words) -> int:
    return cli.main(["find", *words, "-c", str(tmp_path / "configs"), "-d", str(tmp_path / "data")])


def test_find_and_add(model, tmp_path, capsys):
    """The commands that write a sensitivity.yaml, from nothing to one that can run."""
    path = tmp_path / "configs" / "sensitivity.yaml"
    assert _asim_core_find(tmp_path, "nothing", "like", "it") == 1
    assert _asim_core_find(tmp_path, "parking", "fee") == 0
    said = capsys.readouterr().out
    assert "  1  {file: land_use.csv, column: PRKCST}  today: average 1.5" in said and "(used for: Parking fee)" in said
    for words, wrong in (
        (["--add", "3"], "the list has 1 to 2"),
        (["--add", "1"], "give its range too, --min and --max (times today's). It has to include 1"),
        (["--add", "1", "--min", "2", "--max", "3"], "outside 2 to 3"),
        (["--add", "1", "--min", "3", "--max", "2"], "min below max"),
    ):
        with pytest.raises(SystemExit, match=wrong.replace("(", r"\(").replace(")", r"\)")):
            _asim_core_find(tmp_path, "parking", "fee", *words)
        assert not path.exists()

    assert _asim_core_find(tmp_path, "parking", "fee", "--add", "1", "--min", "0.5", "--max", "40") == 0
    assert "Look at this: parking fee: max is 40 times today's" in capsys.readouterr().out
    path.write_text(path.read_text() + "# my own note\n")
    with pytest.raises(SystemExit, match="has parking fee already: give another name"):
        _asim_core_find(tmp_path, "parking", "fee", "--add", "1", "--min", "0.5", "--max", "2")
    assert _asim_core_find(tmp_path, "toll", "--add", "1") == 0  # yes or no
    assert _asim_core_find(tmp_path, "column", "fee", "--add", "1", "--min", "0", "--max", "5") == 1
    assert _asim_core_find(tmp_path, "fee", "--add", "1", "--min", "0", "--max", "5") == 0  # 0 everywhere today
    assert _asim_core_find(tmp_path, "time", "--add", "1", "2", "--min", "1", "--max", "2", "--name", "all times") == 0
    assert _asim_core_find(tmp_path, "share", "--add", "1", "--min", "1", "--max", "3") == 0
    assert _asim_core_find(tmp_path, "cost", "--add", "1", "2", "--min", "1", "--max", "3") == 0
    assert _asim_core_find(tmp_path, "tours", "mode", "--add", "1") == 0

    text = yaml.safe_load(path.read_text())
    land_use = {"file": "land_use.csv"}
    assert text["enable"] is False and text["inputs"] == {
        "parking fee": {"ptype": "lever", "min": 0.5, "max": 40, "address": {**land_use, "column": "PRKCST"}},
        "toll": {"ptype": "lever", "dtype": "bool", "address": {"file": "tour.yaml", "setting": "CONSTANTS.toll"}},
        "fee": {"ptype": "lever", "min": 0, "max": 5, "address": {**land_use, "column": "fee", "change": "add"}},
        "all times": {"ptype": "lever", "min": 1, "max": 2,
                      "address": {"file": "skims.omx", "matrix": ["LONG_TIME__*", "TIME__*"]}},
        "share": {"ptype": "lever", "min": 1, "max": 3, "address": {"file": "trip.yaml", "setting": "CONSTANTS.share"}},
        # one value can't stand for different ones, so it multiplies them
        "cost": {"ptype": "lever", "min": 1, "max": 3,
                 "address": [{**a, "change": "multiply"} for a in (*BY_PURPOSE, TRIP_COST)]},
    }
    assert text["outputs"] == {"tours by mode": {"address": find.OUTPUTS["tours by mode"]}}
    written = path.read_text()
    assert "# my own note" in written and "min: 1  # today it is 2" in written and "0.5  # times today's" in written
    orchestrator.check(model, SensitivityConfig.model_validate({**text, "enable": True}))


def test_matrices_in_a_file_for_each_time_of_day(tmp_path, capsys):
    """One input for all of them, with every number from the list written as 1-2."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "configs" / "settings.yaml").write_text(FILES["settings.yaml"])
    (tmp_path / "configs" / "network_los.yaml").write_text("zone_system: 1\ntaz_skims: skims*.omx\n")
    for time in ("AM", "PM"):
        matrices = {f"{name}__{time}": np.ones((2, 2), np.float32) for name in ("BUS_FARE", "RAIL_FARE")}
        write_omx(tmp_path / "data" / f"skims_{time}.omx", matrices, {"zone": [1, 2]})
    assert _asim_core_find(tmp_path, "fare", "--add", "1-2", "--min", "0", "--max", "2") == 0
    both = {"matrix": ["BUS_FARE__*", "RAIL_FARE__*"]}
    written = yaml.safe_load((tmp_path / "configs" / "sensitivity.yaml").read_text())["inputs"]["fare"]
    assert written["address"] == [{"file": "skims_AM.omx", **both}, {"file": "skims_PM.omx", **both}]
    for wrong in ("2-1", "x"):
        with pytest.raises(SystemExit):
            _asim_core_find(tmp_path, "fare", "--add", wrong)
        assert f"'{wrong}' isn't a number from the list" in capsys.readouterr().err


def test_adding_never_harms_the_file(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "inputs:\n    a:\n        min: 1   # one\n    # b: later\n\n# outputs come next\noutputs: {}  # none\n"
    )
    find.insert(path, "inputs", {"c: d": {"min": 2, "address": [{"file": "f"}, {"file": "g"}]}})
    find.insert(path, "outputs", {"o": {"address": "x"}})
    assert path.read_text() == (
        "inputs:\n    a:\n        min: 1   # one\n    'c: d':\n        min: 2\n        address:\n"
        "            - {file: f}\n            - {file: g}\n    # b: later\n\n# outputs come next\n"
        "outputs:  # none\n  o:\n    address: x\n"
    )
    path.write_text("inputs: {a: {min: 1}}")
    with pytest.raises(RuntimeError, match="has inputs on one line. Add this to it"):
        find.insert(path, "inputs", {"c": {"min": 2}})
    assert path.read_text() == "inputs: {a: {min: 1}}"


# --- the short trial --------------------------------------------------------------

SCRIPT = """
import pathlib, sys, yaml
folder = {o: pathlib.Path(v) for o, v in reversed(list(zip(sys.argv[1::2], sys.argv[2::2])))}
settings = {}
for name in ("settings.yaml", "tour.yaml", "trip.yaml"):
    path = folder["-c"] / name
    settings[name] = yaml.safe_load(path.read_text()) if path.exists() else {}
trip = settings["trip.yaml"].get("CONSTANTS", {"cost": 18.5, "share": 2})
if trip["share"] > 3:
    raise ValueError("too many")
homes = settings["settings.yaml"]["households_sample_size"]
(folder["-o"] / "final_households.csv").write_text("household_id,cars\\n" + "1,1\\n" * homes)
(folder["-o"] / "final_tours.csv").write_text(f"tour_id,cost\\n1,{trip['cost']}\\n")
"""


def test_trial(model, tmp_path, monkeypatch):
    (tmp_path / "model.py").write_text(SCRIPT)
    monkeypatch.setattr(execution, "same_command", lambda *_: [sys.executable, str(tmp_path / "model.py")])
    share = {"file": "trip.yaml", "setting": "CONSTANTS.share"}
    config = _config(model, cost=TRIP_COST, spare={"file": "tour.yaml", "setting": "CONSTANTS.spare"}, share=share)
    config.outputs["homes"] = config.outputs["cars"].model_copy(update={"address": "float(len(households))"})
    config.outputs["none"] = config.outputs["cars"].model_copy(update={"address": "households.cars[:0].mean()"})
    config.settings["households_sample_size"] = 90
    folder = tmp_path / "trial"
    for _ in range(2):  # and again, when the runs are done already
        failed, said = mistakes.trial(model, config, argparse.Namespace(), folder, str(tmp_path), 7)
        assert [f.split(" (")[0] for f in failed] == ["share = 2.0: it stopped with an error: ValueError: too many"]
        assert [s.split(".")[0] for s in said] == [
            "none has no number with the model as it is today",
            "cost: it changed tours or trips, but no output",
            "spare: its lowest and highest gave the same tours and trips as today",
            "share: its lowest and highest gave the same tours and trips as today",
        ]
    assert '"homes": 7.0' in next(folder.glob("runs/*/outputs.json")).read_text()  # the trial's sample
    assert config.settings["households_sample_size"] == 90 and config.runs.one_at_a_time == 4


def test_a_trial_that_ends_before_the_tours():
    plan = pd.DataFrame({"input": ["", "a", "b"]})
    results = pd.DataFrame({"folder": "", "problem": "", "cars": [1.0, 1.0, 1.1]})
    (said,) = mistakes._looks_wrong(plan, results, ["", "", ""])
    assert said == "a: its lowest and highest changed no output, in runs that end before any tours"


def test_the_runs_of_a_trial_are_ordinary_ones(monkeypatch):
    """The command that started it says check, and what is only for a check isn't for the runs."""
    line = "check --trial 500 -c a -m 2 --out report.txt -d x -e ext --no-input-checks --sensitivity"
    monkeypatch.setattr(sys, "argv", ["asim_core", *line.split()])
    monkeypatch.setattr(sys, "orig_argv", ["python", *sys.argv])
    args = argparse.Namespace(command="check", config=["a"], data=["x"], output=None)
    settings = {"households_sample_size": 500}
    assert execution.same_command(args, settings) == [sys.executable, "asim_core", "run", "-m", "2", "-e", "ext"]


def test_check_with_and_without_the_tests(model, tmp_path, capsys):
    """check --sensitivity looks at the tests with enable: False too, as run --sensitivity does."""
    line = ["check", "-c", str(tmp_path / "configs"), "-d", str(tmp_path / "data"), "--no-input-checks"]
    assert cli.main([*line, "--trial"]) == 1
    assert "--trial: there is no sensitivity.yaml" in capsys.readouterr().out
    text = {"enable": False, "inputs": {"cost": {"ptype": "lever", "min": 1, "max": 20, "address": COST}},
            "outputs": {"cars": {"address": "households.cars.mean()"}}}
    (tmp_path / "configs" / "sensitivity.yaml").write_text(yaml.safe_dump(text))
    cli.main(line)
    assert "Sensitivity tests" not in capsys.readouterr().out
    cli.main([*line, "--sensitivity"])
    assert "formulas don't use the CONSTANTS.cost" in capsys.readouterr().out


def _check(folder: Path, *more: str) -> subprocess.CompletedProcess:
    configs = ["-c", folder / "configs", "-c", MTC / "configs", "-c", AS_1X]
    folders = map(str, [*configs, "-d", MTC / "data", "-o", folder / "output"])
    line = [sys.executable, "-m", "asim_core", "check", "--trial", "50", *folders, "--no-input-checks", *more]
    return subprocess.run(line, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)


def test_check_with_a_trial(tmp_path):
    """On a few steps of the MTC example: a value that stops the model, an input that does nothing and one that does."""
    configs = tmp_path / "configs"
    configs.mkdir()
    inputs = {
        **TWO_INPUTS["inputs"],
        "zones": {"ptype": "lever", "min": 0, "max": 1, "address": {"file": "land_use.csv", "column": "COUNTY"}},
        "parking": {"ptype": "lever", "min": 0, "max": 2, "address": {"file": "land_use.csv", "column": "PRKCST"}},
    }
    (configs / "settings.yaml").write_text(yaml.safe_dump(FEW_STEPS, sort_keys=False))
    (configs / "sensitivity.yaml").write_text(yaml.safe_dump({**TWO_INPUTS, "enable": False, "inputs": inputs}))
    run = _check(tmp_path, "-m", "2")
    assert "sensitivity run 7 of 7" in run.stdout and "with 50 households" in run.stdout, run.stdout[-3000:]
    said = run.stdout.split("Trial: ")[1].split("\n\n")[0]
    assert "parking: its lowest and highest changed no output" in said, said
    assert "driving time" not in said and "one car" not in said
    assert run.returncode == int("doesn't run with zones" in said)
