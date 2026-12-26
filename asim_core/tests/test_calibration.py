"""
Calibration (calibration/) and running a model a stretch at a time (model_run.py).

Most tests use a small model made here: one step, whose households own a car or not by one coefficient. The
last ones need ActivitySim 1.x with its calibration (a version after 1.6): its own functions, and a whole
calibration of the MTC example, compared file by file.
"""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from asim_core import day_state_settings
from asim_core.calibration.expressions import Context, From1x, SkimDict, number
from asim_core.calibration.loop import (
    Restart,
    _earlier_users,
    calibration_problems,
    plan_restart,
    run_calibration,
    starts_partway,
)
from asim_core.calibration.reports import read_outcome
from asim_core.calibration.settings import read_calibration_settings
from asim_core.calibration.targets import Coefficients, change, evaluate, read_targets, utility_coefficients
from asim_core.checkpoints import Checkpoints
from asim_core.component import Component
from asim_core.model import build_steps
from asim_core.model_run import ModelRun
from asim_core.spec.legacy import read_settings
from asim_core.store import Store, Table

REPO = Path(__file__).resolve().parents[2]
AS_1X = Path(__file__).parent / "as_1x"  # a day_state.yaml that turns nothing on
MTC = REPO / "activitysim" / "examples" / "prototype_mtc"

HEADER = "description,coefficient,model_value,target_value,hold_fast,min,max,damping,method,tolerance\n"
SHARE = "share with a car,coef_car,households.car.mean(),0.8,False,-5,5,1,odds_ratio,0.011\n"
MODELS = ["make_households", "before", "own_car", "between", "drive", "after"]


@pytest.fixture
def configs(tmp_path):
    """The small model's files: own_car, calibrated so that 80 of 100 households have a car."""
    folder = tmp_path / "configs"
    folder.mkdir()
    for name, text in {
        "settings.yaml": yaml.safe_dump({"models": MODELS}),
        "calibration.yaml": yaml.safe_dump({
            "enable": True,
            "run": {"calibrate_models": ["own_car"], "final_run": False},  # 1.x's order
            "model_settings": {"own_car": {"calibration_spec": "targets.csv", "submodel_max_iterations": 5}}}),
        "own_car.yaml": "SPEC: own_car.csv\nCOEFFICIENTS: own_car_coefficients.csv\n",
        "own_car.csv": "Label,Description,Expression,car\nutil_car,A car,1,coef_car\n",
        "own_car_coefficients.csv": "coefficient_name,value,constrain\ncoef_car,0.0,F\ncoef_other,1.25,T\n",
        "targets.csv": HEADER + SHARE,
    }.items():
        (folder / name).write_text(text)
    return folder


def _settings(configs, **run):
    """calibration.yaml with other ``run`` settings."""
    path = configs / "calibration.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["run"].update(run)
    path.write_text(yaml.safe_dump(raw))
    return read_calibration_settings([configs])


class Small:
    """The small model; ``ran``: the steps in the order they ran, own_car with the coefficient it had."""

    def __init__(self, configs, tmp_path):
        self.configs = configs
        self.ran = []
        self.stops = False  # whether own_car fails once the first round is done
        self.breaks = None  # a step that fails
        self.upstream = 0.0  # how much the step before it all depends on own_car's coefficient
        self.reads = set()  # other steps that are made from own_car's coefficients file
        self.model = ModelRun(MODELS, self.build, self.build(MODELS), tmp_path / "run", tmp_path / "output")

    def build(self, steps):
        coef = 0.0
        if {"own_car", *self.reads, *(["make_households"] if self.upstream else [])} & set(steps):
            coef = self.coefficient()

        def make(ctx):
            self.ran.append("make_households")
            n = np.arange(100)
            u = (n + 0.5) / 100 + self.upstream * coef
            return {"households": Table("households", n + 1, "household_id", {"u": u})}

        def own_car(ctx):
            if self.stops and "drive" in self.ran:
                raise RuntimeError("stopped here")
            self.ran.append(("own_car", round(coef, 3)))
            return {"households": {"car": ctx.column("households", "u") < 1 / (1 + math.exp(-coef))}}

        def adds(step, column, of):
            def run(ctx):
                if step == self.breaks:
                    raise RuntimeError("stopped here")
                self.ran.append(step)
                return {"households": {column: ctx.column("households", of) * 2}}
            return Component(step, needs={"households": [of]}, provides={"households": [column]}, run=run)

        made = {
            "make_households": Component("make_households", provides={"households": ["u"]}, run=make),
            "before": adds("before", "b", "u"),
            "own_car": Component("own_car", needs={"households": ["u"]}, provides={"households": ["car"]}, run=own_car),
            "between": adds("between", "c", "car"),
            "drive": adds("drive", "d", "car"),
            "after": adds("after", "e", "car"),
        }
        return {s: made[s] for s in steps}

    def calibrate(self):
        return run_calibration(read_calibration_settings([self.configs]), self.model, [self.configs])

    def coefficient(self):
        return Coefficients([self.configs], {"COEFFICIENTS": "own_car_coefficients.csv"})["coef_car"]

    def progress(self):
        return json.loads((self.model.output_dir / "calibration" / "calibration_progress.json").read_text())

    def records(self):
        return pd.read_csv(self.model.output_dir / "calibration" / "calibration_iteration_records.csv")


# --- settings ---------------------------------------------------------------------------------------------


def test_calibration_is_off_without_its_file_or_with_enable_false(configs):
    assert read_calibration_settings([configs]).run.calibrate_models == ["own_car"]
    (configs / "calibration.yaml").write_text("enable: False\nanything: [else, isn't, read]\n")
    assert read_calibration_settings([configs]) is None
    (configs / "calibration.yaml").unlink()
    assert read_calibration_settings([configs]) is None


@pytest.mark.parametrize("change_it, says", [
    (lambda c: c["run"].update(global_iteration=2), "run.global_iteration"),
    (lambda c: c["run"].update(global_iterations=0), "run.global_iterations"),
    (lambda c: c["run"].update(calibrate_models=[]), "at least one step"),
    (lambda c: c["run"].update(calibrate_models=["own_car", "own_car"]), "more than once"),
    (lambda c: c.update(model_settings={}), "own_car"),
    (lambda c: c["model_settings"]["own_car"].pop("calibration_spec"), "calibration_spec"),
])
def test_a_mistake_in_calibration_yaml_is_named(configs, change_it, says):
    raw = yaml.safe_load((configs / "calibration.yaml").read_text())
    change_it(raw)
    (configs / "calibration.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=says):
        read_calibration_settings([configs])


def test_everything_that_would_stop_a_calibration_is_found_before_it(configs, tmp_path):
    config = _settings(configs)
    assert calibration_problems(config, [configs], MODELS) == []
    (configs / "targets.csv").write_text(HEADER + SHARE + SHARE.replace("coef_car", "coef_other"))
    out = tmp_path / "output" / "calibration"
    out.mkdir(parents=True)
    (out / "calibration_progress.json").write_text(json.dumps({"in_progress_iteration": 2}))
    stopped, unused = calibration_problems(config, [configs], MODELS, tmp_path / "output")
    assert "stopped in round 2" in stopped
    assert unused.startswith("own_car: ") and "['coef_other']" in unused
    assert "isn't in settings.yaml's models" in calibration_problems(config, [configs], ["drive"])[0]


# --- targets and coefficients -----------------------------------------------------------------------------


def test_how_far_a_coefficient_moves():
    assert change("log_ratio", 0.2, 0.4, 0.5, 2.0) == (pytest.approx(0.5 * math.log(2)), True)
    assert change("odds_ratio", 0.2, 0.5, 1.0, 2.0) == (pytest.approx(math.log(4)), True)
    # where the method can't say: by default_increment, towards the target
    assert change("log_ratio", 0.0, 0.4, 0.5, 2.0) == (2.0, False)
    assert change("log_ratio", 0.4, 0.0, 0.5, 2.0) == (-2.0, False)
    assert change("odds_ratio", 1.0, 0.4, 0.5, 2.0) == (-2.0, False)
    assert change("log_ratio", 0.0, 0.0, 0.5, 2.0) == (0.0, False)


def test_bounds_and_hold_fast(configs):
    rows = ["in bounds,coef_car,0.1,0.9,False,-1,0.5,1,log_ratio,0.01",
            "held,coef_other,0.1,0.9,True,,,1,log_ratio,0.01",
            "met,coef_other,0.5,0.505,False,,,1,log_ratio,0.01"]
    (configs / "targets.csv").write_text(HEADER + "\n".join(rows) + "\n")
    coefficients = Coefficients([configs], {"COEFFICIENTS": "own_car_coefficients.csv"})
    records, summary, met = evaluate("own_car", read_targets([configs], "targets.csv"), coefficients, {}, {}, True)
    assert [r["next_coefficient"] for r in records] == [0.5, 1.25, 1.25]
    assert [r["at_max"] for r in records] == [True, False, False]
    assert [r["converged"] for r in records] == [False, False, True] and not met
    assert (summary["num_converged_iter"], summary["max_change_coefficient"]) == (1, "coef_car")
    # the run with the last coefficients moves nothing
    records, _, _ = evaluate("own_car", read_targets([configs], "targets.csv"), coefficients, {}, {}, False)
    assert [r["coef_delta"] for r in records] == [0, 0, 0]


OPTIONS = ["bus", "bike", "walk", "drive"]  # drive has no constant


@pytest.mark.parametrize("check", [False, True])
def test_the_option_without_a_constant_is_met_if_it_is_checked(configs, check):
    """Three options start above their targets, and drive below its: each of the three can be within its tolerance
    while drive is off by what they leave together."""
    aims = dict(zip(OPTIONS, [0.2, 0.1, 0.1, 0.6], strict=True))
    rows = [f"{o},coef_{o},share['{o}'],{aims[o]},False,,,0.6,log_ratio,0.01" for o in OPTIONS[:3]]
    if check:
        rows.append("drive,,share['drive'],0.6,,,,,,0.01")
    (configs / "targets.csv").write_text(HEADER + "\n".join(rows) + "\n")
    (configs / "own_car_coefficients.csv").write_text(
        "coefficient_name,value\n" + "".join(f"coef_{o},0.0\n" for o in OPTIONS[:3]))
    targets = read_targets([configs], "targets.csv")
    coefficients = Coefficients([configs], {"COEFFICIENTS": "own_car_coefficients.csv"})
    for _ in range(30):
        u = np.exp([*(coefficients[f"coef_{o}"] for o in OPTIONS[:3]), 0.0])
        share = dict(zip(OPTIONS, u / u.sum(), strict=True))
        records, summary, met = evaluate("own_car", targets, coefficients, {"share": share}, {}, True)
        if met:
            break
    assert met and max(abs(share[o] - aims[o]) for o in OPTIONS[:3]) <= 0.01
    assert (abs(share["drive"] - 0.6) <= 0.01) == check  # (without the row: "every target met", and it isn't)
    if check:
        assert (records[3]["coefficient"], records[3]["model_value"]) == ("check: drive", share["drive"])
        assert math.isnan(records[3]["next_coefficient"]) and records[3]["coef_delta"] == 0
        assert summary["num_converged_iter"] == 4 and "check: drive" not in coefficients


def test_with_a_checked_row_what_is_met_moves_too(configs):
    rows = ["met,coef_car,0.5,0.505,False,,,1,log_ratio,0.01", "met at 0,coef_other,0,0.005,False,,,1,log_ratio,0.01",
            "met and held,coef_third,0.5,0.505,True,,,1,log_ratio,0.01"]
    (configs / "own_car_coefficients.csv").write_text(
        "coefficient_name,value\ncoef_car,0\ncoef_other,1\ncoef_third,2\n")

    def moves(*checks):
        (configs / "targets.csv").write_text(HEADER + "\n".join([*rows, *checks]) + "\n")
        records, _, met = evaluate("own_car", read_targets([configs], "targets.csv"),
                                   Coefficients([configs], {"COEFFICIENTS": "own_car_coefficients.csv"}), {}, {}, True)
        return [r["coef_delta"] for r in records][:3], met

    assert moves() == ([0, 0, 0], True)
    # default_increment would take the one at 0 away from its target
    assert moves("the rest,,0.4,0.5,,,,,,0.01") == ([pytest.approx(math.log(1.01)), 0, 0], False)
    assert moves("the rest,,0.5,0.5,,,,,,0.01") == ([0, 0, 0], True)


@pytest.mark.parametrize("row, says", [
    (",,0.4,0.5,,,,,,0.01\n", "description of its own"),
    ("the rest,,0.4,0.5,,,,,,0.01\nthe rest,,0.4,0.6,,,,,,0.01\n", "description of its own"),
    ("the rest,,0.4,0.5,,,,,,\n", "tolerance"),
    (SHARE.replace("odds_ratio", "ratio"), "log_ratio or odds_ratio"),
    (SHARE.replace(",1,odds", ",-1,odds"), "damping"),
    (SHARE.replace("0.011", ""), "tolerance"),
])
def test_a_mistake_in_the_targets_is_named(configs, row, says):
    (configs / "targets.csv").write_text(HEADER + row)
    with pytest.raises(ValueError, match=says):
        read_targets([configs], "targets.csv")


def test_settings_with_files_by_segment_say_what_to_do(configs):
    with pytest.raises(ValueError, match="for each segment.*model_settings_file"):
        Coefficients([configs], {"SPEC_SEGMENTS": {"work": {"COEFFICIENTS": "own_car_coefficients.csv"}}})


def test_the_coefficients_file_keeps_its_other_columns_and_rows(configs):
    coefficients = Coefficients([configs], {"COEFFICIENTS": "own_car_coefficients.csv"})
    coefficients["coef_car"] = 0.1 + 0.2
    coefficients.write()
    again = pd.read_csv(configs / "own_car_coefficients.csv", float_precision="round_trip")
    assert list(again.columns) == ["coefficient_name", "value", "constrain"]
    assert list(again["value"]) == [0.1 + 0.2, 1.25] and list(again["constrain"]) == ["F", "T"]
    assert [p.name for p in configs.iterdir() if p.name.endswith(".tmp")] == []


def test_a_template_leads_to_the_coefficients_its_utilities_use(configs):
    (configs / "own_car_template.csv").write_text("coefficient_name,work,school\n"
                                                  "coef_car,coef_car_work,coef_car_school\n"
                                                  "coef_none,coef_none_work,coef_none_school\n")
    settings = yaml.safe_load((configs / "own_car.yaml").read_text())
    assert "coef_car" in utility_coefficients([configs], settings)
    settings["COEFFICIENT_TEMPLATE"] = "own_car_template.csv"
    assert utility_coefficients([configs], settings) == {"coef_car_work", "coef_car_school"}


# --- what the formulas see ----------------------------------------------------------------------------------


def test_a_formula_sees_the_runs_tables_and_cannot_change_them():
    store = Store([Table("households", np.array([1, 2]), "household_id", {"cars": np.array([0, 2])})])
    context = Context({"np": np}, store)
    assert "persons" not in context and "households" in context
    assert number("np.sum(households.cars)", context, "t", "model_value") == 2.0
    assert number("context['households'].cars.max()", context, "t", "model_value") == 2.0
    context["households"]["cars"] = 7
    context["households"].loc[1, "cars"] = 9
    assert list(store["households"]["cars"]) == [0, 2]


@pytest.mark.parametrize("value, says", [("persons.age.mean()", "NameError"), ("0/0", "ZeroDivisionError"),
                                         ("float('inf')", "inf"), (float("nan"), "nan")])
def test_a_formula_that_gives_no_number_says_which(value, says):
    with pytest.raises(RuntimeError, match=f"a target.*{says}"):
        number(value, Context({}, Store()), "a target", "model_value")


def test_skims_by_zone_id():
    class Skims(dict):
        shape = (2, 2)

        def positions(self, ids):
            return np.searchsorted([10, 20], ids)

    skims = Skims(DIST=np.array([[1.0, 2.0], [3.0, 4.0]], "f4"), TIME__AM=np.array([[5.0, 6.0], [7.0, 8.0]], "f4"),
                  TIME__PM=np.array([[50.0, 60.0], [70.0, 80.0]], "f4"))
    d = SkimDict(skims, None)
    assert list(d.lookup([10, 20], pd.Series([20, 10]), "DIST")) == [2.0, 3.0]
    np.testing.assert_array_equal(d.lookup([10, -1], [20, 10], "DIST"), [2.0, np.nan])
    assert list(d.lookup([20], [20], ("TIME", "PM"))) == [80.0]
    assert list(d.lookup_3d([10, 10], [20, 20], ["PM", "AM"], "TIME")) == [60.0, 6.0]
    with pytest.raises(KeyError, match="DISTANCE"):
        d.lookup([10], [20], "DISTANCE")


def test_1xs_objects_are_only_made_when_used():
    made = []

    class State:
        settings = "its settings"

    state = From1x(lambda: made.append(1) or State())
    assert not made
    assert state.settings == "its settings" and made


# --- the rounds ---------------------------------------------------------------------------------------------


def test_a_step_runs_until_its_target_is_met_and_the_rest_once(configs, tmp_path):
    small = Small(configs, tmp_path)
    end = small.calibrate()
    # 50 of 100 at first; the odds ratio says log(4), which gives 80
    assert small.ran == ["make_households", "before", ("own_car", 0.0), ("own_car", 1.386), "between", "drive", "after"]
    assert small.coefficient() == pytest.approx(math.log(4))
    assert end.store["households"]["car"].mean() == 0.8
    assert small.progress()["complete"] and small.progress()["converged"]
    final = pd.read_csv(small.model.output_dir / "calibration" / "final_calibrated_coefficients.csv")
    assert list(final["coefficient_name"]) == ["coef_car", "coef_other"]


def test_the_last_coefficients_are_run_and_reported(configs, tmp_path):
    raw = yaml.safe_load((configs / "calibration.yaml").read_text())
    raw["model_settings"]["own_car"]["submodel_max_iterations"] = 1
    (configs / "calibration.yaml").write_text(yaml.safe_dump(raw))
    (configs / "targets.csv").write_text(HEADER + SHARE.replace(",1,odds", ",0.5,odds"))
    small = Small(configs, tmp_path)
    end = small.calibrate()
    assert [r for r in small.ran if r[0] == "own_car"] == [("own_car", 0.0), ("own_car", 0.693)]
    records = small.records()
    assert list(records["component_iter"]) == [1, 2] and list(records["coef_delta"] > 0) == [True, False]
    assert end.store["households"]["car"].mean() == records["model_value"].iloc[-1]
    assert not small.progress()["converged"]


def _two_steps(configs, **run):
    """drive calibrated too (own_car's settings and file, with a target it never meets)."""
    raw = yaml.safe_load((configs / "calibration.yaml").read_text())
    raw["run"] = {"calibrate_models": ["drive", "own_car"], "global_iterations": 2, "final_run": False, **run}
    raw["model_settings"]["drive"] = {"calibration_spec": "drive.csv", "model_settings_file": "own_car.yaml"}
    (configs / "calibration.yaml").write_text(yaml.safe_dump(raw))
    (configs / "drive.csv").write_text(HEADER + "never,coef_car,0,1,True,,,1,log_ratio,0.1\n")


@pytest.mark.parametrize("complete_steps", [False, True])
def test_every_round_starts_from_the_tables_before_the_first_calibrated_step(configs, tmp_path, complete_steps):
    _two_steps(configs, complete_steps=complete_steps)
    small = Small(configs, tmp_path)
    small.calibrate()
    after = ["after"] if complete_steps else []
    # in the models list's order, with the step between them; drive once: nothing of it can move
    assert small.ran == ["make_households", "before", ("own_car", 0.0), ("own_car", 1.386), "between", "drive", *after,
                         ("own_car", 1.386), "between", "drive", "after"]


def test_targets_are_compared_after_the_car_step_that_follows(configs, tmp_path, monkeypatch):
    """day_state.yaml's car step chooses again for some of the tours, so it runs with the calibrated step."""
    monkeypatch.setitem(day_state_settings.CAR_STEPS, "between", "own_car")
    path = configs / "targets.csv"
    path.write_text(path.read_text().replace("households.car.mean()", "(households.c / 2).mean()"))  # between's
    small = Small(configs, tmp_path)
    end = small.calibrate()
    assert small.ran == ["make_households", "before", ("own_car", 0.0), "between", ("own_car", 1.386), "between",
                         "drive", "after"]
    assert end.store["households"]["car"].mean() == 0.8 and small.progress()["converged"]
    # and with the next calibrated step before it, it runs after that one
    monkeypatch.setitem(day_state_settings.CAR_STEPS, "after", "own_car")
    _two_steps(configs, global_iterations=1)
    small = Small(configs, tmp_path / "two")
    small.calibrate()
    assert small.ran == ["make_households", "before", ("own_car", 1.386), "between", "drive", "after"]


def test_a_calibration_that_stopped_goes_on_with_the_round_it_was_in(configs, tmp_path):
    _two_steps(configs)
    small = Small(configs, tmp_path)
    small.stops = True
    with pytest.raises(RuntimeError, match="stopped here"):
        small.calibrate()
    assert small.progress()["in_progress_iteration"] == 2 and not small.progress().get("complete")
    again = Small(configs, tmp_path)
    again.calibrate()
    assert again.ran == ["make_households", "before", ("own_car", 1.386), "between", "drive", "after"]
    records = small.records()
    assert list(records["global_iter"].drop_duplicates()) == [1, 2]
    assert list(records.loc[records["global_iter"] == 2, "attempt"].unique()) == [2]
    # done: the same settings run nothing more; more rounds go on from there
    done = Small(configs, tmp_path)
    assert done.calibrate() is None and done.ran == []
    _settings(configs, global_iterations=3)
    more = Small(configs, tmp_path)
    more.calibrate()
    assert more.ran == ["make_households", "before", ("own_car", 1.386), "between", "drive", "after"]
    assert more.progress()["last_completed_global_iteration"] == 3


ONCE = ["make_households", "before", ("own_car", 1.386), "between", "drive", "after"]


def test_the_final_run_is_the_whole_model_with_the_last_coefficients(configs, tmp_path):
    """make_households uses the coefficient too, so what it gave the rounds isn't what the last coefficient gives."""
    _settings(configs, final_run=True)
    small = Small(configs, tmp_path)
    small.upstream, small.model.checkpoints = 0.02, Checkpoints(tmp_path / "kept")
    end = small.calibrate()
    assert small.ran == ["make_households", "before", ("own_car", 0.0), ("own_car", 1.386), *ONCE]
    fresh = Small(configs, tmp_path / "fresh")
    fresh.upstream = small.upstream
    pd.testing.assert_frame_equal(end.store["households"].to_pandas(),
                                  fresh.model.run(MODELS).store["households"].to_pandas())
    assert [r.step for r in end.history] == MODELS == small.model.checkpoints.names()
    # the target was met, and in the final run it isn't: it is reported as one more round, where nothing moved
    records = small.records()
    assert list(records["global_iter"]) == [1, 1, 2] and list(records["model_value"]) == [0.5, 0.8, 0.77]
    assert list(records["converged"]) == [False, True, False] and records["coef_delta"].iloc[-1] == 0
    (outcome,) = read_outcome(small.model.output_dir).itertuples()
    assert outcome.slipped and (outcome.model_before, outcome.model_value) == (0.5, 0.77)
    assert small.progress()["complete"] and not small.progress()["converged"]

    # the same command again keeps it all; another round starts from the new coefficient, and meets the target
    again = Small(configs, tmp_path)
    again.model.checkpoints = Checkpoints(tmp_path / "kept")
    assert again.calibrate() is None and again.ran == [] and again.model.checkpoints.names() == MODELS
    _settings(configs, global_iterations=2)
    again.upstream = small.upstream
    assert again.calibrate().store["households"]["car"].mean() == 0.8 and again.progress()["converged"]
    assert not read_outcome(small.model.output_dir)["slipped"].any()


def test_rounds_begin_with_the_first_step_that_uses_the_coefficients(configs, tmp_path):
    """The target is met in the first round, with the tables that make_households gave before the coefficient moved."""
    _settings(configs, final_run=True, global_iterations=4)
    small = Small(configs, tmp_path)
    small.upstream = 0.02
    end = small.calibrate()
    records = small.records()
    first = records.groupby("global_iter").first()["model_value"]
    # the second round finds the target missed, and moves on; the third moves nothing, and so does the final run
    assert list(first) == [0.5, 0.77, 0.8, 0.8] and small.progress()["last_completed_global_iteration"] == 3
    assert small.ran[:7] == ["make_households", "before", ("own_car", 0.0), ("own_car", 1.386),
                             "make_households", "before", ("own_car", 1.386)]
    assert end.store["households"]["car"].mean() == 0.8 and small.progress()["converged"]


def test_only_the_steps_from_the_first_user_on_are_run_again(configs, tmp_path, caplog):
    _settings(configs, final_run=True, global_iterations=4)
    small = Small(configs, tmp_path)
    small.reads = {"before"}
    with caplog.at_level("INFO", "asim_core"):
        small.calibrate()
    # the second round moves nothing, so what "before" gave it is what the coefficient gives: it is the last
    assert small.ran == ["make_households", "before", ("own_car", 0.0), ("own_car", 1.386),
                         "before", ("own_car", 1.386), *ONCE]
    assert "use the coefficients that moved too (before): the next round" in caplog.text
    # where only later steps use the coefficients, the round that meets the target is the last
    (configs / "own_car_coefficients.csv").write_text("coefficient_name,value\ncoef_car,0.0\ncoef_other,1.25\n")
    other = Small(configs, tmp_path / "other")
    other.reads = {"after"}
    other.calibrate()
    assert other.ran == ["make_households", "before", ("own_car", 0.0), ("own_car", 1.386), *ONCE]


def test_the_steps_up_to_a_checkpoint_use_the_new_coefficients_in_the_final_run(configs, tmp_path, caplog):
    settings = _settings(configs, final_run=True, global_iterations=3)
    small = Small(configs, tmp_path)
    small.reads = {"before"}
    small.model.checkpoints = Checkpoints(tmp_path / "kept")
    small.model.run(MODELS[:2])
    small.ran.clear()
    _, after, start = small.model.resume("before")
    run_calibration(settings, small.model, [configs], steps=after, start=start)
    assert small.ran == [("own_car", 0.0), ("own_car", 1.386), *ONCE]
    assert "steps before the checkpoint use the coefficients too (before)" in caplog.text


def test_the_steps_that_use_the_tour_modes_coefficients(tmp_path):
    """In the MTC example: found from the files that each step is made from."""
    configs = [MTC / "configs"]
    models = read_settings(configs, "settings.yaml")["models"]
    models = models[:models.index("tour_mode_choice_simulate") + 1]

    def build(steps):
        return {c.name: c for c in build_steps(configs, [MTC / "data"], 100, only=set(steps), models=steps)}

    model = ModelRun(models, build, {}, tmp_path, tmp_path)
    model.files_changed()
    users = _earlier_users(model, {
        "tour_mode_choice_simulate": Coefficients(configs, read_settings(configs, "tour_mode_choice.yaml")),
        "auto_ownership_simulate": Coefficients(configs, read_settings(configs, "auto_ownership.yaml"))})
    assert users == {"auto_ownership_simulate": [], "tour_mode_choice_simulate": [
        "school_location", "workplace_location", "mandatory_tour_scheduling", "joint_tour_destination",
        "non_mandatory_tour_destination"]}


def test_a_final_run_that_stopped_is_all_that_is_run_again(configs, tmp_path):
    _settings(configs, final_run=True, global_iterations=3)
    small = Small(configs, tmp_path)
    small.breaks = "after"  # (which only the final run gets to)
    with pytest.raises(RuntimeError, match="stopped here"):
        small.calibrate()
    assert not small.progress().get("complete") and small.progress()["last_completed_global_iteration"] == 1
    assert not starts_partway(read_calibration_settings([configs]), small.model.output_dir)
    again = Small(configs, tmp_path)
    end = again.calibrate()
    assert again.ran == ONCE and end.store["households"]["car"].mean() == 0.8
    assert again.progress()["complete"] and again.progress()["last_completed_global_iteration"] == 1
    assert list(again.records()["global_iter"]) == [1, 1, 2]


def test_stretches_give_the_whole_runs_tables_and_leave_their_start_as_it_was(configs, tmp_path):
    whole = Small(configs, tmp_path / "a").model.run(MODELS)
    model = Small(configs, tmp_path / "b").model
    start = model.run(MODELS[:2])
    columns = {c: start.store["households"][c].copy() for c in ("u", "b")}
    end = model.run(MODELS[3:], model.run(["own_car"], start))
    pd.testing.assert_frame_equal(end.store["households"].to_pandas(), whole.store["households"].to_pandas())
    assert [r.step for r in end.history] == MODELS
    assert set(start.store["households"].column_names) == set(columns)
    assert all(np.array_equal(start.store["households"][c], columns[c]) for c in columns)


# --- against 1.x --------------------------------------------------------------------------------------------


def _calibration_of_1x(module):
    return pytest.importorskip(f"activitysim.core.calibration.{module}", reason="needs ActivitySim 1.x's calibration")


def test_a_calibration_can_start_from_a_checkpoint(configs, tmp_path):
    whole = Small(configs, tmp_path / "whole")
    whole.model.checkpoints = Checkpoints(tmp_path / "kept")
    whole.model.run(MODELS)
    small = Small(configs, tmp_path)
    small.model.checkpoints = Checkpoints(tmp_path / "kept")
    _, after, start = small.model.resume("before")
    settings = read_calibration_settings([configs])
    end = run_calibration(settings, small.model, [configs], steps=after, start=start)
    assert small.ran == [("own_car", 0.0), ("own_car", 1.386), "between", "drive", "after"]
    assert small.coefficient() == pytest.approx(1.386, abs=1e-3)
    assert [r.step for r in end.history] == MODELS and Checkpoints(tmp_path / "kept").names() == MODELS[:2]


def test_the_final_run_after_a_checkpoint_is_from_the_input_files(configs, tmp_path):
    settings = _settings(configs, final_run=True)
    small = Small(configs, tmp_path)
    assert starts_partway(settings, small.model.output_dir)
    small.model.checkpoints = Checkpoints(tmp_path / "kept")
    small.model.run(MODELS[:2])
    small.ran.clear()
    _, after, start = small.model.resume("before")
    end = run_calibration(settings, small.model, [configs], steps=after, start=start)
    assert small.ran == [("own_car", 0.0), ("own_car", 1.386), *ONCE]
    assert [r.step for r in end.history] == MODELS == small.model.checkpoints.names()
    assert not starts_partway(settings, small.model.output_dir)  # (loading one would delete those after it)


def test_restarts_as_1x():
    plan_1x = _calibration_of_1x("orchestrator")._plan_calibration_restart
    actions = {"run": "run", "finalize": "finish", "noop": "nothing"}
    earlier = [None, {}]
    for done in range(4):
        for asked in (done, done + 1, done + 2):
            earlier.append({"complete": True, "last_completed_global_iteration": done,
                            "next_global_iteration": done + 1, "configured_global_iterations": asked})
        earlier.append({"in_progress_iteration": None, "last_completed_global_iteration": done,
                        "next_global_iteration": done + 1, "attempt": 0})
        for attempt in (1, 2):
            earlier.append({"in_progress_iteration": done + 1, "last_completed_global_iteration": done,
                            "next_global_iteration": done + 1, "attempt": attempt})
    for progress in earlier:
        for rounds in range(1, 6):
            theirs = plan_1x(progress, rounds)
            if theirs.action == "error":
                with pytest.raises(ValueError, match="stopped in round"):
                    plan_restart(progress, rounds)
                continue
            ours = plan_restart(progress, rounds)
            assert (ours.action, ours.completed) == (actions[theirs.action], theirs.completed_global_iterations)
            if ours.action == "run":
                assert ours == Restart("run", theirs.start_global_iteration, theirs.attempt,
                                       theirs.completed_global_iterations)


def test_coefficients_move_as_1x():
    delta_1x = _calibration_of_1x("expressions")._compute_delta
    values = [0.0, 1e-9, 0.2, 0.5, 0.999, 1.0, 40.0]
    for method in ("log_ratio", "odds_ratio"):
        for model in values:
            for target in values:
                assert change(method, model, target, 0.7, 1.5)[0] == delta_1x(method, model, target, 0.7, "s", "d", 1.5)


def _calibrate_mtc(command, folder, environment):
    """MTC's own calibration example, cut to 300 households, its two first steps and no later ones."""
    calib = folder / "calib"
    calib.mkdir(parents=True)
    for f in (MTC / "configs_calibration").iterdir():
        if f.name.startswith(("workplace_location", "auto_ownership")):
            shutil.copy(f, calib)
    shutil.copy(AS_1X / "day_state.yaml", calib)
    (calib / "settings.yaml").write_text(yaml.safe_dump({
        "inherit_settings": True, "households_sample_size": 300,
        "models": ["initialize_landuse", "initialize_households", "compute_accessibility", "school_location",
                   "workplace_location", "auto_ownership_simulate", "free_parking", "write_tables"],
        "output_tables": {"action": "include", "prefix": "final_", "sort": True, "tables": ["households", "persons"]}}))
    steps = {}
    for step in ("workplace_location", "auto_ownership"):
        name = "auto_ownership_simulate" if step == "auto_ownership" else step
        steps[name] = {"calibration_spec": f"{step}_calibration.csv", "helper_module": f"{step}_calib_helper.py",
                       "submodel_max_iterations": 2}
    ours = {"final_run": False} if command == ["asim_core"] else {}  # (a setting that 1.x doesn't have)
    (calib / "calibration.yaml").write_text(yaml.safe_dump({
        "enable": True, "run": {"calibrate_models": list(steps), "global_iterations": 2, **ours},
        "model_settings": steps}))
    return subprocess.Popen([sys.executable, "-m", *command, "run", "-c", calib, "-c", MTC / "configs", "-d",
                             MTC / "data", "-o", folder / "out"], cwd=REPO, env=environment, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def test_a_calibration_gives_1xs_files(tmp_path):
    """Both programs calibrate the MTC example: the same coefficient files, records and output tables."""
    _calibration_of_1x("orchestrator")
    if not (MTC / "configs_calibration").exists():
        pytest.skip("needs the MTC example's calibration files")
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MPLBACKEND": "Agg"}
    runs = {}
    for name, command in (("theirs", ["activitysim"]), ("ours", ["asim_core"])):
        (tmp_path / name / "out").mkdir(parents=True)
        runs[name] = _calibrate_mtc(command, tmp_path / name, environment)
    for name, run in runs.items():
        said, _ = run.communicate(timeout=600)
        assert run.returncode == 0, f"{name}: {said[-3000:]}"
    theirs, ours = tmp_path / "theirs", tmp_path / "ours"
    for f in ("workplace_location_coefficients.csv", "auto_ownership_coefficients.csv"):
        assert (ours / "calib" / f).read_bytes() == (theirs / "calib" / f).read_bytes(), f
        assert (ours / "calib" / f).read_bytes() != (MTC / "configs_calibration" / f).read_bytes(), f
    compared = 0
    for f in sorted((theirs / "out" / "calibration").rglob("*.csv")):
        same = f.relative_to(theirs)
        pd.testing.assert_frame_equal(pd.read_csv(ours / same), pd.read_csv(f), check_exact=True, obj=str(same))
        compared += 1
    assert compared >= 7
    ours_png, theirs_png = ({p.relative_to(w) for p in w.rglob("*.png")} for w in (ours, theirs))
    assert theirs_png <= ours_png
    for table in ("households", "persons"):
        pd.testing.assert_frame_equal(pd.read_csv(ours / "out" / f"final_{table}.csv"),
                                      pd.read_csv(theirs / "out" / f"final_{table}.csv"), check_exact=True)


def test_verify_refuses_a_model_being_calibrated(configs, capsys):
    from asim_core.cli import main

    assert main(["verify", "-c", str(configs), "-d", str(configs)]) == 2
    assert "enable: False" in capsys.readouterr().err
