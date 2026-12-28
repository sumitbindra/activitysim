"""
A run that calibrates the model and tests it, before and after, with one report of both (sensitivity/orchestrator.py,
with_calibration.py, plain_text.py and record.py). The last tests run a few steps of the MTC example.
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("sklearn", reason="needs the sensitivity extra")
pytest.importorskip("tables", reason="needs the omx extra")

from asim_core.calibration.reports import ITERATION, RECORDS, read_outcome
from asim_core.sensitivity import design, execution, expect, inputs, orchestrator, record, report
from asim_core.sensitivity.plain_text import markdown
from asim_core.sensitivity.settings import SensitivityConfig, read_sensitivity_settings
from asim_core.sensitivity.with_calibration import Calibrated

STEP = "auto_ownership_simulate"
COST = {"ptype": "lever", "min": 10, "max": 40, "address": {"file": "settings.yaml", "setting": "cost"}}
CARS = {"address": "households.auto_ownership.mean()", "step": STEP}
RULE = {"when": "cost", "then": "cars", "goes": "down"}
TESTS = {"inputs": {"cost": COST}, "outputs": {"cars": CARS}, "expect": [RULE]}


def _config(**changes) -> SensitivityConfig:
    config = SensitivityConfig(**{"enable": True, "runs": {"one_at_a_time": 2, "together": 0}, **TESTS, **changes})
    for i in config.inputs.values():
        i.default = 20.0
    return config


# --- when a run has the tests -----------------------------------------------------


@pytest.mark.parametrize(
    ("file", "ordinary", "calibrates", "asked"),
    [
        ({**TESTS}, False, True, True),
        ({**TESTS, "enable": True}, True, True, True),
        ({**TESTS, "enable": False}, False, True, True),  # nothing turns them off after a calibration
        ({"enable": False}, False, False, None),  # no tests in it
    ],
)
def test_when_a_run_has_the_tests(tmp_path, file, ordinary, calibrates, asked):
    (tmp_path / "sensitivity.yaml").write_text(yaml.safe_dump(file))
    assert (read_sensitivity_settings([tmp_path]) is not None) == ordinary
    assert (read_sensitivity_settings([tmp_path], calibrates=True) is not None) == calibrates
    if asked is None:
        with pytest.raises(ValueError, match="at least one input"):
            read_sensitivity_settings([tmp_path], asked=True)
    else:
        assert read_sensitivity_settings([tmp_path], asked=True) is not None


def test_each_run_is_an_ordinary_one(monkeypatch):
    args = argparse.Namespace(config=["a"], data=["b"], output="c")
    for own in (["--sensitivity"], ["-r", "a_step"], ["--resume", "a_step"]):
        monkeypatch.setattr(sys, "argv", ["asim_core", "run", *own, "-c", "a", "-d", "b", "-o", "c", "-m", "2"])
        monkeypatch.setattr(sys, "orig_argv", ["python", *sys.argv])
        assert execution.same_command(args, {})[-3:] == ["run", "-m", "2"]


def test_before_the_calibration_only_what_the_rules_need():
    config = _config(inputs={"cost": COST, "other": COST}, runs={"one_at_a_time": 3}, what_leads_to=["cars > 1"])
    first = config.before_calibration()
    assert design.one_at_a_time(first).columns.tolist() == ["kind", "input", "cost"]
    assert orchestrator.number_of_runs(first) == 4  # today, and 3 of cost
    assert orchestrator.number_of_runs(config) == 7 + 20 + 6


# --- shorter runs -----------------------------------------------------------------


def _model(tmp_path, **settings) -> inputs.Model:
    (tmp_path / "settings.yaml").write_text(yaml.safe_dump({"cost": 20, **settings}))
    return inputs.Model([tmp_path], [tmp_path])


def test_the_runs_end_after_the_last_step_that_an_output_comes_from(tmp_path):
    groups = [
        {"name": "start", "begin": "initialize"},
        {"name": "homes", "begin": STEP, "slice": {"tables": ["households"]}},
        {"name": "end", "begin": "summarize"},
    ]
    model = _model(
        tmp_path, models=["initialize", STEP, "tours", "summarize", "write_tables"], multiprocess_steps=groups
    )
    config = _config()
    inputs.end_after_the_last_step(model, config)
    assert config.settings["models"] == model.top["models"] == ["initialize", STEP, "write_tables"]
    begins = [g["begin"] for g in config.settings["multiprocess_steps"]]
    assert begins == ["initialize", STEP, "write_tables"]

    config = _config(outputs={"cars": CARS, "trips": {"address": "len(trips)"}})  # it doesn't say which step
    inputs.end_after_the_last_step(_model(tmp_path, models=["initialize", STEP, "write_tables"]), config)
    assert config.settings == {}

    with pytest.raises(RuntimeError, match="output cars: the model's settings have no step auto_ownership_simulate"):
        inputs.end_after_the_last_step(_model(tmp_path, models=["initialize", "write_tables"]), _config())


# --- what the calibration did -----------------------------------------------------


def _record(run: int, model: float, before: float, after: float, met: bool, **more) -> dict:
    return {
        **dict(zip(ITERATION, (1, 1, run), strict=True)),
        **{"component": STEP, "coefficient": "coef_a", "description": "Homes with a car", "target_value": 0.5},
        **{"model_value": model, "prev_coefficient": before, "next_coefficient": after, "converged": met},
        **{"hold_fast": False, "at_min": False, "at_max": False, **more},
    }


def test_the_outcome_is_of_the_last_calibration(tmp_path):
    folder = tmp_path / "calibration"
    folder.mkdir()
    assert read_outcome(tmp_path) is None
    # run 3 is left from an earlier calibration, that took longer
    lines = [_record(3, 0.9, 8, 9, False), _record(1, 0.2, 0, 1, False), _record(2, 0.5, 1, 1, True)]
    pd.DataFrame(lines).to_csv(folder / RECORDS, index=False)
    (t,) = read_outcome(tmp_path).itertuples()
    assert (t.model_before, t.model_value, t.coefficient_before, t.next_coefficient) == (0.2, 0.5, 0, 1)
    assert t.converged


def _verdicts(config: SensitivityConfig, y) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    plan = design.one_at_a_time(config)
    results = pd.DataFrame({"folder": "", "problem": "", "cars": [float(y(c)) for c in plan.cost]}, index=plan.index)
    return plan, results, expect.judge(config, plan, results)


def _calibrated(before: str | None = None, **last) -> Calibrated:
    outcome = pd.DataFrame([_record(2, 0.5, 0, 1, True, **last)])
    outcome = outcome.assign(model_before=0.2, coefficient_before=0.0, tolerance=0.01, check=False)
    was = {} if before is None else {("cost", "cars", "down"): {"result": before, "low": 0.3, "high": 0.4}}
    return Calibrated(outcome, {STEP: "coefficients.csv"}, was)


def _page(calibrated: Calibrated, y, **changes) -> str:
    config = _config(**changes)
    plan, results, verdicts = _verdicts(config, y)
    return report.html(config, plan, results, None, [50], 100, verdicts, calibrated)


def test_one_report_of_both():
    page = markdown(_page(_calibrated("as expected"), lambda c: 1 / c))
    assert page.startswith("# Calibration and sensitivity tests\n")
    assert "- **It matches its targets.** 1 of 1 targets are met.\n" in page
    said = "**It responds as expected.** 1 of 1 responses are as expected."
    assert f"{said} Before the calibration it was 1 of 1." in page
    assert f"| Homes with a car | {STEP} | 0.5, give or take 0.01 | 0.2 | 0.5 | met | `coef_a` | 0 to 1 |" in page
    row = "cars goes down | 0.3 to 0.4 (as expected) | falls: 0.1 to 0.025 | as expected |"
    assert row in page
    assert "| cars | 0.1 at 10; 0.05 at 20 (today); 0.025 at 40: falls |" in page  # the chart's numbers
    assert "The meta-model" not in page  # none was asked for


def test_the_report_says_where_a_wrong_response_comes_from():
    """Whether it was there before the calibration, or came with it."""
    already = _page(_calibrated("wrong way"), lambda c: c)
    assert "It was so before the calibration too, so the calibration isn't the cause" in already
    came_with_it = _page(_calibrated("as expected"), lambda c: c)
    assert "It was as expected before, so the calibration changed it" in came_with_it
    unknown = _page(_calibrated(), lambda c: c)
    assert "before the calibration" not in unknown and "Result now" not in unknown
    assert "Some of the runs that it needs failed" in _page(_calibrated("as expected"), lambda c: float("nan"))


def test_the_report_says_which_size_is_outside_its_range():
    rule = {**RULE, "elasticity": [-0.2, -0.1]}
    page = _page(_calibrated("as expected"), lambda c: 1 / c, expect=[rule])
    assert "It responds as expected." in page and "the elasticity is -1, and -0.2 to -0.1 was expected" in page
    assert "the elasticity is" not in _page(_calibrated(), lambda c: 1 / c)


def test_the_report_says_what_was_not_judged():
    assert "Whether it responds as it should isn't known." in _page(_calibrated(), lambda c: c, expect=[])
    about_another = _page(_calibrated(), lambda c: c, outputs={"cars": {**CARS, "step": "tours"}})
    assert f"No rule is about {STEP}." in about_another
    assert "No rule is about" not in _page(_calibrated(), lambda c: c)


def test_the_report_says_which_targets_are_not_met():
    page = _page(_calibrated("as expected", converged=False, at_max=True), lambda c: 1 / c)
    assert "It doesn't match all its targets." in page and "can't move further: <code>coef_a</code>" in page
    assert "0 to 1 (at its limit)" in page and "More runs" not in page
    assert "More runs of a step" in _page(_calibrated("as expected", converged=False), lambda c: 1 / c)


def test_the_report_has_the_targets_that_are_only_checked():
    calibrated = _calibrated("as expected")
    base = {**_record(2, 0.4, float("nan"), float("nan"), False), "coefficient": "check: No car", "slipped": False}
    base.update(description="No car", target_value=0.5, model_before=0.8, tolerance=0.01, check=True)
    calibrated.outcome = pd.concat([calibrated.outcome.assign(slipped=False), pd.DataFrame([base])], ignore_index=True)
    page = markdown(_page(calibrated, lambda c: 1 / c))
    assert "1 of 2 targets are met." in page and "A row without one is only checked." in page
    assert f"| No car | {STEP} | 0.5, give or take 0.01 | 0.8 | 0.4 | **not met** |  | only checked |" in page
    assert "only checked" not in markdown(_page(_calibrated("as expected"), lambda c: 1 / c))


def test_plain_text():
    text = markdown(
        "<html><style>p{color:red}</style><body><h1>A &amp; b</h1><p>One <b>two</b>\n three</p><ul><li>a</li>"
        "<li><code>b</code></li></ul><table><thead><tr><th></th><th>x|y</th></tr></thead><tbody><tr><th>r</th><td>"
        '<svg aria-label="dots"><title>no</title></svg></td></tr></tbody></table></body></html>'
    )
    assert text == "# A & b\n\nOne **two** three\n\n- a\n- `b`\n\n|  | x\\|y |\n| --- | --- |\n| r | dots |\n"


# --- before the calibration -------------------------------------------------------


@pytest.fixture
def tested(monkeypatch):
    """The tests' runs without a model: ``tested["y"]`` is what cars does. ``tested["runs"]``: how many times."""
    told = {"y": lambda c: 1 / c, "runs": 0}

    def run(model, config, args, folder, start_dir):
        told["runs"] += 1
        folder.mkdir(parents=True, exist_ok=True)
        plan, results, _ = _verdicts(config, told["y"])
        return plan, results, None, [50]

    monkeypatch.setattr(orchestrator, "_run", run)
    monkeypatch.setattr("asim_core.model.build_steps", lambda *a, **k: [])
    return told


def _small(tmp_path) -> inputs.Model:
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "households.csv").write_text("household_id\n1\n")
    tables = {
        "input_table_list": [{"tablename": "households", "filename": "households.csv"}],
        "output_tables": {"file_type": "csv"},
    }
    return _model(configs, models=[STEP, "write_tables"], **tables)


def test_before_a_calibration_that_starts_and_one_that_goes_on(tmp_path, tested):
    model, output, args = _small(tmp_path), tmp_path / "output", argparse.Namespace(resume=None)
    before = output / "sensitivity" / "expectations_before_calibration.csv"
    orchestrator.before_calibration(model, _config(), args, output, "")
    assert pd.read_csv(before).result.tolist() == ["as expected"]
    # once the calibration began, the coefficients aren't those from before it: what came of the rules stays
    (output / "calibration").mkdir()
    (output / "calibration" / "calibration_progress.json").write_text("{}")
    tested["y"] = lambda c: c
    orchestrator.before_calibration(model, _config(), args, output, "")
    assert tested["runs"] == 1 and pd.read_csv(before).result.tolist() == ["as expected"]
    # started over, and without rules: nothing to run, and nothing is left from the time before
    (output / "calibration" / "calibration_progress.json").unlink()
    orchestrator.before_calibration(model, _config(expect=[]), args, output, "")
    assert tested["runs"] == 1 and not before.exists()


def test_stop_before_a_calibration(tmp_path, tested):
    model, output, args = _small(tmp_path), tmp_path / "output", argparse.Namespace(resume=None)
    tested["y"] = lambda c: c
    orchestrator.before_calibration(model, _config(), args, output, "")  # a warning, by default
    with pytest.raises(RuntimeError, match="the model isn't calibrated"):
        orchestrator.before_calibration(model, _config(stop_if_wrong=True), args, output, "")
    text = (output / "calibration_report.md").read_text("utf-8")
    assert "**The model wasn't calibrated.**" in text and "wrong way" in text


def test_stop_after_the_tests(tmp_path, tested):
    model, output, args = _small(tmp_path), tmp_path / "output", argparse.Namespace(resume=None)
    tested["y"] = lambda c: c
    with pytest.raises(RuntimeError, match="not every response is as expected"):
        orchestrator.run_sensitivity_tests(model, _config(stop_if_wrong=True), args, output, "")
    assert "wrong way" in (output / "sensitivity" / "report.md").read_text("utf-8")  # the report is there


# --- the record of the last tests -------------------------------------------------


@pytest.fixture
def says(caplog):
    """What an ordinary run says of the tests: a function of the configs folders."""
    logger = logging.getLogger("asim_core")
    propagates, logger.propagate = logger.propagate, True

    def lines(*configs):
        caplog.clear()
        with caplog.at_level(logging.INFO, "asim_core"):
            record.say_what_was_tested(configs)
        return [(r.levelname, r.getMessage().removeprefix("expected responses: ")) for r in caplog.records]

    yield lines
    logger.propagate = propagates


def test_an_ordinary_run_says_what_was_tested(tmp_path, says):
    assert says(tmp_path) == []  # nothing says how it should respond
    (tmp_path / "sensitivity.yaml").write_text(yaml.safe_dump(TESTS))
    (tmp_path / "coefficients.csv").write_text("coefficient_name,value\ncoef_a,1\n")
    (tmp_path / "targets.csv").write_text("description\n")
    calibration = {"enable": False, "model_settings": {STEP: {"calibration_spec": "targets.csv"}}}
    (tmp_path / "calibration.yaml").write_text(yaml.safe_dump(calibration))
    ((level, said),) = says(tmp_path)
    assert level == "WARNING" and "never tested" in said and said.endswith("the same command with --sensitivity")

    _, _, good = _verdicts(_config(), lambda c: 1 / c)
    record.remember([tmp_path], "settings.yaml", good)
    ((level, said),) = says(tmp_path)
    assert level == "INFO" and said.startswith("1 of 1 were as expected when last tested (")

    (tmp_path / "settings.yaml").write_text("households_sample_size: 10\n")  # how to run it, not how it responds
    (tmp_path / "targets.csv").write_text("description\nmore\n")
    assert len(says(tmp_path)) == 1
    (tmp_path / "coefficients.csv").write_text("coefficient_name,value\ncoef_a,2\n")
    changed = "changed since: coefficients.csv. To test it: the same command with --sensitivity"
    assert ("WARNING", changed) in says(tmp_path)
    (tmp_path / "sensitivity.yaml").write_text(yaml.safe_dump({**TESTS, "expect": [{**RULE, "goes": "up"}]}))
    assert "changed since: coefficients.csv, sensitivity.yaml." in says(tmp_path)[-1][1]

    _, _, wrong = _verdicts(_config(), lambda c: c)
    record.remember([tmp_path], "settings.yaml", wrong)
    found = says(tmp_path)
    assert [level for level, _ in found] == ["WARNING"] * 2 and "0 of 1" in found[0][1]
    assert "as cost goes up, expected: cars goes down. Wrong way (10 to 40)" in found[1][1]


def test_an_ordinary_run_goes_on_whatever_is_in_the_record(tmp_path, says):
    (tmp_path / "sensitivity.yaml").write_text(yaml.safe_dump(TESTS))
    (tmp_path / "sensitivity_record.yaml").write_text("tested: yes\n")
    ((level, said),) = says(tmp_path)
    assert level == "WARNING" and "can't be read" in said


# --- from start to finish, with a few steps of the MTC example --------------------

MTC = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "prototype_mtc"
AS_1X = str(Path(__file__).parent / "as_1x")  # a day_state.yaml that turns nothing on
COEFFICIENTS = "auto_ownership_coefficients.csv"
START = ["initialize_landuse", "initialize_households"]
HOMES = ["school_location", "workplace_location", STEP]
MODELS = [*START, "compute_accessibility", *HOMES, "free_parking", "write_tables"]
ZONES = {"tables": ["accessibility"], "exclude": True}
FILES = {
    "settings.yaml": {
        **{"inherit_settings": True, "households_sample_size": 60, "models": MODELS, "fail_fast": True},
        "output_tables": {"action": "include", "tables": ["households"]},
        "multiprocess_steps": [
            {"name": "start", "begin": "initialize_landuse"},
            {"name": "zones", "begin": "compute_accessibility", "slice": ZONES},
            {"name": "homes", "begin": "school_location", "slice": {"tables": ["households", "persons"]}},
            {"name": "end", "begin": "write_tables"},
        ],
    },
    "calibration.yaml": {
        "enable": True,
        "run": {"calibrate_models": [STEP]},
        "model_settings": {STEP: {"calibration_spec": "targets.csv", "submodel_max_iterations": 9}},
    },
    "sensitivity.yaml": {
        "runs": {"one_at_a_time": 2, "together": 0, "at_once": 2},
        "inputs": {
            "one car": {
                **{"ptype": "uncertainty", "min": -9, "max": 9},
                "address": {"file": COEFFICIENTS, "row": "coef_cars1_asc"},
            }
        },
        "outputs": {"homes": {"address": "households.auto_ownership.eq(1).mean()", "step": STEP}},
        "expect": [{"when": "one car", "then": "homes", "goes": "up"}],
    },
}
TARGET = "one car,coef_cars1_asc,households.auto_ownership.eq(1).mean(),0.5,FALSE,-9,9,1,log_ratio,0.03\n"
HEADER = "description,coefficient,model_value,target_value,hold_fast,min,max,damping,method,tolerance\n"


def _start(
    folder: Path, *more: str, command: str = "run", tests: bool = True, calibrate: bool = True, **sensitivity
) -> tuple[subprocess.Popen, Path]:
    """The run command, with the calibration and these changes to sensitivity.yaml."""
    configs = folder / "configs"
    if not configs.exists():
        configs.mkdir(parents=True)
        for name, content in FILES.items():
            content = {**content, "enable": calibrate} if name == "calibration.yaml" else content
            content = {**content, **sensitivity} if name == "sensitivity.yaml" else content
            if tests or name != "sensitivity.yaml":
                (configs / name).write_text(yaml.safe_dump(content, sort_keys=False))
        (configs / "targets.csv").write_text(HEADER + TARGET)
        (configs / COEFFICIENTS).write_text((MTC / "configs" / COEFFICIENTS).read_text())
    folders = ["-c", configs, "-c", MTC / "configs", "-c", AS_1X, "-d", MTC / "data", "-o", folder / "output"]
    line = [sys.executable, "-m", "asim_core", command, *map(str, folders[: None if command == "run" else -2]), *more]
    return subprocess.Popen(line, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), folder


def _end(run: subprocess.Popen, folder: Path, status: int = 0) -> str:
    said, _ = run.communicate(timeout=600)
    assert run.returncode == status, said[-3000:]
    return said


def _coefficient(folder: Path) -> float:
    return pd.read_csv(folder / "configs" / COEFFICIENTS, comment="#", index_col=0).value["coef_cars1_asc"]


AS_IT_IS = _coefficient(MTC) if MTC.exists() else None  # (the examples come with the repository)


def test_a_calibration_is_tested_by_itself(tmp_path):
    """In one process and in two, with the coefficients that it has without the tests."""
    started = [
        _start(tmp_path / "one"),
        _start(tmp_path / "two", "-m", "2"),
        _start(tmp_path / "without", tests=False),
    ]
    one, two, without = (_end(*run) for run in started)
    found = {_coefficient(folder) for _, folder in started}
    assert len(found) == 1 and AS_IT_IS not in found
    assert "1 of 1 targets are met, and 1 of 1 responses are as expected (before the calibration: 1 of 1)" in one
    # without a sensitivity.yaml it is calibrated, and says that it isn't tested: before, after, and in the report
    assert "sensitivity run" not in without and "how the model responds won't be tested: no sensitivity.yaml" in without
    assert "how the model responds wasn't tested: no sensitivity.yaml" in without
    text = (tmp_path / "without" / "output" / "calibration_report.md").read_text("utf-8")
    assert "**It matches its targets.**" in text and "**How it responds wasn't tested.**" in text
    assert "| `coef_cars1_asc` |" in text and "That is in the final run" in text
    # its tables, and those it keeps after each step, are those of an ordinary run with the new coefficients
    same, processes = {"without": "ordinary", "two": "ordinary in two"}, {"without": [], "two": ["-m", "2"]}
    for name, ordinary in same.items():
        shutil.copytree(tmp_path / name / "configs", tmp_path / ordinary / "configs")
        path = tmp_path / ordinary / "configs" / "calibration.yaml"
        path.write_text(path.read_text().replace("enable: true", "enable: false"))
    for run in [_start(tmp_path / ordinary, *processes[name]) for name, ordinary in same.items()]:
        _end(*run)
    for name, ordinary in same.items():
        ours, theirs = (tmp_path / n / "output" for n in (name, ordinary))
        assert (ours / "final_households.csv").read_bytes() == (theirs / "final_households.csv").read_bytes()
        kept, whole = (
            [c["step"] for c in json.loads((o / "asim_core/checkpoints/index.json").read_text())]
            for o in (ours, theirs)
        )
        assert set(whole) <= set(kept) and (name == "two" or kept == whole == MODELS)

    output = tmp_path / "one" / "output"
    text, page = ((output / f"calibration_report.{kind}").read_text("utf-8") for kind in ("md", "html"))
    assert "**It matches its targets.**" in text and "**It responds as expected.**" in text
    assert "It matches its targets." in page and "<svg" in page
    assert (tmp_path / "two" / "output" / "calibration_report.md").read_text("utf-8").replace("two", "one") == text
    before, after = (pd.read_csv(output / "sensitivity" / f"results{w}.csv") for w in ("_before_calibration", ""))
    assert before["one car"][0] == AS_IT_IS and after["one car"][0] == pytest.approx(*found, 1e-5)
    # each test ends after car ownership, and the run itself goes on to the end
    log = next((output / "sensitivity" / "runs").glob("*/run.log")).read_text("utf-8")
    assert STEP in log and "free_parking" not in log and "free_parking" in one

    # the same command again: all of it is done
    again = _end(*_start(tmp_path / "one"))
    assert "calibration: already done" in again and again.count("done earlier") == 3
    assert (output / "calibration_report.md").read_text("utf-8") == text
    kept = yaml.safe_load((tmp_path / "one" / "configs" / "sensitivity_record.yaml").read_text("utf-8"))
    assert kept["responses"] == 1 and kept["not_as_expected"] == []


def test_with_each_households_day_on(tmp_path):
    """Tour modes are calibrated and tested as the car step after mode choice leaves them (docs/day_state.md)."""
    modes, cars = "tour_mode_choice_simulate", "household_vehicle_tracking"
    models = yaml.safe_load((MTC / "configs" / "settings.yaml").read_text("utf-8"))["models"]
    models.insert(models.index(modes) + 1, cars)
    models = [*models[: models.index("atwork_subtour_scheduling") + 1], "write_tables"]
    share = "tours.tour_mode.eq('WALK').mean()"
    address = {"file": "tour_mode_choice_coefficients.csv", "row": "coef_calib_WALK_auto_suff"}
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copy(MTC / "configs" / address["file"], configs)
    day = (Path(__file__).parents[1] / "docs" / "day_state.yaml").read_text("utf-8")
    (configs / "day_state.yaml").write_text(day.replace("USE_VEHICLE_MODELS: True", "USE_VEHICLE_MODELS: False"))
    target = f"walks,{address['row']},{share},0.5,FALSE,-9,9,1,log_ratio,0.005\n"
    (configs / "targets.csv").write_text(HEADER + target)
    for name, content in {
        "settings.yaml": {"inherit_settings": True, "households_sample_size": 800, "models": models},
        "calibration.yaml": {
            "enable": True,
            "run": {"calibrate_models": [modes]},
            "model_settings": {modes: {"calibration_spec": "targets.csv", "submodel_max_iterations": 9}},
        },
        "sensitivity.yaml": {
            "runs": {"one_at_a_time": 2, "together": 0, "at_once": 2},
            "inputs": {"walking": {"ptype": "uncertainty", "min": -9, "max": 9, "address": address}},
            "outputs": {"walks": {"address": share, "step": modes}},
            "expect": [{"when": "walking", "then": "walks", "goes": "up"}],
        },
    }.items():
        (configs / name).write_text(yaml.safe_dump(content, sort_keys=False))
    said = _end(*_start(tmp_path))
    assert "1 of 1 targets are met, and 1 of 1 responses are as expected (before the calibration: 1 of 1)" in said
    output = tmp_path / "output"
    tours = pd.read_csv(output / "final_tours.csv")
    assert tours.vehicle_tracking.eq("chose_again").any()  # the car step changed some modes
    walks = tours[tours.tour_category != "atwork"].tour_mode.eq("WALK").mean()
    assert walks == pytest.approx(0.5, abs=0.005)
    # the tests' first run is the model as it is now: what the calibration's own final run gave
    assert pd.read_csv(output / "sensitivity" / "results.csv").walks[0] == pytest.approx(walks, abs=1e-9)
    log = next((output / "sensitivity" / "runs").glob("*/run.log")).read_text("utf-8")
    assert f"{cars}: started" in log and "atwork_subtour_frequency: started" not in log


def test_a_calibration_starts_partway_and_its_tests_dont(tmp_path):
    folder = tmp_path / "partway"
    calibration, settings = (folder / "configs" / f"{name}.yaml" for name in ("calibration", "settings"))
    ordinary, whole = _start(folder, "--no-bridge", calibrate=False), _start(tmp_path / "whole", "--no-bridge")
    assert "resuming" not in _end(*ordinary)  # it leaves the checkpoints
    # what it can't do is said before the tests, which take the longest
    calibration.write_text(yaml.safe_dump({**FILES["calibration.yaml"], "run": {"calibrate_models": ["no_step"]}}))
    said = _end(*_start(folder), status=1)
    assert "the calibration can't run" in said and "no_step" in said and "sensitivity" not in said
    calibration.write_text(yaml.safe_dump(FILES["calibration.yaml"]))
    said = _end(*_start(folder, "-r", STEP), status=1)
    assert f"can't resume after {STEP}: the calibration changes {STEP}, which is before it" in said
    assert "sensitivity" not in said and not (folder / "output" / "sensitivity").exists()
    said = _end(*_start(folder, "-r", "no_step"), status=1)
    assert "there is no checkpoint of it" in said and not (folder / "output" / "sensitivity").exists()

    settings.write_text(settings.read_text() + "resume_after: compute_accessibility\n")
    said = _end(*_start(folder))
    rounds, final = said.split("calibration: the final run")  # which is the whole model, as the tests are
    assert rounds.count("run: resuming after compute_accessibility") == 1
    assert "initialize_households: done" not in rounds and final.count("initialize_households: done") == 1
    assert "1 of 1 targets are met, and 1 of 1 responses are as expected (before the calibration: 1 of 1)" in said
    logs = [p.read_text("utf-8") for p in (folder / "output" / "sensitivity" / "runs").glob("*/run.log")]
    assert len(logs) == 6 and all("initialize_households: done" in log and "resuming" not in log for log in logs)
    # the same command again runs no step, and leaves the tables that the final run kept
    index = folder / "output" / "asim_core" / "checkpoints" / "index.json"
    kept = index.read_text()
    again = _end(*_start(folder))
    assert "calibration: already done" in again and "resuming" not in again and index.read_text() == kept
    assert [c["step"] for c in json.loads(kept)] == MODELS
    _end(*whole)
    assert _coefficient(folder) == _coefficient(tmp_path / "whole") != AS_IT_IS
    # without a calibration there is only the model to start partway, and the tests are of the whole of it
    assert "can't start partway" in _end(*_start(folder, "--sensitivity"), status=1)


def test_a_wrong_response_stops_a_calibration_and_can_be_tested_alone(tmp_path):
    wrong = {"expect": [{"when": "one car", "then": "homes", "goes": "down"}]}
    started = [
        _start(tmp_path / "stops", stop_if_wrong=True, **wrong),
        _start(tmp_path / "alone", "--sensitivity", **wrong),
    ]
    stops, alone = _end(*started[0], status=1), _end(*started[1])
    assert "the model isn't calibrated: not every response is as expected" in stops
    assert "Wrong way" in alone and "calibration:" not in alone
    for name in ("stops", "alone"):  # no coefficient was changed
        assert _coefficient(tmp_path / name) == AS_IT_IS
        assert not (tmp_path / name / "output" / "calibration").exists()
    text = (tmp_path / "stops" / "output" / "calibration_report.md").read_text("utf-8")
    assert "**The model wasn't calibrated.**" in text and "### Where to look: one car, and homes" in text
    assert "wrong way" in (tmp_path / "alone" / "output" / "sensitivity" / "report.md").read_text("utf-8")


def test_check_says_that_a_calibration_is_tested(tmp_path):
    started = [
        _start(tmp_path / "with", "--no-input-checks", command="check"),
        _start(tmp_path / "without", "--no-input-checks", command="check", tests=False),
        _start(tmp_path / "wrong", "--no-input-checks", command="check", expect=[{**RULE, "when": "two cars"}]),
    ]
    tested, untested, wrong = _end(*started[0]), _end(*started[1]), _end(*started[2], status=1)
    assert "are on: 3 runs of the model before the calibration, and up to 3 runs of the model after" in tested
    assert "how the calibrated model responds won't be tested: no sensitivity.yaml" in untested
    assert "can't run: sensitivity.yaml: expect: there is no input two cars" in wrong


def test_tests_without_a_file(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "settings.yaml").write_text("models: [write_tables]\n")
    line = [sys.executable, "-m", "asim_core", "run", "--sensitivity", "-w", str(tmp_path)]
    done = subprocess.run(line, capture_output=True, text=True)
    assert done.returncode == 1 and "there is no sensitivity.yaml in the configs folders" in done.stdout + done.stderr
