from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from activitysim.core.sensitivity import design, expect, report
from activitysim.core.sensitivity.settings import SensitivityConfig

SETTINGS = {
    "enable": True,
    "runs": {"one_at_a_time": 3, "together": 0},
    "inputs": {
        "people": {"ptype": "lever", "min": 0.5, "max": 2, "address": {}},
        "fare": {"ptype": "lever", "min": 0, "max": 4, "address": {}},
    },
    "outputs": {
        "cars": {"address": "households.cars.mean()", "step": "own_cars"},
        "bus trips": {"address": "len(trips)", "step": "ride"},
    },
    "expect": [
        {"when": "people", "then": "cars", "goes": "down"},
        {"when": "fare", "then": "bus trips", "goes": "down"},
    ],
}
ADDRESS = {"file": "land_use.csv", "column": "homes"}


def _config(**changes) -> SensitivityConfig:
    given = {**SETTINGS, **changes}
    given["inputs"] = {n: {**i, "address": ADDRESS} for n, i in given["inputs"].items()}
    config = SensitivityConfig(**given)
    for i in config.inputs.values():
        i.default = 1.0
    return config


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ({"when": "rain"}, "no input rain"),
        ({"then": "bikes"}, "no output bikes"),
        ({"goes": "sideways"}, "goes"),
        ({"elasticity": [-0.1, -0.5]}, "the lower one first"),
        ({"elasticity": [0.1, 0.5]}, "doesn't fit"),
    ],
)
def test_mistakes_in_a_rule(rule, message):
    with pytest.raises(ValueError, match=message):
        _config(expect=[{**SETTINGS["expect"][0], **rule}])


def test_rules_need_runs_with_one_input_changed():
    with pytest.raises(ValueError, match="one_at_a_time is 0"):
        _config(runs={"one_at_a_time": 0, "together": 20})


def test_a_size_takes_a_run_close_to_today():
    rule = {**SETTINGS["expect"][0], "elasticity": [-0.5, -0.1]}
    plan = design.one_at_a_time(_config(expect=[rule]))
    assert plan[plan.input == "people"].people.tolist() == [0.5, 1.1, 1.25, 2]
    assert plan[plan.input == "fare"].fare.tolist() == [0, 2, 4]


def _judge(goes: str, change, **more) -> expect.Verdict:
    """What comes of a rule about cars, in a model in which people change them so."""
    rule = {"when": "people", "then": "cars", "goes": goes, **more}
    config = _config(expect=[rule])
    plan = design.one_at_a_time(config)
    results = pd.DataFrame({"cars": [float(change(p)) for p in plan.people]})
    return expect.judge(config, plan, results)[0]


@pytest.mark.parametrize(
    ("goes", "change", "result"),
    [
        ("down", lambda p: 2 - p / 2, "as expected"),
        ("down", lambda p: 1 + p, "wrong way"),
        ("down", lambda p: 2 - (p - 1) ** 2, "both ways"),
        ("down", lambda p: 2, "no response"),
        ("down", lambda p: 2 - p / 1000, "no response"),
        ("up", lambda p: 1 + p, "as expected"),
        ("not up", lambda p: 2, "as expected"),
        ("not up", lambda p: 1 + p, "wrong way"),
        ("down", lambda p: np.nan, "not known"),
    ],
)
def test_verdicts(goes, change, result):
    verdict = _judge(goes, change)
    assert verdict.result == result
    assert verdict.holds == (result == "as expected")


def test_size():
    inside = _judge("down", lambda p: p**-0.2, elasticity=[-0.35, -0.1])
    outside = _judge("down", lambda p: p**-0.9, elasticity=[-0.35, -0.1])
    assert inside.size == pytest.approx(-0.2) and inside.size_fits
    assert outside.size == pytest.approx(-0.9) and outside.size_fits is False
    # the direction is right, so the rule holds: the size is something to look at
    assert outside.holds and "is outside -0.35 to -0.1" in str(outside)


def test_the_report_says_what_was_expected():
    config = _config()
    plan = design.one_at_a_time(config)
    results = pd.DataFrame(
        {
            "folder": "",
            "problem": "",
            "cars": 1 + plan.people.astype(float),
            "bus trips": 9 - plan.fare.astype(float),
        }
    )
    verdicts = expect.judge(config, plan, results)
    page = report.html(config, plan, results, verdicts=verdicts)
    assert "1 of 2 responses are as expected" in page and "<b>wrong way</b>" in page
    assert expect.table(verdicts).result.tolist() == ["wrong way", "as expected"]
    assert "respond as expected" not in report.html(config, plan, results)


def test_only_steps_keeps_what_the_steps_can_show():
    config = _config(runs={"only_steps": ["own_cars"]})
    assert [*config.inputs, *config.outputs] == ["people", "cars"]
    assert [e.when for e in config.expect] == ["people"]
    assert config.together == 0
    with pytest.raises(ValueError, match="no output has a step"):
        _config(runs={"only_steps": ["sleep"]})
    # without rules, every input is of interest
    config = _config(runs={"only_steps": ["own_cars"]}, expect=[])
    assert list(config.inputs) == ["people", "fare"]
