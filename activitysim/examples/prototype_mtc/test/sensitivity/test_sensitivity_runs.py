"""Sensitivity tests from start to finish, with a few steps of the MTC example."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import openmatrix as omx
import pandas as pd
import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parents[2]
SETTINGS = {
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
    "output_tables": {
        "h5_store": False,
        "action": "include",
        "prefix": "final_",
        "tables": ["households", "persons", "accessibility"],
    },
}
SENSITIVITY = {
    "enable": True,
    "runs": {"one_at_a_time": 2, "together": 0, "at_once": 2},
    "inputs": {
        "driving time": {
            "ptype": "lever",
            "min": 0.5,
            "max": 2,
            "address": {"file": "skims.omx", "matrix": "SOVTOLL_TIME__*"},
        },
    },
    "outputs": {
        "cars": {"address": "households.auto_ownership.mean()"},
        "shops": {"address": "accessibility.auPkRetail.mean()"},
    },
}


def _configs(folder: Path, sensitivity: dict | None = None, **settings) -> Path:
    folder.mkdir()
    for name, content in (
        ("settings.yaml", {**SETTINGS, **settings}),
        ("sensitivity.yaml", {**SENSITIVITY, **(sensitivity or {})}),
    ):
        (folder / name).write_text(yaml.safe_dump(content, sort_keys=False))
    return folder


def _run(configs: Path, output: Path, *more: str, data: Path | None = None) -> str:
    output.mkdir(exist_ok=True)
    folders = ["-c", configs, "-c", EXAMPLE / "configs", "-o", output]
    for d in (data, EXAMPLE / "data"):
        folders += ["-d", d] if d else []
    line = [sys.executable, "-m", "activitysim", "run", *map(str, folders), *more]
    done = subprocess.run(line, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout + done.stderr


def _results(output: Path) -> pd.DataFrame:
    table = pd.read_csv(output / "sensitivity" / "results.csv", index_col="run")
    assert table.problem.isna().all()
    return table


def _twice_the_time(folder: Path) -> Path:
    """The example's data with SOVTOLL_TIME doubled, made here and not by the package."""
    folder.mkdir()
    with omx.open_file(str(EXAMPLE / "data" / "skims.omx")) as old:
        with omx.open_file(str(folder / "skims.omx"), "w") as new:
            for name in old.list_matrices():
                times = 2 if name.startswith("SOVTOLL_TIME__") else 1
                new[name] = old[name][:] * times
            for name in old.list_mappings():
                new.create_mapping(name, old.map_entries(name))
    return folder


def _by_itself(tmp_path: Path, data: Path, **settings) -> dict[str, float]:
    """The outputs of a normal run, without sensitivity tests."""
    configs = _configs(tmp_path / "configs_alone", {"enable": False}, **settings)
    _run(configs, tmp_path / "alone", data=data)
    households = pd.read_csv(tmp_path / "alone" / "final_households.csv")
    accessibility = pd.read_csv(tmp_path / "alone" / "final_accessibility.csv")
    found = {"shops": accessibility.auPkRetail.mean()}
    if "auto_ownership" in households:
        found["cars"] = households.auto_ownership.mean()
    return found


@pytest.fixture(scope="module")
def tested(tmp_path_factory) -> tuple[Path, Path]:
    """The configs and output folders after the sensitivity tests."""
    folder = tmp_path_factory.mktemp("tested")
    configs = _configs(folder / "configs")
    _run(configs, folder / "output")
    return configs, folder / "output"


def test_runs(tested, tmp_path):
    """Two runs at once give what the model gives by itself with the same inputs, and
    the same command again does only what is new."""
    configs, output = tested
    first = _results(output)
    assert first["driving time"].tolist() == [1, 0.5, 2]
    alone = _by_itself(tmp_path, _twice_the_time(tmp_path / "data"))
    assert first.loc[2, list(alone)].to_dict() == pytest.approx(alone, rel=1e-6)
    assert first.shops[1] > first.shops[0] > first.shops[2]
    page = (output / "sensitivity" / "report.html").read_text(encoding="utf-8")
    assert "Each run had 50 of the model's 5,000 households." in page

    said = _run(configs, output)
    runs = [line for line in said.splitlines() if "sensitivity run" in line]
    assert runs and all(line.endswith("done earlier") for line in runs)
    pd.testing.assert_frame_equal(_results(output), first)


def test_multiprocess(tested, tmp_path):
    """With -m, every run uses that many processes, and gives the same."""
    steps = [
        {"name": "start", "begin": "initialize_landuse"},
        {
            "name": "zones",
            "begin": "compute_accessibility",
            "slice": {"tables": ["accessibility"], "exclude": True},
        },
        {
            "name": "homes",
            "begin": "school_location",
            "slice": {"tables": ["households", "persons"]},
        },
        {"name": "end", "begin": "write_tables"},
    ]
    configs = _configs(tmp_path / "configs", multiprocess_steps=steps, fail_fast=True)
    _run(configs, tmp_path / "output", "-m", "2")
    one, two = _results(tested[1]), _results(tmp_path / "output")
    pd.testing.assert_frame_equal(one[["cars", "shops"]], two[["cars", "shops"]])
    log = tmp_path / "output" / "sensitivity" / "runs" / two.folder[2] / "run.log"
    assert "run multiprocess simulation" in log.read_text(encoding="utf-8")


@pytest.mark.skipif(
    importlib.util.find_spec("sharrow") is None, reason="sharrow isn't installed"
)
def test_runs_at_once_with_sharrow(tmp_path):
    """With sharrow, travel times go in shared memory: each run has to use its own."""
    settings = {
        "sharrow": "require",
        "models": [*SETTINGS["models"][:3], "write_tables"],  # less to compile
    }
    outputs = {"outputs": {"shops": SENSITIVITY["outputs"]["shops"]}}
    configs = _configs(tmp_path / "configs", outputs, **settings)
    _run(configs, tmp_path / "output")
    alone = _by_itself(tmp_path, _twice_the_time(tmp_path / "data"), **settings)
    results = _results(tmp_path / "output")
    assert results.shops[2] == pytest.approx(alone["shops"], rel=1e-6)


def test_only_some_steps(tmp_path):
    """Starting from a finished run, a few steps give what the whole run gives."""
    file = {"file": "land_use.csv", "column": "TOTHH"}
    tests = {
        "runs": {"one_at_a_time": 2, "together": 0, "at_once": 2},
        "inputs": {"homes": {"ptype": "lever", "min": 1, "max": 9, "address": file}},
        "outputs": {
            "cars": {
                "address": "households.auto_ownership.mean()",
                "step": "auto_ownership_simulate",
            },
            "shops": {
                "address": "accessibility.auPkRetail.mean()",
                "step": "compute_accessibility",
            },
        },
        "expect": [
            {"when": "homes", "then": "cars", "goes": "down"},
            {"when": "homes", "then": "shops", "goes": "not down"},
        ],
    }
    whole = _configs(tmp_path / "whole", tests)
    _run(whole, tmp_path / "output_whole")
    before = _results(tmp_path / "output_whole")

    _run(_configs(tmp_path / "finished", {"enable": False}), tmp_path / "output")
    steps = ["initialize_landuse", "auto_ownership_simulate"]
    runs = {**tests["runs"], "only_steps": steps}
    said = _run(
        _configs(tmp_path / "steps", {**tests, "runs": runs}), tmp_path / "output"
    )
    after = _results(tmp_path / "output")
    assert before.cars[1] < before.cars[0]
    assert after.cars.tolist() == before.cars.tolist()
    assert "shops" not in after
    assert "expected: cars goes down. As expected" in said
    assert (tmp_path / "output" / "final_households.csv").is_file()
