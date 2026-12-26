"""
A region's own steps written for asim_core (extension.py): found in the extensions folder's asim_core_steps,
run in asim_core instead of through the bridge, in worker processes too, with the results of the same step
run by 1.x. Made-up steps on MTC's example.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from asim_core.extension import load_steps

REPO = Path(__file__).resolve().parents[2]
AS_1X = Path(__file__).parent / "as_1x"  # a day_state.yaml that turns nothing on
MTC = REPO / "activitysim" / "examples" / "prototype_mtc"

# a region's step, written for 1.x: skims, a new land use column, a random draw per household
ASIM1_STEP = '''
import numpy as np
import pandas as pd

from activitysim.core import los, workflow


@workflow.step
def lot_connectivity_check(state: workflow.State, land_use: pd.DataFrame, households: pd.DataFrame,
                           network_los: los.Network_LOS) -> None:
    skim_dict = network_los.get_default_skim_dict()
    lots = land_use.index.to_numpy()[:5]
    dest = land_use.index.to_numpy()
    dist = np.asarray(skim_dict.lookup(np.repeat(lots, len(dest)), np.tile(dest, len(lots)), "DIST"))
    land_use = land_use.copy()
    land_use["lot_min_dist"] = dist.reshape(len(lots), len(dest)).min(axis=0)
    state.add_table("land_use", land_use)
    households = households.copy()
    households["lot_draw"] = state.get_rn_generator().random_for_df(households).ravel()
    state.add_table("households", households)
'''

# the same step written for asim_core
ASIM_CORE_STEP = '''
import numpy as np

from asim_core.component import SKIMS, Component
from asim_core.extension import ExtensionModel, step


@step("lot_connectivity_check")
def lot_connectivity_check(model: ExtensionModel) -> Component:
    def run(ctx):
        zones = ctx.ids("land_use")
        lots = zones[:5]
        lot_pos, zone_pos = ctx.skim_positions(lots), ctx.skim_positions(zones)
        dist = ctx.skim("DIST", np.repeat(lot_pos, len(zones)), np.tile(zone_pos, len(lots)))
        hh = ctx.ids("households")
        return {"land_use": {"lot_min_dist": np.asarray(dist).reshape(len(lots), len(zones)).min(axis=0)},
                "households": {"lot_draw": ctx.random.uniform("households", hh).ravel()}}

    return Component(name="lot_connectivity_check", run=run,
                     needs={"land_use": [], "households": [], SKIMS: ["DIST"]},
                     provides={"land_use": ["lot_min_dist"], "households": ["lot_draw"]})
'''


def _extensions(folder: Path, asim_core_version: bool = True) -> Path:
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("from . import lot_connectivity  # noqa: F401\n", encoding="utf-8")
    (folder / "lot_connectivity.py").write_text(ASIM1_STEP, encoding="utf-8")
    if asim_core_version:
        (folder / "asim_core_steps.py").write_text(ASIM_CORE_STEP, encoding="utf-8")
    return folder


def test_steps_are_found_in_asim_core_steps(tmp_path):
    ext = _extensions(tmp_path / "ext")
    steps = load_steps([ext])
    assert list(steps) == ["lot_connectivity_check"] and steps["lot_connectivity_check"].source.endswith(
        "asim_core_steps.py")
    assert load_steps([_extensions(tmp_path / "ext_1x_only", asim_core_version=False)]) == {}


def test_loading_needs_no_1x(tmp_path):
    """asim_core_steps is loaded from its file: the extensions package itself (1.x's steps) isn't imported."""
    ext = _extensions(tmp_path / "ext")
    code = (f"import sys; from asim_core.extension import load_steps; s = load_steps([{str(ext)!r}]); "
            "print(sorted(s), any(m == 'activitysim' or m.startswith('activitysim.') for m in sys.modules))")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "['lot_connectivity_check'] False"


def test_a_package_of_steps_and_its_problems(tmp_path):
    ext = tmp_path / "ext"
    pkg = ext / "asim_core_steps"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from . import lots  # noqa: F401\n", encoding="utf-8")
    (pkg / "lots.py").write_text(ASIM_CORE_STEP, encoding="utf-8")
    assert list(load_steps([ext])) == ["lot_connectivity_check"]
    # the same step from two folders
    other = tmp_path / "other"
    other.mkdir()
    (other / "asim_core_steps.py").write_text(ASIM_CORE_STEP, encoding="utf-8")
    with pytest.raises(ValueError, match="defined in both"):
        load_steps([ext, other])
    # a module and a package of that name in one folder
    (ext / "asim_core_steps.py").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="keep one"):
        load_steps([ext])


def test_a_step_must_build_the_component_it_names(tmp_path):
    from asim_core.model import build_steps

    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "asim_core_steps.py").write_text(ASIM_CORE_STEP.replace('@step("lot_connectivity_check")',
                                                                   '@step("misnamed")'), encoding="utf-8")
    with pytest.raises(ValueError, match="must return a Component named 'misnamed'"):
        build_steps([MTC / "configs"], [MTC / "data"], ext=[ext], only={"misnamed"})


def _run_cli(*args):
    return subprocess.run([sys.executable, "-m", "asim_core", *map(str, args)], capture_output=True, text=True)


def _compare(ours: Path, theirs: Path):
    sys.path.insert(0, str(REPO / "asim_core" / "harness"))
    from compare_outputs import compare_output_files

    rows = compare_output_files(ours, theirs)
    return [r for r in rows if r[1] != "exact"], len(rows)


@pytest.mark.parametrize("processes", [1, 2], ids=["one process", "two processes, the step in the workers"])
def test_a_regions_step_written_for_asim_core_gives_1x_files(processes, tmp_path):
    """The region's step in asim_core (from asim_core_steps) and the same step in 1.x (from the package):
    every output file the same. In two processes the step runs in the household workers, which load it
    themselves."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import yaml

    from asim_core.spec.legacy import load_top_settings

    ext = _extensions(tmp_path / "extensions")
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    folders = ["configs_mp", "configs"] if processes > 1 else ["configs"]
    models = list(load_top_settings([MTC / f for f in folders])["models"])
    after = "school_location" if processes > 1 else "initialize_households"  # school_location: the workers' first
    models.insert(models.index(after) + 1, "lot_connectivity_check")
    (overlay / "settings.yaml").write_text(yaml.safe_dump(
        {"inherit_settings": True, "households_sample_size": 1000, "models": models}, sort_keys=False),
        encoding="utf-8")
    common = ["-c", overlay, *[a for f in folders for a in ("-c", f)], "-c", AS_1X, "-d", "data", "-e", ext]
    check = _run_cli("check", "-w", MTC, *common)
    assert check.returncode == 0, check.stdout[-3000:]
    assert "the region's own, from" in check.stdout and "0 with 1.x's code" in check.stdout, check.stdout
    ours = _run_cli("run", "-w", MTC, *common, "-o", tmp_path / "asim_core")
    assert ours.returncode == 0, ours.stderr[-3000:]
    assert "bridge:" not in ours.stdout + ours.stderr  # 1.x was never started
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *map(str, common), "-o",
                             str(tmp_path / "asim1")], cwd=MTC, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    assert "lot_min_dist" in pd.read_csv(tmp_path / "asim_core" / "final_land_use.csv", nrows=1).columns
    assert "lot_draw" in pd.read_csv(tmp_path / "asim_core" / "final_households.csv", nrows=1).columns
    different, n = _compare(tmp_path / "asim_core", tmp_path / "asim1")
    assert n >= 39 and not different, different


@pytest.mark.parametrize("correct", [True, False], ids=["a correct rewrite", "a wrong one (max for min)"])
def test_verify_checks_a_rewritten_step_against_its_1x_version(correct, tmp_path):
    """asim_core verify: the model run with the region's asim_core step and with its 1.x version; every
    output file the same for a correct rewrite, the differing files named for a wrong one. (The model's
    settings in a file of another name, 1.x's ``-s``.)"""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import yaml

    from asim_core.spec.legacy import load_top_settings

    ext = _extensions(tmp_path / "extensions")
    if not correct:
        step = (ext / "asim_core_steps.py").read_text(encoding="utf-8")
        (ext / "asim_core_steps.py").write_text(step.replace(".min(axis=0)", ".max(axis=0)"), encoding="utf-8")
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    models = list(load_top_settings([MTC / "configs"])["models"])
    models.insert(models.index("initialize_households") + 1, "lot_connectivity_check")
    (overlay / "settings_region.yaml").write_text(yaml.safe_dump(
        {"inherit_settings": "settings.yaml", "households_sample_size": 500, "models": models}, sort_keys=False),
        encoding="utf-8")
    res = _run_cli("verify", "-w", MTC, "-c", overlay, "-c", "configs", "-c", AS_1X, "-d", "data", "-e", ext,
                   "-s", "settings_region.yaml", "-o", tmp_path / "verify")
    assert "Steps checked (asim_core_steps against 1.x's code): lot_connectivity_check" in res.stdout, res.stderr
    if correct:
        assert res.returncode == 0 and "the steps give 1.x's results" in res.stdout, res.stdout
    else:
        assert res.returncode == 1, res.stdout
        assert "final_land_use.csv" in res.stdout and "lot_min_dist" in res.stdout.split("final_land_use.csv")[1]


def test_checkpoint_timestamps_are_each_runs_own(tmp_path):
    """final_checkpoints.parquet: the same steps and tables with other times is the same file; another
    table version is not."""
    from asim_core.output_compare import compare_output_files

    a, b, c = (tmp_path / x for x in "abc")
    for folder, stamp, version in ((a, "2026-01-01", "x"), (b, "2026-02-02", "x"), (c, "2026-02-02", "y")):
        folder.mkdir()
        pd.DataFrame({"checkpoint_name": ["init", "step"], "timestamp": pd.to_datetime([stamp] * 2),
                      "tours": ["", version]}).to_parquet(folder / "final_checkpoints.parquet")
    (same,) = compare_output_files(a, b)
    assert same[1] == "exact" and "timestamps aside" in same[2]
    (other,) = compare_output_files(a, c)
    assert other[1] == "different" and "tours" in other[2]


def test_core_steps_are_1x_own_steps():
    """asim_core's own steps are ActivitySim 1.x's own models and output steps; a region's steps stay in its
    extensions folder (asim_core_steps), however general the pieces they're built from. A core step that
    1.x doesn't have would be a region's step folded into the core; only the day state's two car steps are new."""
    import ast

    from asim_core.model import STEPS, step_name

    repo = Path(__file__).resolve().parents[2]
    folders = [repo / "activitysim" / "abm" / "models", repo / "activitysim" / "core" / "steps"]
    if not all(f.is_dir() for f in folders):
        pytest.skip("needs ActivitySim 1.x's source (this repository)")
    steps_1x = set()
    for folder in folders:
        for path in folder.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.FunctionDef) and any("workflow.step" in ast.unparse(d)
                                                             for d in node.decorator_list):
                    steps_1x.add(node.name)
    core = {step_name(make) for make in STEPS}
    assert len(core) == len(STEPS)
    cars = {"household_vehicle_tracking", "household_vehicle_tracking_trips"}  # docs/day_state.md
    assert core - steps_1x == cars, f"core steps that aren't 1.x's own, but for the cars': {sorted(core - steps_1x)}"


# a program that runs 1.x in its own process (as a model's launcher script does), with the import changed
DRIVER = '''
import argparse
import importlib
import logging
import sys

from asim_core.cli import add_run_args, run

importlib.import_module("extensions")  # the region's 1.x steps, imported by the program itself

if __name__ == "__main__":  # (worker processes import this file again)
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    code = run(parser.parse_args(sys.argv[1:]))
    logging.getLogger("program").info("after the run")  # the program's own message, shown as with 1.x
    sys.exit(code)
'''

# 1.x's line in its main log as a process finishes a step (what tools that follow a 1.x run read)
STEP_DONE = (r"^(\d\d/\d\d/\d{4} \d\d:\d\d:\d\d) - \w+ - activitysim\.core\.mp_tasks - "
             r"(mp_\w+?) (\w+) : [\d.]+ seconds \([\d.]+ minutes\)$")


def test_a_program_that_runs_1x_in_its_own_process_runs_asim_core(tmp_path):
    """asim_core.cli's add_run_args and run, as 1.x's activitysim.cli.run: a program imports the region's
    extensions package and runs the model in its own process, without -e. asim_core finds the package from the
    steps it added to 1.x, runs the region's asim_core_steps (in the workers), and writes 1.x's log files: the
    main log with 1.x's line as each process finishes each step, each worker's own log, and timing_log.csv
    with mp_setup_skims first, added to by the next run."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import re

    import yaml

    from asim_core.spec.legacy import load_top_settings

    program = tmp_path / "program"
    _extensions(program / "extensions")
    (program / "launch.py").write_text(DRIVER, encoding="utf-8")
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    settings = load_top_settings([MTC / "configs_mp", MTC / "configs"])
    models = list(settings["models"])
    models.insert(models.index("school_location") + 1, "lot_connectivity_check")
    (overlay / "settings.yaml").write_text(yaml.safe_dump(
        {"inherit_settings": True, "households_sample_size": 200, "models": models}, sort_keys=False),
        encoding="utf-8")
    out = tmp_path / "output"
    (out / "log").mkdir(parents=True)  # as 1.x's, the log files go there because the folder is there
    args = ["-w", MTC, "-c", overlay, "-c", "configs_mp", "-c", "configs", "-c", AS_1X, "-d", "data",
            "-o", out]
    for _ in range(2):
        res = subprocess.run([sys.executable, program / "launch.py", *map(str, args)], cwd=program,
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stderr[-3000:]
    assert "bridge:" not in res.stdout + res.stderr  # the region's step ran in asim_core
    assert res.stdout.splitlines()[-1] == "INFO - after the run"
    assert "lot_draw" in pd.read_csv(out / "final_households.csv", nrows=1).columns

    n = settings["num_processes"]  # mp_households's processes (asim_core runs MTC's other groups in one)
    starts = [models.index(g["begin"]) for g in settings["multiprocess_steps"]] + [len(models)]
    in_group = {g["name"]: models[a:b] for g, a, b in zip(settings["multiprocess_steps"], starts, starts[1:])}
    main_log = (out / "log" / "activitysim.log").read_text(encoding="utf-8").splitlines()
    done = [m.groups()[1:] for m in map(re.compile(STEP_DONE).match, main_log) if m]
    expected = []
    for name, steps in in_group.items():
        processes = [f"{name}_{k}" for k in range(n)] if name == "mp_households" else [name]
        expected += [(p, s) for s in steps for p in processes]
    assert sorted(done) == sorted(expected)
    assert any(line.endswith("mp_tasks - run_sub_simulations step mp_households models resume_after None")
               for line in main_log)
    assert any(line.endswith(f"mp_tasks - start process mp_households_{n - 1}") for line in main_log)
    assert (out / "log" / "mp_households_0-activitysim.log").stat().st_size > 0

    timing = pd.read_csv(out / "log" / "timing_log.csv")
    assert list(timing.columns) == ["process_name", "model_name", "seconds", "minutes", "notes"]
    runs = timing.index[timing.model_name == "mp_setup_skims"]
    assert len(runs) == 2 and runs[0] == 0 and (timing.process_name[runs] == "MainProcess").all()
    last = timing.loc[runs[1] + 1:]
    assert list(last.model_name) == models
    assert list(last.process_name) == [g for g, steps in in_group.items() for _ in steps]
