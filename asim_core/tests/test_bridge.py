"""
The bridge to ActivitySim 1.x (bridge.py) and the command line (cli.py): steps asim_core doesn't have run
with 1.x's own code inside an asim_core run, and give 1.x's results.

The runner's part needs no 1.x; the rest needs ActivitySim 1.x installed, and the whole-model checks need
1.x's saved MTC run (asim_core/work/asim1_legacy, as made by harness/run_asim1.py).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from asim_core.component import Component
from asim_core.runner import Runner, StartupCheckError
from asim_core.store import Store, Table

REPO = Path(__file__).resolve().parents[2]
AS_1X = Path(__file__).parent / "as_1x"  # a day_state.yaml that turns nothing on
MTC = REPO / "activitysim" / "examples" / "prototype_mtc"
SAVED = REPO / "asim_core" / "work" / "asim1_legacy"
HARNESS = REPO / "asim_core" / "harness"


def _asim1():
    return pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")


# --- the runner: a step whose outputs are known once it has run ---------------------------------------


def _store():
    return Store([Table("households", np.array([1, 2, 3]), "household_id", {"size": np.array([1, 2, 3])})])


def _dynamic(columns):
    """A step like a bridged one: reads everything, writes whole tables it decides on when it runs."""

    def run(ctx):
        df = ctx.table_frame("households")
        for c in columns:
            df[c] = df["size"] * 10
        return {"households": Table.from_pandas("households", df)}

    return Component(name="ext_step", run=run, resolve_needs=lambda available: {t: sorted(c) for t, c in
                                                                                 available.items()},
                     dynamic=True)


def _reader(column):
    return Component(name="reader", needs={"households": [column]},
                     provides={"households": ["twice"]},
                     run=lambda ctx: {"households": {"twice": ctx.column("households", column) * 2}})


def test_inputs_after_a_dynamic_step_are_checked_once_it_has_run(tmp_path):
    store = _store()
    runner = Runner([_dynamic(["made"]), _reader("made")], tmp_path, save_outputs=False)
    runner.run(["ext_step", "reader"], store)
    assert list(store["households"]["twice"]) == [20, 40, 60]


def test_a_step_whose_outputs_depend_on_its_inputs_waits_for_a_dynamic_step(tmp_path):
    """A later step that works out what it writes from its inputs (resolve_provides after resolve_needs,
    as write_trip_matrices) isn't asked before the dynamic step has made those inputs."""
    from asim_core.component import MissingInputError

    state = {}

    def needs(available):
        if "made" not in available.get("households", set()):
            raise MissingInputError("households need 'made'")
        state["writes"] = ["twice"]
        return {"households": ["made"]}

    later = Component(name="reader", resolve_needs=needs, resolve_provides=lambda available: {"households": state["writes"]},
                      run=lambda ctx: {"households": {"twice": ctx.column("households", "made") * 2}})
    store = _store()
    Runner([_dynamic(["made"]), later], tmp_path, save_outputs=False).run(["ext_step", "reader"], store)
    assert list(store["households"]["twice"]) == [20, 40, 60]


def test_a_missing_input_after_a_dynamic_step_still_stops_the_run(tmp_path):
    runner = Runner([_dynamic(["other"]), _reader("made")], tmp_path, save_outputs=False)
    with pytest.raises(StartupCheckError, match="households..'made'"):
        runner.run(["ext_step", "reader"], _store())


def test_a_missing_input_before_any_dynamic_step_stops_the_run_at_startup(tmp_path):
    runner = Runner([_reader("made"), _dynamic(["made"])], tmp_path, save_outputs=False)
    with pytest.raises(StartupCheckError):
        runner.run(["reader", "ext_step"], _store())


# --- the bridge -------------------------------------------------------------------------------------------


def test_run_history_steps_are_never_bridged():
    from asim_core.bridge import BridgeError, BridgeSpec, bridged_step

    for step in ("write_tables", "write_data_dictionary", "track_skim_usage"):
        with pytest.raises(BridgeError, match="always"):
            bridged_step(step, BridgeSpec(configs=("configs",), data_dirs=("data",)))


def test_unbuilt_and_named_steps_are_bridged():
    """A step asim_core doesn't have, and one named to run in 1.x, become bridged steps; the rest stay."""
    from asim_core.bridge import BridgeSpec
    from asim_core.model import build_steps

    spec = BridgeSpec(configs=(str(MTC / "configs"),), data_dirs=(str(MTC / "data"),), steps=("free_parking",))
    steps = {c.name: c for c in build_steps([MTC / "configs"], [MTC / "data"], 100, bridge=spec,
                                            models=["initialize_landuse", "free_parking", "a_regions_own_step"])}
    assert not steps["initialize_landuse"].dynamic
    assert steps["free_parking"].info["reason"] == "named to run in 1.x"
    assert steps["a_regions_own_step"].info["reason"] == "not in asim_core"


@pytest.mark.parametrize("step", ["cdap_simulate", "mandatory_tour_frequency"])
def test_a_bridged_step_draws_1x_random_numbers(step, tmp_path):
    """1.x's step through the bridge, on the tables 1.x had before it: the tables 1.x wrote, exactly."""
    _asim1()
    if not (SAVED / "final_trips.csv").exists():
        pytest.skip("needs 1.x's saved MTC run (asim_core/work/asim1_legacy)")
    from asim_core.asim1 import Asim1State
    from asim_core.bridge import Asim1Bridge, BridgeSpec

    saved = Asim1State(SAVED)
    before = saved.previous_step(step)
    bridge = Asim1Bridge(BridgeSpec(configs=(str(MTC / "configs"),), data_dirs=(str(MTC / "data"),),
                                    output_dir=str(tmp_path)))
    changed, dropped = bridge.run(step, {t: saved.read(t, before) for t in saved.tables_at(before)})
    assert sorted(changed) == sorted(saved.written_at(step)) and not dropped
    for table in changed:
        ref = saved.read(table, step)
        pd.testing.assert_frame_equal(changed[table][ref.columns].sort_index(), ref.sort_index(),
                                      check_dtype=False, check_categorical=False)


# --- whole runs from the command line ---------------------------------------------------------------------


def _run_cli(*args, cwd=REPO):
    return subprocess.run([sys.executable, "-m", "asim_core", *map(str, args)], cwd=cwd, capture_output=True,
                          text=True)


def _compare(ours, theirs):
    sys.path.insert(0, str(HARNESS))
    from compare_outputs import compare_output_files

    files = compare_output_files(Path(ours), Path(theirs))
    return [f for f in files if f[1] != "exact"], len(files)


def _saved_run():
    _asim1()
    if not (SAVED / "final_trips.csv").exists():
        pytest.skip("needs 1.x's saved MTC run (asim_core/work/asim1_legacy)")


@pytest.mark.parametrize("bridge", [(), ("cdap_simulate", "trip_destination", "write_trip_matrices")],
                         ids=["asim_core", "three steps in 1.x"])
def test_run_command_gives_1x_files(bridge, tmp_path):
    """``asim_core run`` on MTC's example, from its folders as 1.x's ``activitysim run`` takes them: every
    output file 1.x's, with or without steps run in 1.x through the bridge."""
    _saved_run()
    named = [a for s in bridge for a in ("--bridge", s)]
    res = _run_cli("run", "-w", MTC, "-c", "configs", "-c", AS_1X, "-d", "data", "-o",
                   tmp_path / "out", *named)
    assert res.returncode == 0, res.stderr[-3000:]
    different, n = _compare(tmp_path / "out", SAVED)
    assert n >= 39 and not different, different


EXTENSION = '''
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


def test_a_regions_own_step_runs_from_its_extensions(tmp_path):
    """A region's own step, from its extensions folder (skims, a new land use column, random draws), in an
    asim_core run: the same output files as 1.x's run of the same model."""
    _asim1()
    import yaml

    from asim_core.spec.legacy import load_top_settings

    ext = tmp_path / "extensions"
    ext.mkdir()
    (ext / "__init__.py").write_text("from . import lot_connectivity  # noqa: F401\n", encoding="utf-8")
    (ext / "lot_connectivity.py").write_text(EXTENSION, encoding="utf-8")
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    models = list(load_top_settings([MTC / "configs"])["models"])
    models.insert(models.index("initialize_households") + 1, "lot_connectivity_check")
    (overlay / "settings.yaml").write_text(yaml.safe_dump({"inherit_settings": True, "models": models},
                                                          sort_keys=False), encoding="utf-8")
    common = ["-c", overlay, "-c", "configs", "-c", AS_1X, "-d", "data", "-e", ext]
    check = _run_cli("check", "-w", MTC, *common)
    assert check.returncode == 0 and "lot_connectivity_check" in check.stdout and "1 with 1.x's code" in check.stdout
    ours = _run_cli("run", "-w", MTC, *common, "-o", tmp_path / "asim_core")
    assert ours.returncode == 0, ours.stderr[-3000:]
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *map(str, common), "-o",
                             str(tmp_path / "asim1")], cwd=MTC, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    assert "lot_min_dist" in pd.read_csv(tmp_path / "asim_core" / "final_land_use.csv", nrows=1).columns
    different, n = _compare(tmp_path / "asim_core", tmp_path / "asim1")
    assert n >= 39 and not different, different


def test_steps_1x_syncs_across_processes_are_not_bridged_in_worker_processes(tmp_path):
    """Shadow-priced location choice through the bridge in worker processes would see each process's
    households alone (1.x adds up every process's choices): check says it can't run, run stops before
    starting; in one process it runs with 1.x's code."""
    _asim1()
    test_configs = tmp_path / "configs_test"
    test_configs.mkdir()
    (test_configs / "settings.yaml").write_text("inherit_settings: True\nuse_shadow_pricing: True\n",
                                                encoding="utf-8")
    model = ["-w", MTC, "-c", test_configs, "-c", "configs_mp", "-c", "configs", "-c", AS_1X, "-d", "data",
             "--bridge", "workplace_location"]
    res = _run_cli("check", *model, "--out", tmp_path / "check.txt")
    assert res.returncode == 1
    report = (tmp_path / "check.txt").read_text(encoding="utf-8")
    assert "workplace_location" in report and "shadow pricing" in report and "can't run" in report
    res = _run_cli("run", *model, "-o", tmp_path / "out")
    assert res.returncode != 0 and "shadow pricing" in res.stderr
    one = tmp_path / "configs_one"
    one.mkdir()
    (one / "settings.yaml").write_text("inherit_settings: True\nmultiprocess: False\n", encoding="utf-8")
    res = _run_cli("check", "-w", MTC, "-c", one, *model[2:])
    assert res.returncode == 0, res.stdout
    assert "1.x (bridge)" in res.stdout


def test_another_settings_file_as_1x(tmp_path):
    """1.x's ``-s``: the run's settings from another file, and all it inherits from (settings.yaml by name, in
    more than one configs folder), in asim_core's steps and in those run with 1.x's code."""
    _asim1()
    overlay = tmp_path / "configs"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text("inherit_settings: True\nhouseholds_sample_size: 50\n", encoding="utf-8")
    (overlay / "settings_short.yaml").write_text(yaml.safe_dump({
        "inherit_settings": "settings.yaml", "rng_base_seed": 7,
        "models": ["initialize_landuse", "initialize_households", "compute_accessibility", "school_location",
                   "workplace_location", "auto_ownership_simulate", "write_tables"],
        "output_tables": {"prefix": "short_", "action": "include", "tables": ["households", "persons"]}}),
        encoding="utf-8")
    common = ["-c", overlay, "-c", "configs", "-c", AS_1X, "-d", "data", "-s", "settings_short"]  # (1.x adds .yaml)
    check = _run_cli("check", "-w", MTC, *common, "--no-input-checks")
    assert check.returncode == 0 and "7 steps: 7 in asim_core" in check.stdout, check.stdout + check.stderr
    for name, more in [("ours", ()), ("bridged", ("--bridge", "auto_ownership_simulate"))]:
        res = _run_cli("run", "-w", MTC, *common, *more, "-o", tmp_path / name)
        assert res.returncode == 0, res.stderr[-3000:]
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *map(str, common), "-o",
                             str(tmp_path / "asim1")], cwd=MTC, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    for table in ("households", "persons"):
        want = (tmp_path / "asim1" / f"short_{table}.csv").read_bytes()
        assert len(want.splitlines()) > 50
        for name in ("ours", "bridged"):
            assert (tmp_path / name / f"short_{table}.csv").read_bytes() == want, (name, table)
    res = _run_cli("run", "-w", MTC, "-c", overlay, "-s", "settings_none.yaml", "-o", tmp_path / "none")
    assert res.returncode != 0 and "settings file 'settings_none.yaml' not found" in res.stderr
    assert "Traceback" not in res.stderr


def test_every_steps_formula_problems_are_reported_together(tmp_path):
    """Steps whose formulas or settings can't be taken (ValueError, NotImplementedError) are all listed at
    startup, not one per run."""

    def failing(name, err):
        def needs(available):
            raise err
        return Component(name=name, resolve_needs=needs, run=lambda ctx: {})

    runner = Runner([failing("first", ValueError("a formula it can't take")),
                     failing("second", NotImplementedError("a setting not supported yet"))], tmp_path,
                    save_outputs=False)
    with pytest.raises(StartupCheckError) as err:
        runner.run(["first", "second"], _store())
    assert "first: ValueError: a formula" in str(err.value) and "second: NotImplementedError" in str(err.value)


def test_run_traces_the_origin_of_trace_od(tmp_path):
    """1.x's trace_od setting: asim_core run writes compute_accessibility's values for that origin, every
    destination, each formula's value."""
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text("inherit_settings: True\ntrace_od: [5, 11]\n", encoding="utf-8")
    res = _run_cli("run", "-w", MTC, "-c", overlay, "-c", "configs", "-c", AS_1X, "-d", "data", "-o",
                   tmp_path / "out")
    assert res.returncode == 0, res.stderr[-3000:]
    trace = pd.read_csv(tmp_path / "out" / "asim_core" / "trace" / "compute_accessibility.origin_5.csv")
    assert set(trace.origin) == {5} and 11 in set(trace.destination) and "_auPkTime" in trace.columns
