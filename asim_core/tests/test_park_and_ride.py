"""
Park-and-ride (components/park_and_ride.py and the lot skims in
tour_mode_choice.py): the random draw IDs of lot choice, lot skim lookups for
rows without a lot, lot capacity with each resample strategy, and the steps
against saved ActivitySim 1.x runs of the park-and-ride test model (skipped
unless they exist; harness/make_pnr_example.py has the commands).
"""

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from asim_core.components.park_and_ride import ParkAndRideCapacity, draw_ids
from asim_core.components.tour_mode_choice import MODE_WRAPPERS, SkimLookup, lot_positions
from asim_core.processes import ONE_PROCESS
from asim_core.skims import ZonePairs

REPO = Path(__file__).resolve().parents[2]
AS_1X = Path(__file__).parent / "as_1x"  # a day_state.yaml that turns nothing on
WORK = REPO / "asim_core/work/pnr"
MTC = REPO / "activitysim/examples/prototype_mtc/configs"
RANDOM = REPO / "asim_core/configs/park_and_ride/mtc_random"


def test_draw_ids_are_the_choosers_own_when_all_different():
    ids, temp = draw_ids([7, 3, 9])
    assert ids.tolist() == [7, 3, 9] and not temp


def test_draw_ids_number_repeated_rows_as_1x():
    # 1.x: ID times the most rows of one ID rounded up to tens, plus the row's number among its ID's rows
    ids, temp = draw_ids([5, 5, 7, 5])
    assert temp and ids.tolist() == [50, 51, 70, 52]
    ids, _ = draw_ids([5, 5, 7, 5], most=12)  # the call's most rows of one ID, given by the caller
    assert ids.tolist() == [100, 101, 140, 102]
    ids, temp = draw_ids([5, 7], most=3)  # these rows are unique, the call's aren't
    assert temp and ids.tolist() == [50, 70]


class _Skims:
    """A context with one skim, ``DIST`` (from * 10 + to), for SkimLookup."""

    def zone_pairs(self, o, d):
        return ZonePairs(o, d, 4)

    def skim(self, name, pairs, by_period=None):
        return (pairs.orig * 10 + pairs.dest).astype(np.float32)

    def skim_positions(self, zones):
        return np.asarray(zones, dtype=np.intp) - 1


def test_lot_skims_are_nan_for_rows_without_a_lot():
    ctx = _Skims()
    lot, none = lot_positions(ctx, np.array([3, -1, 2.0]))
    assert lot.tolist() == [2, 0, 1] and none.tolist() == [False, True, False]
    s = SkimLookup(ctx, SimpleNamespace(unique_labels=["AM"]), np.array([0, 1, 2]), np.array([3, 3, 3]), {},
                   wrappers=MODE_WRAPPERS, zones={"orig": np.array([0, 1, 2]), "dest": np.array([3, 3, 3]),
                                                  "lot": lot}, missing={"lot": none})
    ol = s("ol_skims", "DIST")
    assert ol.dtype == np.float32 and ol[0] == 2 and np.isnan(ol[1]) and ol[2] == 21  # orig -> lot
    assert s("ld_skims", "DIST")[[0, 2]].tolist() == [23, 13] and np.isnan(s("ld_skims", "DIST")[1])
    assert s("od_skims", "DIST").tolist() == [3, 13, 23]  # no lot in it: every row


class _Lots:
    """The settings ParkAndRideCapacity reads, and a context with three lots."""

    def __init__(self, strategy, spaces=(2, 5, 0), rate=1.0, rands=None):
        self.lc = SimpleNamespace(spaces="pnr_spaces", pnr_modes=["DRIVE_LOC"], tolerance=0.95,
                                  strategy=strategy, trace_capacities=True, settings_file="x.yaml")
        land_use = {"pnr_spaces": np.asarray(spaces, dtype=np.float64)}
        households = {"sample_rate": np.array([rate, rate, 0.5])}
        rands = rands or {}
        self.drawn = []

        def uniform(channel, ids):
            self.drawn += [(channel, int(i)) for i in ids]
            return np.array([[rands[i]] for i in ids])

        self.ctx = SimpleNamespace(
            ids=lambda t: np.array([4, 8, 11]),
            column=lambda t, c: (land_use if t == "land_use" else households)[c],
            processes=ONE_PROCESS,
            random=SimpleNamespace(uniform=uniform),
            # 1.x's make_choices on [1 - rate, rate]: the second once the draw reaches the first
            engine=SimpleNamespace(choose=lambda p, r: (r.reshape(-1) >= p[:, 0]).astype(np.int64)),
        )


def test_latest_departures_choose_again_at_a_lot_over_capacity(tmp_path):
    t = _Lots("latest")
    cap = ParkAndRideCapacity(t.lc, t.ctx)
    assert cap.capacity.tolist() == [2, 5, 0]
    ids = np.arange(1, 9)
    modes = ["DRIVE_LOC"] * 6 + ["WALK", "DRIVE_LOC"]
    lots = [4, 4, 4, 4, 4, 4, 4, 8]
    starts = [10, 12, 12, 9, 15, 8, 20, 10]
    cap.set_choices(t.ctx, ids, modes, lots, starts)
    assert cap.occupancy.tolist() == [6, 1, 0]  # the WALK tour isn't at the lot
    again = cap.select_new_choosers(t.ctx, ids, tmp_path)
    # lot 4 is 4 over: its latest departures (15, 12, 12, then 10), the same time by tour ID
    assert ids[again].tolist() == [1, 2, 3, 5]
    assert cap.capacitated.tolist() == [4] and cap.occupancy.tolist() == [2, 1, 0]
    snap = pd.read_csv(tmp_path / "pnr_capacity_snapshot_i0.csv", index_col=0)
    assert snap.loc["4", "over_by_i0"] == 4 and snap.loc["Total", "pnr_capacity_i0"] == 7  # lots with spaces


def test_capacity_scales_spaces_by_the_most_common_sample_rate():
    t = _Lots("latest", spaces=(3, 5, 0), rate=0.25)
    assert ParkAndRideCapacity(t.lc, t.ctx).capacity.tolist() == [1, 2, 0]  # ceil(spaces * 0.25)


def test_random_draws_for_every_tour_at_a_full_lot(tmp_path):
    rands = {1: 0.1, 2: 0.6, 3: 0.9, 4: 0.7, 5: 0.99}
    t = _Lots("random", spaces=(2, 1, 0), rands=rands)
    cap = ParkAndRideCapacity(t.lc, t.ctx)
    ids = np.array([1, 2, 3, 4, 5])
    cap.set_choices(t.ctx, ids, ["DRIVE_LOC"] * 5, [4, 4, 4, 4, 8], [9] * 5)
    again = cap.select_new_choosers(t.ctx, ids, None)
    # lot 4: 4 at 2 spaces, each chooses again with chance (4 - 2) / 4; lot 8 is full but not over:
    # its tour still draws (chance 0), as 1.x
    assert ids[again].tolist() == [2, 3, 4]
    assert sorted(t.drawn) == [("tours", i) for i in (1, 2, 3, 4, 5)]
    assert cap.capacitated.tolist() == [4, 8] and cap.occupancy.tolist() == [1, 1, 0]


def _skims(tmp_path):
    pytest.importorskip("tables")
    from asim_core.skims import import_omx

    return import_omx(REPO / "activitysim/examples/prototype_mtc/data/skims.omx", tmp_path / "skims")


STEPS = ["park_and_ride_lot_choice", "tour_mode_choice_simulate", "atwork_subtour_mode_choice"]


@pytest.mark.parametrize("variant,step", [("latest", s) for s in STEPS + [
    "workplace_location", "non_mandatory_tour_destination", "mandatory_tour_scheduling"]]
    + [("random", s) for s in STEPS])
def test_steps_match_1x_exactly(variant, step, tmp_path):
    """Each step from 1.x's state before it: its columns, and tour mode choice's capacity
    snapshots (1.x's trace files). Lots in the logsums of location, destination and scheduling."""
    run = WORK / f"asim1_{variant}"
    if not (run / "pipeline.parquetpipeline").exists():
        pytest.skip(f"no 1.x run {run.name}")
    from asim_core.asim1 import Asim1State
    from asim_core.compare import compare_column
    from asim_core.model import build_steps
    from asim_core.runner import Runner

    skims = _skims(tmp_path)
    configs = ([RANDOM] if variant == "random" else []) + [WORK / "configs", MTC]
    not_built: dict = {}
    (comp,) = build_steps(configs, [WORK / "data"], households_sample_size=0, not_built=not_built, only={step})
    st = Asim1State(run / "pipeline.parquetpipeline")
    store = st.load_store(st.previous_step(step))
    Runner([comp], tmp_path / "run", skims=skims).run([step], store)
    for table, cols in comp.provides.items():
        ref = st.read(table, step)
        for col in cols:
            result = compare_column(step, store[table], col, ref[col])
            assert result.status == "exact", result
    if step == "tour_mode_choice_simulate":
        theirs = {re.sub(r"-[0-9a-f]{6}\.csv$", ".csv", p.name): p
                  for p in (run / "trace").glob("pnr_capacity_snapshot_*")}
        ours = {p.name: p for p in (tmp_path / "run" / "output" / "trace").glob("pnr_capacity_snapshot_*")}
        assert set(ours) == set(theirs) and ours
        for name, path in theirs.items():
            assert ours[name].read_bytes() == path.read_bytes()


def test_logsum_preprocessor_sees_the_lot_column_as_1x(tmp_path):
    """Where logsums choose park-and-ride lots (include_pnr_for_logsums), 1.x adds pnr_zone_id to the
    choosers before the preprocessor runs, so a column test on it is True there. The park-and-ride test
    model with a preprocessor row that depends on it, against activitysim run: every output file 1.x's."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    if not (WORK / "configs" / "tour_mode_choice.yaml").exists():
        pytest.skip("no park-and-ride test model (harness/make_pnr_example.py)")
    import subprocess
    import sys

    mtc = REPO / "activitysim/examples/prototype_mtc"
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    pre = "tour_mode_choice_annotate_choosers_preprocessor.csv"
    text = (MTC / pre).read_text(encoding="utf-8").rstrip("\n")
    (overlay / pre).write_text(text + "\n,ivot,\"ivot * (1.0 if 'pnr_zone_id' in df.columns else 3.0)\"\n",
                               encoding="utf-8")
    common = ["-c", str(overlay), "-c", str(WORK / "configs"), "-c", "configs", "-c", str(AS_1X), "-d",
              str(WORK / "data")]
    ours = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(mtc), *common, "-o",
                           str(tmp_path / "asim_core")], capture_output=True, text=True)
    assert ours.returncode == 0, ours.stderr[-3000:]
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *common, "-o", str(tmp_path / "asim1")],
                            cwd=mtc, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    sys.path.insert(0, str(REPO / "asim_core" / "harness"))
    from compare_outputs import compare_output_files

    rows = compare_output_files(tmp_path / "asim_core", tmp_path / "asim1")
    different = [r for r in rows if r[1] != "exact"]
    assert len(rows) >= 39 and not different, different


# --- a region's own lot choice, written for asim_core (extensions/asim_core_steps) ------------------------

# A made-up region step, as 1.x's extensions write it: 1.x's run_park_and_ride_lot_choice with the
# step's own settings file and output column, and a land use column of the zones transit reaches from a lot
_EXT_1X = '''
import numpy as np
import pandas as pd
from activitysim.abm.models.park_and_ride_lot_choice import (
    ParkAndRideLotChoiceSettings,
    run_park_and_ride_lot_choice,
)
from activitysim.core import los, workflow


def _settings(state):
    return ParkAndRideLotChoiceSettings.read_settings_file(state.filesystem, "made_up_lot_choice.yaml")


@workflow.step
def made_up_lot_reach(state: workflow.State, land_use: pd.DataFrame, network_los: los.Network_LOS) -> None:
    s = _settings(state)
    skim_dict = network_los.get_default_skim_dict()
    lots = land_use[land_use[s.LANDUSE_PNR_SPACES_COLUMN] > 0].index.values
    reach = np.zeros(len(land_use), dtype=bool)
    for name in s.TRANSIT_SKIMS_FOR_ELIGIBILITY:
        key = tuple(name.split("__"))
        for i, dest in enumerate(land_use.index.values):
            reach[i] |= bool((skim_dict.lookup(lots, np.full(len(lots), dest), key) > 0).any())
    land_use[s.LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST] = reach
    state.add_table("land_use", land_use)


@workflow.step
def made_up_lot_choice(state: workflow.State, tours: pd.DataFrame, tours_merged: pd.DataFrame,
                       land_use: pd.DataFrame, network_los: los.Network_LOS) -> None:
    choices = run_park_and_ride_lot_choice(state, choosers=tours_merged, land_use=land_use, network_los=network_los,
                                           model_settings=_settings(state), trace_label="made_up_lot_choice")
    tours["made_up_zone_id"] = choices.reindex(tours.index, fill_value=-1)
    state.add_table("tours", tours)
'''

# the same steps written for asim_core: asim_core's lot choice under the step's name and column
_EXT_ASIM_CORE = '''
from asim_core.component import SKIMS, Component
from asim_core.components.park_and_ride import LotChoice, park_and_ride_lot_choice
from asim_core.extension import step


@step("made_up_lot_reach")
def made_up_lot_reach(model):
    lc = LotChoice(model.configs, "made_up_lot_choice.yaml", name="made_up_lot_reach")

    def run(ctx):
        return {"land_use": {lc.eligible_col: lc.transit_reachable(ctx, ctx.ids("land_use"))}}

    return Component(name="made_up_lot_reach", run=run,
                     needs={"land_use": [lc.spaces], SKIMS: sorted(lc.eligibility_skims)},
                     provides={"land_use": [lc.eligible_col]})


@step("made_up_lot_choice")
def made_up_lot_choice(model):
    return park_and_ride_lot_choice(model.configs, "made_up_lot_choice.yaml", name="made_up_lot_choice",
                                    column="made_up_zone_id")
'''


@pytest.mark.parametrize("lots", ["some lots", "no lots"])
def test_region_lot_choice_under_its_own_name(lots, tmp_path):
    """A region's step that runs 1.x's lot choice with its own settings and column, and one that marks the
    zones transit reaches from a lot, written for asim_core with park_and_ride_lot_choice(name=, column=)
    and LotChoice.transit_reachable: every output file the same as with the 1.x code (asim_core verify).
    With no lots, no zone is reached, and every tour gets -1, as in 1.x."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    if not (WORK / "configs" / "settings.yaml").exists():
        pytest.skip("no park-and-ride test model (harness/make_pnr_example.py)")
    import shutil

    import yaml

    from asim_core.extension import verify_steps

    data = tmp_path / "data"
    shutil.copytree(WORK / "data", data)
    lu = pd.read_csv(data / "land_use.csv")
    lu["made_up_spaces"] = lu.pnr_spaces if lots == "some lots" else 0
    lu.to_csv(data / "land_use.csv", index=False)
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    settings = yaml.safe_load((WORK / "configs" / "settings.yaml").read_text(encoding="utf-8"))
    for t in settings["input_table_list"]:
        if t["tablename"] == "land_use":
            t["keep_columns"].append("made_up_spaces")
    models = settings["models"]
    models.insert(models.index("initialize_landuse") + 1, "made_up_lot_reach")
    models.insert(models.index("park_and_ride_lot_choice") + 1, "made_up_lot_choice")
    (overlay / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    lot_settings = yaml.safe_load((WORK / "configs" / "park_and_ride_lot_choice.yaml").read_text(encoding="utf-8"))
    for key in ("ITERATE_WITH_TOUR_MODE_CHOICE", "PARK_AND_RIDE_MODES", "TRACE_PNR_CAPACITIES_PER_ITERATION"):
        lot_settings.pop(key, None)
    lot_settings.update(LANDUSE_PNR_SPACES_COLUMN="made_up_spaces", LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST="made_up_reach",
                        TRANSIT_SKIMS_FOR_ELIGIBILITY=["WLK_LOC_WLK_TOTIVT__AM", "WLK_LOC_WLK_TOTIVT__MD"],
                        ALLOW_ZERO_PROBS=False)
    (overlay / "made_up_lot_choice.yaml").write_text(yaml.safe_dump(lot_settings), encoding="utf-8")
    ext = tmp_path / "extensions"
    ext.mkdir()
    (ext / "__init__.py").write_text(_EXT_1X, encoding="utf-8")
    (ext / "asim_core_steps.py").write_text(_EXT_ASIM_CORE, encoding="utf-8")
    mtc = REPO / "activitysim/examples/prototype_mtc"
    result = verify_steps(["-w", str(mtc), "-c", str(overlay), "-c", str(WORK / "configs"), "-c", "configs",
                           "-c", str(AS_1X), "-d", str(data), "-e", str(ext)], tmp_path / "verify", ext=[ext], models=models)
    assert result.steps == ["made_up_lot_reach", "made_up_lot_choice"]
    assert result.same, result.report()
    tours = pd.read_csv(result.runs["asim_core_steps"] / "final_tours.csv")
    chosen = tours.made_up_zone_id >= 0
    assert chosen.any() if lots == "some lots" else not chosen.any()


@pytest.mark.parametrize("step", ["park_and_ride_lot_choice", "workplace_location"])
def test_lot_choice_in_small_blocks_matches_1x(step, monkeypatch, tmp_path):
    """Lot choice evaluates its choosers a block at a time (LOT_ROWS chooser and lot pairs): one or two
    choosers per block still give 1.x's choices, in the step and in location choice's logsums."""
    import asim_core.components.park_and_ride as pr

    monkeypatch.setattr(pr, "LOT_ROWS", 7)
    test_steps_match_1x_exactly("latest", step, tmp_path)
