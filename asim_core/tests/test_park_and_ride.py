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
    common = ["-c", str(overlay), "-c", str(WORK / "configs"), "-c", "configs", "-d", str(WORK / "data")]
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
