"""
1.x's skip_failed_choices (skipped.py): a household with a failed choice is set aside, dropped from every
table after the step and kept in households_skipped, up to fraction_of_failed_choices_allowed. Made-up steps.
"""

import numpy as np
import pandas as pd
import pytest

from asim_core.component import Component
from asim_core.runner import Runner
from asim_core.store import Store, Table


def _store(n_households=10, sample_rate=None):
    hh_ids = np.arange(1, n_households + 1)
    hh = {"income": hh_ids * 1000}
    if sample_rate is not None:
        hh["sample_rate"] = np.asarray(sample_rate, dtype=float)
    households = Table("households", hh_ids, "household_id", hh)
    skipped = Table("households_skipped", hh_ids[:0], "household_id",
                    {c: np.asarray(v)[:0] for c, v in hh.items()})
    person_hh = np.repeat(hh_ids, 2)
    persons = Table("persons", np.arange(101, 101 + len(person_hh)), "person_id", {"household_id": person_hh})
    land_use = Table("land_use", np.array([1, 2]), "zone_id", {"area": np.array([1.0, 2.0])})
    return Store([land_use, households, skipped, persons])


def _failing(fail_households):
    """A step that writes a column for every person and finds the given households' choices failed."""

    def run(ctx):
        ids = ctx.ids("persons")
        hh = np.asarray(ctx.column("persons", "household_id"))
        bad = np.isin(hh, fail_households)
        if bad.any():
            ctx.failed_choices(f"made_up: {int(bad.sum())} persons have no usable probabilities",
                               table="persons", ids=ids[bad])
        return {"persons": {"made_up": np.where(bad, -99, 1)}}

    return Component(name="made_up", run=run, needs={"persons": ["household_id"]},
                     provides={"persons": ["made_up"]})


def test_failed_households_are_dropped_and_kept_aside(tmp_path):
    store = _store()
    runner = Runner([_failing([3])], tmp_path, save_outputs=False, skip_failed_choices=True,
                    fraction_of_failed_choices_allowed=0.2)
    runner.run(["made_up"], store)
    assert 3 not in store["households"].index and len(store["households"]) == 9
    assert not np.isin(store["persons"]["household_id"], [3]).any() and len(store["persons"]) == 18
    assert list(store["households_skipped"].index) == [3]
    assert np.asarray(store["households_skipped"]["income"]).tolist() == [3000]
    assert (np.asarray(store["persons"]["made_up"]) == 1).all()  # the failed rows went with their household
    assert len(store["land_use"]) == 2  # tables without households untouched
    assert runner.skipped.by_step == {"made_up": [3]}
    assert "households_skipped" in runner.history[-1].tables  # saved again at this step, as 1.x


def test_without_skipping_the_step_stops(tmp_path):
    runner = Runner([_failing([3])], tmp_path, save_outputs=False, skip_failed_choices=False)
    with pytest.raises(ValueError, match="no usable probabilities"):
        runner.run(["made_up"], _store())


def test_too_many_skipped_households_stop_the_run_as_1x(tmp_path):
    runner = Runner([_failing([3])], tmp_path, save_outputs=False, skip_failed_choices=True,
                    fraction_of_failed_choices_allowed=0.05)
    with pytest.raises(RuntimeError, match=r"Too many households skipped: 10\.00% exceeds the allowed threshold "
                                           r"of 5\.00%"):
        runner.run(["made_up"], _store())


def test_the_share_is_weighted_by_sample_rate_as_1x(tmp_path):
    # household 3 stands for 10 households (rate 0.1), the 9 others for 1 each: 10 of 19 weighted
    rates = [1.0] * 10
    rates[2] = 0.1
    runner = Runner([_failing([3])], tmp_path, save_outputs=False, skip_failed_choices=True,
                    fraction_of_failed_choices_allowed=0.5)
    with pytest.raises(RuntimeError, match=r"Too many weighted households skipped: 52\.63%"):
        runner.run(["made_up"], _store(sample_rate=rates))


def test_households_skipped_keeps_the_columns_both_tables_have(tmp_path):
    """1.x: pd.concat([households_skipped, newly skipped], join='inner')."""
    store = _store()
    hh = store["households"]
    hh.set_column("auto_ownership", np.arange(len(hh)))  # a column households_skipped (made earlier) hasn't
    Runner([_failing([5])], tmp_path, save_outputs=False, skip_failed_choices=True,
           fraction_of_failed_choices_allowed=0.2).run(["made_up"], store)
    assert store["households_skipped"].column_names == ["income"]
    assert "auto_ownership" in store["households"].column_names


def test_a_skim_free_household_lookup_for_tables_without_the_column(tmp_path):
    """A failed row of a table without household_id can't be traced to a household: the step stops."""
    store = Store([Table("households", np.array([1]), "household_id", {"x": np.array([1])}),
                   Table("zones", np.array([7]), "zone_id", {"y": np.array([0])})])

    def run(ctx):
        ctx.failed_choices("made_up: a zone failed", table="zones", ids=np.array([7]))
        return {}

    comp = Component(name="made_up", run=run, needs={"zones": ["y"]}, provides={})
    with pytest.raises(ValueError, match="has no household_id"):
        Runner([comp], tmp_path, save_outputs=False, skip_failed_choices=True).run(["made_up"], store)


def test_households_skipped_pandas_concat_matches(tmp_path):
    """The table households_skipped becomes is exactly 1.x's pandas concat."""
    store = _store()
    before = store["households_skipped"].to_pandas()
    newly = store["households"].to_pandas().loc[[2, 7]]
    Runner([_failing([2, 7])], tmp_path, save_outputs=False, skip_failed_choices=True,
           fraction_of_failed_choices_allowed=0.5).run(["made_up"], store)
    pd.testing.assert_frame_equal(store["households_skipped"].to_pandas(),
                                  pd.concat([before, newly], join="inner"))


# --- against 1.x: MTC with some households' choices made impossible ------------------------------------


@pytest.mark.parametrize("folders", [["configs"], ["configs_mp", "configs"]], ids=["one process", "two processes"])
def test_skipped_households_as_1x(folders, tmp_path):
    """MTC with rows that make every alternative impossible for a few households, in auto ownership (a
    simple choice, by household) and workplace sampling (by person): the same households skipped, and every
    output file 1.x's (households_skipped among the checkpointed tables, the trip matrices' weights adjusted for
    them in one process; not in two, where 1.x writes them in a new process that skipped none)."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    mtc = repo / "activitysim" / "examples" / "prototype_mtc"
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text("inherit_settings: True\nhouseholds_sample_size: 2000\n"
                                           "fraction_of_failed_choices_allowed: 0.05\n", encoding="utf-8")

    def add(name, row):
        text = (mtc / "configs" / name).read_text(encoding="utf-8").rstrip("\n") + "\n" + row + "\n"
        (overlay / name).write_text(text, encoding="utf-8")

    add("auto_ownership.csv", "util_made_up_fail,made-up failure,@(df.index % 250 == 3)," + ",".join(["-999"] * 5))
    add("workplace_location_sample.csv", "util_made_up_fail,made-up failure,@(df.household_id % 257 == 11),-999")
    common = ["-c", str(overlay), *[a for f in folders for a in ("-c", f)],
              "-c", str(Path(__file__).parent / "as_1x"), "-d", "data"]
    ours = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(mtc), *common, "-o",
                           str(tmp_path / "asim_core")], capture_output=True, text=True)
    assert ours.returncode == 0, ours.stderr[-3000:]
    assert "households skipped" in ours.stderr
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *common, "-o", str(tmp_path / "asim1")],
                            cwd=mtc, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    from asim_core.output_compare import compare_output_files

    households = pd.read_csv(tmp_path / "asim_core" / "final_households.csv")
    assert len(households) == 2000 - 7  # 4 households in workplace location, 3 in auto ownership
    assert "households_skipped" in pd.read_csv(tmp_path / "asim_core" / "final_checkpoints.csv").columns
    rows = compare_output_files(tmp_path / "asim_core", tmp_path / "asim1")
    different = [r for r in rows if r[1] != "exact"]
    assert len(rows) >= 39 and not different, different


# --- failures 1.x records wrongly or can't skip (1.x findings #34) ----------------------------------------


def _mtc_failure_run(tmp_path, rows):
    import subprocess
    import sys
    from pathlib import Path

    mtc = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "prototype_mtc"
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text("inherit_settings: True\nhouseholds_sample_size: 2000\n"
                                           "fraction_of_failed_choices_allowed: 0.5\n", encoding="utf-8")
    for name, row in rows.items():
        text = (mtc / "configs" / name).read_text(encoding="utf-8").rstrip("\n") + "\n" + row + "\n"
        (overlay / name).write_text(text, encoding="utf-8")
    run = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(mtc), "-c", str(overlay), "-c",
                          "configs", "-c", str(Path(__file__).parent / "as_1x"), "-d", "data", "-o", str(tmp_path / "out")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    initial = set(pd.read_csv(mtc / "data" / "households.csv", usecols=["HHID"]).HHID)
    final = set(pd.read_csv(tmp_path / "out" / "final_households.csv", usecols=["household_id"]).household_id)
    return run.stderr, final, initial


def test_joint_tour_participants_failing_skipped(tmp_path):
    """1.x records these three households, then draws for their tours until it gives up (5,001 rounds);
    asim_core leaves their candidates out of the rounds and carries on without them."""
    log, final, _ = _mtc_failure_run(tmp_path, {
        "joint_tour_participation.csv": "util_made_up_fail,made-up failure,@(df.person_id % 31 == 4),-999,-999"})
    assert len(final) == 2000 - 3 and not {226800, 1402915, 701701} & final
    assert "joint_tour_participation 3" in log


def test_destination_and_mode_failures_skipped(tmp_path):
    """Failures in destination sampling and choice (by person; 1.x records person IDs for both) and in
    nested-logit mode choice (1.x stops re-running one for tracing): every failing chooser's household
    skipped, df.index in mode choice's formulas the rows' IDs (persons in location choice's logsums)."""
    fail = ",".join(["-999"] * 8)
    log, final, _ = _mtc_failure_run(tmp_path, {
        "non_mandatory_tour_destination_sample.csv": f"made-up failure (sample),@(df.person_id % 97 == 5),{fail}",
        "non_mandatory_tour_destination.csv": f"made-up failure (simulate),@(df.person_id % 89 == 7),{fail}",
        "tour_mode_choice.csv": "util_made_up_fail,made-up failure,@(df.index % 83 == 2)," + ",".join(["-999"] * 21)})
    assert len(final) == 2000 - 103
    assert {2760889, 659146, 1651161} & final == set()  # one sampling failure's, one choice failure's household
    assert "non_mandatory_tour_destination 47" in log
