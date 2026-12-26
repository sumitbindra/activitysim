"""Checkpoints (checkpoints.py): the tables kept after each step, and runs that resume from them."""

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from asim_core import cli
from asim_core.checkpoints import Checkpoints, changed
from asim_core.component import Component, StepRecord
from asim_core.model_run import ModelRun, Point
from asim_core.multiprocess import dealt, slice_rules, split_store
from asim_core.output_compare import compare_output_files
from asim_core.skipped import SkippedHouseholds
from asim_core.store import Store, Table

MTC = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "prototype_mtc"


def _store() -> Store:
    ids = np.array([11, 12, 13])
    mixed = np.empty(3, dtype=object)
    mixed[:] = ["a", None, np.nan]
    return Store([Table("households", ids, "household_id", {
        "income": np.array([1.5, np.nan, 3], dtype=np.float32), "size": np.array([1, 2, 3], dtype=np.int8),
        "kind": pd.Categorical(["b", "a", "b"], categories=["c", "b", "a"], ordered=True),
        "name": np.array(["x", "y", "z"], dtype=object), "mixed": mixed,
        "count": np.array([1, 2, 3], dtype=object)}),
        Table("none", np.array([], dtype=np.int64), "id", {})])


def _same(a: Store, b: Store) -> None:
    assert list(a.tables) == list(b.tables)
    for name, t in a.tables.items():
        u = b[name]
        assert (t.index_name, t.column_names) == (u.index_name, u.column_names)
        assert t.index.dtype == u.index.dtype and (t.index == u.index).all()
        for c in t.column_names:
            assert type(t[c]) is type(u[c]) and t[c].dtype == u[c].dtype, c
            pd.testing.assert_series_equal(pd.Series(t[c]), pd.Series(u[c]))
            if t[c].dtype == object:
                assert [type(v) for v in t[c]] == [type(v) for v in u[c]], c


def test_tables_come_back_as_they_were(tmp_path):
    store, kept = _store(), Checkpoints(tmp_path / "kept")
    kept.save("first", store, [], None)
    store["households"].set_column("size", np.array([4, 5, 6], dtype=np.int8))
    store["households"].drop_column("income")
    kept.save("second", store, [], None)
    step, loaded, history, _ = Checkpoints(tmp_path / "kept").load("_", SkippedHouseholds())
    assert (step, history) == ("second", [])
    _same(store, loaded)
    _same(_store(), Checkpoints(tmp_path / "kept").load("first", SkippedHouseholds())[1])
    assert Checkpoints(tmp_path / "kept").names() == ["first"]  # the later one is forgotten, as in 1.x
    assert not (tmp_path / "kept" / "02_second").exists()


def test_a_column_is_written_once(tmp_path):
    store, kept = _store(), Checkpoints(tmp_path / "kept")
    kept.save("first", store, [], None)
    kept.save("same", store.copy(), [], None)
    assert not list((tmp_path / "kept" / "02_same").iterdir())
    store["households"].set_column("new", np.arange(3))
    kept.save("third", store, [], None)
    assert pd.read_parquet(tmp_path / "kept" / "03_third" / "households.parquet").columns.tolist() == ["new"]
    rows = store["households"].to_pandas().iloc[:2]
    store.add(Table.from_pandas("households", rows))  # other rows: the whole table again
    kept.save("fourth", store, [], None)
    assert len(pd.read_parquet(tmp_path / "kept" / "04_fourth" / "households.parquet")) == 2
    _same(store, Checkpoints(tmp_path / "kept").load("fourth", SkippedHouseholds())[1])


def test_what_two_runs_dont_have_the_same(tmp_path):
    now = datetime(2026, 1, 1)
    history = [StepRecord("first", now, {"households": ["income", "size"], "none": []}),
               StepRecord("second", now, {"households": ["income", "size", "kind", "name", "mixed", "count"]})]

    def left(name: str, change) -> dict:
        store = _store()
        change(store)
        Checkpoints(tmp_path / name).save("second", store, history, None)
        return changed(tmp_path / "one", tmp_path / name, "second")

    assert left("one", lambda store: None) == left("same", lambda store: None) == {}
    assert left("columns", lambda store: (store["households"].set_column("size", np.array([1, 2, 4], dtype=np.int8)),
                                          store["households"].drop_column("name"))) == {
        "households.size": "first", "households.name": "second"}
    more = Table("none", np.array([1]), "id", {})
    assert left("rows", lambda store: store.add(more)) == {"none": "first"}


def test_which_steps_are_kept(tmp_path):
    for steps, wanted in ((True, ["a", "b"]), (False, []), (["b"], ["b"])):
        kept = Checkpoints(tmp_path / "kept", steps)
        kept.start_over()
        for step in ("a", "b"):
            kept.save(step, _store(), [], None)
        assert kept.names() == wanted


def test_what_is_wrong_is_said(tmp_path):
    kept = Checkpoints(tmp_path / "kept")
    with pytest.raises(ValueError, match="there are no checkpoints in .*kept"):
        kept.load("a", SkippedHouseholds())
    kept.save("a", _store(), [], None)
    with pytest.raises(ValueError, match="no checkpoint of it in .*There are checkpoints of a$"):
        kept.load("b", SkippedHouseholds())


def test_numexpr_is_as_it_was(tmp_path):
    """A step can load a package that switches it off, and 8-bit formulas then give other values."""
    kept = Checkpoints(tmp_path / "kept")
    with pd.option_context("compute.use_numexpr", False):
        kept.save("a", _store(), [], None)
    with pd.option_context("compute.use_numexpr", True):
        kept.load("a", SkippedHouseholds())
        assert not pd.get_option("compute.use_numexpr")


# --- running from one -------------------------------------------------------------------------------------


def _adds(name: str, fails=None) -> Component:
    def run(ctx):
        if fails:
            ctx.failed_choices("none fits", table="households", ids=np.array([fails]))
        return {"households": {name: ctx.column("households", "size") + len(name)}}

    return Component(name, run, needs={"households": ["size"]}, provides={"households": [name]})


def test_history_and_skipped_households_go_on(tmp_path):
    steps = {"one": _adds("one", fails=12), "two": _adds("two"), "three": _adds("three")}

    def model(folder):
        return ModelRun(list(steps), lambda s: steps, steps, tmp_path / "run", tmp_path / "output",
                        fraction_of_failed_choices_allowed=0.5, checkpoints=Checkpoints(folder))

    first = model(tmp_path / "kept")
    store = _store()
    store.tables.pop("none")
    end = first.run(["one", "two", "three"], Point(store))
    step, after, start = model(tmp_path / "kept").resume("one")
    assert (step, after) == ("one", ["two", "three"])
    assert start.skipped.ids == {12} and not start.skipped.pending
    again = first.run(after, start)
    _same(end.store, again.store)
    assert [r.step for r in again.history] == ["one", "two", "three"]
    assert [r.tables for r in again.history] == [r.tables for r in end.history]


def test_a_group_cut_in_two_is_split_the_same_way():
    ids = np.arange(100, 107)
    store = Store([Table("households", ids, "household_id", {"x": ids})])
    rules = slice_rules(store, ["households"])
    parts = [p["households"] for p in split_store(store, rules, 3)]
    together = Table("households", np.concatenate([ids[p] for p in parts]), "household_id",
                     {"x": np.concatenate([ids[p] for p in parts])})
    assert (dealt(together, [len(p) for p in parts]).index == ids).all()


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """The MTC example, 200 households, run from its input files, in one process and in two."""
    folder = tmp_path_factory.mktemp("resume")
    overlay = folder / "configs"
    overlay.mkdir()
    named = {"inherit_settings": True,
             "checkpoints": ["compute_accessibility", "workplace_location", "trip_destination"]}
    (overlay / "settings.yaml").write_text(yaml.safe_dump(named))
    lines = {
        "one": ["-c", str(MTC / "configs"), "-d", str(MTC / "data")],
        "two": ["-c", str(overlay), "-c", str(MTC / "configs_mp"), "-c", str(MTC / "configs"),
                "-d", str(MTC / "data")],
    }
    for name, line in lines.items():
        lines[name] = ["run", *line, "--households_sample_size", "200"]
        assert cli.main([*lines[name], "-o", str(folder / name)]) == 0
    return folder, lines


@pytest.mark.parametrize(
    ("name", "step"),
    [("one", "initialize_households"), ("one", "mandatory_tour_scheduling"), ("one", "trip_destination"),
     ("two", "compute_accessibility"), ("two", "workplace_location"), ("two", "trip_destination")],
)
def test_a_resumed_run_gives_the_whole_runs_files(whole, tmp_path, name, step):
    folder, lines = whole
    kept = "asim_core/checkpoints"
    shutil.copytree(folder / name / kept, tmp_path / kept)
    assert cli.main([*lines[name], "-o", str(tmp_path), "-r", step]) == 0
    found = compare_output_files(tmp_path, folder / name)
    assert len(found) > 30 and [f for f in found if f[1] != "exact"] == []
    steps = [c["step"] for c in json.loads((tmp_path / kept / "index.json").read_text())]
    assert steps == [c["step"] for c in json.loads((folder / name / kept / "index.json").read_text())]


def test_cleaned_up_after_a_run(tmp_path):
    overlay = tmp_path / "configs"
    overlay.mkdir()
    settings = {"inherit_settings": True, "models": ["initialize_landuse", "initialize_households"]}
    line = ["run", "-c", str(overlay), "-c", str(MTC / "configs"), "-d", str(MTC / "data"),
            "--households_sample_size", "20", "-o", str(tmp_path / "output")]
    for cleanup in (False, True):
        (overlay / "settings.yaml").write_text(yaml.safe_dump({**settings, "cleanup_pipeline_after_run": cleanup}))
        assert cli.main(line) == 0
        assert (tmp_path / "output/asim_core/checkpoints").exists() is not cleanup


def test_resume_after_in_the_settings_and_no_checkpoints(whole, tmp_path):
    folder, lines = whole
    overlay = tmp_path / "configs"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text("inherit_settings: True\nresume_after: trip_scheduling\n")
    line = ["run", "-c", str(overlay), *lines["one"][1:], "-o", str(tmp_path / "output")]
    with pytest.raises(SystemExit, match="can't resume after trip_scheduling: there are no checkpoints"):
        cli.main(line)
