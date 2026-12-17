"""
summarize builds its merged tables with only the columns its expressions can
read, and lets go of tables and temporaries after their last use; the output
files must be the same as with every column. Made-up tables and expressions.
"""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import pytest

from asim_core.runner import Runner
from asim_core.components import summarize as summarize_module
from asim_core.components.summarize_columns import ColumnPlan, plan_columns
from asim_core.store import Store, Table

MERGED = summarize_module.MERGED
WHOLE = summarize_module.WHOLE

SPEC = """\
Description,Output,Expression
,kind_counts,trips_merged.groupby('tour_kind')[['n']].sum().T
,_with_band,"pd.merge(trips_merged, persons_merged['age_band'], left_on='person_id', right_index=True)"
,trips_by_band,"_with_band.groupby(['age_band', 'major_mode']).size().unstack(-1).reset_index()"
,_long,trips_merged[trips_merged.dist > 2]
,long_by_purpose,_long.groupby('purpose_tour').dist.sum().reset_index()
,trip_count,trips_merged.reset_index()[['trip_id']].count().rename('trips')
,_both,"pd.merge(persons_merged, households_merged, left_on='household_id', right_index=True)"
,income_both,"_both[['hh_income_x', 'hh_income_y']].sum()"
,_del,"_long, _with_band"
,dist_by_destination,"trips_merged.loc[trips_merged.n > 1, 'dist'].groupby(trips_merged.destination_trip).sum().reset_index()"
,density,(land_use.people / land_use.acres).rename('density').reset_index()
,dist_thirds,"quantiles(trips_merged.dist, 3, '{rank}').value_counts().sort_index().reset_index()"
,double_dist,trips_merged[['double_dist']].sum()
,per_person,"pd.Series(len(trips_merged) / len(persons_merged), name='trips_per_person')"
,tours_by_start,tours_merged.groupby('start').size().rename('tours').reset_index()
"""

SETTINGS = """\
SPECIFICATION: summarize.csv
OUTPUT: summarize
EXPORT_PIPELINE_TABLES: False
preprocessor:
  SPEC: summarize_preprocessor.csv
  DF: trips_merged
persons_merged:
  BIN:
    - column: age
      label: age_band
      type: manual_breaks
      bin_breaks: [0, 18, 65, 120]
      bin_labels: [young, adult, old]
    - column: age
      label: age_thirds
      type: quantiles
      bins: 3
      label_format: "{rank}"
trips_merged:
  AGGREGATE:
    - column: mode
      label: major_mode
      map: {car: drive, van: drive, bus: transit}
    - column: mode
      label: minor_mode
      map: {car: c}
"""


def _store(seed: int = 3) -> Store:
    rng = np.random.default_rng(seed)
    zones = np.arange(1, 6)
    land_use = Table("land_use", zones, "zone_id", {"people": rng.integers(10, 99, 5), "acres": rng.random(5) + 1,
                                                    "shared": np.arange(5)})
    accessibility = Table("accessibility", zones, "zone_id", {"acc": rng.random(5)})
    n_hh, n_p, n_tours, n_trips = 6, 12, 20, 50
    households = Table("households", np.arange(100, 100 + n_hh), "household_id", {
        "home_zone_id": rng.choice(zones, n_hh), "hh_income": rng.integers(0, 9, n_hh), "shared": np.zeros(n_hh)})
    hh = rng.choice(households.index, n_p)
    persons = Table("persons", np.arange(1000, 1000 + n_p), "person_id", {
        "household_id": hh, "home_zone_id": rng.choice(zones, n_p), "age": rng.integers(1, 90, n_p),
        "unread": rng.random(n_p)})
    pers = rng.choice(persons.index, n_tours)
    tours = Table("tours", np.arange(5000, 5000 + n_tours), "tour_id", {
        "person_id": pers, "household_id": hh[pers - 1000], "tour_kind": rng.choice(["a", "b", "c"], n_tours),
        "purpose": rng.choice(["work", "shop"], n_tours), "origin": rng.choice(zones, n_tours),
        "destination": rng.choice(zones, n_tours), "start": rng.integers(5, 12, n_tours),
        "end": rng.integers(12, 23, n_tours), "unread_tour": rng.random(n_tours)})
    tour = rng.choice(tours.index, n_trips)
    trips = Table("trips", np.arange(9000, 9000 + n_trips), "trip_id", {
        "tour_id": tour, "person_id": pers[tour - 5000], "household_id": hh[pers[tour - 5000] - 1000],
        "purpose": rng.choice(["work", "home", "eat"], n_trips), "mode": rng.choice(["car", "van", "bus"], n_trips),
        "origin": rng.choice(zones, n_trips), "destination": rng.choice(zones, n_trips),
        "depart": rng.integers(5, 23, n_trips), "dist": rng.random(n_trips) * 4, "n": rng.integers(1, 3, n_trips)})
    return Store([land_use, accessibility, households, persons, tours, trips])


def _configs(tmp_path, spec: str = SPEC):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "summarize.yaml").write_text(SETTINGS)
    (configs / "summarize.csv").write_text(spec)
    (configs / "summarize_preprocessor.csv").write_text(
        "Description,Target,Expression\n,_twice,trips_merged['dist'] * 2\n,double_dist,_twice\n"
        ",unread_pre,trips_merged['n'] + 1\n")
    (configs / "network_los.yaml").write_text(textwrap.dedent("""\
        skim_time_periods:
          time_window: 1440
          period_minutes: 60
          periods: [0, 6, 11, 16, 24]
          labels: [EA, AM, MD, PM]
        """))
    return configs


def _run(tmp_path, name: str, configs, monkeypatch, prune: bool) -> tuple[dict, dict]:
    widths = {}
    real_tables = summarize_module._tables

    def tables(ctx, keep, whole):
        out = real_tables(ctx, keep, whole)
        widths.update({t: len(df.columns) for t, df in out.items()})
        return out

    monkeypatch.setattr(summarize_module, "_tables", tables)
    if not prune:
        monkeypatch.setattr(summarize_module, "plan_columns", lambda *a: ColumnPlan(None, "every column"))
    comp = summarize_module.summarize([configs])
    out = tmp_path / name
    Runner([comp], out).run([comp.name], _store())
    monkeypatch.undo()
    files = {p.name: p.read_bytes() for p in sorted((out / "output" / "summarize").glob("*.csv"))}
    return files, widths


def test_outputs_are_the_same_with_only_the_columns_read(tmp_path, monkeypatch):
    configs = _configs(tmp_path)
    rows = list(pd.read_csv(configs / "summarize.csv", comment="#")[["Output", "Expression"]].itertuples(index=False))
    plan = plan_columns(rows, MERGED, WHOLE, MERGED + WHOLE)
    assert plan.reason == "" and {"hh_income", "purpose", "dist"} <= plan.columns  # hh_income_x, purpose_tour
    assert "unread_tour" not in plan.columns and "unread" not in plan.columns

    pruned, narrow = _run(tmp_path, "pruned", configs, monkeypatch, prune=True)
    whole, wide = _run(tmp_path, "whole", configs, monkeypatch, prune=False)
    assert len(pruned) == 11 and pruned == whole
    assert all(narrow[t] < wide[t] for t in ("trips_merged", "persons_merged", "tours_merged")), (narrow, wide)


@pytest.mark.parametrize("expression", [
    "trips_merged.sum()",                                     # every column
    "trips_merged.columns.to_series()",                       # the column names
    "pd.concat([trips_merged, trips_merged])",                # a merged table passed to a function
    "trips_merged[trips_merged.dist > 1]",                    # a whole merged table written out
    "trips_merged.groupby('tour_kind').sum()",                # every column's groups
    "trips_merged[_name]",                                    # a column named by a computed string
    "trips_merged.loc[9001]",                                 # one row: every column
    "pd.merge(trips_merged, tours_merged)",                   # merged on the shared columns
    "trips_merged.apply(lambda r: r.dist, axis=1)",           # rows as wholes
])
def test_any_other_use_keeps_every_column(expression):
    rows = [("_name", "'di' + 'st'"), ("out", expression)]
    plan = plan_columns(rows, MERGED, WHOLE, MERGED + WHOLE)
    assert plan.columns is None and plan.reason, expression


@pytest.mark.parametrize("expression", [
    "locals()['trips_merged'].sum()", "trips_merged.query('dist > 1')", "pd.eval('trips_merged.dist')",
    "(t := trips_merged).dist", "trips_merged.__class__",
])
def test_names_reached_through_strings_turn_everything_off(expression):
    plan = plan_columns([("_t", "trips_merged.dist"), ("out", expression), ("out2", "_t.sum()")],
                        MERGED, WHOLE, MERGED + WHOLE)
    assert plan.columns is None and plan.free_after == {} and plan.unused == []


def test_tables_and_temporaries_are_let_go_after_their_last_use():
    rows = [("_a", "trips_merged.dist"), ("_unread", "persons_merged.age"), ("x", "_a.sum()"),
            ("y", "trips_merged.n.sum()"), ("_del", "_a")]
    plan = plan_columns(rows, MERGED, WHOLE, MERGED + WHOLE)
    assert plan.free_after == {1: ["persons_merged", "_unread"], 2: ["_a"], 3: ["trips_merged"]}
    assert "tours_merged" in plan.unused and "land_use" in plan.unused


def test_an_unknown_bin_type_stops_before_the_run(tmp_path):
    configs = _configs(tmp_path)
    (configs / "summarize.yaml").write_text(SETTINGS.replace("type: quantiles", "type: deciles"))
    with pytest.raises(ValueError, match="unknown BIN type 'deciles'"):
        summarize_module.summarize([configs])
