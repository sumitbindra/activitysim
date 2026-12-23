"""
write_trip_matrices' faster pieces (components/trip_matrices.py): the trips grouped once for every table
(ODGroups) give the per-table code's matrices bit for bit, and the files written by worker processes
(write_files_in_processes) hold the same matrices as those written in the main process.
"""

import numpy as np
import pandas as pd
import pytest

from asim_core.components import trip_matrices as tm
from asim_core.lookups import OneTableTrips, PerMatrixTrips
from asim_core.omx import OmxWriter, read_omx


def make_trips(n=20_000, seed=3, two_zone=False):
    rng = np.random.default_rng(seed)
    zones = np.arange(1, 61)
    maz_taz = None
    if two_zone:  # 60 MAZs in 25 TAZs
        maz_taz = pd.Series(rng.integers(1, 26, len(zones)), index=zones)
        labels = pd.Index(pd.unique(maz_taz.sort_index().to_numpy()), name="TAZ")
    else:
        labels = pd.Index(zones[:-5], name="zone_id")  # 5 zones not in the matrices
    origin = rng.choice(np.append(zones, [999]), n).astype(float)  # 999: a zone of none
    origin[rng.random(n) < 0.01] = np.nan  # a trip without an origin
    cols = {"origin": origin, "destination": rng.choice(zones, n),
            "sample_rate": rng.choice([0.25, 0.5, 0.0], n, p=[0.6, 0.38, 0.02]),
            "household_id": rng.integers(1, 5_000, n),
            "flag": rng.random(n) < 0.1,
            "count": (rng.random(n) < 0.2).astype(np.int64),
            "share": np.where(rng.random(n) < 0.3, 1.0 / rng.integers(1, 4, n), 0.0),
            "gaps": np.where(rng.random(n) < 0.05, np.nan, rng.random(n))}
    tables = [("A", "flag", "origin", "destination"), ("B", "share", "origin", "destination"),
              ("A", "count", "origin", "destination"),  # two tables into one matrix
              ("C", "gaps", "origin", "destination"), ("D", "missing", "origin", "destination"),
              ("E", "share", "destination", "origin")]  # another origin-destination pair
    return cols, tables, labels, maz_taz


@pytest.mark.parametrize("two_zone", [False, True])
@pytest.mark.parametrize("weight", ["sample_rate", None])
def test_grouped_once_gives_the_per_table_matrices_bit_for_bit(two_zone, weight):
    cols, tables, labels, maz_taz = make_trips(two_zone=two_zone)
    trips = PerMatrixTrips(cols, np.arange(len(cols["origin"])), set(cols))
    groups = tm.ODGroups(trips, labels, weight, maz_taz)
    before = dict(tm._each_matrix(trips, tables, labels, weight, maz_taz))
    after = dict(groups.each_matrix(tables))
    assert list(after) == list(before) == ["A", "B", "C", "E"]
    for name in before:
        assert after[name].tobytes() == before[name].tobytes(), name
    one = OneTableTrips(cols, np.arange(len(cols["origin"])))
    before = tm._matrices(one, tables, labels, weight, maz_taz)
    after = tm.ODGroups(one, labels, weight, maz_taz).matrices(tables)
    assert list(after) == list(before)
    for name in before:
        assert after[name].tobytes() == before[name].tobytes(), name


def test_files_written_by_worker_processes_hold_the_same_matrices(tmp_path):
    cols, tables, labels, _ = make_trips()
    trips = PerMatrixTrips(cols, np.arange(len(cols["origin"])), set(cols))
    files = [("one.omx", tables[:3]), ("two.omx", tables[3:]), ("three.omx", tables[1:2])]
    mapping = {"zone_id": labels.to_numpy()}
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    for name, file_tables in files:
        with OmxWriter(here / name) as w:
            for matrix, data in tm.ODGroups(trips, labels, "sample_rate").each_matrix(file_tables):
                w.add_matrix(matrix, data)
            for k, v in mapping.items():
                w.add_mapping(k, v)
    tm.write_files_in_processes(tm.ODGroups(trips, labels, "sample_rate"),
                                [(there / name, t) for name, t in files], mapping, writers=2)
    assert sorted(p.name for p in there.iterdir()) == sorted(name for name, _ in files)  # no leftovers
    for name, _ in files:
        (a, a_map, a_attrs), (b, b_map, b_attrs) = read_omx(here / name), read_omx(there / name)
        assert list(a) == list(b) and {k: str(v) for k, v in a_attrs.items()} == {k: str(v) for k, v in b_attrs.items()}
        for m in a:
            assert a[m].tobytes() == b[m].tobytes()
        assert {k: v.tolist() for k, v in a_map.items()} == {k: v.tolist() for k, v in b_map.items()}


def test_writers_follow_the_runs_processes(monkeypatch):
    from asim_core import cpus

    monkeypatch.delenv(tm.WRITERS_VARIABLE, raising=False)
    monkeypatch.setattr(cpus, "available", lambda: 16)
    assert tm.matrix_writers(25, processes=1) == 0  # a one-process run takes no more CPUs than it was given
    assert tm.matrix_writers(25, processes=4) == 4 and tm.matrix_writers(25, processes=40) == 8
    assert tm.matrix_writers(3, processes=40) == 3  # at most one a file
    monkeypatch.setattr(cpus, "available", lambda: 2)
    assert tm.matrix_writers(25, processes=4) == 2  # at most the CPUs there are
    monkeypatch.setenv(tm.WRITERS_VARIABLE, "3")  # the setting decides
    assert tm.matrix_writers(25, processes=1) == 3 and tm.matrix_writers(2, processes=1) == 2
    monkeypatch.setenv(tm.WRITERS_VARIABLE, "0")
    assert tm.matrix_writers(25, processes=16) == 0
    assert cpus.run_processes({"multiprocess": True, "num_processes": 16}) == 16
    assert cpus.run_processes({"num_processes": 16}) == 1  # without multiprocess: one process


TM_SETTINGS = """\
preprocessor:
  SPEC: tm_pre.csv
  DF: trips
HH_EXPANSION_WEIGHT_COL: sample_rate
MATRICES:
  - file_name: am.omx
    tables:
{am}
      - name: BACK
        data_field: CAR_AM
        origin: destination
        destination: origin
  - file_name: pm.omx
    tables:
{pm}
      - name: ONE
        data_field: ONE
"""

TM_PRE = """\
Description,Target,Expression
,_twice,trips.n * 2
,is_am,"trips.depart.between(6 * 2, 9 * 2)"
,is_pm,trips.depart > 15 * 2
,unread,trips.n + 100
,_base,trips.n + 1
,_base,_base * 3
,n,trips.n * 1.5
,ONE,1
{rows}
"""


def _tm_configs(tmp_path):
    modes = ["car", "van", "bus", "rail", "walk", "bike", "taxi", "tnc", "ferry", "scooter"]
    rows, am, pm = [], [], []
    for p in ("am", "pm"):
        for i, m in enumerate(modes):
            rows.append(f",{m.upper()}_{p.upper()},((trips.mode == '{m}') & is_{p}) * _twice / {i + 3} + _base / 7")
            (am if p == "am" else pm).append(f"      - name: {m.upper()}_{p.upper()}\n"
                                              f"        data_field: {m.upper()}_{p.upper()}")
    pm.append("      - name: N_PM\n        data_field: n")  # a result that replaces a trip column
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "write_trip_matrices.yaml").write_text(TM_SETTINGS.format(am="\n".join(am), pm="\n".join(pm)))
    (configs / "tm_pre.csv").write_text(TM_PRE.format(rows="\n".join(rows)))
    (configs / "network_los.yaml").write_text(
        "skim_time_periods:\n  time_window: 1440\n  period_minutes: 30\n  periods: [0, 12, 24, 36, 48]\n"
        "  labels: [EA, AM, MD, PM]\n")
    return configs, modes


def _tm_store(modes, seed=5):
    from asim_core.store import Store, Table

    rng = np.random.default_rng(seed)
    n, hh = 30_000, np.arange(1, 2_001)
    zones = np.arange(1, 41)
    land_use = Table("land_use", zones, "zone_id", {"area": rng.random(len(zones))})
    households = Table("households", hh, "household_id",
                       {"sample_rate": rng.choice([0.5, 0.25, 0.0], len(hh), p=[0.6, 0.38, 0.02])})
    trips = Table("trips", np.arange(100, 100 + n), "trip_id", {
        "household_id": rng.choice(hh, n), "origin": rng.choice(zones, n), "destination": rng.choice(zones, n),
        "depart": rng.integers(1, 48, n), "mode": rng.choice(modes, n), "n": rng.integers(1, 4, n)})
    return Store([land_use, households, trips])


def test_columns_made_a_few_at_a_time_give_the_same_matrices(tmp_path, monkeypatch):
    """The default (the preprocessor's columns made and summed a few at a time, the variables many of them read
    worked out once, trips of households with weight 0 left out) against every column made first in one
    table, as 1.x."""
    from asim_core.runner import Runner
    from asim_core.seams import Engine

    configs, modes = _tm_configs(tmp_path)
    assert len(modes) > tm.SUM_COLUMNS  # each file's columns summed in more than one go
    cuts = []
    real = tm._subset
    monkeypatch.setattr(tm, "_subset", lambda bound, wanted, given=frozenset(): cuts.append(
        (set(wanted), set(given))) or real(bound, wanted, given))
    out = {}
    for way, engine in (("each", None), ("one", Engine({"trip_matrix_table": "one_table"}))):
        comp = tm.write_trip_matrices([configs])
        Runner([comp], tmp_path / way, engine=engine).run([comp.name], _tm_store(modes))
        out[way] = {f: read_omx(tmp_path / way / "output" / f)[0] for f in ("am.omx", "pm.omx")}
    # each: nothing first (no result is read but by the matrices), the variables many columns read, then a few
    # columns at a time with those given; one: every column at once. "unread": no matrix reads it, never made
    am, pm = {f"{m.upper()}_AM" for m in modes}, {f"{m.upper()}_PM" for m in modes} | {"n", "ONE"}
    shared = {"_twice", "is_am", "is_pm"}  # (not _base: two rows make it, so each part makes it again)
    assert cuts[:2] == [(set(), set()), (shared, set())] and cuts[-2:] == [(set(), set()), (am | pm, set())]
    parts = cuts[2:-2]
    assert all(given == shared and 0 < len(wanted) <= tm.SUM_COLUMNS for wanted, given in parts)
    assert set().union(*(wanted for wanted, _ in parts)) == am | pm and len(parts) == 5  # 8+2, 1 (BACK), 8+4
    for f, count in (("am.omx", 11), ("pm.omx", 12)):
        assert list(out["each"][f]) == list(out["one"][f]) and len(out["each"][f]) == count
        for name, data in out["one"][f].items():
            assert data.any() and out["each"][f][name].tobytes() == data.tobytes(), (f, name)


@pytest.mark.parametrize("taz_recode", ["land_use_taz.TAZ", "zero-based", None])
def test_matrices_of_renumbered_two_zone_models_are_by_original_taz(tmp_path, taz_recode):
    """Zones renumbered from 0 in a two-zone model: the matrices are by TAZ, in land_use_taz's order, with the
    original TAZ numbers as the zone mapping. Here every trip's MAZ (0 to 2) is a TAZ's number too, and is
    still taken to its TAZ. Where the land use keeps its original TAZ numbers, the matrices are by those."""
    import yaml

    from asim_core.runner import Runner
    from asim_core.store import Store, Table

    recode = {"zone_id": "zero-based", **({"TAZ": taz_recode} if taz_recode else {})}
    settings = {
        "settings.yaml": {"recode_pipeline_columns": True, "input_table_list": [
            {"tablename": "land_use", "filename": "land_use.csv", "recode_columns": recode}]},
        "network_los.yaml": {"zone_system": 2, "skim_time_periods": {"periods": [0, 24], "labels": ["AM"]}},
        "write_trip_matrices.yaml": {"MATRICES": [{"file_name": "trips.omx", "tables": [
            {"name": "WALK", "data_field": "walk"}, {"name": "BACK", "data_field": "walk",
                                                     "origin": "destination", "destination": "origin"}]}]}}
    for name, content in settings.items():
        (tmp_path / name).write_text(yaml.safe_dump(content), encoding="utf-8")
    tazs = np.array([1, 2, 7, 9])  # (TAZ 1 is number 0, TAZ 2 number 1...)
    taz_of = np.array([3, 0, 1, 2, 2])  # each MAZ's TAZ, by number
    n = 4
    store = Store([
        Table("land_use", np.arange(5), "zone_id", {"TAZ": taz_of if taz_recode else tazs[taz_of],
                                                    "_original_zone_id": np.arange(5) + 101}),
        Table("land_use_taz", np.arange(4), "TAZ", {"_original_TAZ": tazs}),
        Table("households", np.array([1, 2]), "household_id", {"sample_rate": np.array([0.5, 0.5])}),
        Table("trips", np.arange(n), "trip_id", {
            "household_id": np.array([1, 1, 2, 2]), "depart": np.array([8, 9, 8, 9]),
            "origin": np.array([0, 1, 0, 2]), "destination": np.array([1, 2, 1, 0]), "walk": np.ones(n)})])
    Runner([tm.write_trip_matrices([tmp_path])], tmp_path / "run", save_outputs=False,
           output_dir=tmp_path).run(["write_trip_matrices"], store)
    matrices, mappings, _ = read_omx(tmp_path / "trips.omx")
    labels = mappings["TAZ"].tolist()
    assert sorted(labels) == [1, 2, 7, 9] and (labels == [1, 2, 7, 9] or taz_recode is None)
    cells = {(labels[o], labels[d]): v for (o, d), v in np.ndenumerate(matrices["WALK"]) if v}
    assert cells == {(9, 1): 4.0, (1, 2): 2.0, (2, 9): 2.0}
    np.testing.assert_array_equal(matrices["BACK"], matrices["WALK"].T)
