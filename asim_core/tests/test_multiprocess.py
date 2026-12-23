"""
The multiprocess runner's pieces, as 1.x does them: the plan from multiprocess_steps, how tables are split
(households by stride, other tables following by index or column), and how they are put back together
(split tables in process order, the others from process 0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from asim_core.multiprocess import (
    Group,
    coalesce,
    plan_groups,
    reorder_as_split,
    slice_rules,
    split_store,
    take_rows,
)
from asim_core.store import Store, Table


def made_up_store():
    hh = Table("households", np.array([11, 12, 13, 14, 15]), "household_id", {"size": np.array([1, 2, 3, 1, 2])})
    persons = Table("persons", np.array([101, 102, 103, 104, 105, 106, 107, 108, 109]), "person_id",
                    {"household_id": np.array([11, 12, 12, 13, 13, 13, 14, 15, 15])})
    tours = Table("tours", np.array([1001, 1002, 1003, 1004]), "tour_id",
                  {"person_id": np.array([102, 104, 107, 109]), "household_id": np.array([12, 13, 14, 15])})
    land_use = Table("land_use", np.array([1, 2, 3]), "zone_id", {"area": np.array([1.0, 2.0, 3.0])})
    return Store([land_use, hh, persons, tours])


def test_plan_from_1x_multiprocess_steps():
    settings = {"num_processes": 3, "multiprocess_steps": [
        {"name": "mp_initialize", "begin": "a"},
        {"name": "mp_households", "begin": "c", "slice": {"tables": ["households", "persons"]}},
        {"name": "mp_summarize", "begin": "e"}]}
    groups = plan_groups(settings, ["a", "b", "c", "d", "e"])
    assert [(g.name, g.steps, g.sliced, g.num_processes) for g in groups] == [
        ("mp_initialize", ["a", "b"], False, 3), ("mp_households", ["c", "d"], True, 3),
        ("mp_summarize", ["e"], False, 3)]
    with pytest.raises(ValueError, match="not in models"):
        plan_groups({"multiprocess_steps": [{"name": "x", "begin": "zz"}]}, ["a"])


def test_slice_rules_follow_1x():
    store = made_up_store()
    rules = slice_rules(store, ["households", "persons"])
    assert rules["households"] == ("primary",)
    assert rules["persons"] == ("column", "household_id", "households")
    assert rules["tours"] == ("column", "household_id", "households")
    assert rules["land_use"] is None  # whole to every process
    assert slice_rules(store, ["households", "persons"], exclude=["tours"])["tours"] is None
    assert slice_rules(store, ["land_use"], exclude=True) == {
        "land_use": ("primary",), "households": None, "persons": None, "tours": None}


def test_split_by_stride_and_put_back_in_process_order():
    store = made_up_store()
    rules = slice_rules(store, ["households", "persons"])
    parts = split_store(store, rules, 2)
    # households by stride: rows 0, 2, 4 to process 0; 1, 3 to process 1
    assert store["households"].index[parts[0]["households"]].tolist() == [11, 13, 15]
    assert store["persons"].index[parts[1]["persons"]].tolist() == [102, 103, 107]
    assert parts[0]["land_use"] is None
    stores = [Store([take_rows(store[t], parts[k][t]) for t in rules]) for k in range(2)]
    merged = coalesce(stores, slice_rules(stores[0], ["households", "persons"]))
    assert merged["households"].index.tolist() == [11, 13, 15, 12, 14]  # process 0's rows, then process 1's
    assert merged["tours"].index.tolist() == [1002, 1004, 1001, 1003]
    assert merged["land_use"] is stores[0]["land_use"]
    # every row, every value kept
    for t in ("households", "persons", "tours"):
        a = store[t].to_pandas().sort_index()
        b = merged[t].to_pandas().sort_index()
        pd.testing.assert_frame_equal(a, b)


def test_put_back_in_1x_table_order():
    """1.x reopens the pipeline to put the tables back: those there before the group keep their places,
    the group's new tables follow (those taken whole first, then the split ones)."""
    store = made_up_store()
    before = list(store.tables)  # land_use, households, persons, tours
    rules = slice_rules(store, ["households", "persons"])
    parts = split_store(store, rules, 2)
    stores = []
    for k in range(2):
        part = Store([take_rows(store[t], parts[k][t]) for t in rules])  # the worker's order: split tables first
        hh = part["households"].index
        part.add(Table("trips", hh * 10, "trip_id", {"household_id": hh}))  # new, split by household
        part.add(Table("sizes", np.array([1, 2]), "zone_id", {"n": np.array([5, 6])}))  # new, whole
        stores.append(part)
    merged = coalesce(stores, slice_rules(stores[0], ["households", "persons"]), before=before)
    assert list(merged.tables) == ["land_use", "households", "persons", "tours", "sizes", "trips"]


def test_categories_survive_the_split():
    t = Table("households", np.array([1, 2, 3]), "household_id",
              {"kind": pd.Categorical(["a", "b", "a"], categories=["a", "b", "c"])})
    part = take_rows(t, np.array([0, 2]))
    assert isinstance(part["kind"], pd.Categorical) and list(part["kind"].categories) == ["a", "b", "c"]


def test_a_group_split_by_zones_is_reordered_as_1x_leaves_it():
    store = made_up_store()
    g = Group("mp_accessibility", ["compute_accessibility"], ["land_use"], True, 2)
    out = reorder_as_split(store, g)
    assert out["land_use"].index.tolist() == [1, 3, 2]
    assert out["households"] is store["households"]


def test_more_processes_than_households_is_an_error():
    store = made_up_store()
    with pytest.raises(ValueError, match="fewer rows"):
        split_store(store, slice_rules(store, ["households"]), 6)


def test_mtc_in_two_processes_matches_1x_in_two_processes(tmp_path):
    """The MTC example run as configs_mp says (2 processes): every output file 1.x's, byte for byte or cell by cell."""
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    mp_run = repo / "asim_core" / "work" / "asim1_mp2"
    if not (mp_run / "final_trips.csv").exists():
        pytest.skip("needs 1.x's 2-process MTC run (run_asim1.py --configs configs_mp configs --out asim_core/work/asim1_mp2)")
    sys.path.insert(0, str(repo / "asim_core" / "harness"))
    import run_multiprocess

    rc = run_multiprocess.main(["--asim1-out", str(mp_run), "--out", str(tmp_path / "mp"), "--read-skim-cache", "true"])
    summary = (tmp_path / "mp" / "summary.md").read_text(encoding="utf-8")
    assert rc == 0, summary
    assert "39 of 39 exact" in summary


@pytest.mark.parametrize("method", ["simulation", "ctramp", "daysim"])
def test_shadow_pricing_in_two_processes_matches_1x_in_two_processes(tmp_path, method):
    """School and workplace location shadow priced in worker processes: each run's modeled sizes are added up
    across processes before prices are updated, as 1.x's synchronize_modeled_size does, so every output file
    and every run's trace files (sizes and prices) are 1.x's. Simulation also counts the processes with persons
    left to re-choose (1.x stops on none, which it checks only in multiprocess runs)."""
    import filecmp
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    work = repo / "asim_core" / "work" / "shadow"
    mp_run = work / f"asim1_mp2_{method}"
    if not (mp_run / "final_trips.csv").exists():
        pytest.skip(f"needs 1.x's 2-process MTC run with {method} shadow pricing (tests/README.md)")
    sys.path.insert(0, str(repo / "asim_core" / "harness"))
    import run_multiprocess

    rc = run_multiprocess.main(["--configs", str(mp_run / "_overlay_configs"), str(repo / "asim_core" / "configs" / "shadow_pricing" / f"mtc_{method}"),
                                "configs_mp", "configs", "--asim1-out", str(mp_run), "--out", str(tmp_path / "mp"),
                                "--read-skim-cache", "true"])
    summary = (tmp_path / "mp" / "summary.md").read_text(encoding="utf-8")
    assert rc == 0, summary
    assert "39 of 39 exact" in summary
    ours = tmp_path / "mp" / "run" / "output" / "trace"
    theirs = {p.name.rsplit("-", 1)[0] + ".csv": p for p in (mp_run / "trace").glob("shadow_price_*.csv")}
    assert len(theirs) >= 20 and sorted(p.name for p in ours.glob("shadow_price_*.csv")) == sorted(theirs)
    for name, path in theirs.items():
        assert filecmp.cmp(ours / name, path, shallow=False), name


PROTO = ["proto_households", "proto_persons", "proto_tours"]  # SANDAG's mp_disaggregate_accessibility


def made_up_proto_store():
    land_use = Table("land_use", np.array([1, 2, 3]), "zone_id", {"area": np.array([1.0, 2.0, 3.0])})
    hh = Table("proto_households", np.array([1, 2, 3, 4]), "proto_household_id", {"home_zone_id": np.array([1, 2, 3, 1])})
    person_hh = np.array([1, 1, 2, 3, 4])
    persons = Table("proto_persons", np.array([10, 11, 20, 30, 40]), "proto_person_id",
                    {"proto_household_id": person_hh})
    tours = Table("proto_tours", np.array([100, 101, 200, 300]), "proto_tour_id",
                  {"proto_person_id": np.array([10, 11, 20, 30]), "proto_household_id": np.array([1, 1, 2, 3])})
    merged = Table("proto_persons_merged", np.array([10, 11, 20, 30, 40]), "proto_person_id",
                   {"proto_household_id": person_hh, "area": np.array([1.0, 1.0, 2.0, 3.0, 1.0])})
    sizes = Table("workplace_destination_size", np.array([1, 2, 3]), "zone_id", {"health": np.array([5.0, 0.0, 2.0])})
    return Store([land_use, hh, persons, tours, merged, sizes])


def test_an_empty_tables_categories_survive_its_file(tmp_path):
    """Parquet keeps a category column's categories with its values, so an empty table's came back with none,
    and a process given no rows of a table put back plain values instead of categories (1.x's Parquet pipeline
    does the same). An empty table's categories are kept in its file."""
    from asim_core.store import read_frame, write_frame

    kinds = pd.CategoricalDtype(["walk", "bike", "drive"], ordered=True)
    for n in (0, 2):
        df = pd.DataFrame({"mode": pd.Categorical.from_codes(np.arange(n), dtype=kinds),
                           "who": np.array(["a", None][:n], dtype=object)}, index=pd.Index(np.arange(n), name="trip_id"))
        write_frame(df, tmp_path, f"trips{n}")
        pd.testing.assert_frame_equal(read_frame(tmp_path, f"trips{n}"), df)
    both = pd.concat([read_frame(tmp_path, "trips0"), read_frame(tmp_path, "trips2")])
    assert both["mode"].dtype == kinds


def test_proto_population_split_and_put_back_as_1x():
    """1.x's mp_disaggregate_accessibility (SANDAG): the proto tables and proto_persons_merged follow the proto
    households; land use and size tables go whole (as 1.x's coalescing log lists them). A table the step makes
    (no index name, the proto IDs as columns) is put back together in process order."""
    store = made_up_proto_store()
    rules = slice_rules(store, PROTO)
    by_household = ("column", "proto_household_id", "proto_households")
    assert rules == {"proto_households": ("primary",), "proto_persons": by_household, "proto_tours": by_household,
                     "land_use": None, "proto_persons_merged": by_household, "workplace_destination_size": None}
    parts = split_store(store, rules, 2)
    assert list(store["proto_persons"].index[parts[0]["proto_persons"]]) == [10, 11, 30]  # households 1 and 3
    stores = []
    for k in range(2):
        part = Store([take_rows(store[t], parts[k][t]) for t in rules])
        persons = part["proto_persons"].to_pandas()
        made = pd.DataFrame({"proto_household_id": persons.proto_household_id.to_numpy(),
                             "proto_person_id": persons.index.to_numpy(), "logsums": persons.index.to_numpy() / 10})
        part.add(Table.from_pandas("workplace_location_accessibility", made))
        stores.append(part)
    put_back = coalesce(stores, slice_rules(stores[0], PROTO))
    made = put_back["workplace_location_accessibility"].to_pandas()
    assert list(made.proto_person_id) == [10, 11, 30, 20, 40]  # process 0's rows, then process 1's
    assert list(made.index) == [0, 1, 2, 0, 1]  # as 1.x's concatenation leaves them
    assert list(put_back["land_use"].index) == [1, 2, 3]


def test_sandag_two_zone_in_two_processes_matches_1x_in_two_processes(tmp_path):
    """SANDAG's two-zone example, 5,000 households, its multiprocess groups in 2 processes (disaggregate
    accessibility and the households' steps in workers, with the two-zone skims): every output file 1.x's.
    The workers get one thread for the numeric libraries, as 1.x's run had (pytest loads NumPy with the
    machine's default; with more threads, a logsum's last digits can differ: asim1 findings, 24)."""
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    work = repo / "asim_core" / "work" / "sandag_abm3"
    mp_run = work / "asim1_5k_mp2"
    example = Path("/home/user/sandag/sandag-abm3-example")
    if not (mp_run / "final_trips.csv").exists() or not example.exists():
        pytest.skip("needs SANDAG's two-zone example and 1.x's 2-process run of it (tests/README.md)")
    sys.path.insert(0, str(repo / "asim_core" / "harness"))
    import run_multiprocess

    rc = run_multiprocess.main(["--example-dir", str(example), "--configs", str(mp_run / "_overlay_configs"),
                                str(work / "configs_mp2"), "configs/common", "configs/resident", "--data", "data",
                                "--asim1-out", str(mp_run), "--out", str(tmp_path / "mp"), "--read-skim-cache", "true",
                                "--threads-per-process", "1"])
    summary = (tmp_path / "mp" / "summary.md").read_text(encoding="utf-8")
    assert rc == 0, summary
    assert "39 of 39 exact" in summary


def test_two_processes_data_dictionary_and_skim_usage_as_1x(tmp_path):
    """MTC in two processes with accessibility in the first group, track_skim_usage in the last and the data
    dictionary of every table: its table order after the merge, and skim_usage.txt listing only the last
    group's lookups (1.x runs each group in a new process), as 1.x's files."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import subprocess
    import sys
    from pathlib import Path

    import yaml

    mtc = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "prototype_mtc"
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    mp = yaml.safe_load((mtc / "configs_mp" / "settings.yaml").read_text(encoding="utf-8"))
    models = list(mp["models"])
    models.insert(models.index("write_data_dictionary") + 1, "track_skim_usage")
    groups = [g for g in mp["multiprocess_steps"] if g["name"] != "mp_accessibility"]
    (overlay / "settings.yaml").write_text(yaml.safe_dump(
        {"inherit_settings": True, "households_sample_size": 500, "models": models,
         "multiprocess_steps": groups}, sort_keys=False), encoding="utf-8")
    (overlay / "write_data_dictionary.yaml").write_text("txt_format: data_dict.txt\ncsv_format: data_dict.csv\n",
                                                         encoding="utf-8")
    common = ["-c", str(overlay), "-c", "configs_mp", "-c", "configs", "-c", str(Path(__file__).parent / "as_1x"), "-d", "data"]
    ours = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(mtc), *common, "-o",
                           str(tmp_path / "asim_core")], capture_output=True, text=True)
    assert ours.returncode == 0, ours.stderr[-3000:]
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *common, "-o", str(tmp_path / "asim1")],
                            cwd=mtc, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    for name in ("data_dict.txt", "data_dict.csv"):
        assert (tmp_path / "asim_core" / name).read_bytes() == (tmp_path / "asim1" / name).read_bytes(), name
    usage = [sorted((tmp_path / d / "skim_usage.txt").read_text().splitlines()) for d in ("asim_core", "asim1")]
    assert usage[0] == usage[1]
    assert not any(line.startswith("('SOVTOLL_TIME'") for line in usage[0])  # read by accessibility only


def test_sandag_two_zone_settings_mp_as_1x(tmp_path):
    """SANDAG's two-zone example as its instructions run it, with ``-s settings_mp.yaml``: worker processes,
    zones renumbered from 0 and disaggregate accessibilities. Every output table is 1.x's (1.x leaves the
    trip matrices empty where a two-zone model's zones are renumbered). The example's data lacks the
    MAZ-to-MAZ bike table, so the walk table is the only one here."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import subprocess
    import sys
    from pathlib import Path

    examples = Path(__file__).resolve().parents[2] / "activitysim" / "examples"
    sandag = examples / "placeholder_sandag"
    if not (sandag / "data_2" / "maz.csv").exists():
        pytest.skip("needs the SANDAG two-zone example's data")
    overlay = tmp_path / "configs"
    overlay.mkdir()
    (overlay / "network_los.yaml").write_text(
        "inherit_settings: True\nmaz_to_maz:\n  tables: [maz_to_maz_walk.csv]\n", encoding="utf-8")
    common = ["-c", str(overlay), "-c", "test/configs_2_zone", "-c", "configs_2_zone", "-c",
              str(examples / "placeholder_psrc" / "configs"), "-c", str(Path(__file__).parent / "as_1x"),
              "-d", "data_2", "-s", "settings_mp.yaml",
              "--households_sample_size", "30"]
    runs = {}
    for program in ("asim_core", "activitysim"):
        (tmp_path / program).mkdir()
        runs[program] = subprocess.Popen([sys.executable, "-m", program, "run", *common, "-o",
                                          str(tmp_path / program)], cwd=sandag, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.PIPE, text=True)
    for program, run in runs.items():
        _, err = run.communicate()
        assert run.returncode == 0, (program, err[-3000:])
    tables = sorted(p.name for p in (tmp_path / "activitysim").glob("final_2_zone_*.csv"))
    assert len(tables) == 7, tables
    for name in tables:
        assert (tmp_path / "asim_core" / name).read_bytes() == (tmp_path / "activitysim" / name).read_bytes(), name


def test_step_names_of_the_factories():
    """build_steps(only=...) picks factories by the step they make: check the names against built steps."""
    from pathlib import Path

    from asim_core.model import READS_INPUTS, STEPS, build_steps, step_name

    ex = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "prototype_mtc"
    if not ex.exists():
        pytest.skip("needs the MTC example")
    built = build_steps([ex / "configs"], [ex / "data"])
    assert {c.name for c in built} <= {step_name(m) for m in STEPS}
    some = build_steps([ex / "configs"], [ex / "data"], only={"auto_ownership_simulate", "trip_purpose"})
    assert sorted(c.name for c in some) == ["auto_ownership_simulate", "trip_purpose"]
    assert READS_INPUTS <= set(STEPS)
