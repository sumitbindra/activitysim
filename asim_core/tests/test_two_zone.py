"""
Two-zone skims (1.x's zone_system 2): lookups by MAZ read the TAZ skims through each MAZ's TAZ; the
MAZ-to-MAZ tables give their measures for the pairs they list, the TAZ skim of the same name for the
others, or 0 when there is none, as 1.x's MazSkimDict without blending. The expected values below are
worked out as 1.x does: the tables joined on OMAZ * ceiling + DMAZ and looked up with pandas reindex.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from asim_core.skims import ZonePairs, import_omx
from asim_core.two_zone import TwoZoneSkims, two_zone_skims
from test_skims import write_omx

TAZ = [10, 20, 30]
MAZ_TAZ = {101: 10, 102: 10, 201: 20, 202: 20, 203: 20, 301: 30}  # MAZ -> TAZ


@pytest.fixture
def two_zone(tmp_path):
    rng = np.random.default_rng(5)
    mats = {"DIST": rng.random((3, 3)), "SOV_TIME__AM": rng.random((3, 3)), "BIKE_TIME": rng.random((3, 3))}
    write_omx(tmp_path / "taz.omx", mats, lookup=TAZ)
    taz = import_omx(tmp_path / "taz.omx", tmp_path / "cache", zone_ids="omx")
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"MAZ": list(MAZ_TAZ), "TAZ": list(MAZ_TAZ.values()), "hh": 1}).to_csv(data / "land_use.csv",
                                                                                    index=False)
    walk = pd.DataFrame({"JunkValue": [1, 2, 3], "OMAZ": [101, 102, 201], "DMAZ": [102, 101, 301],
                         "DISTWALK": [0.25, 0.3, 1.7], "walkTime": [5.0, 6.0, 34.0]})
    walk.to_csv(data / "maz_maz_walk.csv", index=False)
    bike = pd.DataFrame({"OMAZ": [101, 202], "DMAZ": [102, 203], "BIKE_TIME": [1.25, 2.5]})
    bike.to_csv(data / "maz_maz_bike.csv", index=False)
    los = {"zone_system": 2, "maz": "land_use.csv", "maz_to_maz": {"tables": ["maz_maz_walk.csv", "maz_maz_bike.csv"]}}
    return taz, two_zone_skims(taz, los, [data]), walk, bike


def expected(taz, walk, bike, name, o_maz, d_maz):
    """1.x's MazSkimDict.lookup, worked out with its own steps."""
    taz_pos = {t: i for i, t in enumerate(TAZ)}
    ot = np.array([taz_pos[MAZ_TAZ[m]] for m in o_maz])
    dt = np.array([taz_pos[MAZ_TAZ[m]] for m in d_maz])
    if name not in ("DISTWALK", "walkTime", "BIKE_TIME", "JunkValue"):
        return np.asarray(taz[name])[ot, dt]
    ceiling = max(MAZ_TAZ) + 1
    frames = []
    for df in (walk, bike):
        df = df.set_index(df.OMAZ * ceiling + df.DMAZ).drop(columns=["OMAZ", "DMAZ"]).astype(np.float32)
        frames.append(df)
    joined = pd.concat(frames, axis=1)
    values = joined[[name]].reindex(np.asarray(o_maz) * ceiling + np.asarray(d_maz))[name].to_numpy()
    missing = np.isnan(values)
    if name in {n.split("__")[0] for n in taz.names}:
        values = np.where(missing, np.asarray(taz[name])[ot, dt], values)
    else:
        values = np.where(missing, 0, values)
    return values.astype(np.float32)


def test_lookups_by_maz_are_1x_values(two_zone):
    taz, skims, walk, bike = two_zone
    mazs = np.array(list(MAZ_TAZ))
    o_maz, d_maz = np.meshgrid(mazs, mazs, indexing="ij")
    o_maz, d_maz = o_maz.ravel(), d_maz.ravel()
    pairs = ZonePairs(skims.positions(o_maz), skims.positions(d_maz), skims.shape[1])
    assert skims.shape == (len(skims.names), 6, 6)
    for name in ["DIST", "SOV_TIME__AM", "BIKE_TIME", "DISTWALK", "walkTime", "JunkValue"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = skims.values_at(name, pairs)
        want = expected(taz, walk, bike, name, o_maz, d_maz)
        assert got.dtype == np.float32
        assert np.array_equal(got, want), name
        # and from destination to origin
        back = skims.values_at(name, pairs.reversed())
        assert np.array_equal(back, expected(taz, walk, bike, name, d_maz, o_maz)), name
    # walk and bike measures: the tables' values where listed
    i = (o_maz == 201) & (d_maz == 301)
    assert skims.values_at("DISTWALK", pairs)[i][0] == np.float32(1.7)
    assert skims.values_at("BIKE_TIME", pairs)[(o_maz == 202) & (d_maz == 203)][0] == np.float32(2.5)


def test_no_taz_skim_of_the_name_gives_0_with_a_warning(two_zone):
    _, skims, _, _ = two_zone
    pairs = ZonePairs(skims.positions(np.array([101, 301])), skims.positions(np.array([102, 101])), 6)
    with pytest.warns(UserWarning, match="no TAZ skim 'DISTWALK'"):
        values = skims.values_at("DISTWALK", pairs)
    assert values.tolist() == [np.float32(0.25), 0.0]


def test_names_matrices_and_positions(two_zone):
    taz, skims, _, _ = two_zone
    assert set(taz.names) <= set(skims.names) and {"DISTWALK", "walkTime", "JunkValue"} <= set(skims.names)
    assert "DISTWALK" in skims and "SOV_TIME__AM" in skims and "NOPE" not in skims
    assert skims.positions(np.array([301, 101])).tolist() == [5, 0]
    with pytest.raises(KeyError):
        skims.positions(np.array([999]))
    with pytest.raises(TypeError, match="looked up by MAZ pairs"):
        skims["DIST"]


def test_listed_pairs_must_be_unique(tmp_path, two_zone):
    taz, _, walk, _ = two_zone
    data = tmp_path / "data2"
    data.mkdir()
    pd.DataFrame({"MAZ": list(MAZ_TAZ), "TAZ": list(MAZ_TAZ.values())}).to_csv(data / "land_use.csv", index=False)
    pd.concat([walk, walk.iloc[:1]]).to_csv(data / "maz_maz_walk.csv", index=False)
    los = {"zone_system": 2, "maz": "land_use.csv", "maz_to_maz": {"tables": ["maz_maz_walk.csv"]}}
    with pytest.raises(ValueError, match="more than once"):
        two_zone_skims(taz, los, [data])


def test_other_skim_access_options_refuse_two_zone_skims(two_zone):
    from asim_core.seams import Engine

    _, skims, _, _ = two_zone
    assert Engine({}).skim_access(skims, ["DIST"]) is skims
    for access in ("prefault", "in_memory", "whole"):
        with pytest.raises(NotImplementedError, match="two-zone"):
            Engine({"skim_access": access}).skim_access(skims, ["DIST"])


def test_flipped_two_zone_lookups_are_the_same_values(two_zone, monkeypatch):
    """skim_access 'flipped' reads the TAZ skims for each batch's TAZ pairs from the flipped files; the
    MAZ-to-MAZ tables still give their pairs' values. Every lookup is the memory_map lookup's value."""
    from asim_core.seams import Engine
    from asim_core.skim_access import FlippedSkims

    taz, skims, _, _ = two_zone
    monkeypatch.setattr(FlippedSkims, "MIN_DECLARED", 1)  # the test's few skims read flipped all the same
    monkeypatch.setattr(FlippedSkims, "DENSE_SHARE", 100)
    names = ["DIST", "SOV_TIME__AM", "BIKE_TIME", "DISTWALK"]
    skims.declared = frozenset(names)
    assert taz.declared == frozenset(["DIST", "SOV_TIME__AM", "BIKE_TIME"])  # the TAZ skims among them
    flipped = Engine({"skim_access": "flipped"}).skim_access(skims, names)
    assert flipped is not skims and flipped.two_zone
    o_maz = np.array(list(MAZ_TAZ) * 6)
    d_maz = np.repeat(np.array(list(MAZ_TAZ)), 6)
    pairs = ZonePairs(skims.positions(o_maz), skims.positions(d_maz), len(MAZ_TAZ))
    for name in names:
        got = flipped.values_at(name, pairs)
        assert got.dtype == skims.values_at(name, pairs).dtype
        np.testing.assert_array_equal(got, skims.values_at(name, pairs))
    assert flipped._taz_access.blocks_read >= 2  # two periods' files read: '' (DIST, BIKE_TIME) and AM
    assert skims._taz_access is None  # the shared store itself is unchanged


def test_packed_two_zone_lookups_are_the_same_values(two_zone, monkeypatch):
    """skim_access 'packed': the TAZ skims for each batch's TAZ pairs come from the packed files."""
    from asim_core import skim_packed
    from asim_core.seams import Engine

    _, skims, _, _ = two_zone
    monkeypatch.setattr(skim_packed, "FULL", 1.0)  # the test's skims have no zeros: packed all the same
    names = ["DIST", "SOV_TIME__AM", "BIKE_TIME", "DISTWALK"]
    skims.declared = frozenset(names)
    held = Engine({"skim_access": "packed"}).skim_access(skims, names)
    o_maz, d_maz = np.array(list(MAZ_TAZ) * 6), np.repeat(np.array(list(MAZ_TAZ)), 6)
    pairs = ZonePairs(skims.positions(o_maz), skims.positions(d_maz), len(MAZ_TAZ))
    for name in names:
        np.testing.assert_array_equal(held.values_at(name, pairs), skims.values_at(name, pairs))
    assert held._taz_access.blocks_read == 2  # DIST and BIKE_TIME at once, and AM


def test_a_two_zone_store_without_maz_tables(two_zone):
    taz, _, _, _ = two_zone
    skims = TwoZoneSkims(taz, list(MAZ_TAZ), list(MAZ_TAZ.values()))
    pairs = ZonePairs(skims.positions(np.array([101])), skims.positions(np.array([301])), 6)
    assert skims.values_at("DIST", pairs)[0] == np.asarray(taz["DIST"])[0, 2]


# --- destination presampling: a MAZ for each TAZ drawn ----------------------------

def test_maz_for_taz_is_1x(monkeypatch):
    """asim_core's MAZ-within-TAZ draw against 1.x's choose_MAZ_for_TAZ, given the same random numbers
    (padding to the widest TAZ, the 64-bit probabilities and the (chooser, MAZ) rows included)."""
    pytest.importorskip("activitysim")
    from types import SimpleNamespace

    from activitysim.abm.models.util import tour_destination as td1

    from asim_core.components.tour_destination import DEST_TAZ, maz_for_taz

    rng = np.random.default_rng(11)
    n_taz = 40
    maz_taz = np.sort(rng.integers(1, n_taz + 1, 300))  # MAZs per TAZ: 0 to about 20
    maz = pd.DataFrame({"zone_id": np.arange(1000, 1000 + len(maz_taz)), DEST_TAZ: maz_taz,
                        "size_term": rng.random(len(maz_taz)) * 30})
    maz = maz.sort_values([DEST_TAZ, "zone_id"]).reset_index(drop=True)
    tazs = np.unique(maz_taz)
    rows = []
    for person in range(500, 560):  # each chooser's TAZ sample: 8 draws over a few TAZs
        picks = rng.choice(tazs, 8)
        u, c = np.unique(picks, return_counts=True)
        rows += [(person, t, np.float32(rng.random() / 10), k) for t, k in zip(u, c)]
    taz_sample = pd.DataFrame(rows, columns=["person_id", DEST_TAZ, "prob", "pick_count"]).set_index("person_id")
    rands = rng.random((len(taz_sample.index.unique()), 8)).reshape(-1, 1)
    monkeypatch.setattr(td1, "draw_maz_rands", lambda **kw: rands)
    state = SimpleNamespace(settings=SimpleNamespace(trace_hh_id=None))
    want = td1.choose_MAZ_for_TAZ(state, taz_sample, maz.copy(), "test", None)

    reps = taz_sample.pick_count.to_numpy()
    for max_rows in (1_000_000, 50):  # in pieces or not, the same
        got = maz_for_taz(np.repeat(taz_sample.index.to_numpy(), reps), np.repeat(taz_sample[DEST_TAZ].to_numpy(), reps),
                          np.repeat(taz_sample.prob.to_numpy(), reps), rands.ravel(), maz, max_rows)
        assert got["tour"].tolist() == want.index.tolist()
        assert got["zone"].tolist() == want.dest_MAZ.tolist()
        assert got["prob"].dtype == want.prob.dtype and np.array_equal(got["prob"], want.prob.to_numpy())
        assert got["pick_count"].tolist() == want.pick_count.tolist()


def _blended_store(two_zone, tmp_path, blend):
    taz, _, walk, bike = two_zone
    data = tmp_path / "data"  # the fixture's files
    los = {"zone_system": 2, "maz": "land_use.csv", "maz_to_maz": {
        "tables": ["maz_maz_walk.csv", "maz_maz_bike.csv"], "max_blend_distance": blend,
        "blend_distance_skim_name": "DISTWALK"}}
    return two_zone_skims(taz, los, [data])


def test_blending_maz_and_taz_values_as_1x(two_zone, tmp_path):
    """maz_to_maz.max_blend_distance: a listed pair's value is the TAZ skim's share distance / max (at most 1)
    of the TAZ value plus the rest of the MAZ-to-MAZ value; unlisted pairs the TAZ value (1.x's
    sparse_lookup). The distance is blend_distance_skim_name's; a pair missing there is missing."""
    taz, plain, walk, bike = two_zone
    skims = _blended_store(two_zone, tmp_path, {"BIKE_TIME": 1.0})
    mazs = np.array(list(MAZ_TAZ))
    o_maz, d_maz = (a.ravel() for a in np.meshgrid(mazs, mazs, indexing="ij"))
    pairs = ZonePairs(skims.positions(o_maz), skims.positions(d_maz), skims.shape[1])
    got = skims.values_at("BIKE_TIME", pairs)
    # 1.x's steps: the table's values (missing where unlisted), the TAZ backstop, the distance pairs
    ceiling = max(MAZ_TAZ) + 1
    keys = o_maz * ceiling + d_maz
    values = bike.set_index(bike.OMAZ * ceiling + bike.DMAZ).BIKE_TIME.astype(np.float32).reindex(keys).to_numpy()
    distance = walk.set_index(walk.OMAZ * ceiling + walk.DMAZ).DISTWALK.astype(np.float32).reindex(keys).to_numpy()
    taz_pos = {t: i for i, t in enumerate(TAZ)}
    backstop = np.asarray(taz["BIKE_TIME"])[[taz_pos[MAZ_TAZ[m]] for m in o_maz], [taz_pos[MAZ_TAZ[m]] for m in d_maz]]
    fractions = np.minimum(distance / 1.0, 1)
    want = np.where(np.isnan(values), backstop, fractions * backstop + (1 - fractions) * values).astype(np.float32)
    np.testing.assert_array_equal(got, want)
    blended = (o_maz == 101) & (d_maz == 102)  # listed in both tables: 0.25 of the TAZ value
    assert got[blended][0] == np.float32(0.25 * backstop[blended][0] + 0.75 * 1.25)
    assert np.isnan(got[(o_maz == 202) & (d_maz == 203)][0])  # listed for bike, no walk distance
    # skims without a blend distance are as before
    np.testing.assert_array_equal(skims.values_at("DIST", pairs), plain.values_at("DIST", pairs))


def test_a_single_blend_distance_blends_nothing_as_1x(two_zone, tmp_path):
    """1.x keeps a single number as {'DEFAULT': n} and looks the distance up by the skim's name, so no skim
    is blended; 0 is no blending either."""
    taz, plain, _, _ = two_zone
    mazs = np.array(list(MAZ_TAZ))
    o_maz, d_maz = (a.ravel() for a in np.meshgrid(mazs, mazs, indexing="ij"))
    for blend in (5, {"BIKE_TIME": 0}):
        skims = _blended_store(two_zone, tmp_path, blend)
        pairs = ZonePairs(skims.positions(o_maz), skims.positions(d_maz), skims.shape[1])
        np.testing.assert_array_equal(skims.values_at("BIKE_TIME", pairs), plain.values_at("BIKE_TIME", pairs))


def write_model(folder, taz_table=True, recode=True, first_maz=0):
    """A two-zone model's settings and files: TAZs 10, 20, 30 and MAZs 101... (or, with ``first_maz``,
    numbered one after the other), renumbered from 0 if ``recode``. Returns the MAZs' original numbers."""
    configs, data = folder / "configs", folder / "data"
    configs.mkdir(parents=True), data.mkdir()
    mazs = {m: (first_maz + i if first_maz else m) for i, m in enumerate(MAZ_TAZ)}
    rng = np.random.default_rng(5)
    write_omx(data / "taz.omx", {"DIST": rng.random((3, 3)), "WALK": rng.random((3, 3))}, lookup=TAZ)
    # the files in another order than the zones' numbers
    lu = pd.DataFrame({"MAZ": list(mazs.values()), "TAZ": list(MAZ_TAZ.values())}).iloc[::-1]
    lu.to_csv(data / "land_use.csv", index=False)
    lu.to_csv(data / "maz.csv", index=False)
    pd.DataFrame({"TAZ": TAZ[::-1]}).to_csv(data / "taz.csv", index=False)
    pd.DataFrame({"OMAZ": [mazs[101], mazs[301], mazs[202]], "DMAZ": [mazs[102], mazs[201], mazs[203]],
                  "WALK": [0.25, 1.7, 0.5]}).to_csv(data / "walk.csv", index=False)
    (configs / "network_los.yaml").write_text(
        "zone_system: 2\ntaz_skims: taz.omx\nmaz: maz.csv\nmaz_to_maz:\n  tables: [walk.csv]\n")
    (configs / "settings.yaml").write_text(
        f"recode_pipeline_columns: {recode}\ninput_table_list:\n"
        "  - tablename: land_use\n    filename: land_use.csv\n    rename_columns: {MAZ: zone_id}\n"
        "    recode_columns: {zone_id: zero-based" + (", TAZ: land_use_taz.TAZ" if taz_table else "") + "}\n"
        + ("  - tablename: land_use_taz\n    filename: taz.csv\n    index_col: TAZ\n"
           "    recode_columns: {TAZ: zero-based}\n" if taz_table else ""))
    return configs, data, np.array(list(mazs.values()))


@pytest.mark.parametrize("taz_table", [True, False])  # False: 1.x makes land_use_taz from the land use
@pytest.mark.parametrize("first_maz", [0, 7])
def test_renumbered_zones_have_the_values_of_the_original_ones(tmp_path, taz_table, first_maz):
    """recode_columns with recode_pipeline_columns: MAZs and TAZs are 0, 1, 2... in the run, and every pair
    of zones has the values it has with the original numbers."""
    from asim_core.skims import open_skims, prepare_skims_from_settings

    configs, data, mazs = write_model(tmp_path / "plain", taz_table, recode=False, first_maz=first_maz)
    plain = prepare_skims_from_settings([configs], [data], tmp_path / "plain")
    configs, data, _ = write_model(tmp_path / "new", taz_table, first_maz=first_maz)
    new = prepare_skims_from_settings([configs], [data], tmp_path / "new")
    assert new.zone_ids.tolist() == [0, 1, 2, 3, 4, 5]
    assert new.taz_of(np.arange(6)).tolist() == [0, 0, 1, 1, 1, 2]
    assert plain.taz_of(mazs).tolist() == list(MAZ_TAZ.values())
    o, d = (a.ravel() for a in np.meshgrid(np.arange(6), np.arange(6)))
    for store in (new, open_skims(new.path, [configs], [data])):  # (opened again: as worker processes do)
        for name in ("DIST", "WALK"):
            old = plain.values_at(name, ZonePairs(plain.positions(mazs[o]), plain.positions(mazs[d]), 6))
            np.testing.assert_array_equal(
                store.values_at(name, ZonePairs(store.positions(o), store.positions(d), 6)), old)


def test_renumbered_tazs_must_be_the_skims_rows(tmp_path):
    from asim_core.skims import prepare_skims_from_settings, skim_setup_problems

    configs, data, _ = write_model(tmp_path)
    assert not skim_setup_problems([configs], [data])
    (data / "taz.csv").write_text("TAZ\n10\n20\n")  # a TAZ of the skims missing
    with pytest.raises(ValueError, match="2 TAZs and the skims 3"):
        prepare_skims_from_settings([configs], [data], tmp_path)
    (data / "taz.csv").write_text("TAZ\n10\n20\n25\n")  # another TAZ in its place
    with pytest.raises(ValueError, match="row 2 of the skims is TAZ 30, and TAZ number 2 is 25"):
        prepare_skims_from_settings([configs], [data], tmp_path)


def test_zones_outside_the_zone_tables_are_named(tmp_path):
    from asim_core.skims import prepare_skims_from_settings

    configs, data, _ = write_model(tmp_path)
    (data / "walk.csv").write_text("OMAZ,DMAZ,WALK\n101,999,0.5\n")
    with pytest.raises(ValueError, match=r"walk.csv, DMAZ: zones that aren't in the model's.*\[999\]"):
        prepare_skims_from_settings([configs], [data], tmp_path)


def test_psrc_example_as_1x(tmp_path):
    """1.x's PSRC example (two zones): land_use_taz read from its own file (taz.csv), the land use's TAZ
    column, and maz_to_maz.max_blend_distance of 0 (no blending). Every step in asim_core, none with 1.x's
    code, and every output file 1.x's."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import subprocess
    import sys
    from pathlib import Path

    from asim_core.output_compare import compare_output_files

    psrc = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "placeholder_psrc"
    common = ["-c", "configs", "-c", str(Path(__file__).parent / "as_1x"), "-d", "data"]
    check = subprocess.run([sys.executable, "-m", "asim_core", "check", "-w", str(psrc), *common],
                           capture_output=True, text=True)
    assert check.returncode == 0 and ", 0 with 1.x's code" in check.stdout, check.stdout[-3000:]
    ours = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(psrc), *common, "-o",
                           str(tmp_path / "asim_core")], capture_output=True, text=True)
    assert ours.returncode == 0, ours.stderr[-3000:]
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *common, "-o", str(tmp_path / "asim1")],
                            cwd=psrc, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    rows = compare_output_files(tmp_path / "asim_core", tmp_path / "asim1")
    different = [r for r in rows if r[1] != "exact"]
    assert len(rows) >= 16 and not different, different


def test_psrc_example_with_renumbered_zones(tmp_path):
    """The PSRC example with recode_pipeline_columns: True (it lists the recode_columns): every output table
    is 1.x's. 1.x leaves its trip matrices empty then; asim_core's are those of the run with the original zone
    numbers, by the same TAZs."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import subprocess
    import sys
    from pathlib import Path

    from asim_core.omx import read_omx
    from asim_core.output_compare import compare_output_files

    psrc = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "placeholder_psrc"
    runs = {}
    for name, program, recode in [("ours", "asim_core", True), ("theirs", "activitysim", True),
                                  ("original", "asim_core", False)]:
        overlay = tmp_path / f"configs_{name}"
        overlay.mkdir()
        (overlay / "settings.yaml").write_text(
            f"inherit_settings: True\nrecode_pipeline_columns: {recode}\nhouseholds_sample_size: 100\n")
        runs[name] = subprocess.Popen(
            [sys.executable, "-m", program, "run", "-c", str(overlay), "-c", "configs", "-c",
             str(Path(__file__).parent / "as_1x"), "-d", "data", "-o", str(tmp_path / name)], cwd=psrc, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        (tmp_path / name).mkdir()
    for name, run in runs.items():
        _, err = run.communicate()
        assert run.returncode == 0, (name, err[-3000:])
    rows = compare_output_files(tmp_path / "ours", tmp_path / "theirs")
    different = [r for r in rows if r[1] != "exact" and not r[0].endswith(".omx")]
    assert len(rows) >= 16 and not different, different
    files = sorted(p.name for p in (tmp_path / "ours").glob("trips_*.omx"))
    assert len(files) == 5
    for name in files:
        (new, new_zones, _), (old, old_zones, _) = read_omx(tmp_path / "ours" / name), read_omx(
            tmp_path / "original" / name)
        assert sorted(new) == sorted(old) and new
        a, b = np.argsort(new_zones["TAZ"]), np.argsort(old_zones["TAZ"])
        assert new_zones["TAZ"][a].tolist() == old_zones["TAZ"][b].tolist()
        for m in new:
            np.testing.assert_array_equal(new[m][np.ix_(a, a)], old[m][np.ix_(b, b)], err_msg=m)
