import gc
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from asim_core.component import Component, ContractError
from asim_core.runner import Runner, StartupCheckError
from asim_core.skims import (
    SkimStore,
    fingerprint,
    import_omx,
    omx_files_from_settings,
    prepare_skims,
    prepare_skims_from_settings,
)
from asim_core.store import Store, Table

tables = pytest.importorskip("tables")  # only needed for importing OMX


def write_omx(path, mats, lookup=None):
    with tables.open_file(str(path), "w") as f:
        f.root._v_attrs["OMX_VERSION"] = b"0.2"
        shape = next(iter(mats.values())).shape
        f.root._v_attrs["SHAPE"] = np.array(shape, dtype=np.int32)
        f.create_group("/", "data")
        for name, m in mats.items():
            f.create_carray("/data", name, obj=np.asarray(m, dtype=np.float64))
        if lookup is not None:
            f.create_group("/", "lookup")
            f.create_carray("/lookup", "zone_number", obj=np.asarray(lookup))


def bump_mtime(path):
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


@pytest.fixture
def omx(tmp_path):
    """A tiny OMX file: 3 zones, one plain skim and one per time period."""
    path = tmp_path / "skims.omx"
    rng = np.random.default_rng(1)
    mats = {"DIST": rng.random((3, 3)) * 10, "TIME__AM": rng.random((3, 3)) * 30,
            "TIME__PM": rng.random((3, 3)) * 30}
    write_omx(path, mats)
    return path, mats


def test_import_and_read(omx, tmp_path):
    path, mats = omx
    store = import_omx(path, tmp_path / "store")
    assert store.names == ["DIST", "TIME__AM", "TIME__PM"]
    assert store.dtype == np.float32
    for name, m in mats.items():
        np.testing.assert_array_equal(store[name], m.astype(np.float32))
    reopened = SkimStore(tmp_path / "store")
    np.testing.assert_array_equal(reopened["DIST"], store["DIST"])
    with pytest.raises(ValueError):
        reopened["DIST"][0, 0] = 1.0  # read-only
    with pytest.raises(FileExistsError):
        import_omx(path, tmp_path / "store")  # never overwritten


def test_zone_positions(omx, tmp_path):
    path, _ = omx
    default = import_omx(path, tmp_path / "a")
    assert default.positions([2, 0]).tolist() == [2, 0]
    with pytest.raises(KeyError):
        default.positions([3])
    numbered = import_omx(path, tmp_path / "b", zone_ids=[101, 102, 103])
    assert numbered.positions([103, 101]).tolist() == [2, 0]
    with pytest.raises(KeyError):
        numbered.positions([5])
    with pytest.raises(KeyError, match="no skim named"):
        numbered["NOPE"]


def test_fingerprint_changes_when_the_file_changes(omx):
    path, _ = omx
    before = fingerprint([path])
    assert fingerprint([path]) == before
    bump_mtime(path)
    assert fingerprint([path]) != before
    assert fingerprint([path], dtype="float64") != fingerprint([path])


def test_read_skim_cache_off_imports_every_run(omx, tmp_path):
    path, _ = omx
    cache = tmp_path / "cache"
    first = prepare_skims([path], cache, reuse=False)
    second = prepare_skims([path], cache, reuse=False)
    assert second.path != first.path  # a new folder: never overwritten
    np.testing.assert_array_equal(first["DIST"], second["DIST"])  # the first is still readable
    remaining = [p for p in cache.iterdir() if p.name.startswith("asim_core_taz_")]
    if sys.platform == "win32":
        # Windows can't delete a file that is memory-mapped: the first cache, still open here,
        # is left, and removed by a later preparation once it's closed
        assert second.path in remaining
        first_path = first.path
        del first
        gc.collect()
        prepare_skims([path], cache, reuse=False)
        assert not first_path.exists()
    else:
        assert remaining == [second.path]  # old folder removed


class WindowsLikeFiles:
    """
    Windows' rule for memory-mapped files, on any system: a data file open in
    some process can't be deleted (PermissionError), and removing a folder
    deletes its files one by one, in name order (skims.json, then
    skims.npy), stopping at the first that can't go.
    """

    def __init__(self, monkeypatch):
        import asim_core.skims as sk

        self.open: set[Path] = set()
        real_unlink = Path.unlink

        def unlink(path, missing_ok=False):
            if Path(path).resolve() in self.open:
                raise PermissionError(32, "The process cannot access the file because it is being used by "
                                          "another process")
            return real_unlink(path, missing_ok=missing_ok)

        def rmtree(path, *args, **kwargs):
            path = Path(path)
            for f in sorted(path.iterdir()):
                f.unlink()
            path.rmdir()

        monkeypatch.setattr(Path, "unlink", unlink)
        monkeypatch.setattr(sk.shutil, "rmtree", rmtree)

    def opened(self, store):
        from asim_core.skims import DATA

        self.open.add((store.path / DATA).resolve())

    def closed(self, store_path):
        from asim_core.skims import DATA

        self.open.discard((store_path / DATA).resolve())


def test_an_open_cache_is_left_whole_and_removed_once_closed(omx, tmp_path, monkeypatch):
    """A cache still open elsewhere (Windows) is left whole, manifest included, and removed by a later run once
    closed; never half-deleted, which would leave a folder no run recognizes or removes."""
    from asim_core.skims import DATA, MANIFEST

    files = WindowsLikeFiles(monkeypatch)
    path, _ = omx
    cache = tmp_path / "cache"
    first = prepare_skims([path], cache, reuse=False)
    files.opened(first)
    second = prepare_skims([path], cache, reuse=False)
    files.opened(second)
    assert (first.path / MANIFEST).exists() and (first.path / DATA).exists()  # left whole while open
    first_path = first.path
    del first  # really closed too: on Windows the store's own memory map would still hold the file
    gc.collect()
    files.closed(first_path)
    third = prepare_skims([path], cache, reuse=False)
    assert not first_path.exists()  # closed: removed
    assert (second.path / MANIFEST).exists() and (second.path / DATA).exists()  # still open: whole
    assert len({first_path, second.path, third.path}) == 3


def test_fresh_imports_get_their_own_folders_when_old_ones_are_open(omx, tmp_path, monkeypatch):
    """Imports in the same second, every older cache still open: each gets a folder of its own, never
    overwriting one."""
    files = WindowsLikeFiles(monkeypatch)
    path, _ = omx
    cache = tmp_path / "cache"
    stores = []
    for _ in range(4):
        stores.append(prepare_skims([path], cache, reuse=False))
        files.opened(stores[-1])
    assert len({s.path for s in stores}) == 4
    for s in stores:
        np.testing.assert_array_equal(s["DIST"], stores[0]["DIST"])


def test_a_half_deleted_cache_is_cleared_and_its_name_reused(omx, tmp_path):
    """A cache folder without its manifest (left by an interrupted removal, e.g. by an earlier version on
    Windows) is removed, and the name it held is used again, so read_skim_cache keeps reusing one cache."""
    from asim_core.skims import MANIFEST

    path, _ = omx
    cache = tmp_path / "cache"
    first = prepare_skims([path], cache, reuse=True)
    stable = first.path
    del first
    gc.collect()
    (stable / MANIFEST).unlink()  # what the old removal left on Windows
    again = prepare_skims([path], cache, reuse=True)
    assert again.path == stable and (stable / MANIFEST).exists()
    assert [p for p in cache.iterdir() if p.name.startswith("asim_core_taz_")] == [stable]


def test_read_skim_cache_on_reuses_only_unchanged_skims(omx, tmp_path):
    path, mats = omx
    cache = tmp_path / "cache"
    first = prepare_skims([path], cache, reuse=True)
    again = prepare_skims([path], cache, reuse=True)
    assert again.path == first.path  # reused

    # assignment writes new skims: the cache must not be reused
    new = {k: v + 1.0 for k, v in mats.items()}
    write_omx(path, new)
    bump_mtime(path)
    updated = prepare_skims([path], cache, reuse=True)
    assert updated.path != first.path
    np.testing.assert_array_equal(updated["DIST"], new["DIST"].astype(np.float32))


def test_cleanup_leaves_other_models_caches_alone(omx, tmp_path):
    path, mats = omx
    other = tmp_path / "other.omx"
    write_omx(other, {"DIST": np.ones((3, 3))})
    cache = tmp_path / "cache"
    mine = prepare_skims([path], cache)
    theirs = prepare_skims([other], cache)
    assert mine.path.exists() and theirs.path.exists()
    mine_path = mine.path
    del mine  # released, as at the end of a run (Windows can't delete a cache that is still open)
    gc.collect()
    newer = prepare_skims([path], cache)  # replaces only the older cache of the same files
    assert not mine_path.exists() and newer.path.exists() and theirs.path.exists()


def test_later_files_win_and_unknown_periods_are_skipped(tmp_path):
    a, b = tmp_path / "a.omx", tmp_path / "b.omx"
    write_omx(a, {"DIST": np.ones((2, 2)), "TIME__AM": np.ones((2, 2)), "TIME__XX": np.ones((2, 2))})
    write_omx(b, {"DIST": np.full((2, 2), 2.0)})
    with pytest.warns(UserWarning) as record:
        store = import_omx([a, b], tmp_path / "s", periods=["AM", "PM"])
    messages = " ".join(str(w.message) for w in record)
    assert "duplicate skim 'DIST'" in messages and "unknown time period 'XX'" in messages
    assert store.names == ["DIST", "TIME__AM"]
    assert store["DIST"][0, 0] == 2.0


def test_a_failed_import_leaves_nothing_behind(tmp_path):
    bad = tmp_path / "bad.omx"
    write_omx(bad, {"DIST": np.ones((2, 3))})  # not square
    with pytest.raises(ValueError, match="square"):
        prepare_skims([bad], tmp_path / "cache")
    assert not any((tmp_path / "cache").iterdir())


def test_files_found_as_1x_does(tmp_path):
    configs, data1, data2 = (tmp_path / d for d in ("configs", "data1", "data2"))
    for d in (configs, data1, data2):
        d.mkdir()
    write_omx(data2 / "skims1.omx", {"DIST": np.ones((2, 2))})
    write_omx(data2 / "skims2.omx", {"TIME__AM": np.ones((2, 2))})
    for value in ["taz_skims: skims*.omx",
                  "taz_skims: [skims1.omx, skims2.omx]",
                  "taz_skims:\n  omx: skims*.omx"]:
        (configs / "network_los.yaml").write_text(value + "\nskim_time_periods:\n  labels: [AM, PM]\n")
        found = omx_files_from_settings([configs], [data1, data2])
        assert [p.name for p in found] == ["skims1.omx", "skims2.omx"]
    store = prepare_skims_from_settings([configs], [data1, data2], tmp_path / "out")
    assert store.names == ["DIST", "TIME__AM"]
    assert store.path.parent == tmp_path / "out" / "cache"
    (configs / "network_los.yaml").write_text("taz_skims: missing.omx\n")
    with pytest.raises(FileNotFoundError):
        omx_files_from_settings([configs], [data1, data2])


def _write_settings(configs, recode: bool | None):
    lines = ["input_table_list:", "  - tablename: land_use", "    index_col: zone_id"]
    if recode is not None:
        lines += ["    recode_columns:", "      zone_id: zero-based"]
        lines += [f"recode_pipeline_columns: {recode}"]
    (configs / "settings.yaml").write_text("\n".join(lines) + "\n")
    (configs / "network_los.yaml").write_text("taz_skims: skims.omx\n")


def test_zone_numbers_follow_1x_recoding_rules(tmp_path):
    from asim_core.skims import land_use_zones_recoded

    configs, data = tmp_path / "configs", tmp_path / "data"
    configs.mkdir(), data.mkdir()
    write_omx(data / "skims.omx", {"DIST": np.arange(9.0).reshape(3, 3)}, lookup=[10, 20, 30])

    # recoding off (1.x's default, as in MWCOG): original zone numbers, via the OMX lookup
    _write_settings(configs, recode=False)
    assert not land_use_zones_recoded([configs])
    store = prepare_skims_from_settings([configs], [data], tmp_path / "out1")
    assert store.positions([30, 10]).tolist() == [2, 0]

    # recode_columns alone does nothing without recode_pipeline_columns
    _write_settings(configs, recode=None)
    assert not land_use_zones_recoded([configs])

    # both set (as in MTC): zones renumbered 0, 1, 2 = matrix positions
    _write_settings(configs, recode=True)
    assert land_use_zones_recoded([configs])
    store = prepare_skims_from_settings([configs], [data], tmp_path / "out2")
    assert store.positions([2, 0]).tolist() == [2, 0]
    assert store.omx_zone_numbers.tolist() == [10, 20, 30]


def test_zone_order_is_checked_against_land_use(tmp_path):
    from asim_core.skims import check_zone_order

    write_omx(tmp_path / "skims.omx", {"DIST": np.ones((3, 3))}, lookup=[10, 20, 30])
    store = import_omx(tmp_path / "skims.omx", tmp_path / "s")
    good = Table("land_use", np.array([0, 1, 2]), "zone_id", {"_original_zone_id": np.array([10, 20, 30])})
    bad = Table("land_use", np.array([0, 1, 2]), "zone_id", {"_original_zone_id": np.array([10, 30, 20])})
    assert check_zone_order(store, good) is None
    assert "doesn't match land_use" in check_zone_order(store, bad)


def _store():
    return Store([Table("land_use", np.array([0, 1, 2]), "zone_id", {"x": np.ones(3)})])


def test_components_must_declare_skims(omx, tmp_path):
    path, mats = omx
    skims = import_omx(path, tmp_path / "s")

    def run(ctx):
        pos = ctx.skim_positions(ctx.ids("land_use"))
        return {"land_use": {"d": ctx.skim("DIST", pos, pos)}}

    ok = Component("ok", run, needs={"land_use": [], "skims": ["DIST"]}, provides={"land_use": ["d"]})
    store = _store()
    Runner([ok], tmp_path / "r1", skims=skims).run(["ok"], store)
    np.testing.assert_array_equal(store["land_use"]["d"], np.diag(mats["DIST"]).astype(np.float32))

    sneaky = Component("sneaky", run, needs={"land_use": [], "skims": ["TIME__AM"]},
                       provides={"land_use": ["d"]})
    with pytest.raises(ContractError, match="skims.DIST"):
        Runner([sneaky], tmp_path / "r2", skims=skims).run(["sneaky"], _store())

    missing = Component("missing", run, needs={"land_use": [], "skims": ["TOLL"]},
                        provides={"land_use": ["d"]})
    with pytest.raises(StartupCheckError, match="TOLL"):
        Runner([missing], tmp_path / "r3", skims=skims).run(["missing"], _store())
    with pytest.raises(StartupCheckError, match="no skim store"):
        Runner([ok], tmp_path / "r4").run(["ok"], _store())


def test_skim_access_and_lookup_options_give_the_same_values(tmp_path):
    """Every way of holding skims (memory-mapped, pages mapped up front, in memory) and of
    looking them up (2-D indexing, 1-D gather) gives the reference's values, bit for bit."""
    from asim_core.seams import Engine

    rng = np.random.default_rng(1)
    mats = {f"S{k}__{p}": rng.random((40, 40)).astype(np.float64) for k in range(5) for p in ("AM", "MD")}
    path = tmp_path / "s.omx"
    write_omx(path, mats)
    store = import_omx(path, tmp_path / "cache")
    o, d = rng.integers(0, 40, 5000), rng.integers(0, 40, 5000)
    names = ["S1__AM", "S3__MD", "S4__AM"]
    ref = {n: store[n][o, d] for n in names}
    for access in ("memory_map", "prefault", "in_memory", "whole", "flipped", "flipped_prefetch"):
        for lookup in ("index_2d", "flat_take"):
            e = Engine({"skim_access": access, "skim_lookup": lookup})
            held = e.skim_access(store, names)
            for n in names:
                assert np.array_equal(e.skim_lookup(held[n], o, d), ref[n]), (access, lookup, n)
            assert np.array_equal(held.positions(np.arange(5)), store.positions(np.arange(5)))


def test_flipped_skims_give_the_same_values_and_are_built_once(tmp_path, monkeypatch):
    """'flipped': a period's skims for a set of zone pairs read at once at the first skim asked for;
    the values are the skim cache's, bit for bit, both ways round, for subsets and skims without a period;
    the flipped files are built once, next to the cache, and reused."""
    from asim_core.skim_access import FlippedSkims
    from asim_core.skims import ZonePairs

    rng = np.random.default_rng(3)
    mats = {f"S{k}__{p}": rng.random((30, 30)).astype(np.float32) for k in range(4) for p in ("AM", "MD")}
    mats["DIST"] = rng.random((30, 30)).astype(np.float32)
    write_omx(tmp_path / "s.omx", mats)
    store = import_omx(tmp_path / "s.omx", tmp_path / "cache")
    monkeypatch.setattr(FlippedSkims, "MIN_DECLARED", 1)  # small test data: every request may use blocks
    monkeypatch.setattr(FlippedSkims, "DENSE_SHARE", 1.0)
    held = FlippedSkims(store, list(mats))
    assert not (store.path / "flipped").exists()  # built when first needed
    o, d = rng.integers(0, 30, 500), rng.integers(0, 30, 500)
    pairs = ZonePairs(o, d, 30)
    sub = pairs.subset(("period", "AM"), np.arange(0, 500, 3))
    held.values_at("S0__MD", pairs)
    built = {f.name: f.stat().st_mtime_ns for f in (store.path / "flipped").glob("*.npy")}
    assert sorted(n.split("-")[0] for n in built) == ["AM", "MD", "_no_period"]  # all skims: none declared
    for zp in (pairs, pairs.reversed(), sub):
        for name in ["S1__AM", "S2__AM", "S0__AM", "S3__AM"]:
            got = held.values_at(name, zp)
            assert got.flags.c_contiguous and got.dtype == np.float32
            assert np.array_equal(got, store[name][zp.orig, zp.dest]), name
    assert np.array_equal(held.values_at("DIST", pairs), store["DIST"][o, d])
    assert held.values_at("NOT_A_SKIM", pairs) is None
    assert held.blocks_read == 5  # MD; AM both ways and a subset; skims without a period
    # a block goes as soon as its zone pairs do (the batch is done)
    import gc

    kept = held._bytes
    del pairs, sub, zp
    gc.collect()
    assert held._bytes < kept and not held._blocks
    pairs = ZonePairs(o, d, 30)
    # a period the step declares few skims of, or pairs covering most zone pairs: looked up as usual
    monkeypatch.setattr(FlippedSkims, "MIN_DECLARED", 3)
    few = FlippedSkims(store, ["S0__AM", "S1__AM", "S0__MD", "S1__MD", "S2__MD"])
    assert few.values_at("S0__AM", pairs) is None and few.values_at("S1__AM", pairs) is None
    assert few.values_at("S0__MD", pairs) is not None
    monkeypatch.setattr(FlippedSkims, "MIN_DECLARED", 1)
    monkeypatch.setattr(FlippedSkims, "DENSE_SHARE", 0.25)
    dense = FlippedSkims(store, list(mats))
    assert dense.values_at("S0__MD", pairs) is None  # 500 pairs > a quarter of 900
    monkeypatch.setattr(FlippedSkims, "DENSE_SHARE", 1.0)
    # too big a block: looked up as usual
    small = FlippedSkims(store, list(mats))
    small.BLOCK_BYTES = 100
    assert small.values_at("S1__MD", pairs) is None
    # the files are reused, not rebuilt
    again = FlippedSkims(store, list(mats))
    again.values_at("S0__AM", pairs)
    again.values_at("S1__AM", pairs)
    assert {f.name: f.stat().st_mtime_ns for f in (store.path / "flipped").glob("*.npy")} == built


def test_flipped_files_hold_only_the_declared_skims(tmp_path, monkeypatch):
    """With the model's declared skims noted on the store, the flipped files hold only those (per period);
    any other skim is looked up as usual; other declared skims give files of their own; the same are reused."""
    from asim_core.skim_access import FlippedSkims
    from asim_core.skims import ZonePairs

    monkeypatch.setattr(FlippedSkims, "MIN_DECLARED", 1)
    monkeypatch.setattr(FlippedSkims, "DENSE_SHARE", 1.0)
    rng = np.random.default_rng(4)
    mats = {f"S{k}__{p}": rng.random((20, 20)).astype(np.float32) for k in range(4) for p in ("AM", "MD")}
    mats["DIST"] = rng.random((20, 20)).astype(np.float32)
    write_omx(tmp_path / "s.omx", mats)
    store = import_omx(tmp_path / "s.omx", tmp_path / "cache")
    store.declared = frozenset({"S0__AM", "S2__AM", "S3__AM", "DIST"})
    held = FlippedSkims(store, list(mats))
    pairs = ZonePairs(rng.integers(0, 20, 300), rng.integers(0, 20, 300), 20)
    for name in ["S2__AM", "S0__AM", "S3__AM", "DIST"]:
        assert np.array_equal(held.values_at(name, pairs), store[name][pairs.orig, pairs.dest]), name
    assert held.values_at("S1__AM", pairs) is None  # not declared: looked up as usual
    assert held.values_at("S0__MD", pairs) is None  # no MD skim declared: no MD file
    files = {f.name: f.stat().st_mtime_ns for f in (store.path / "flipped").glob("*.npy")}
    assert sorted(n.split("-")[0] for n in files) == ["AM", "_no_period"]
    am = next(n for n in files if n.startswith("AM"))
    assert np.load(store.path / "flipped" / am, mmap_mode="r").shape == (20, 20, 3)
    # other declared skims: files of their own; the same ones again: reused
    store.declared = frozenset({"S0__AM", "S1__AM"})
    other = FlippedSkims(store, list(mats))
    assert np.array_equal(other.values_at("S1__AM", pairs), store["S1__AM"][pairs.orig, pairs.dest])
    assert len(list((store.path / "flipped").glob("AM-*.npy"))) == 2
    store.declared = frozenset({"S0__AM", "S2__AM", "S3__AM", "DIST"})
    FlippedSkims(store, list(mats)).values_at("S0__AM", pairs)
    assert (store.path / "flipped" / am).stat().st_mtime_ns == files[am]


def test_page_runs_are_the_rows_pages_in_runs_of_adjacent_pages():
    """page_runs: every page a row touches, and no other, in maximal runs of adjacent pages."""
    from asim_core.skim_flipped import page_runs

    rng = np.random.default_rng(7)
    for row_bytes in (100, 844, 4096, 9000):
        starts = np.sort(rng.integers(0, 200, 300)) * row_bytes + 37  # repeats, neighbours and gaps
        first, count = page_runs(starts, row_bytes, 4096)
        got = np.concatenate([np.arange(f, f + c) for f, c in zip(first, count, strict=True)])
        want = np.unique(np.concatenate([np.arange(b // 4096, (b + row_bytes - 1) // 4096 + 1) for b in starts]))
        assert np.array_equal(got, want), row_bytes
        assert np.all(first[1:] > first[:-1] + count[:-1])  # runs apart: none touches the next
    first, count = page_runs(np.array([], dtype=np.int64), 100)
    assert len(first) == len(count) == 0


def _flipped_group(tmp_path, zones=60, skims=7):
    from asim_core.skim_flipped import flipped_groups

    rng = np.random.default_rng(8)
    mats = {f"S{k}__AM": rng.random((zones, zones)).astype(np.float32) for k in range(skims)}
    write_omx(tmp_path / "s.omx", mats)
    store = import_omx(tmp_path / "s.omx", tmp_path / "cache")
    return store, flipped_groups(store)["AM"], rng


def test_flipped_prefetch_asks_for_the_rows_pages_and_reads_the_same_values(tmp_path, monkeypatch):
    """gather(prefetch=True): the values are gather()'s, bit for bit; Linux: madvise(WILLNEED) on page-aligned
    runs covering every row asked for and no page without one; Windows: PrefetchVirtualMemory with the same
    pages as virtual addresses; a hint refused is no error."""
    import mmap

    from asim_core import skim_flipped
    from asim_core.skims import ZonePairs

    store, group, rng = _flipped_group(tmp_path)
    page = mmap.PAGESIZE
    pairs = ZonePairs(rng.integers(0, 60, 400), rng.integers(0, 60, 400), 60)
    want = group.gather(pairs)
    rows = np.unique(pairs.flat)
    needed = np.unique(np.concatenate([np.arange((group._rows_at + r * group.row_bytes) // page,
                                                 (group._rows_at + (r + 1) * group.row_bytes - 1) // page + 1)
                                       for r in rows]))

    class Advice:  # the memory map, recording what it's asked
        def __init__(self, fail=False):
            self.calls, self.fail = [], fail

        def madvise(self, option, start, length):
            if self.fail:
                raise OSError("not supported")
            self.calls.append((option, start, length))

    native = skim_flipped._WINDOWS_PREFETCH  # this system's own call (None but on Windows)
    monkeypatch.setattr(skim_flipped, "_WINDOWS_PREFETCH", None)
    monkeypatch.setattr(skim_flipped, "MADV_WILLNEED", getattr(mmap, "MADV_WILLNEED", 3))  # Windows' mmap has none
    real, group._mmap = group._mmap, Advice()
    assert np.array_equal(group.gather(pairs, prefetch=True), want)
    calls = group._mmap.calls
    assert {c[0] for c in calls} == {skim_flipped.MADV_WILLNEED} and all(c[1] % page == 0 for c in calls)
    asked = np.concatenate([np.arange(c[1] // page, (c[1] + c[2]) // page) for c in calls])
    assert np.array_equal(asked, needed) and group.pages_prefetched == len(needed)
    group._mmap = Advice(fail=True)
    assert np.array_equal(group.gather(pairs, prefetch=True), want)
    group._mmap = real
    monkeypatch.setattr(skim_flipped, "_WINDOWS_PREFETCH", native)
    assert np.array_equal(group.gather(pairs, prefetch=True), want)  # this system's own call, for real

    seen = []
    monkeypatch.setattr(skim_flipped, "_WINDOWS_PREFETCH", lambda a, n: seen.append((a.copy(), n.copy())))
    assert np.array_equal(group.gather(pairs, prefetch=True), want)
    (addresses, sizes), = seen
    assert np.all(addresses % page == 0)
    base = group.data.ctypes.data
    got = np.concatenate([np.arange(a // page, (a + n) // page) for a, n in zip(addresses, sizes, strict=True)])
    want_pages = np.unique(np.concatenate([np.arange((base + r * group.row_bytes) // page,
                                                     (base + (r + 1) * group.row_bytes - 1) // page + 1)
                                           for r in rows]))
    assert np.array_equal(got, want_pages)


def test_whole_skims_keep_the_most_recently_used_within_their_budget(tmp_path):
    """'whole' reads a skim once while it stays within the budget, again once let go; same values."""
    from asim_core.skim_access import WholeSkims

    rng = np.random.default_rng(2)
    mats = {f"S{k}": rng.random((30, 30)).astype(np.float32) for k in range(4)}
    write_omx(tmp_path / "s.omx", mats)
    store = import_omx(tmp_path / "s.omx", tmp_path / "cache")
    one = 30 * 30 * 4
    held = WholeSkims(store, list(mats), budget=2 * one)  # room for two
    for name in ["S0", "S1", "S0", "S2", "S0", "S1"]:
        assert np.array_equal(held[name], store[name])
    # S0, S1 read; S0 kept (used again); S2 read, S1 let go; S0 kept; S1 read again
    assert held.reads == 4
    with pytest.raises(KeyError):
        held["MISSING"]


def test_prefault_without_madvise_reads_the_pages(tmp_path, monkeypatch):
    """On Windows a memory map has no madvise: prefault reads one value per page instead, same values."""
    import asim_core.skim_access as sa

    rng = np.random.default_rng(2)
    mats = {f"S{k}": rng.random((60, 60)) for k in range(3)}
    write_omx(tmp_path / "s.omx", mats)
    store = import_omx(tmp_path / "s.omx", tmp_path / "cache")

    class NoMadvise:  # what a memory map looks like on Windows, for prefault's purposes
        pass

    monkeypatch.setattr(sa, "_skim_ranges", lambda st, names: (NoMadvise(), []))
    held = sa.prefault(store, ["S0", "S2", "MISSING"])
    assert held is store
    for n in ("S0", "S2"):
        assert np.array_equal(held[n][:, :], mats[n].astype(np.float32))  # the cache holds float32, as 1.x loads skims


def test_zones_without_a_lookup_are_numbered_from_1_as_in_1x(tmp_path):
    """Original zone numbers and no zone lookup in the OMX file: 1.x reads zone z from
    row z - 1 ("assume this is a one-based skim map"). Renumbered zones: zone i is row i."""
    configs, data = tmp_path / "configs", tmp_path / "data"
    configs.mkdir(), data.mkdir()
    mat = np.arange(9.0).reshape(3, 3)
    write_omx(data / "skims.omx", {"DIST": mat})

    _write_settings(configs, recode=False)
    store = prepare_skims_from_settings([configs], [data], tmp_path / "out1")
    assert store.positions([1, 3]).tolist() == [0, 2]
    with pytest.raises(KeyError):
        store.positions([0])  # no zone 0
    with pytest.raises(KeyError):
        store.positions([4])

    _write_settings(configs, recode=True)
    store = prepare_skims_from_settings([configs], [data], tmp_path / "out2")
    assert store.positions([0, 2]).tolist() == [0, 2]


def test_a_zone_lookup_in_any_order_finds_the_right_values(tmp_path):
    """Zones listed out of order in the OMX lookup are matched by number, with both lookups."""
    from asim_core.seams import Engine

    order = [30, 10, 20]  # matrix rows/columns, not ascending
    mat = np.array([[0.0, 1, 2], [3, 4, 5], [6, 7, 8]])  # mat[i, j] = 3 * i + j
    write_omx(tmp_path / "skims.omx", {"DIST": mat}, lookup=order)
    store = import_omx(tmp_path / "skims.omx", tmp_path / "s", zone_ids="omx")
    orig, dest = np.array([10, 10, 30, 20]), np.array([30, 20, 10, 20])
    row = {z: i for i, z in enumerate(order)}
    expected = np.array([mat[row[o], row[d]] for o, d in zip(orig, dest)], dtype=np.float32)
    for lookup in ("index_2d", "flat_take"):
        got = Engine({"skim_lookup": lookup}).skim_lookup(
            store["DIST"], store.positions(orig), store.positions(dest))
        assert np.array_equal(got, expected), lookup


class _Problems:
    def __init__(self):
        self.found = []

    def add(self, level, table, column, message, *args, **kwargs):
        self.found.append((level, message))


@pytest.mark.parametrize("lookup, zones, recoded, expect", [
    (None, [1, 2, 3], False, None),                       # zone z is row z
    (None, [0, 1, 2], False, "outside 1 to 3"),           # zone 0 has no row
    (None, [1, 2, 7], False, "outside 1 to 3"),
    (None, [1, 2], False, "have no land use"),            # fewer zones than rows: warning
    (None, [1, 2, 3], True, None),                        # renumbered: i-th smallest zone is row i
    (None, [1, 2, 7], True, "gaps"),                      # can't be checked: warning
    ([30, 10, 20], [10, 20, 30], False, None),            # any order, matched by number
    ([30, 10, 20], [10, 20, 30], True, "ascending zone order"),  # renumbered: lookup ignored by 1.x
    ([10, 20, 30], [10, 20, 30], True, None),
    ([10, 20, 30], [10, 40], False, "not in the skims"),
])
def test_input_checks_find_zones_where_1x_would_look(lookup, zones, recoded, expect):
    from asim_core.inputs.checks import _Checker

    p = _Problems()
    _Checker._check_skim_zones(p, Path("skims.omx"), (3, 3),
                               None if lookup is None else np.array(lookup), np.sort(np.array(zones)), recoded)
    if expect is None:
        assert p.found == []
    else:
        assert len(p.found) == 1 and expect in p.found[0][1], p.found


def test_zone_pairs_share_positions_and_give_the_same_values():
    from asim_core.seams import Engine
    from asim_core.skims import ZonePairs

    rng = np.random.default_rng(3)
    m = rng.random((30, 30)).astype(np.float32)
    o, d = rng.integers(0, 30, 1000), rng.integers(0, 30, 1000)
    pairs = ZonePairs(o, d, 30)
    rows = np.flatnonzero(o % 2 == 0)
    for lookup in ("index_2d", "flat_take"):
        e = Engine({"skim_lookup": lookup})
        assert np.array_equal(e.skim_lookup(m, o, d, pairs=pairs), m[o, d])
        assert np.array_equal(e.skim_lookup(m, d, o, pairs=pairs.reversed()), m[d, o])
        sub = pairs.subset("even", rows)
        assert np.array_equal(e.skim_lookup(m, sub.orig, sub.dest, pairs=sub), m[o[rows], d[rows]])
    assert pairs.reversed().reversed() is pairs
    assert pairs.subset("even", rows) is pairs.subset("even", rows)


@pytest.mark.parametrize("asks", [True, False], ids=["network_los asks for a cache", "it asks for none"])
def test_run_leaves_a_skim_cache_only_where_1x_would(asks, tmp_path):
    """1.x writes a skim cache to the output folder only with write_skim_cache (or read_skim_cache); asim_core
    always imports the OMX files into one for the run, and removes it at the end unless the settings ask for
    one (it would read the OMX files again next time anyway). Pipelines that archive the whole output folder
    after each run then archive what they would with 1.x."""
    import subprocess
    import sys

    import yaml

    mtc = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "prototype_mtc"
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    los = yaml.safe_load((mtc / "configs" / "network_los.yaml").read_text(encoding="utf-8"))
    los["write_skim_cache"], los["read_skim_cache"] = asks, False
    (overlay / "network_los.yaml").write_text(yaml.safe_dump(los, sort_keys=False), encoding="utf-8")
    (overlay / "settings.yaml").write_text(yaml.safe_dump(
        {"inherit_settings": True, "households_sample_size": 100,
         "models": ["initialize_landuse", "initialize_households", "compute_accessibility"]}, sort_keys=False),
        encoding="utf-8")
    out = tmp_path / "output"
    res = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(mtc), "-c", str(overlay), "-c",
                          "configs", "-c", str(Path(__file__).parent / "as_1x"), "-d", "data", "-o", str(out)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    caches = sorted(p.name for p in (out / "cache").glob("asim_core_taz_*"))
    assert len(caches) == (1 if asks else 0), caches
    assert ("skim cache removed" in res.stderr) == (not asks)
