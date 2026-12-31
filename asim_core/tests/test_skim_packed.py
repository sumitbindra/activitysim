"""Packed skims (skim_access 'packed', skim_packed.py): every value comes back exactly as it was."""

import gc
import json
from pathlib import Path

import numpy as np
import pytest

from asim_core import skim_packed
from asim_core.component import SKIMS, Component, StepContext
from asim_core.seams import Engine
from asim_core.skim_access import PackedSkims
from asim_core.skims import ZonePairs, import_omx
from asim_core.store import Store

tables = pytest.importorskip("tables")
Z = 40
AS_1X = str(Path(__file__).parent / "as_1x")  # a day_state.yaml that turns nothing on


def bits(a):
    return np.ascontiguousarray(a).view(np.uint32)


def sparse(rng, share, make):
    out = np.zeros((Z, Z), np.float32)
    some = rng.random((Z, Z)) < share
    out[some] = make(int(some.sum())).astype(np.float32)
    return out


@pytest.fixture
def store(tmp_path):
    """70 transit-like skims in a period, so that their bits take two words, of every kind there is."""
    rng = np.random.default_rng(5)
    kinds = [
        lambda n: rng.integers(1, 900, n),  # whole numbers
        lambda n: rng.integers(1, 60000, n) / 100,  # hundredths
        lambda n: rng.integers(1, 9000, n) / 1000,  # thousandths
        lambda n: rng.random(n) * 50,  # any number: four bytes
        lambda n: rng.integers(-300, 300, n),  # with negatives
        lambda n: np.full(n, 70000.0),  # too big for two bytes
    ]
    mats = {f"T{k}__AM": sparse(rng, 0.02 + 0.6 * rng.random(), kinds[k % len(kinds)]) for k in range(70)}
    mats["T0__AM"][0, :3] = [1e6, 0.123, 7]  # a few odd values in a skim of whole numbers
    many = sparse(rng, 0.8, lambda n: rng.integers(1, 900, n))
    many[3, 3], many[4, 4] = 65535, 65534  # the code for "odd", and the largest there is
    mats["MANY__AM"] = many
    odd = sparse(rng, 0.5, lambda n: rng.integers(1, 900, n))
    odd[5, 5], odd[6, 6], odd[7, 7] = np.nan, -0.0, np.inf
    mats["ODD__AM"] = odd
    mats["EMPTY__AM"] = np.zeros((Z, Z), np.float32)
    mats["CAR__AM"] = rng.random((Z, Z)).astype(np.float32) + 1
    mats["T0__MD"] = sparse(rng, 0.3, kinds[1])
    mats["CAR__MD"] = mats["CAR__AM"] + 1
    mats["DIST"] = rng.random((Z, Z)).astype(np.float32) + 1
    mats["FERRY"] = sparse(rng, 0.1, kinds[0])
    with tables.open_file(str(tmp_path / "s.omx"), "w") as f:
        f.root._v_attrs["OMX_VERSION"] = b"0.2"
        f.root._v_attrs["SHAPE"] = np.array([Z, Z], dtype="int32")
        f.create_group("/", "data")
        for name, m in mats.items():
            f.create_carray("/data", name, obj=m)
    return import_omx(tmp_path / "s.omx", tmp_path / "cache")


def pairs_of(rng, n):
    return ZonePairs(rng.integers(0, Z, n), rng.integers(0, Z, n), Z)


def test_every_value_comes_back(store, monkeypatch):
    monkeypatch.setattr(skim_packed, "BUILD_BLOCK_BYTES", 7 * Z * 72 * 4)  # built a few origins at a time
    held = Engine({"skim_access": "packed"}).skim_access(store, store.names)
    everything = ZonePairs(np.repeat(np.arange(Z), Z), np.tile(np.arange(Z), Z), Z)
    looked_up_as_usual = set()
    for name in store.names:
        got = held.values_at(name, everything)
        if got is None:
            looked_up_as_usual.add(name)
        else:
            assert np.array_equal(bits(got), bits(store[name]).reshape(-1)), name
    assert looked_up_as_usual == {"CAR__AM", "CAR__MD", "DIST"}  # values for every zone pair
    assert held.blocks_read == 3  # AM, MD, no period
    group = held._groups["AM"]
    assert 0 < group.narrow < len(group.names) and len(group.odd) > 0  # both kinds, and values kept apart
    assert group.place["MANY__AM"] < group.narrow <= group.place["ODD__AM"]


def test_lookups_of_batches(store):
    """Both ways round, for subsets, one by one without ZonePairs; what is unpacked goes with its zone pairs."""
    rng = np.random.default_rng(6)
    held = PackedSkims(store, ["T1__AM", "T2__AM", "T3__AM", "T4__AM"])
    pairs = pairs_of(rng, 500)
    sub = pairs.subset(("period", "AM"), np.arange(0, 500, 3))
    for zp in (pairs, pairs.reversed(), sub):
        for name in ("T3__AM", "T1__AM"):
            assert np.array_equal(bits(held.values_at(name, zp)), bits(store[name][zp.orig, zp.dest])), name
    # the first time: all the step declares; after that, what sets that started with the same skim asked for
    assert held.blocks_read == 3
    assert [sorted(h.values) for h in held._held.values()] == [["T1__AM", "T2__AM", "T3__AM", "T4__AM"],
                                                              ["T1__AM", "T3__AM"], ["T1__AM", "T3__AM"]]
    # a skim the step doesn't declare is right too
    assert np.array_equal(held.values_at("T5__AM", pairs), store["T5__AM"][pairs.orig, pairs.dest])
    assert np.array_equal(held.values_for("T5__AM", pairs.orig, pairs.dest), store["T5__AM"][pairs.orig, pairs.dest])
    assert held.values_for("CAR__AM", pairs.orig, pairs.dest) is None
    del pairs, sub, zp
    gc.collect()
    assert not held._held and held._bytes == 0
    # a skim no set asked for before: the rest of what the step declares
    pairs = pairs_of(rng, 400)
    held.values_at("T3__AM", pairs)
    assert np.array_equal(held.values_at("T4__AM", pairs), store["T4__AM"][pairs.orig, pairs.dest])
    # too many pairs to unpack several skims for: one at a time, not kept
    held.BLOCK_BYTES = 100
    more = pairs_of(rng, 300)
    assert np.array_equal(held.values_at("T1__AM", more), store["T1__AM"][more.orig, more.dest])
    assert len(held._held) == 1
    # little room: the oldest goes
    held.BLOCK_BYTES, held.KEEP_BYTES = 1 << 30, 5000
    held.values_at("T1__AM", more)
    assert len(held._held) == 1 and next(iter(held._held.values())).pairs() is more
    # pairs outside the skims are left to the usual lookup, whatever it does with them
    assert held.values_at("T1__AM", ZonePairs(np.array([Z]), np.array([0]), Z)) is None


def test_files_hold_the_declared_skims_and_are_built_once(store):
    store.declared = frozenset({"T1__AM", "T2__AM", "CAR__AM", "CAR__MD"})
    PackedSkims(store, ["T1__AM"]).prepare()
    built = {p: p.stat().st_mtime_ns for p in (store.path / "packed").rglob("*.*")}
    names = {p.name.split("-")[0]: json.loads((p / "info.json").read_text())["names"]
             for p in (store.path / "packed").iterdir()}
    assert {k: sorted(v) for k, v in names.items()} == {"AM": ["T1__AM", "T2__AM"], "MD": []}
    held = PackedSkims(store, ["T1__AM", "T0__MD"])
    pairs = pairs_of(np.random.default_rng(7), 100)
    assert np.array_equal(held.values_at("T1__AM", pairs), store["T1__AM"][pairs.orig, pairs.dest])
    assert held.values_at("T0__MD", pairs) is None  # not declared: looked up as usual
    assert {p: p.stat().st_mtime_ns for p in (store.path / "packed").rglob("*.*")} == built
    # every step reads the same open files, and they close with the skim cache
    again = PackedSkims(store, ["T2__AM"])
    again.prepare()
    assert again._groups["AM"] is held._groups["AM"]


def test_a_steps_lookups(store):
    """Through StepContext.skim, as the steps look skims up: the same values as the reference's."""
    names = ["T1__AM", "CAR__AM", "DIST", "FERRY"]
    rng = np.random.default_rng(8)
    o, d = rng.integers(0, Z, 200), rng.integers(0, Z, 200)
    got = {}
    for access in ("memory_map", "packed"):
        engine = Engine({"skim_access": access})
        ctx = StepContext(Component("step", lambda c: None), Store(), {SKIMS: frozenset(names)}, engine, None, 0,
                          skims=engine.skim_access(store, names))
        pairs = ctx.zone_pairs(o, d)
        got[access] = [ctx.skim(n, pairs) for n in names] + [ctx.skim(n, o, d) for n in names]
    for a, b in zip(got["memory_map"], got["packed"], strict=True):
        assert np.array_equal(bits(a), bits(b))


def test_skims_are_read_as_they_are_where_packed_files_cant_be_written(store, monkeypatch, caplog):
    tried = []

    def cannot(path, *args, **kwargs):
        tried.append(path)
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(skim_packed.Path, "mkdir", cannot)
    pairs = pairs_of(np.random.default_rng(1), 500)
    for _ in range(2):  # (every step asks again: tried, and said, once per time period)
        held = Engine({"skim_access": "packed"}).skim_access(store, store.names)
        assert held.values_at("T0__AM", pairs) is None and held.values_for("T0__AM", pairs.orig, pairs.dest) is None
    periods = len({name.partition("__")[2] for name in store.names})
    assert len(tried) == periods == sum("can't write" in r.message for r in caplog.records)


@pytest.mark.parametrize("example", ["placeholder_psrc", "prototype_arc"])  # two zones; half-hour periods
def test_a_run_is_the_same_with_packed_skims_or_without(example, tmp_path, monkeypatch):
    """``asim_core run`` packs skims unless settings.yaml says ``packed_skims: False``; every output file is the same."""
    from asim_core import cli
    from asim_core.output_compare import compare_output_files

    model = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / example
    if not (model / "data" / "skims.omx").exists():
        pytest.skip(f"needs the {example} example")
    built = []
    build = skim_packed._build
    monkeypatch.setattr(skim_packed, "_build", lambda store, names, path: built.append(path) or build(store, names, path))
    for name, setting in (("packed", ""), ("as_is", "packed_skims: False\n")):
        configs, out = tmp_path / f"configs_{name}", tmp_path / name
        configs.mkdir(), out.mkdir()
        (configs / "settings.yaml").write_text(f"inherit_settings: True\nhouseholds_sample_size: 100\n{setting}", encoding="utf-8")
        folders = ["-c", str(configs), "-c", str(model / "configs"), "-c", AS_1X, "-d", str(model / "data"), "-o", str(out)]
        assert cli.main(["run", *folders]) == 0
        assert len(built) > 1  # (a file per time period, all by the first run)
        if name == "packed":
            files = len(built)
    assert len(built) == files
    rows = compare_output_files(tmp_path / "packed", tmp_path / "as_is")
    assert len(rows) >= 16 and not [r for r in rows if r[1] != "exact"]
