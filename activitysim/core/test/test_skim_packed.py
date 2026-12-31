# ActivitySim
# See full license in LICENSE.txt.
"""Packed skims (skim_packed.py): every value is the one in the skim files, bit for bit."""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import openmatrix as omx
import pytest

from activitysim.core import skim_packed
from activitysim.core.skim_packed import PackedSkimFactory

ZONES = 40
PERIODS = ["AM", "MD"]


def bits(a):
    assert a.dtype == np.float32
    return np.ascontiguousarray(a).view(np.uint32)


def make_skims():
    """Skims of every kind there is, so many that a zone pair's bits take three words."""
    rng = np.random.default_rng(5)
    kinds = [
        lambda n: rng.integers(1, 900, n),  # whole numbers
        lambda n: rng.integers(1, 60000, n) / 100,  # hundredths
        lambda n: rng.integers(1, 9000, n) / 1000,  # thousandths
        lambda n: rng.random(n) * 50,  # any number: four bytes
        lambda n: np.where(
            rng.random(n) < 0.001, -7.5, rng.integers(1, 90, n)
        ),  # odd ones
        lambda n: rng.choice([-0.0, np.nan, np.inf, 1e6, 3.25], n),
    ]
    skims = {}
    for i in range(70):
        for period in PERIODS:
            share = [0.0, 0.02, 0.3, 0.8, 1.0][i % 5]
            m = np.zeros((ZONES, ZONES), np.float32)
            some = rng.random(m.shape) < share
            m[some] = kinds[i % len(kinds)](int(some.sum()))
            skims[f"S{i}", period] = m
    skims["DIST"] = (rng.integers(1, 9999, (ZONES, ZONES)) / 100).astype(np.float32)
    return skims


@pytest.fixture
def packed(tmp_path):
    """(the skims, their place in the array, the packed ones, a function that packs them again)"""
    skims = make_skims()
    path = str(tmp_path / "skims.omx")
    names = {k: k if isinstance(k, str) else "__".join(k) for k in skims}
    with omx.open_file(path, "w") as f:
        for key, m in skims.items():
            f[names[key]] = m
    info = SimpleNamespace(
        skim_tag="taz",
        dtype_name="float32",
        omx_file_paths=[path],
        omx_keys=names,
        omx_manifest={name: path for name in names.values()},
        block_offsets={k: i for i, k in enumerate(skims)},
        skim_data_shape=(len(skims), ZONES, ZONES),
        parquet_files={},
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    los = SimpleNamespace(
        state=SimpleNamespace(filesystem=SimpleNamespace(get_cache_dir=lambda: cache))
    )

    def pack():
        return PackedSkimFactory(los).get_skim_data("taz", info)

    return np.stack(list(skims.values())), pack(), pack, path, cache


def test_every_value_is_the_same(packed):
    whole, data, *_ = packed
    assert data.shape == whole.shape
    orig, dest = np.divmod(np.arange(ZONES * ZONES), ZONES)
    for block in range(len(whole)):
        np.testing.assert_array_equal(
            bits(data[block, orig, dest]), bits(whole[block, orig, dest])
        )


def test_lookups_are_those_of_the_array(packed):
    whole, data, *_ = packed
    rng = np.random.default_rng(1)
    n = 5000
    # -1 stands for "not in the skims": SkimDict replaces the value afterwards
    orig, dest = rng.integers(-1, ZONES, n), rng.integers(-1, ZONES, n)
    block = rng.integers(0, len(whole), n)
    for at in [
        (block, orig, dest),  # a skim for each zone pair, as in lookup_3d
        (3, orig, dest),
        (3, orig.astype(np.int32), 4),
        (3, orig[:0], dest[:0]),
        (3, slice(None), slice(None)),
        (3, slice(2, 9), slice(None, 30)),
        (3, 5, slice(None)),
        (3, slice(None), 6),
    ]:
        assert data[at].shape == whole[at].shape
        np.testing.assert_array_equal(bits(data[at]), bits(whole[at]))
    for at in [(3, np.array([ZONES]), np.array([0])), (len(whole), orig, dest)]:
        with pytest.raises(IndexError):
            data[at]


def _change_the_skims(path):
    with omx.open_file(path, "a") as f:
        f["DIST"][0, 1] = 77.5


def test_packed_once_until_the_skim_files_change(packed, monkeypatch):
    whole, _, pack, path, cache = packed
    built = []
    save = skim_packed._Packer.close
    monkeypatch.setattr(
        skim_packed._Packer, "close", lambda *a: built.append(1) or save(*a)
    )
    pack()
    assert not built
    (in_use,) = cache.iterdir()
    files = sorted(in_use.iterdir())
    old = cache / "packed_taz_old"
    old.mkdir()
    (old / "bits").write_bytes(b"1")

    _change_the_skims(path)
    assert pack()[len(whole) - 1, np.array([0]), np.array([1])] == 77.5
    assert built and not old.exists()
    # (the first skims are still in use here: Windows doesn't let them be removed)
    assert not in_use.exists() or sorted(in_use.iterdir()) == files


def test_old_skims_that_are_in_use_stay_whole(packed, monkeypatch):
    _, _, pack, path, cache = packed
    (in_use,) = cache.iterdir()
    files = sorted(in_use.iterdir())
    replace = os.replace

    def replace_as_on_windows(old, new):
        if old == in_use:
            raise PermissionError("in use")
        replace(old, new)

    monkeypatch.setattr(skim_packed.os, "replace", replace_as_on_windows)
    _change_the_skims(path)
    pack()
    assert sorted(in_use.iterdir()) == files
    assert len(list(cache.iterdir())) == 2
