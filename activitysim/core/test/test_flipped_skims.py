from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import numpy.testing as npt
import pytest

import openmatrix as omx

from activitysim.core import flipped_skims


def _skims(tmp_path):
    # five skims of 7 zones: two time periods of two skims each, and one without a period
    names = ["SOV__AM", "DIST", "SOV__PM", "BUS__AM", "BUS__PM"]
    zones = 7
    rng = np.random.default_rng(0)
    cache = rng.random((len(names), zones, zones), dtype=np.float32)
    skim_info = SimpleNamespace(
        skim_data_shape=cache.shape,
        dtype_name="float32",
        omx_keys={n: n for n in names},
        block_offsets={n: i for i, n in enumerate(names)},
    )
    calls = []

    def open_source():
        calls.append(1)
        return flipped_skims.CacheRows(cache)

    flipped = flipped_skims.FlippedSkims(skim_info, tmp_path / "flipped", open_source)
    return cache, skim_info, flipped, calls


def test_flipped_skims_lookups(tmp_path):
    cache, skim_info, flipped, calls = _skims(tmp_path)
    assert calls == [1]  # the source, opened once to build the files
    assert flipped.shape == cache.shape
    assert len(list((tmp_path / "flipped").glob("*.npy"))) == 3  # AM, PM, no period

    rng = np.random.default_rng(1)
    orig = rng.integers(
        -7, 7, 50
    )  # positions below zero count from the end, as numpy's
    dest = rng.integers(-7, 7, 50)
    for b in range(len(cache)):  # one skim
        npt.assert_array_equal(flipped[b, orig, dest], cache[b, orig, dest])
    offsets = rng.integers(0, len(cache), 50)  # a skim for each row
    npt.assert_array_equal(flipped[offsets, orig, dest], cache[offsets, orig, dest])
    same = np.full(50, 3)
    npt.assert_array_equal(flipped[same, orig, dest], cache[same, orig, dest])
    o2, d2 = orig.reshape(5, 10), dest.reshape(5, 10)
    npt.assert_array_equal(flipped[2, o2, d2], cache[2, o2, d2])
    with pytest.raises(IndexError):
        flipped[0, np.array([7]), np.array([0])]
    with pytest.raises(IndexError):
        flipped[0, np.array([0]), np.array([-8])]

    # built once: a second time, the files are used as they are
    again = flipped_skims.FlippedSkims(skim_info, tmp_path / "flipped", lambda: None)
    npt.assert_array_equal(again[offsets, orig, dest], cache[offsets, orig, dest])


def test_flipped_skims_from_omx(tmp_path, monkeypatch):
    # skims in two OMX files, stored as float64 in chunks of 3 origins, give
    # the values the skim cache file would hold (float32), built in blocks of
    # whole chunks with a part block at the end
    names = ["SOV__AM", "DIST", "SOV__PM", "BUS__AM", "BUS__PM"]
    zones = 7
    rng = np.random.default_rng(2)
    values = rng.random((len(names), zones, zones)) * 100  # float64
    files = [tmp_path / "a.omx", tmp_path / "b.omx"]
    manifest = {}
    for i, n in enumerate(names):
        path = files[i % 2]
        with omx.open_file(str(path), "a") as f:
            f.create_matrix(n, obj=values[i], chunkshape=(3, zones))
        manifest[n] = str(path)
    skim_info = SimpleNamespace(
        skim_data_shape=values.shape,
        dtype_name="float32",
        omx_keys={n: n for n in names},
        omx_manifest=manifest,
        block_offsets={n: i for i, n in enumerate(names)},
    )
    cache = np.empty(values.shape, dtype=np.float32)
    cache[:] = values  # as the skim cache file is filled

    # two chunks of origins at a time for the two-skim files
    monkeypatch.setattr(flipped_skims, "BUILD_BLOCK_BYTES", 6 * zones * 2 * 4)
    sources = []

    def open_source():
        sources.append(flipped_skims.OmxRows(skim_info))
        return sources[-1]

    flipped = flipped_skims.FlippedSkims(skim_info, tmp_path / "flipped", open_source)
    assert len(sources) == 1 and not sources[0]._files  # closed after the build
    orig = np.repeat(np.arange(zones), zones)
    dest = np.tile(np.arange(zones), zones)
    for b in range(len(names)):
        npt.assert_array_equal(flipped[b, orig, dest], cache[b, orig, dest])


def test_page_runs():
    # rows of 10 bytes at 0, 10, 100 and 5000, pages of 64 bytes: pages 0, 1, 78
    first, count = flipped_skims.page_runs(np.array([0, 10, 100, 5000]), 10, 64)
    npt.assert_array_equal(first, [0, 78])
    npt.assert_array_equal(count, [2, 1])
    first, count = flipped_skims.page_runs(np.array([], dtype=np.int64), 10, 64)
    assert len(first) == len(count) == 0
