from __future__ import annotations

import gc
import logging
import os
from types import SimpleNamespace

import numpy as np
import numpy.testing as npt
import pytest

import openmatrix as omx

from activitysim.core import flipped_skims


def _skims(tmp_path, whole_skims="private", whole_mb_skims=0):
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

    flipped = flipped_skims.FlippedSkims(
        skim_info,
        tmp_path / "flipped",
        open_source,
        whole_skims,
        whole_mb_skims * zones * zones * 4,
    )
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


def test_full_block():
    zones = 7
    every = np.arange(zones * zones)
    assert flipped_skims.full_block(every, zones)
    # every destination of two origins, and every origin of two destinations
    o, d = np.repeat([2, 5], zones), np.tile(np.arange(zones), 2)
    assert flipped_skims.full_block(o * zones + d, zones)
    assert flipped_skims.full_block(d * zones + o, zones)
    # repeated pairs, as two-zone models' lookups of zones by MAZ have
    assert flipped_skims.full_block(np.repeat(o * zones + d, 3), zones)
    # one zone's worth of pairs at least
    assert not flipped_skims.full_block(np.array([3, 3, 3, 3, 3, 3, 3, 3]), zones)
    assert not flipped_skims.full_block(np.arange(zones - 1), zones)
    # scattered pairs: a sample of destinations for each origin
    rng = np.random.default_rng(3)
    o = np.repeat(np.arange(zones), 2)
    d = rng.integers(0, zones, len(o))
    assert not flipped_skims.full_block(o * zones + d, zones)


def test_whole_skims(tmp_path):
    # lookups of full blocks of zone pairs read their skims whole, two at most
    cache, skim_info, flipped, calls = _skims(
        tmp_path, whole_skims="private", whole_mb_skims=2
    )
    zones = 7
    o, d = np.repeat([2, 5], zones), np.tile(np.arange(zones), 2)
    for b in (0, 3, 0):  # SOV__AM and BUS__AM, every destination of two origins
        npt.assert_array_equal(flipped[b, o, d], cache[b, o, d])
    assert len(calls) == 3  # opened to build the files, and to read each skim whole
    assert list(flipped._whole) == [3, 0]
    # every origin of two destinations: SOV__PM pushes out BUS__AM, used least recently
    npt.assert_array_equal(flipped[2, d, o], cache[2, d, o])
    assert list(flipped._whole) == [0, 2]
    # the same batch of pairs: DIST pushes out SOV__AM, but a batch doesn't push
    # out the skims it has read whole itself, so BUS__PM is read from the flipped files
    for b in (1, 4):
        npt.assert_array_equal(flipped[b, d, o], cache[b, d, o])
    assert list(flipped._whole) == [2, 1]
    assert len(calls) == 5
    # scattered pairs, and time periods row by row, from the flipped files
    rng = np.random.default_rng(4)
    orig, dest = rng.integers(0, zones, 30), rng.integers(0, zones, 30)
    npt.assert_array_equal(flipped[0, orig, dest], cache[0, orig, dest])
    offsets = rng.integers(0, len(cache), len(o))
    npt.assert_array_equal(flipped[offsets, o, d], cache[offsets, o, d])
    assert list(flipped._whole) == [2, 1]
    assert len(calls) == 5

    # none read whole without memory for them
    cache, skim_info, flipped, calls = _skims(tmp_path / "none", whole_mb_skims=0)
    npt.assert_array_equal(flipped[0, o, d], cache[0, o, d])
    assert not flipped._whole and calls == [1]
    with pytest.raises(ValueError):
        _skims(tmp_path / "bad", "everywhere")


def test_shared_whole_skims(tmp_path, monkeypatch):
    # lookups of full blocks of zone pairs read their skims whole into files of
    # their own, which every process maps, all kept mapped (written however
    # full the test machine's drive is)
    monkeypatch.setattr(flipped_skims, "WHOLE_SKIMS_MIN_FREE", 0)
    cache, skim_info, flipped, calls = _skims(tmp_path, whole_skims="shared")
    zones = 7
    o, d = np.repeat([2, 5], zones), np.tile(np.arange(zones), 2)
    for b in (0, 3, 2, 1, 4, 0):  # every skim, the first one twice
        npt.assert_array_equal(flipped[b, o, d], cache[b, o, d])
        npt.assert_array_equal(flipped[b, d, o], cache[b, d, o])
    assert len(calls) == 6  # opened to build the files, and once for each skim's file
    assert list(flipped._mapped) == [0, 3, 2, 1, 4] and not flipped._whole
    whole = tmp_path / "flipped" / "whole"
    assert sorted(whole.iterdir()) == sorted(flipped.whole_path(b) for b in range(5))
    for b in range(5):
        file = flipped._mapped[b]
        assert isinstance(file.data, np.memmap)  # mapped, not this process's copy
        npt.assert_array_equal(np.load(flipped.whole_path(b)), cache[b])
    # scattered pairs from the flipped files
    rng = np.random.default_rng(5)
    orig, dest = rng.integers(0, zones, 30), rng.integers(0, zones, 30)
    npt.assert_array_equal(flipped[3, orig, dest], cache[3, orig, dest])

    # another process (or a later run) maps the files as they are
    again = flipped_skims.FlippedSkims(
        skim_info, tmp_path / "flipped", lambda: None, "shared"
    )
    for b in range(5):
        npt.assert_array_equal(again[b, o, d], cache[b, o, d])
    assert sorted(whole.iterdir()) == sorted(flipped.whole_path(b) for b in range(5))


def test_shared_whole_skim_written_meanwhile(tmp_path, monkeypatch):
    # worker processes that need the same skim at once each write its file. On
    # Windows the one another process put in place first is kept and mapped,
    # never replaced (a process opening it then would be refused)
    def windows_rename(src, dst):  # Windows' os.rename never replaces
        if os.path.exists(dst):
            raise FileExistsError(dst)
        os.replace(src, dst)

    monkeypatch.setattr(flipped_skims, "WHOLE_SKIMS_MIN_FREE", 0)
    monkeypatch.setattr(flipped_skims, "_WINDOWS", True)
    monkeypatch.setattr(flipped_skims.os, "rename", windows_rename)
    cache, skim_info, flipped, calls = _skims(tmp_path, whole_skims="shared")
    publish, theirs = flipped_skims._publish, {}

    def another_process_first(tmp, path):
        # another process's file of the skim put in place just before this one's
        other = path.with_name(f".{path.stem}-other.building.npy")
        np.save(other, np.load(tmp))
        publish(other, path)
        theirs[path] = os.stat(path).st_ino
        publish(tmp, path)

    monkeypatch.setattr(flipped_skims, "_publish", another_process_first)
    zones = 7
    o, d = np.repeat([2, 5], zones), np.tile(np.arange(zones), 2)
    npt.assert_array_equal(flipped[3, o, d], cache[3, o, d])
    path = flipped.whole_path(3)
    assert list(theirs) == [path] and os.stat(path).st_ino == theirs[path]
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # none left


def test_shared_whole_skims_no_room(tmp_path, monkeypatch):
    # past the room the drive has for skims' files, they're kept in memory, as private
    monkeypatch.setattr(flipped_skims, "WHOLE_SKIMS_MIN_FREE", 1 << 62)
    cache, skim_info, flipped, calls = _skims(tmp_path, "shared", whole_mb_skims=1)
    zones = 7
    o, d = np.repeat([2, 5], zones), np.tile(np.arange(zones), 2)
    for b in (0, 3):
        npt.assert_array_equal(flipped[b, o, d], cache[b, o, d])
    assert not flipped._mapped and list(flipped._whole) == [0]  # room for one
    assert not (tmp_path / "flipped" / "whole").exists() or not any(
        (tmp_path / "flipped" / "whole").iterdir()
    )


def test_shared_whole_skims_when_skims_change(tmp_path, monkeypatch):
    # skims in two OMX files, read whole into shared files; one OMX file
    # rewritten (as a feedback loop's assignment rewrites them) gives new
    # flipped files and files of skims read whole for its skims, deletes the
    # earlier ones, and keeps the other file's
    monkeypatch.setattr(flipped_skims, "WHOLE_SKIMS_MIN_FREE", 0)
    names = ["SOV__AM", "DIST", "SOV__PM", "BUS__AM", "BUS__PM"]
    zones = 7
    values = np.random.default_rng(6).random((len(names), zones, zones)) * 100
    files = [tmp_path / "a.omx", tmp_path / "b.omx"]  # b: DIST and BUS__AM
    for i, n in enumerate(names):
        with omx.open_file(str(files[i % 2]), "a") as f:
            f.create_matrix(n, obj=values[i])
    skim_info = SimpleNamespace(
        skim_data_shape=values.shape,
        dtype_name="float32",
        omx_keys={n: n for n in names},
        omx_manifest={n: str(files[i % 2]) for i, n in enumerate(names)},
        block_offsets={n: i for i, n in enumerate(names)},
    )
    folder = tmp_path / "flipped"
    o, d = np.repeat([2, 5], zones), np.tile(np.arange(zones), 2)

    def run():  # every skim read whole, and one looked up from the flipped files
        flipped = flipped_skims.FlippedSkims(
            skim_info, folder, lambda: flipped_skims.OmxRows(skim_info), "shared"
        )
        got = np.stack([flipped[b, o, d] for b in range(len(names))])
        orig = np.arange(zones)
        got_flipped = flipped[[0, 1, 2, 3, 4, 0, 1], orig, orig]
        whole = {b: flipped.whole_path(b).name for b in range(len(names))}
        del flipped
        gc.collect()  # unmapped, as at the end of a run (Windows deletes no mapped file)
        return got, got_flipped, whole, sorted(p.name for p in folder.glob("*.npy"))

    got, got_flipped, whole, flipped_names = run()
    npt.assert_array_equal(got, values.astype(np.float32)[:, o, d])
    assert run()[2:] == (whole, flipped_names)  # unchanged: the same files

    with omx.open_file(str(files[1]), "a") as f:
        for n in ("DIST", "BUS__AM"):
            f[n][:] = f[n][:] * 2
    st = os.stat(files[1])  # a later modification time, whatever the clock's resolution
    os.utime(files[1], ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    values[[1, 3]] *= 2

    got, got_flipped, whole2, flipped_names2 = run()
    npt.assert_array_equal(got, values.astype(np.float32)[:, o, d])
    orig = np.arange(zones)
    npt.assert_array_equal(
        got_flipped, values.astype(np.float32)[[0, 1, 2, 3, 4, 0, 1], orig, orig]
    )
    # new files for b.omx's skims (DIST, BUS__AM; the AM and no-period flipped
    # files), the same for the others; none left from b.omx's earlier version
    assert [b for b in whole if whole2[b] != whole[b]] == [1, 3]
    assert sorted(p.name for p in (folder / "whole").iterdir()) == sorted(
        whole2.values()
    )
    changed = sorted(set(flipped_names2) - set(flipped_names))
    assert [n.split("-")[0] for n in changed] == ["AM", "_no_period"]
    assert len(flipped_names2) == len(flipped_names) == 3


@pytest.mark.parametrize("windows", [False, True])
def test_publish_when_another_process_wrote_it(tmp_path, monkeypatch, windows):
    # two processes building the same file: the second finds it there. Giving a
    # file its name refused (on Windows, os.rename, tried again first; elsewhere
    # os.replace) is an error only if the file isn't there.
    path = tmp_path / "x.npy"
    np.save(path, np.arange(3))
    tmp = tmp_path / ".x-1.building.npy"
    np.save(tmp, np.arange(3))

    def refused(src, dst):  # as a file another process holds is refused
        raise PermissionError(dst)

    monkeypatch.setattr(flipped_skims, "_WINDOWS", windows)
    monkeypatch.setattr(flipped_skims.os, "rename" if windows else "replace", refused)
    monkeypatch.setattr(flipped_skims.time, "sleep", lambda seconds: None)
    flipped_skims._publish(tmp, path)
    assert not tmp.exists() and path.exists()
    path.unlink()
    np.save(tmp, np.arange(3))
    with pytest.raises(PermissionError):
        flipped_skims._publish(tmp, path)


def test_publish_on_windows_keeps_the_file_in_place(tmp_path, monkeypatch):
    # two processes building the same file: on Windows the first file put in
    # place stays (replacing it would hold it for a moment, and another
    # process opening it then would be refused)
    def windows_rename(src, dst):  # Windows' os.rename never replaces
        if os.path.exists(dst):
            raise FileExistsError(dst)
        os.replace(src, dst)

    monkeypatch.setattr(flipped_skims, "_WINDOWS", True)
    monkeypatch.setattr(flipped_skims.os, "rename", windows_rename)
    path = tmp_path / "x.npy"
    first, second = tmp_path / ".x-1.building.npy", tmp_path / ".x-2.building.npy"
    np.save(first, np.arange(3))
    np.save(second, np.arange(3) + 10)
    flipped_skims._publish(first, path)
    flipped_skims._publish(second, path)
    assert not first.exists() and not second.exists()
    npt.assert_array_equal(np.load(path), np.arange(3))


def test_open_retried_on_windows(tmp_path, monkeypatch):
    # on Windows, opening a file another process holds for a moment is refused
    path = tmp_path / "x.npy"
    np.save(path, np.zeros((4, 4, 2), dtype=np.float32))
    load, refusals, sleeps = np.load, [2], []

    def refused_twice(*args, **kwargs):
        if refusals[0]:
            refusals[0] -= 1
            raise PermissionError(13, "Permission denied", str(path))
        return load(*args, **kwargs)

    monkeypatch.setattr(flipped_skims.np, "load", refused_twice)
    monkeypatch.setattr(flipped_skims.time, "sleep", sleeps.append)
    monkeypatch.setattr(flipped_skims, "_WINDOWS", True)
    f = flipped_skims.FlippedFile(path, 2, 4)
    assert len(sleeps) == 2 and f.data.shape == (16, 2)
    del f
    gc.collect()  # unmapped, for Windows to delete tmp_path

    # refused for longer than RETRY_SECONDS: the error is raised
    refusals[0] = 1000
    with pytest.raises(PermissionError):
        flipped_skims.FlippedFile(path, 2, 4)
    assert sum(sleeps) >= flipped_skims.RETRY_SECONDS

    # elsewhere a refusal isn't a moment's: raised at once
    monkeypatch.setattr(flipped_skims, "_WINDOWS", False)
    refusals[0], sleeps[:] = 1, []
    with pytest.raises(PermissionError):
        flipped_skims.FlippedFile(path, 2, 4)
    assert sleeps == []


def test_temporary_file_left_if_it_cant_be_deleted(tmp_path, monkeypatch, caplog):
    # another process built the file meanwhile, and this one's temporary file
    # can't be deleted (an antivirus scanner has it open): left, with a warning
    path = tmp_path / "x.npy"
    tmp = tmp_path / ".x-1.building.npy"
    np.save(path, np.arange(3))
    np.save(tmp, np.arange(3))

    def refused(src, dst):
        raise FileExistsError(dst)

    def held(self, missing_ok=False):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(flipped_skims, "_WINDOWS", False)  # either way
    monkeypatch.setattr(flipped_skims.os, "replace", refused)
    monkeypatch.setattr(type(tmp), "unlink", held)
    with caplog.at_level(logging.WARNING, logger=flipped_skims.logger.name):
        flipped_skims._publish(tmp, path)
    # (a Windows path holds a colon: C:\...)
    assert len(caplog.records) == 1
    assert caplog.records[0].getMessage().startswith(f"left {tmp}: ")


def test_build_flipped_files(tmp_path):
    cache, skim_info, flipped, calls = _skims(tmp_path)
    # a folder of its own: the files in tmp_path / "flipped" are mapped by
    # ``flipped``, and Windows doesn't delete a mapped file
    folder = tmp_path / "built"
    files = [path for path, _ in flipped_skims.flipped_files(skim_info, folder)]
    opened = []

    def open_source():
        opened.append(1)
        return flipped_skims.CacheRows(cache)

    assert flipped_skims.build_flipped_files(skim_info, folder, open_source) == 3
    assert opened == [1] and sorted(folder.glob("*.npy")) == sorted(files)
    for path in files:  # the files FlippedSkims built
        assert np.array_equal(np.load(path), np.load(tmp_path / "flipped" / path.name))
    # built already: the source isn't opened
    assert flipped_skims.build_flipped_files(skim_info, folder, lambda: None) == 0
    files[0].unlink()
    assert flipped_skims.build_flipped_files(skim_info, folder, open_source) == 1
    assert opened == [1, 1] and files[0].exists()

    # a file of the same skims built from an earlier version of their files is
    # deleted; another model's (other skims, or other files) is kept
    held = files[0].stem.rsplit("-", 1)[0]  # "<period>-<what it holds>"
    earlier = folder / f"{held}-000000000000.npy"
    other = folder / f"{held.split('-')[0]}-000000000000-000000000000.npy"
    earlier.write_bytes(b"")
    other.write_bytes(b"")
    assert flipped_skims.build_flipped_files(skim_info, folder, lambda: None) == 0
    assert not earlier.exists() and other.exists()


def test_earlier_version_deleted_meanwhile(tmp_path, monkeypatch, caplog):
    # another process deleted an earlier file between this one listing it and
    # deleting it (two worker processes reading the same skim whole): no warning
    path = tmp_path / "AM-aaaaaaaaaaaa-bbbbbbbbbbbb.npy"
    gone = tmp_path / "AM-aaaaaaaaaaaa-000000000000.npy"
    monkeypatch.setattr(type(tmp_path), "glob", lambda self, pattern: iter([gone]))
    with caplog.at_level(logging.INFO, logger=flipped_skims.logger.name):
        flipped_skims._remove_earlier_versions(path)
    assert not caplog.records
