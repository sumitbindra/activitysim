"""
Packed skim files: the skims that are mostly zeros, without the zeros.

Most of a region's skims are transit skims, and most zone pairs have no
such service: their values are zero. The skim cache holds four bytes for
each of them all the same. A packed file holds, for one time period, zone
pair after zone pair:

* a head: where the pair's values start, and one bit per skim that says
  whether the pair has a value for it (one that isn't zero);
* only those values, side by side.

A value takes two bytes where it can: a skim whose values are whole
numbers, or whole numbers of tenths, hundredths or thousandths, is kept as
those whole numbers and its scale. The few values of such a skim that don't
fit are kept apart as they are (``odd``). A skim with more of them takes
four bytes a value, the skim cache's own. Every value comes back exactly.

Skims with a value for more than ``FULL`` of the zone pairs (car times,
distances) aren't packed: they are looked up in the skim cache as usual,
whose layout suits how models read them (a few, for every zone in order).

The packed files hold the skims the model's steps declare, are named by a
fingerprint of those, are built the first time they are needed, and go when
the skim cache goes (``packed/`` in its folder). They are memory-mapped, so processes share
them. Building reads the skim cache a piece at a time, not through its
memory map, so it doesn't fill the process with it.

Used by the ``skim_access`` implementation ``packed`` (``skim_access.py``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
import uuid
import weakref
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

FOLDER = "packed"
FORMAT_VERSION = 1
FULL = 0.9  # skims with values for more of the zone pairs than this aren't packed
SCALES = (1.0, 10.0, 100.0, 1000.0)
MOST_ODD = 1 / 500  # share of a two-byte skim's values that may be kept apart
BUILD_BLOCK_BYTES = 256 << 20  # origins read at a time when building
PARTS = ("heads", "values", "odd_at", "odd", "scale")
# the packed files a skim cache has open, by path: every step reads the same ones, opened (mapped) once
_OPEN: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _loops():
    from . import skim_packed_loops  # (Numba takes a second to import: only when it is used)

    return skim_packed_loops


def group_of(name: str) -> str:
    """A skim's time period ('' for skims without one): ``SOV_TIME__AM`` -> ``AM``."""
    _, sep, period = name.partition("__")
    return period if sep else ""


class PackedGroup:
    """One time period's packed skims."""

    def __init__(self, path: Path, zones: int):
        info = json.loads((path / "info.json").read_text(encoding="utf-8"))
        self.path, self.zones = path, zones
        self.names: list[str] = info["names"]
        self.narrow: int = info["narrow"]  # the first so many have two-byte values
        self.place = {n: s for s, n in enumerate(self.names)}
        if self.names:
            for part in PARTS:
                setattr(self, part, np.load(path / f"{part}.npy", mmap_mode="r"))

    def gather(self, flat: np.ndarray, names: list[str]) -> np.ndarray | None:
        """These skims' values (skims x zone pairs) for zone pairs numbered origin * zones + destination;
        None if there are pairs outside the skims (the compiled loop doesn't check)."""
        if len(flat) and (flat.min() < 0 or flat.max() >= self.zones * self.zones):
            return None
        want = np.zeros(self.heads.shape[1] - 1, np.uint64)
        column = np.zeros(len(self.names), np.int64)
        for j, name in enumerate(names):
            s = self.place[name]
            want[s // 64] |= np.uint64(1 << (s % 64))
            column[s] = j
        out = np.zeros((len(names), len(flat)), np.float32)
        _loops().gather(self.heads, self.values, self.odd_at, self.odd, self.scale, self.narrow,
                        np.asarray(flat, np.int64), want, column, out)
        return out


def _read(store, name: str, o0: int, o1: int) -> np.ndarray:
    """A skim's values from some origins, read from the skim cache's file (not through its memory map)."""
    from .skims import DATA

    data, zones, path = store._data, store.shape[1], store.path / DATA
    if getattr(data, "_mmap", None) is None or not path.exists():
        return np.ascontiguousarray(data[store._index[name], o0:o1]).reshape(-1)
    at = data.offset + (store._index[name] * zones + o0) * zones * data.dtype.itemsize
    return np.fromfile(path, dtype=data.dtype, count=(o1 - o0) * zones, offset=at)


def _survey(store, names: list[str]) -> list[tuple[str, float, bool, int, int]]:
    """The skims to pack: (name, scale, two bytes a value or not, values, odd values), two-byte ones first."""
    survey, zones, found = _loops().survey, store.shape[1], []
    for name in names:
        values = _read(store, name, 0, zones)
        for scale in SCALES:
            filled, odd = survey(values, np.float32(scale))
            if odd <= MOST_ODD * filled or filled > FULL * len(values):
                break
        if filled <= FULL * len(values):
            narrow = odd <= MOST_ODD * filled
            found.append((name, scale if narrow else 1.0, narrow, filled, odd if narrow else 0))
    return sorted(found, key=lambda f: not f[2])


def _build(store, names: list[str], path: Path) -> None:
    t0, zones, pack = time.perf_counter(), store.shape[1], _loops().pack
    found = _survey(store, names)
    kept, k = [f[0] for f in found], len(found)
    narrow, words = sum(f[2] for f in found), (k + 63) // 64
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(f".{path.name}-{uuid.uuid4().hex[:8]}.building")
    tmp.mkdir()
    try:
        if kept:
            parts = {
                "heads": np.empty((zones * zones, words + 1), np.uint64),
                "values": np.zeros(sum(f[3] * (1 if f[2] else 2) for f in found) + 1, np.uint16),  # (one spare: the
                "odd_at": np.empty(sum(f[4] for f in found), np.uint64),  # loop reads ahead)
                "odd": np.empty(sum(f[4] for f in found), np.float32),
                "scale": np.array([f[1] for f in found], np.float32),
            }
            rows, at, odds = max(1, BUILD_BLOCK_BYTES // (zones * k * 4)), 0, 0
            block = np.empty((k, rows * zones), np.float32)
            for o0 in range(0, zones, rows):
                o1 = min(zones, o0 + rows)
                part = block[:, : (o1 - o0) * zones]
                for s, name in enumerate(kept):
                    part[s] = _read(store, name, o0, o1)
                at, odds = pack(np.ascontiguousarray(part), o0 * zones, parts["scale"], narrow, words, parts["heads"],
                                parts["values"], at, parts["odd_at"], parts["odd"], odds)
            for part, data in parts.items():
                np.save(tmp / f"{part}.npy", data)
            logger.info("packed skims: %s: %d of %d skims, %s -> %s MB in %.1f s", path.name.partition("-")[0], k,
                        len(names), f"{k * zones * zones * 4 / 2**20:,.0f}",
                        f"{sum(d.nbytes for d in parts.values()) / 2**20:,.0f}", time.perf_counter() - t0)
        (tmp / "info.json").write_text(json.dumps({"names": kept, "narrow": narrow}), encoding="utf-8")
        try:
            os.replace(tmp, path)
        except OSError:
            if not path.exists():
                raise  # (otherwise another process built it meanwhile)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def packed_groups(store) -> dict[str, PackedGroup]:
    """Every time period's packed skims for this skim cache and the skims the model declares (all of them if
    that isn't known), built the first time they are needed."""
    wanted = getattr(store, "declared", None)
    groups: dict[str, list[str]] = {}
    for name in store.names:  # the cache's order, so the same skims always give the same files
        if wanted is None or name in wanted:
            groups.setdefault(group_of(name), []).append(name)
    out = {}
    for group, names in sorted(groups.items()):
        digest = hashlib.sha1("\n".join([str(FORMAT_VERSION), *names]).encode()).hexdigest()[:12]
        path = store.path / FOLDER / f"{group or '_no_period'}-{digest}"
        opened = _OPEN.setdefault(store, {})
        if path not in opened:
            opened[path] = _open(store, names, path)
            if opened[path] is not None and opened[path].names:  # compiled now, once, and not by every worker process
                opened[path].gather(np.zeros(1, np.int64), opened[path].names[:1])
        if opened[path] is not None:
            out[group] = opened[path]
    return out


def _open(store, names: list[str], path: Path) -> PackedGroup | None:
    """These packed skims, built if they aren't there; None if they can't be written (then the skims are read as they are)."""
    if not path.exists():
        try:
            _build(store, names, path)
        except OSError as err:  # e.g. a shared skim cache that is read-only, or a full disk
            logger.warning("packed skims: can't write %s (%s): these skims are read from the skim file as they are", path, err)
            return None
    return PackedGroup(path, store.shape[1])
