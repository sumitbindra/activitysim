"""
A prototype for ActivitySim 1.x, in this probe only: asim_core's flipped skim files, with each batch's pages
asked for at once, under 1.x's memory-mapped skims (``skim_dict_factory: MemMapSkimFactory``). Does 1.x keep
memory-mapping's low memory without its cost in time?

1.x's memory-mapped skims (``JitMemMapSkimData``) open the skim cache file at every skim lookup, take the values
and close it again. Each patch here puts another class in its place; 1.x's own files are not changed
(``run_flipped.py`` runs the harness's ``run_asim1.py`` with them):

``mapped_once``
    The same cache file (one skim after another), mapped once for the run: 1.x's ``JIT = False`` branch in
    ``MemMapSkimFactory.get_skim_data``, which its code has but doesn't use.
``flipped``
    One file per time period of that period's skims, zone pair after zone pair (``SOV_TIME__AM`` in the AM
    file; skims without a period in a file of their own), as asim_core's ``skim_access: flipped`` builds them
    (``asim_core.skim_flipped``), written once from 1.x's cache file into ``flipped_asim1/`` beside it and
    mapped once. 1.x still looks up one skim at a time: a lookup reads that skim's column for its zone pairs.
``flipped_prefetch``
    ``flipped``, and the first lookup of a batch of zone pairs in a period's file first asks the operating
    system for the pages of all those pairs' rows at once (Linux: ``madvise(MADV_WILLNEED)``; Windows:
    ``PrefetchVirtualMemory``), as asim_core's ``flipped_prefetch``. The next lookups of the same pairs in that
    file (the other skims of the period) find the pages there. A batch is known by its zone pairs: the last
    few batches of each file are remembered.

Every skim the model has goes in the files: 1.x looks up every one of full MTC's 826 skims (its
``skim_usage.txt``), so leaving out the unused ones, as asim_core does, would leave out nothing here. The values
are copied, never changed, and read as numpy reads them from the cache file (a zone position below zero counts
from the end, one past the last is an error), so the results are 1.x's.
"""

from __future__ import annotations

import hashlib
import os
import sys
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "asim_core" / "src"))
from asim_core.skim_flipped import FlippedGroup, group_of  # noqa: E402  (asim_core's file layout and prefetch)

FOLDER = "flipped_asim1"
BUILD_BLOCK_BYTES = 256 << 20  # origins copied at a time when building
BATCHES_REMEMBERED = 16  # per file: a batch's pages are asked for at its first lookup there only


def _cache(skim_cache_path, skim_info) -> np.memmap:
    return np.memmap(skim_cache_path, dtype=np.dtype(skim_info.dtype_name), mode="r",
                     shape=tuple(skim_info.skim_data_shape))


class MappedOnceSkimData:
    """1.x's skim cache file, mapped once for the run (as 1.x's unused ``JIT = False`` branch)."""

    def __init__(self, skim_cache_path, skim_info):
        self.data = _cache(skim_cache_path, skim_info)

    def __getitem__(self, indexes):
        return np.asarray(self.data[indexes])

    @property
    def shape(self):
        return self.data.shape


def _build(cache: np.memmap, offsets: list[int], path: Path) -> None:
    """A period's skims (block offsets in 1.x's cache file) as one file, zone pair after zone pair."""
    z = cache.shape[1]
    k = len(offsets)
    tmp = path.with_name(f".{path.stem}-{uuid.uuid4().hex[:8]}.building.npy")
    try:
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=cache.dtype, shape=(z, z, k))
        rows = max(1, BUILD_BLOCK_BYTES // (z * k * cache.dtype.itemsize))
        buf = np.empty((rows, z, k), dtype=cache.dtype)
        for o0 in range(0, z, rows):
            o1 = min(z, o0 + rows)
            for j, b in enumerate(offsets):
                buf[: o1 - o0, :, j] = cache[b, o0:o1]  # these origins of one skim: one stretch of the cache
            out[o0:o1] = buf[: o1 - o0]
        out.flush()
        del out
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


class FlippedSkimData:
    """1.x's skims in flipped files, one per time period, each mapped once; looked up as 1.x indexes its skim
    data: ``[block offset(s), origin positions, destination positions]``."""

    prefetch = False

    def __init__(self, skim_cache_path, skim_info):
        from activitysim.core import skim_dictionary

        assert skim_dictionary.ROW_MAJOR_LAYOUT, "the flipped files are built from 1.x's cache in its default order"
        self._shape = tuple(skim_info.skim_data_shape)  # (skims, zones, zones)
        n, z, z2 = self._shape
        assert z == z2
        self.zones = z
        names = {offset: skim_info.omx_keys[key] for key, offset in skim_info.block_offsets.items()}
        assert sorted(names) == list(range(n))
        by_period: dict[str, list[int]] = {}
        for offset in range(n):  # 1.x's order, so the same skims always give the same file
            by_period.setdefault(group_of(names[offset]), []).append(offset)
        folder = Path(skim_cache_path).parent / FOLDER
        folder.mkdir(exist_ok=True)
        cache = None
        self.groups: list[FlippedGroup] = []
        self.where = np.empty((n, 2), dtype=np.int64)  # block offset -> (file, column)
        for g, (period, offsets) in enumerate(sorted(by_period.items())):
            period_names = [names[b] for b in offsets]
            digest = hashlib.sha1("\n".join(period_names).encode()).hexdigest()[:12]
            path = folder / f"{period or '_no_period'}-{digest}.npy"
            if not path.exists():
                cache = _cache(skim_cache_path, skim_info) if cache is None else cache
                _build(cache, offsets, path)
            self.groups.append(FlippedGroup(path, period_names, z))
            self.where[offsets, 0] = g
            self.where[offsets, 1] = np.arange(len(offsets))
        del cache
        self._batches = [OrderedDict() for _ in self.groups]

    @property
    def shape(self):
        return self._shape

    def _positions(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=np.int64)
        z = self.zones
        if p.size and (p.min() < -z or p.max() >= z):  # as numpy's indexing of the cache would
            raise IndexError(f"index out of bounds for axis with size {z}")
        return np.where(p < 0, p + z, p)

    def __getitem__(self, indexes):
        offsets, orig, dest = indexes
        orig, dest = self._positions(orig), self._positions(dest)
        if np.ndim(offsets) == 0 and orig.shape == dest.shape:  # 1.x's 2-D lookups: one skim
            return self._read(int(offsets), (orig * self.zones + dest).ravel()).reshape(orig.shape)
        offsets, orig, dest = np.broadcast_arrays(np.asarray(offsets), orig, dest)
        shape = orig.shape
        rows = (orig * self.zones + dest).ravel()
        offsets = offsets.ravel()
        if offsets.size and (offsets == offsets[0]).all():  # a 3-D lookup with one time period
            return self._read(int(offsets[0]), rows).reshape(shape)
        out = np.empty(len(rows), dtype=self.groups[0].data.dtype)
        for b in np.unique(offsets):  # a 3-D lookup: each row's time period
            sel = offsets == b
            out[sel] = self._read(int(b), rows[sel])
        return out.reshape(shape)

    def _read(self, offset: int, rows: np.ndarray) -> np.ndarray:
        g, j = self.where[offset]
        group = self.groups[g]
        if self.prefetch:
            self._prefetch_once(g, rows)
        return np.asarray(group.data[rows, j])

    def _prefetch_once(self, g: int, rows: np.ndarray) -> None:
        """Ask for these rows' pages unless this batch's were asked for already. A batch is known by a short
        fingerprint of its rows; a mistaken match only leaves the pages to be read as they are touched."""
        if not len(rows):
            return
        key = (len(rows), int(rows.sum()), rows[:: max(1, len(rows) // 64)].tobytes())
        seen = self._batches[g]
        if key in seen:
            seen.move_to_end(key)
            return
        seen[key] = None
        if len(seen) > BATCHES_REMEMBERED:
            seen.popitem(last=False)
        self.groups[g].prefetch(np.sort(rows))


class FlippedPrefetchSkimData(FlippedSkimData):
    prefetch = True


def _install(cls) -> None:
    from activitysim.core import skim_dict_factory

    skim_dict_factory.JitMemMapSkimData = cls  # what MemMapSkimFactory.get_skim_data makes


PATCHES = {
    "mapped_once": lambda: _install(MappedOnceSkimData),
    "flipped": lambda: _install(FlippedSkimData),
    "flipped_prefetch": lambda: _install(FlippedPrefetchSkimData),
}
