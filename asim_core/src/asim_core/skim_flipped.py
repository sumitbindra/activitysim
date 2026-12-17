"""
Flipped skim files: for each origin and destination, all of a time
period's skims side by side.

The skim cache holds one skim after another (each skim: every origin, then
every destination), so a trip's values for the many skims a mode choice
model reads sit in as many places, one skim's size apart. A flipped file
holds, for one time period, every skim of that period for zone pair after
zone pair: a trip's values in one place. Skims without a period (``DIST``)
get a file of their own.

The files hold the skims the running model's steps declare (the runner
notes them on the skim store, ``SkimStore.declared``), so each zone pair's
row is no longer than it needs to be; all of the cache's skims when that
isn't known. A skim a file doesn't hold is looked up in the skim cache as
usual. Each file's name carries a fingerprint of its skims, so a model
declaring other skims gets files of its own, built the first time they are
needed. They are kept in the cache's folder (``flipped/``) and go when the
cache goes. Values are copied, never changed.

Used by the ``skim_access`` alternatives ``flipped`` and ``flipped_prefetch``
(``skim_access.py``).

**Prefetching** (``gather(..., prefetch=True)``): a batch's rows are known
before any is read, but reading them through the memory map brings in one
page at a time, each read waiting for the one before. Instead, the pages of
all the batch's rows are asked of the operating system in one go first
(Windows: ``PrefetchVirtualMemory``; Linux: ``madvise(MADV_WILLNEED)``, one
call per run of adjacent pages), so the drive reads them together. Only the
rows' pages are asked for. A hint: the values read are the same either way.
"""

from __future__ import annotations

import hashlib
import mmap
import os
import sys
import uuid
from pathlib import Path

import numpy as np

FOLDER = "flipped"
BUILD_BLOCK_BYTES = 256 << 20  # origins copied at a time when building
PREFETCH_CHUNK = 1 << 14  # ranges per PrefetchVirtualMemory call
MADV_WILLNEED = getattr(mmap, "MADV_WILLNEED", None)  # Linux and macOS; Windows' mmap has no madvise


def page_runs(first_byte: np.ndarray, row_bytes: int, page: int = mmap.PAGESIZE) -> tuple[np.ndarray, np.ndarray]:
    """The pages holding rows of ``row_bytes`` that start at ``first_byte`` (sorted, repeats allowed), as runs
    of adjacent pages: (first page, pages in the run), in page numbers (byte position // page)."""
    first = np.asarray(first_byte, dtype=np.int64)
    if not len(first):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    lo = first // page
    hi = (first + (row_bytes - 1)) // page
    new = np.flatnonzero(lo[1:] > hi[:-1] + 1) + 1  # a run starts where a row's pages don't touch the last's
    starts = lo[np.r_[0, new]]
    ends = hi[np.r_[new - 1, len(lo) - 1]]
    return starts, ends - starts + 1


def _windows_prefetcher():
    """kernel32's PrefetchVirtualMemory, as f(addresses, sizes) for this process, or None where there's none."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = k32.PrefetchVirtualMemory  # Windows 8 and later
    except (OSError, AttributeError):
        return None
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    fn.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_void_p, wintypes.ULONG]
    fn.restype = wintypes.BOOL
    process = k32.GetCurrentProcess()

    def prefetch(addresses: np.ndarray, sizes: np.ndarray) -> None:
        entries = np.empty(len(addresses), dtype=[("address", np.uintp), ("bytes", np.uintp)])  # WIN32_MEMORY_RANGE_ENTRY
        entries["address"] = addresses
        entries["bytes"] = sizes
        for i in range(0, len(entries), PREFETCH_CHUNK):
            part = entries[i:i + PREFETCH_CHUNK]
            fn(process, len(part), part.ctypes.data, 0)  # a hint: a failure is no error

    return prefetch


_WINDOWS_PREFETCH = _windows_prefetcher()


def group_of(name: str) -> str:
    """A skim's time period ('' for skims without one): ``SOV_TIME__AM`` -> ``AM``."""
    _, sep, period = name.partition("__")
    return period if sep else ""


class FlippedGroup:
    """One flipped file: rows are zone pairs (origin * zones + destination), columns the group's skims."""

    def __init__(self, path: Path, names: list[str], zones: int):
        self.path = path
        self.names = names
        self.col = {n: j for j, n in enumerate(names)}
        self.k = len(names)
        raw = np.load(path, mmap_mode="r")
        self._mmap = getattr(raw, "_mmap", None)
        # numpy maps the file from an allocation-aligned offset: where the rows start in that mapping
        self._rows_at = raw.offset % mmap.ALLOCATIONGRANULARITY
        self.data = raw.reshape(zones * zones, self.k)
        self.itemsize = self.data.dtype.itemsize
        self.row_bytes = self.k * self.itemsize
        self.pages_prefetched = 0  # (for measuring)

    def gather(self, pairs, prefetch: bool = False) -> np.ndarray:
        """Every skim of the group for these zone pairs (rows in the pairs' order), read in file order;
        ``prefetch``: the rows' pages asked for all at once first (the same values)."""
        flat = pairs.flat
        order = np.argsort(flat, kind="stable")
        rows = flat[order]
        if prefetch:
            self.prefetch(rows)
        out = np.empty((len(flat), self.k), self.data.dtype)
        out[order] = self.data[rows]
        return out

    def prefetch(self, rows: np.ndarray) -> None:
        """Ask the operating system for the pages of these rows (sorted) in one go, so the drive reads them
        together rather than one page fault at a time. A hint: nothing happens where it can't be asked."""
        page = mmap.PAGESIZE
        offsets = np.asarray(rows, dtype=np.int64) * self.row_bytes
        if _WINDOWS_PREFETCH is not None:  # virtual addresses
            first, count = page_runs(offsets + self.data.ctypes.data, self.row_bytes, page)
            _WINDOWS_PREFETCH(first * page, count * page)
        elif MADV_WILLNEED is not None and hasattr(self._mmap, "madvise"):  # positions in the mapping
            first, count = page_runs(offsets + self._rows_at, self.row_bytes, page)
            advise = self._mmap.madvise
            try:
                for start, n in zip((first * page).tolist(), (count * page).tolist(), strict=True):
                    advise(MADV_WILLNEED, start, n)
            except (OSError, ValueError):  # a hint only
                return
        else:
            return
        self.pages_prefetched += int(count.sum())


def _build(store, names: list[str], path: Path) -> None:
    z = store.shape[1]
    k = len(names)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(f".{path.stem}-{uuid.uuid4().hex[:8]}.building.npy")
    try:
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=store.dtype, shape=(z, z, k))
        rows = max(1, BUILD_BLOCK_BYTES // (z * k * store.dtype.itemsize))
        buf = np.empty((rows, z, k), dtype=store.dtype)
        index = [store._index[n] for n in names]
        for o0 in range(0, z, rows):
            o1 = min(z, o0 + rows)
            for j, i in enumerate(index):
                buf[: o1 - o0, :, j] = store._data[i, o0:o1]  # these origins: one stretch of the skim cache
            out[o0:o1] = buf[: o1 - o0]
        out.flush()
        del out
        if path.exists():  # another process built it meanwhile
            tmp.unlink()
        else:
            os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def flipped_groups(store) -> dict[str, FlippedGroup]:
    """Every time period's flipped file for this skim cache and the skims the model declares (all of them
    if that isn't known), built the first time it's needed."""
    wanted = getattr(store, "declared", None)
    groups: dict[str, list[str]] = {}
    for name in store.names:  # the cache's order, so the same skims always give the same file
        if wanted is None or name in wanted:
            groups.setdefault(group_of(name), []).append(name)
    folder = store.path / FOLDER
    out = {}
    for group, names in sorted(groups.items()):
        digest = hashlib.sha1("\n".join(names).encode()).hexdigest()[:12]
        path = folder / f"{group or '_no_period'}-{digest}.npy"
        if not path.exists():
            _build(store, names, path)
        out[group] = FlippedGroup(path, names, store.shape[1])
    return out
