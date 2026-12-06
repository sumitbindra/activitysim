"""
Memory-mapped skims in files by time period and zone pair, for the
MemMapSkimFactory with ``memmap_skim_access: flipped`` in ``network_los.yaml``.

The skim cache file holds one skim after another, each one origin row after
another. A model step looks up many skims for the same zone pairs: a mode
choice model reads hundreds for each trip. So a trip's values sit in as many
places in the file, one skim's size apart. When the file is bigger than the
memory the operating system can keep it in, each of those places is a
separate read from disk.

The flipped files hold the same values the other way around. There is one
file per time period, and for each zone pair it holds all of that period's
skims side by side. Skims without a time period go in a file of their own. A
trip's values for a period are then in one place, read from disk together.

A step looks up the same zone pairs in skim after skim. So the first lookup
of a batch of zone pairs in a file asks the operating system for all those
pairs' pages at once, and the drive reads them together rather than one page
at a time. Linux and macOS use ``madvise(MADV_WILLNEED)``, Windows
``PrefetchVirtualMemory``. This is only a hint: the values read are the same
either way.

The files are built from the skims' OMX files the first time they're
needed, a block of origins at a time, in the cache directory's
``flipped_<skim tag>`` folder. They take as much disk as the skim cache file,
which isn't needed: it's built (and read) only for skims in parquet files.
The values are copied as the skim cache file gets them, never changed, so the
results are the same as with the skim cache file.
"""

from __future__ import annotations

import hashlib
import logging
import mmap
import os
import sys
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

BUILD_BLOCK_BYTES = 256 << 20  # origins copied at a time when building a file
BATCHES_REMEMBERED = (
    16  # per file: a batch's pages are asked for at its first lookup there
)
PREFETCH_CHUNK = 1 << 14  # page ranges per PrefetchVirtualMemory call
MADV_WILLNEED = getattr(mmap, "MADV_WILLNEED", None)


def time_period(omx_key: str) -> str:
    """A skim's time period ("" for skims without one): ``SOV_TIME__AM`` -> ``AM``."""
    _, sep, period = omx_key.partition("__")
    return period if sep else ""


def page_runs(first_byte, row_bytes: int, page: int = mmap.PAGESIZE):
    """
    The pages holding rows of ``row_bytes`` that start at ``first_byte``
    (sorted, repeats allowed), as runs of adjacent pages: (first page, pages
    in the run), in page numbers (byte position // page).
    """
    first = np.asarray(first_byte, dtype=np.int64)
    if not len(first):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    lo = first // page
    hi = (first + (row_bytes - 1)) // page
    # a run starts where a row's pages don't touch the previous row's
    new = np.flatnonzero(lo[1:] > hi[:-1] + 1) + 1
    starts = lo[np.r_[0, new]]
    ends = hi[np.r_[new - 1, len(lo) - 1]]
    return starts, ends - starts + 1


def _windows_prefetcher():
    """kernel32's PrefetchVirtualMemory for this process, or None where there's none."""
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

    def prefetch(addresses, sizes):
        # an array of WIN32_MEMORY_RANGE_ENTRY
        entries = np.empty(
            len(addresses), dtype=[("address", np.uintp), ("bytes", np.uintp)]
        )
        entries["address"] = addresses
        entries["bytes"] = sizes
        for i in range(0, len(entries), PREFETCH_CHUNK):
            part = entries[i : i + PREFETCH_CHUNK]
            fn(process, len(part), part.ctypes.data, 0)  # a hint: a failure is no error

    return prefetch


_WINDOWS_PREFETCH = _windows_prefetcher()


class FlippedFile:
    """
    One flipped file, mapped once: a row for each zone pair
    (origin position * zones + destination position), a column for each skim.
    """

    def __init__(self, path: Path, num_skims: int, zones: int):
        raw = np.load(path, mmap_mode="r")
        if raw.shape != (zones, zones, num_skims):
            raise RuntimeError(
                f"{path} has shape {raw.shape}, not {(zones, zones, num_skims)}"
            )
        self._mmap = getattr(raw, "_mmap", None)
        # numpy maps the file from an allocation-aligned offset: where the rows start in that mapping
        self._rows_at = raw.offset % mmap.ALLOCATIONGRANULARITY
        self.data = raw.reshape(zones * zones, num_skims)
        self.row_bytes = num_skims * self.data.dtype.itemsize
        self._batches = OrderedDict()

    def prefetch_once(self, rows: np.ndarray) -> None:
        """
        Ask for these rows' pages, unless this batch's were asked for already.
        A batch is known by a short fingerprint of its rows. A mistaken match
        only leaves the pages to be read as they are touched.
        """
        if not len(rows):
            return
        key = (len(rows), int(rows.sum()), rows[:: max(1, len(rows) // 64)].tobytes())
        if key in self._batches:
            self._batches.move_to_end(key)
            return
        self._batches[key] = None
        if len(self._batches) > BATCHES_REMEMBERED:
            self._batches.popitem(last=False)
        self._prefetch(np.sort(rows))

    def _prefetch(self, rows: np.ndarray) -> None:
        page = mmap.PAGESIZE
        offsets = rows.astype(np.int64) * self.row_bytes
        if _WINDOWS_PREFETCH is not None:  # virtual addresses
            first, count = page_runs(
                offsets + self.data.ctypes.data, self.row_bytes, page
            )
            _WINDOWS_PREFETCH(first * page, count * page)
        elif MADV_WILLNEED is not None and hasattr(self._mmap, "madvise"):
            # positions in the mapping
            first, count = page_runs(offsets + self._rows_at, self.row_bytes, page)
            try:
                for start, n in zip((first * page).tolist(), (count * page).tolist()):
                    self._mmap.madvise(MADV_WILLNEED, start, n)
            except (OSError, ValueError):  # a hint only
                pass


class OmxRows:
    """
    The skims' values, a block of origins at a time, read from their OMX
    files as the skim cache file gets them (``omx_file[key]``, then the
    skims' dtype).
    """

    def __init__(self, skim_info):
        import openmatrix as omx

        self._open = omx.open_file
        self._keys = {
            offset: skim_info.omx_keys[key]
            for key, offset in skim_info.block_offsets.items()
        }
        self._manifest = skim_info.omx_manifest  # OMX key -> file
        self._files = {}

    def _matrix(self, offset: int):
        key = self._keys[offset]
        path = self._manifest[key]
        if path not in self._files:
            self._files[path] = self._open(path, mode="r")
        return self._files[path][key]

    def rows(self, offset: int, o0: int, o1: int) -> np.ndarray:
        return self._matrix(offset)[o0:o1]

    def chunk_rows(self, offset: int) -> int:
        """Origins in a stored chunk of the matrix (compressed together)."""
        chunks = getattr(self._matrix(offset), "chunkshape", None)
        return int(chunks[0]) if chunks else 1

    def close(self) -> None:
        for f in self._files.values():
            f.close()
        self._files.clear()


class CacheRows:
    """The skims' values, a block of origins at a time, read from the skim cache file's array."""

    def __init__(self, skim_cache):
        self._cache = skim_cache

    def rows(self, offset: int, o0: int, o1: int) -> np.ndarray:
        return self._cache[offset, o0:o1]  # one stretch of the file

    def chunk_rows(self, offset: int) -> int:
        return 1

    def close(self) -> None:
        self._cache = None


def _build(source, offsets: list[int], zones: int, dtype, path: Path) -> None:
    """Write the skims at these block offsets as one flipped file, reading them from ``source``."""
    k = len(offsets)
    t0 = time.time()
    tmp = path.with_name(f".{path.stem}-{uuid.uuid4().hex[:8]}.building.npy")
    try:
        out = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=dtype, shape=(zones, zones, k)
        )
        rows = max(1, BUILD_BLOCK_BYTES // (zones * k * dtype.itemsize))
        # whole stored chunks of origins, so that each is decompressed once
        chunk = source.chunk_rows(offsets[0])
        rows = max(chunk, rows // chunk * chunk)
        buf = np.empty((rows, zones, k), dtype=dtype)
        for o0 in range(0, zones, rows):
            o1 = min(zones, o0 + rows)
            for j, b in enumerate(offsets):
                buf[: o1 - o0, :, j] = source.rows(b, o0, o1)
            out[o0:o1] = buf[: o1 - o0]
        out.flush()
        del out
        try:
            os.replace(tmp, path)
        except OSError:
            if not path.exists():
                raise
            tmp.unlink()  # another process built it meanwhile (and has it mapped)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    logger.info(f"built {path} ({k} skims) in {time.time() - t0:.1f} s")


class FlippedSkims:
    """
    The skims a skim cache file would hold, read from flipped files.

    Indexed as the skim cache's array is: ``[block offset(s), origin
    positions, destination positions]``, with numpy's rules (a position below
    zero counts from the end; one past the last is an IndexError).
    """

    def __init__(self, skim_info, folder, open_source):
        """
        Parameters
        ----------
        skim_info : SkimInfo
        folder : path-like
            where the flipped files are kept (made if missing)
        open_source : callable
            returns where to read the skims from to build a file (an
            ``OmxRows`` or ``CacheRows``); called only if a flipped file has
            to be built, and closed after
        """
        self._shape = tuple(int(n) for n in skim_info.skim_data_shape)
        num_skims, zones, zones2 = self._shape
        if zones != zones2:
            raise RuntimeError(
                f"flipped skims need square skims, not {zones} x {zones2}"
            )
        self.zones = zones
        names = {
            offset: skim_info.omx_keys[key]
            for key, offset in skim_info.block_offsets.items()
        }
        if sorted(names) != list(range(num_skims)):
            raise RuntimeError("the skims' block offsets don't cover the skim cache")
        by_period: dict[str, list[int]] = {}
        for offset in range(
            num_skims
        ):  # in the cache's order, so the same skims give the same files
            by_period.setdefault(time_period(names[offset]), []).append(offset)

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        dtype = np.dtype(skim_info.dtype_name)
        source = None
        self.files: list[FlippedFile] = []
        self.where = np.empty(
            (num_skims, 2), dtype=np.int64
        )  # block offset -> (file, column)
        for f, (period, offsets) in enumerate(sorted(by_period.items())):
            # a fingerprint of what the file holds, so other skims get other files
            what = [dtype.str, str(zones)] + [names[b] for b in offsets]
            digest = hashlib.sha1("\n".join(what).encode()).hexdigest()[:12]
            path = folder / f"{period or '_no_period'}-{digest}.npy"
            if not path.exists():
                if source is None:
                    source = open_source()
                try:
                    _build(source, offsets, zones, dtype, path)
                except BaseException:
                    source.close()
                    raise
            self.files.append(FlippedFile(path, len(offsets), zones))
            self.where[offsets, 0] = f
            self.where[offsets, 1] = np.arange(len(offsets))
        if source is not None:
            source.close()
        logger.info(f"flipped skims: {len(self.files)} files in {folder}")

    @property
    def shape(self):
        return self._shape

    def _positions(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=np.int64)
        z = self.zones
        if p.size and (
            p.min() < -z or p.max() >= z
        ):  # as numpy's indexing of the cache would
            raise IndexError(f"index out of bounds for axis with size {z}")
        return np.where(p < 0, p + z, p)

    def __getitem__(self, indexes):
        offsets, orig, dest = indexes
        orig, dest = self._positions(orig), self._positions(dest)
        if np.ndim(offsets) == 0 and orig.shape == dest.shape:  # one skim (2-D lookup)
            return self._read(int(offsets), (orig * self.zones + dest).ravel()).reshape(
                orig.shape
            )
        offsets, orig, dest = np.broadcast_arrays(np.asarray(offsets), orig, dest)
        shape = orig.shape
        rows = (orig * self.zones + dest).ravel()
        offsets = offsets.ravel()
        if offsets.size and (offsets == offsets[0]).all():  # 3-D, one time period
            return self._read(int(offsets[0]), rows).reshape(shape)
        out = np.empty(len(rows), dtype=self.files[0].data.dtype)
        for b in np.unique(offsets):  # 3-D: each row's time period
            sel = offsets == b
            out[sel] = self._read(int(b), rows[sel])
        return out.reshape(shape)

    def _read(self, offset: int, rows: np.ndarray) -> np.ndarray:
        f, j = self.where[offset]
        file = self.files[f]
        file.prefetch_once(rows)
        return np.asarray(file.data[rows, j])
