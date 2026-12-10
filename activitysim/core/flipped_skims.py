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
needed (in a multiprocess run, by the main process before the worker
processes start), a block of origins at a time, in the cache directory's
``flipped_<skim tag>`` folder. They take as much disk as the skim cache file,
which isn't needed: it's built (and read) only for skims in parquet files.
The values are copied as the skim cache file gets them, never changed, so the
results are the same as with the skim cache file.

A file's name holds a fingerprint of the skims it holds and of the files they
come from (their paths, sizes and modification times). When those files are
rewritten, as a feedback loop's assignment rewrites them, the next run builds
new flipped files from them, and deletes the ones built from their earlier
versions (on Windows, one another process has mapped is left for a later run).

A file is written under a temporary name, then given its name; if another
process has built the same file meanwhile (another run using the same cache
folder), that one is kept. On Windows a file in place is never replaced, and
opening one is tried again for a while if it's refused: another process can
hold a file for a moment as it's renamed, and so can an antivirus scanner
reading a new file.

Some lookups read a skim for every destination of a set of origins, or every
origin of a set of destinations: accessibility does, and so does sampling
from every destination. In the flipped files that touches each of those zone
pairs' rows, holding all of the period's skims, to use one value from each;
for the reversed pairs the rows are spread over the whole file. Such a skim
is read whole instead, from where the files are built from (the OMX files,
or the skim cache file). Its values are the ones the flipped files hold.
``memmap_whole_skims`` says where it's kept:

* ``private`` (the default): read into each process's own memory, up to
  ``memmap_whole_skims_mb`` (0: none read whole, such lookups read the
  flipped files), the most recently used kept.
* ``shared``: written, the first time, to a file of its own in the flipped
  files' ``whole`` folder, which every process maps. The operating system
  keeps one copy of its pages for all the processes of a multiprocess run,
  and later runs use the file as it is. A file is written only if the drive
  keeps ``WHOLE_SKIMS_MIN_FREE`` free; past that, a skim is kept as
  ``private`` keeps it. Processes that need the same skim at the same time
  may each write it; the first file put in place is the one they all map
  (on Windows, never replaced, as the flipped files aren't).
"""

from __future__ import annotations

import hashlib
import logging
import mmap
import os
import re
import shutil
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
# a batch of zone pairs is a full block when its pairs fill at least this much of
# (its origins x its destinations), and are at least one zone's worth
FULL_BLOCK = 0.5
MADV_WILLNEED = getattr(mmap, "MADV_WILLNEED", None)
WHOLE_SKIMS = ("private", "shared")  # memmap_whole_skims
WHOLE_SKIMS_MIN_FREE = (
    10 << 30
)  # shared: disk left free on the drive after writing a skim's file
_WINDOWS = sys.platform == "win32"
# Windows: how long a refused open or rename of a skim file is tried again
RETRY_SECONDS = 30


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


def fingerprint(rows: np.ndarray) -> tuple:
    """A short fingerprint of a batch of zone pairs' rows."""
    return len(rows), int(rows.sum()), rows[:: max(1, len(rows) // 64)].tobytes()


def full_block(rows: np.ndarray, zones: int) -> bool:
    """
    Whether these zone pairs' rows (origin * zones + destination) are a full
    block: every destination of their origins, or every origin of their
    destinations, near enough (``FULL_BLOCK``), and at least ``zones`` pairs.
    """
    if len(rows) < zones:
        return False
    orig = rows // zones
    origins = np.count_nonzero(np.bincount(orig, minlength=zones))
    destinations = np.count_nonzero(np.bincount(rows - orig * zones, minlength=zones))
    block = origins * destinations
    if len(rows) < FULL_BLOCK * block:  # too few rows to fill it, repeats or not
        return False
    seen = np.zeros(zones * zones, dtype=bool)  # the distinct pairs, without sorting
    seen[rows] = True
    pairs = np.count_nonzero(seen)
    return pairs >= zones and pairs >= FULL_BLOCK * block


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


def _retried(action, *args, **kwargs):
    """
    ``action(*args, **kwargs)``. On Windows, tried again while it's refused
    (PermissionError), for up to ``RETRY_SECONDS``: another process can hold
    a file for a moment (one renaming a file into place, or an antivirus
    scanner reading a new file), and opening or renaming it is refused then.
    """
    waited, pause, tries = 0.0, 0.05, 1
    while True:
        try:
            result = action(*args, **kwargs)
        except PermissionError:
            if not _WINDOWS or waited >= RETRY_SECONDS:
                raise
            time.sleep(pause)
            waited += pause
            pause = min(2 * pause, 1.0)
            tries += 1
            continue
        if tries > 1:
            logger.info(
                f"{getattr(action, '__name__', action)} {args[0]}: done at try {tries}"
            )
        return result


def _discard(tmp: Path) -> None:
    """Delete a temporary file, if it's there; one that can't be deleted is left, with a warning."""
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning(f"left {tmp}: {e}")


class MappedFile:
    """
    An ``.npy`` file mapped once, whose pages can be asked of the operating
    system before they're read, once for each batch of zone pairs.
    """

    def __init__(self, path: Path, shape: tuple):
        raw = _retried(np.load, path, mmap_mode="r")
        if raw.shape != shape:
            raise RuntimeError(f"{path} has shape {raw.shape}, not {shape}")
        self._mmap = getattr(raw, "_mmap", None)
        # numpy maps the file from an allocation-aligned offset: where the values start in that mapping
        self._values_at = raw.offset % mmap.ALLOCATIONGRANULARITY
        self._raw = raw
        self._batches = OrderedDict()

    def _first_time(self, key: tuple) -> bool:
        """
        Whether this is the batch's first lookup here. A batch is known by a
        short fingerprint of its rows (``key``). A mistaken match only leaves
        the pages to be read as they are touched.
        """
        if key in self._batches:
            self._batches.move_to_end(key)
            return False
        self._batches[key] = None
        if len(self._batches) > BATCHES_REMEMBERED:
            self._batches.popitem(last=False)
        return True

    def _prefetch(self, offsets: np.ndarray, nbytes: int) -> None:
        """Ask for the pages of the stretches of ``nbytes`` at these (sorted) byte offsets."""
        page = mmap.PAGESIZE
        if _WINDOWS_PREFETCH is not None:  # virtual addresses
            first, count = page_runs(offsets + self._raw.ctypes.data, nbytes, page)
            _WINDOWS_PREFETCH(first * page, count * page)
        elif MADV_WILLNEED is not None and hasattr(self._mmap, "madvise"):
            # positions in the mapping
            first, count = page_runs(offsets + self._values_at, nbytes, page)
            try:
                for start, n in zip((first * page).tolist(), (count * page).tolist()):
                    self._mmap.madvise(MADV_WILLNEED, start, n)
            except (OSError, ValueError):  # a hint only
                pass


class FlippedFile(MappedFile):
    """
    One flipped file, mapped once: a row for each zone pair
    (origin position * zones + destination position), a column for each skim.
    """

    def __init__(self, path: Path, num_skims: int, zones: int):
        super().__init__(path, (zones, zones, num_skims))
        self.data = self._raw.reshape(zones * zones, num_skims)
        self.row_bytes = num_skims * self.data.dtype.itemsize

    def prefetch_once(self, rows: np.ndarray, key: tuple) -> None:
        """Ask for these rows' pages, unless this batch's were asked for already."""
        if len(rows) and self._first_time(key):
            offsets = np.sort(rows).astype(np.int64) * self.row_bytes
            self._prefetch(offsets, self.row_bytes)


class WholeSkimFile(MappedFile):
    """One skim read whole, in a file of its own mapped once: a value for each zone pair."""

    def __init__(self, path: Path, zones: int):
        super().__init__(path, (zones, zones))
        self.data = self._raw.reshape(-1)

    def prefetch_once(self, key: tuple) -> None:
        """Ask for the whole file's pages, unless this batch has already."""
        if self._first_time(key):
            self._prefetch(np.zeros(1, dtype=np.int64), self.data.nbytes)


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


def _publish(tmp: Path, path: Path) -> None:
    """
    Give a file written under a temporary name its own name, unless another
    process has meanwhile. On Windows a file in place is never replaced:
    replacing it holds it for a moment, and another process opening it then is
    refused.
    """
    try:
        if _WINDOWS:
            _retried(os.rename, tmp, path)  # FileExistsError if path is there
        else:
            # processes that have the file open keep the one they opened
            os.replace(tmp, path)
    except OSError:
        if not path.exists():
            raise
        _discard(tmp)  # another process wrote it meanwhile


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
        _publish(tmp, path)
    except BaseException:
        _discard(tmp)
        raise
    logger.info(f"built {path} ({k} skims) in {time.time() - t0:.1f} s")


def _write_whole(source, offset: int, zones: int, dtype, path: Path) -> None:
    """Write the skim at this block offset, read whole from ``source``, as a file of its own."""
    t0 = time.time()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}-{uuid.uuid4().hex[:8]}.building.npy")
    try:
        # cast as the flipped files' values were
        skim = np.array(source.rows(offset, 0, zones), dtype=dtype)
        with open(tmp, "wb") as f:
            np.save(f, skim)
        del skim
        _publish(tmp, path)
    except BaseException:
        _discard(tmp)
        raise
    logger.info(f"wrote {path} in {time.time() - t0:.1f} s")


def _digest(*what) -> str:
    return hashlib.sha1("\n".join(map(str, what)).encode()).hexdigest()[:12]


def files_version(paths) -> str:
    """
    A short fingerprint of these files' sizes and modification times: it
    changes when one of them is rewritten.
    """
    stats = [os.stat(p) for p in paths]
    what = [f"{p} {s.st_size} {s.st_mtime_ns}" for p, s in zip(paths, stats)]
    return hashlib.sha1("\n".join(what).encode()).hexdigest()[:12]


def _source_paths(skim_info, names) -> list[str]:
    """The files (OMX or parquet) these skims are read from, sorted."""
    manifest = getattr(skim_info, "omx_manifest", None) or {}
    return sorted({str(Path(manifest[n]).resolve()) for n in names if n in manifest})


def _remove_earlier_versions(path: Path) -> None:
    """
    Delete the files (flipped files, or skims read whole) that hold the same
    skims from the same files as ``path``, built from earlier versions of
    those files. One that can't be
    deleted (on Windows, while another process has it mapped) is left for a
    later run.
    """
    held = path.stem.rsplit("-", 1)[0]  # "<period>-<what it holds>"
    for old in path.parent.glob(f"{held}-*.npy"):
        if old.name == path.name:
            continue
        try:
            old.unlink()
            logger.info(f"deleted {old}, built from earlier versions of the skim files")
        except FileNotFoundError:
            pass  # another process deleted it meanwhile
        except OSError as e:
            logger.warning(f"left {old}, built from earlier skim files: {e}")


def flipped_files(skim_info, folder) -> list[tuple[Path, list[int]]]:
    """
    The flipped files that hold these skims, one for each time period (and
    one for skims without a period): each file's path, and the block offsets
    of its skims, in its columns' order.

    A file's name is ``<period>-<what it holds>-<version>.npy``: a fingerprint
    of its skims and the files they're read from, then one of those files'
    sizes and modification times, so that skims rewritten in those files (a
    feedback loop's) give a new file.
    """
    num_skims, zones, zones2 = (int(n) for n in skim_info.skim_data_shape)
    if zones != zones2:
        raise RuntimeError(f"flipped skims need square skims, not {zones} x {zones2}")
    names = skim_names(skim_info)
    if sorted(names) != list(range(num_skims)):
        raise RuntimeError("the skims' block offsets don't cover the skim cache")
    by_period: dict[str, list[int]] = {}
    for offset in range(
        num_skims
    ):  # in the cache's order, so the same skims give the same files
        by_period.setdefault(time_period(names[offset]), []).append(offset)
    dtype = np.dtype(skim_info.dtype_name)
    files = []
    for period, offsets in sorted(by_period.items()):
        held = [names[b] for b in offsets]
        sources = _source_paths(skim_info, held)
        # a fingerprint of what the file holds and where from, so other skims get
        # other files, and of those files' versions, so rewritten skims get new ones
        digest = _digest(dtype.str, zones, *held, *sources)
        version = files_version(sources)
        name = f"{period or '_no_period'}-{digest}-{version}.npy"
        files.append((Path(folder) / name, offsets))
    return files


def skim_names(skim_info) -> dict[int, str]:
    """The skims' OMX keys by block offset."""
    return {
        offset: skim_info.omx_keys[key]
        for key, offset in skim_info.block_offsets.items()
    }


def build_flipped_files(skim_info, folder, open_source) -> int:
    """
    Build the flipped files not built yet, reading the skims from
    ``open_source()``; returns how many were built. A multiprocess run builds
    them in the main process before the worker processes start, so that they
    don't each build them. Files built from earlier versions of the skim
    files are deleted first, to make room.
    """
    Path(folder).mkdir(parents=True, exist_ok=True)
    zones = int(skim_info.skim_data_shape[1])
    dtype = np.dtype(skim_info.dtype_name)
    source = None
    built = 0
    try:
        for path, offsets in flipped_files(skim_info, folder):
            _remove_earlier_versions(path)
            if not path.exists():
                if source is None:
                    source = open_source()
                _build(source, offsets, zones, dtype, path)
                built += 1
    finally:
        if source is not None:
            source.close()
    return built


class FlippedSkims:
    """
    The skims a skim cache file would hold, read from flipped files.

    Indexed as the skim cache's array is: ``[block offset(s), origin
    positions, destination positions]``, with numpy's rules (a position below
    zero counts from the end; one past the last is an IndexError).
    """

    def __init__(
        self,
        skim_info,
        folder,
        open_source,
        whole_skims: str = "private",
        whole_skims_bytes: int = 0,
    ):
        """
        Parameters
        ----------
        skim_info : SkimInfo
        folder : path-like
            where the flipped files are kept (made if missing)
        open_source : callable
            returns where to read the skims from to build a file (an
            ``OmxRows`` or ``CacheRows``); called if a flipped file has to be
            built, and each time a skim is read whole (and not found in its
            own file), and closed after
        whole_skims : str
            where skims read whole, for lookups of full blocks of zone pairs,
            are kept: in this process's memory (``private``), or in files of
            their own that every process maps (``shared``)
        whole_skims_bytes : int
            with ``private`` (and ``shared``, for skims the drive has no room
            for), memory for skims read whole (0: none, such lookups read the
            flipped files too)
        """
        if whole_skims not in WHOLE_SKIMS:
            raise ValueError(f"whole_skims {whole_skims!r} is not one of {WHOLE_SKIMS}")
        self._shape = tuple(int(n) for n in skim_info.skim_data_shape)
        self.zones = self._shape[1]
        folder = Path(folder)
        build_flipped_files(skim_info, folder, open_source)
        self.files: list[FlippedFile] = []
        self.where = np.empty(
            (self._shape[0], 2), dtype=np.int64
        )  # block offset -> (file, column)
        for f, (path, offsets) in enumerate(flipped_files(skim_info, folder)):
            self.files.append(FlippedFile(path, len(offsets), self.zones))
            self.where[offsets, 0] = f
            self.where[offsets, 1] = np.arange(len(offsets))
        logger.info(f"flipped skims: {len(self.files)} files in {folder}")

        self._folder = folder
        self._names = skim_names(skim_info)
        self._skim_info = skim_info
        self._open_source = open_source
        self._dtype = np.dtype(skim_info.dtype_name)
        self._skim_bytes = self.zones * self.zones * self._dtype.itemsize
        self._shared = whole_skims == "shared"
        self._whole_bytes = int(whole_skims_bytes)
        self._reads_whole = self._shared or self._whole_bytes >= self._skim_bytes
        # shared: block offset -> the skim's WholeSkimFile, all kept mapped
        self._mapped = {}
        self._no_room = False  # shared: the drive had no room for a skim's file
        # private: block offset -> the skim read whole (flat), least recently used first
        self._whole = OrderedDict()
        # batch fingerprint -> block offsets read whole for it, or None
        self._blocks = OrderedDict()
        if self._shared:
            logger.info(
                "flipped skims: lookups of full blocks of zone pairs read their skims "
                f"whole, from files of their own in {folder / 'whole'}"
            )
        elif self._reads_whole:
            logger.info(
                "flipped skims: lookups of full blocks of zone pairs read their skims "
                f"whole, up to {self._whole_bytes // self._skim_bytes} skims "
                f"({self._whole_bytes / 2**20:.0f} MB) in this process's memory"
            )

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
        key = fingerprint(rows)
        if self._reads_whole:
            skim = self._whole_skim(offset, rows, key)
            if skim is not None:
                return np.asarray(skim[rows])
        f, j = self.where[offset]
        file = self.files[f]
        file.prefetch_once(rows, key)
        return np.asarray(file.data[rows, j])

    def whole_path(self, offset: int) -> Path:
        """
        The file of the skim at this block offset, read whole (``shared``):
        ``<skim>-<what it holds>-<version>.npy``, as the flipped files are
        named, so that a skim rewritten in its file gets a new one.
        """
        name = self._names[offset]
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        sources = _source_paths(self._skim_info, [name])
        digest = _digest(self._dtype.str, self.zones, name, *sources)
        version = files_version(sources)
        return self._folder / "whole" / f"{safe}-{digest}-{version}.npy"

    def _map_whole(self, offset: int) -> WholeSkimFile | None:
        """The skim's file, mapped (written first if need be), or None if the drive has no room for it."""
        path = self.whole_path(offset)
        if path.parent.exists():
            _remove_earlier_versions(path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            if (
                shutil.disk_usage(path.parent).free
                < self._skim_bytes + WHOLE_SKIMS_MIN_FREE
            ):
                if not self._no_room:
                    self._no_room = True
                    logger.warning(
                        f"flipped skims: no room on the drive for more skims read whole in "
                        f"{path.parent} (less than {WHOLE_SKIMS_MIN_FREE / 2**30:.0f} GB would be "
                        f"left); the others are kept in this process's memory, up to "
                        f"{self._whole_bytes / 2**20:.0f} MB"
                    )
                return None
            source = self._open_source()  # rarely: closed after
            try:
                _write_whole(source, offset, self.zones, self._dtype, path)
            finally:
                source.close()
        file = self._mapped[offset] = WholeSkimFile(path, self.zones)
        return file

    def _whole_skim(self, offset: int, rows: np.ndarray, key: tuple):
        """
        The skim read whole (flat), if these rows (fingerprint ``key``) are a
        full block of zone pairs (and, ``private``, it fits); else None.
        ``private``: a batch doesn't push out a skim it has read whole
        itself: past what fits, it reads the flipped files.
        """
        if key in self._blocks:
            self._blocks.move_to_end(key)
            used = self._blocks[key]
        else:
            used = set() if full_block(rows, self.zones) else None
            self._blocks[key] = used
            if len(self._blocks) > BATCHES_REMEMBERED:
                self._blocks.popitem(last=False)
        if used is None:
            return None
        if self._shared:
            file = self._mapped.get(offset) or self._map_whole(offset)
            if file is not None:
                file.prefetch_once(key)
                return file.data
            # no room on the drive for its file: kept in this process's memory, as private
        if offset in self._whole:
            self._whole.move_to_end(offset)
            used.add(offset)
            return self._whole[offset]
        others = [b for b in self._whole if b not in used]  # least recently used first
        room = self._whole_bytes - len(self._whole) * self._skim_bytes
        if room + len(others) * self._skim_bytes < self._skim_bytes:
            return None
        for b in others:
            if room >= self._skim_bytes:
                break
            del self._whole[b]
            room += self._skim_bytes
        source = self._open_source()  # rarely: closed after
        try:
            # a copy in memory, cast as the flipped files' values were
            skim = np.array(
                source.rows(offset, 0, self.zones), dtype=self._dtype
            ).reshape(-1)
        finally:
            source.close()
        self._whole[offset] = skim
        used.add(offset)
        return skim
