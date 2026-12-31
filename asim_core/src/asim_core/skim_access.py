"""
The ``skim_access`` seam: how a step holds the skims it reads while it runs.

asim_core keeps skims in one memory-mapped file per region. The reference,
``memory_map``, reads straight from it: the operating system brings a page
into the process the first time a lookup touches it. With large zone
systems (MTC: 826 skims of 1,475 x 1,475, 7 GB) a step touches many pages,
and every fresh process pays for mapping them again; if the operating
system has dropped the file from its cache, the pages come from disk.

Alternatives, all giving exactly the same values:

* ``prefault``: before the step, ask the operating system to map every page
  of the skims the step declares, in one call per skim (``madvise`` with
  ``MADV_POPULATE_READ``), instead of one page fault at a time.
* ``in_memory``: before the step, read the skims it declares from the file
  into memory (as 1.x holds all of its skims), and look up from the copies.
* ``whole``: read a skim whole from the file (one plain read) when a lookup
  first asks for it, and keep the most recently used ones up to a memory
  budget (1 GB). Meant for skim files several times bigger than memory
  (SANDAG at full scale), where a memory map reads
  scattered pages from disk.
* ``flipped``: read from flipped files (``skim_flipped.py``), where each zone
  pair's skims of a time period sit side by side. When a batch asks for a
  skim of a period the step reads many skims of, all of that period's
  skims are read for those pairs at once, and the batch's later skims come
  from what was read. Periods the step reads few
  skims of, and batches too big to hold, are looked up as with
  ``memory_map``.
* ``flipped_prefetch``: ``flipped``, and before a batch's rows are read,
  their pages are asked of the operating system all at once, so the drive
  reads them together instead of one page fault after another
  (``skim_flipped.py``).
* ``packed``: the skims that are mostly zeros (transit) are read from packed
  files that leave the zeros out (``skim_packed.py``), and the others as
  with ``memory_map``: the same values in less memory (full MTC's 6 GB of
  transit skims take 1 GB). A run uses this one unless settings.yaml has
  ``packed_skims: False``.

The time this takes is part of the step's time.
"""

from __future__ import annotations

import mmap
import weakref
from collections import OrderedDict
from collections.abc import Iterable

import numpy as np

from .seams import register

MADV_POPULATE_READ = getattr(mmap, "MADV_POPULATE_READ", 22)  # Linux 5.14+


def _one_zone_only(store, name: str) -> None:
    if getattr(store, "two_zone", False):
        raise NotImplementedError(f"skim_access '{name}' is for one-zone skims; two-zone models use memory_map")


@register("skim_access", "memory_map", reference=True,
          description="read from the memory-mapped skims; pages come in on first use")
def memory_map(store, names: Iterable[str]):
    return store


def _skim_ranges(store, names):
    """(start, length) in the mapping of each skim's bytes, page-aligned."""
    data = store._data
    mm = getattr(data, "_mmap", None)
    if mm is None:
        return None, []
    # numpy maps from an allocation-aligned offset below the array's offset
    array_start = data.offset - (data.offset - data.offset % mmap.ALLOCATIONGRANULARITY)
    per_skim = data.shape[1] * data.shape[2] * data.dtype.itemsize
    page = mmap.PAGESIZE
    ranges = []
    for name in sorted(set(names)):
        if name not in store:
            continue
        start = array_start + store._index[name] * per_skim
        aligned = start - start % page
        ranges.append((aligned, per_skim + (start - aligned)))
    return mm, ranges


@register("skim_access", "prefault", agreement="exact",
          description="map the pages of the step's skims up front (madvise MADV_POPULATE_READ)")
def prefault(store, names: Iterable[str]):
    _one_zone_only(store, 'prefault')
    mm, ranges = _skim_ranges(store, names)
    if mm is None:
        return store
    if not hasattr(mm, "madvise"):  # Windows has no madvise: read one value per page instead
        data = store._data
        every = max(1, mmap.PAGESIZE // data.dtype.itemsize)
        for name in sorted(set(names)):
            if name in store:
                data[store._index[name]].reshape(-1)[::every].sum()
        return store
    for start, length in _merge(ranges):
        try:
            mm.madvise(MADV_POPULATE_READ, start, length)
        except OSError:  # older kernels: ask for read-ahead instead
            mm.madvise(mmap.MADV_WILLNEED, start, length)
    return store


def _merge(ranges):
    """Adjacent ranges as one (skims declared together often sit next to each other)."""
    out = []
    for start, length in sorted(ranges):
        if out and start <= out[-1][0] + out[-1][1]:
            s, n = out[-1]
            out[-1] = (s, max(n, start + length - s))
        else:
            out.append((start, length))
    return out


def _read_copy(store, name):
    """One skim read from the cache file into the process's own memory (not through the map,
    so the process doesn't also hold the mapped pages)."""
    from .skims import DATA

    data = store._data
    path = getattr(store, "path", None)
    if getattr(data, "_mmap", None) is None or path is None or not (path / DATA).exists():
        return np.array(store[name])
    per_skim = data.shape[1] * data.shape[2]
    offset = data.offset + store._index[name] * per_skim * data.dtype.itemsize
    out = np.fromfile(path / DATA, dtype=data.dtype, count=per_skim, offset=offset)
    return out.reshape(data.shape[1:])


class InMemorySkims:
    """The step's skims copied into memory; anything else is asked of the store."""

    def __init__(self, store, names: Iterable[str]):
        self._store = store
        wanted = [n for n in sorted(set(names)) if n in store]
        self._copies = {n: _read_copy(store, n) for n in wanted}

    def __getitem__(self, name: str) -> np.ndarray:
        if name in self._copies:
            return self._copies[name]
        return self._store[name]

    def __contains__(self, name: str) -> bool:
        return name in self._store

    def __getattr__(self, attr):
        return getattr(self._store, attr)


@register("skim_access", "in_memory", agreement="exact",
          description="copy the step's skims into memory before it runs (as 1.x holds its skims)")
def in_memory(store, names: Iterable[str]):
    _one_zone_only(store, 'in_memory')
    return InMemorySkims(store, names)


class WholeSkims:
    """Each skim read whole from the file when first asked for; the most recently used kept up to
    ``budget`` bytes, the rest let go. Anything else is asked of the store."""

    BUDGET = 1 << 30  # 1 GB: about 10 of SANDAG's full-scale skims, 120 of full MTC's

    def __init__(self, store, names: Iterable[str], budget: int | None = None):
        self._store = store
        self._budget = self.BUDGET if budget is None else budget
        self._held: OrderedDict[str, np.ndarray] = OrderedDict()
        self._bytes = 0
        self.reads = 0  # skims read from the file (for measuring)

    def __getitem__(self, name: str) -> np.ndarray:
        held = self._held.get(name)
        if held is not None:
            self._held.move_to_end(name)
            return held
        if name not in self._store:
            return self._store[name]  # the store's own error
        values = _read_copy(self._store, name)
        self.reads += 1
        if values.nbytes <= self._budget:
            self._held[name] = values
            self._bytes += values.nbytes
            while self._bytes > self._budget:
                _, old = self._held.popitem(last=False)
                self._bytes -= old.nbytes
        return values

    def __contains__(self, name: str) -> bool:
        return name in self._store

    def __getattr__(self, attr):
        return getattr(self._store, attr)


@register("skim_access", "whole", agreement="exact",
          description="each skim read whole from the file when first needed, the most recently used kept "
                      "up to 1 GB (for skim files bigger than memory)")
def whole(store, names: Iterable[str]):
    _one_zone_only(store, 'whole')
    return WholeSkims(store, names)


class FlippedSkims:
    """
    The skim cache, plus ``values_at(name, pairs)`` from its flipped files.
    For each set of zone pairs (``skims.ZonePairs``, shared by a batch's
    lookups) and time period, the first skim asked for reads every skim of
    the period for those pairs at once (so the skim cache itself isn't read
    for them); later skims are columns of that. ``values_at`` gives None
    where the caller should look up as usual: a period of which the step
    declares fewer than ``MIN_DECLARED`` skims (a few skims are looked up
    faster one by one); pairs covering more than ``DENSE_SHARE`` of all
    zone pairs (e.g. every chooser with every zone: the skim file's own
    layout suits them); a block bigger than ``BLOCK_BYTES``; or one read
    twice already (kept blocks went over ``KEEP_BYTES``). A block is let go
    as soon as its zone pairs are (the batch is done). The flipped files
    are built and opened when first needed.
    """

    BLOCK_BYTES = 1 << 30  # biggest block read for one set of pairs
    KEEP_BYTES = 2 << 30  # blocks kept, the most recently used
    MIN_DECLARED = 8
    DENSE_SHARE = 1 / 8

    def __init__(self, store, names: Iterable[str], prefetch: bool = False):
        from .skim_flipped import group_of

        self._store = store
        self._prefetch = prefetch
        self._group_of = group_of
        declared: dict[str, int] = {}
        for name in names:
            declared[group_of(name)] = declared.get(group_of(name), 0) + 1
        self._declared = declared
        self._groups = None  # opened (and built, if need be) when first needed
        self._asked: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # pairs -> {group: [asked, read]}
        self._blocks: OrderedDict = OrderedDict()  # (id(pairs), group) -> (weak ref to pairs, block)
        self._bytes = 0
        me = weakref.ref(self)

        def forget(key):  # a batch's zone pairs are gone: its blocks can't be asked for again
            held = me()
            if held is not None:
                held._drop(key)

        self._forget = forget
        self.blocks_read = 0  # (for measuring)

    def prepare(self) -> None:
        """Open the flipped files now, building any not built yet (as the first lookup would): the main
        process does this before worker processes start, so they don't each build them."""
        if self._groups is None:
            from .skim_flipped import flipped_groups

            self._groups = flipped_groups(self._store)

    def values_at(self, name: str, pairs) -> np.ndarray | None:
        group = self._group_of(name)
        if self._declared.get(group, 0) < self.MIN_DECLARED:
            return None
        zones = self._store.shape[1]
        if len(pairs) > self.DENSE_SHARE * zones * zones:
            return None
        self.prepare()
        flipped = self._groups.get(group)
        if flipped is None or name not in flipped.col:
            return None
        key = (id(pairs), group)
        held = self._blocks.get(key)
        if held is not None and held[0]() is pairs:
            self._blocks.move_to_end(key)
            return np.ascontiguousarray(held[1][:, flipped.col[name]])
        counts = self._asked.setdefault(pairs, {}).setdefault(group, [0, 0])
        counts[0] += 1
        size = len(pairs) * flipped.k * flipped.itemsize
        if counts[1] >= 2 or size > self.BLOCK_BYTES:
            return None
        block = flipped.gather(pairs, prefetch=self._prefetch)
        counts[1] += 1
        self.blocks_read += 1
        if held is not None:  # a dead pairs object's block under a reused id
            self._drop(key)
        self._blocks[key] = (weakref.ref(pairs, lambda _ref, key=key: self._forget(key)), block)
        self._bytes += block.nbytes
        while self._bytes > self.KEEP_BYTES and len(self._blocks) > 1:
            _, (_, old) = self._blocks.popitem(last=False)
            self._bytes -= old.nbytes
        return np.ascontiguousarray(block[:, flipped.col[name]])

    def _drop(self, key) -> None:
        held = self._blocks.pop(key, None)
        if held is not None:
            self._bytes -= held[1].nbytes

    def __getitem__(self, name: str) -> np.ndarray:
        return self._store[name]

    def __contains__(self, name: str) -> bool:
        return name in self._store

    def __getattr__(self, attr):
        return getattr(self._store, attr)


@register("skim_access", "flipped", agreement="exact",
          description="read a period's skims for a batch's zone pairs at once, from flipped files "
                      "(each zone pair's skims side by side), built next to the skim cache when first needed")
def flipped(store, names: Iterable[str]):
    if getattr(store, "two_zone", False):  # the TAZ skims, for each batch's TAZ pairs (MAZ tables as before)
        return store.with_taz_access(FlippedSkims(store.taz, [n for n in names if n in store.taz]))
    return FlippedSkims(store, names)


@register("skim_access", "flipped_prefetch", agreement="exact",
          description="flipped, and each batch's pages asked of the operating system all at once before they're "
                      "read (Windows PrefetchVirtualMemory, Linux madvise), so the drive reads them together")
def flipped_prefetch(store, names: Iterable[str]):
    if getattr(store, "two_zone", False):
        return store.with_taz_access(FlippedSkims(store.taz, [n for n in names if n in store.taz], prefetch=True))
    return FlippedSkims(store, names, prefetch=True)


class _Unpacked:
    """What has been unpacked for one set of zone pairs, of one time period."""

    def __init__(self, pairs, first: tuple[str, str]):
        self.pairs = pairs  # a weak reference
        self.first = first  # the period, and the first skim asked for
        self.values: dict[str, np.ndarray] = {}


class PackedSkims:
    """
    The skim cache, plus ``values_at(name, pairs)`` and ``values_for(name,
    orig, dest)`` from its packed files, which give None for a skim that
    isn't in them (looked up as usual).

    For each set of zone pairs (``skims.ZonePairs``, shared by a batch's
    lookups) and time period, the first skim asked for unpacks several at
    once, since a zone pair's values sit side by side: those asked for so far
    by the sets of pairs that started with the same skim (a model's formulas
    ask for the same skims batch after batch), or, the first time, all of
    the period's that the step declares. What is unpacked is let go as soon
    as its zone pairs are, or when it all takes more than ``KEEP_BYTES``.
    For pairs so many that this would take more than ``BLOCK_BYTES``, skims
    are unpacked one at a time and not kept. The packed files are built and
    opened when first needed.
    """

    BLOCK_BYTES = 1 << 29
    KEEP_BYTES = 1 << 29

    def __init__(self, store, names: Iterable[str]):
        self._store = store
        self._names = list(dict.fromkeys(names))
        self._groups = None  # opened (and built, if need be) when first needed
        self._declared: dict[str, list[str]] = {}
        self._held: OrderedDict[tuple[int, str], _Unpacked] = OrderedDict()  # by (id(pairs), period)
        self._asked: dict[tuple[str, str], dict[str, None]] = {}  # by sets that started with this skim, so far
        self._bytes = 0
        me = weakref.ref(self)

        def forget(key):  # a batch's zone pairs are gone: what was unpacked for them can't be asked for again
            held = me()
            if held is not None:
                held._drop(key)

        self._forget = forget
        self.blocks_read = 0  # (for measuring)

    def prepare(self) -> None:
        """Open the packed files now, building any not built yet (as the first lookup would): the main
        process does this before worker processes start, so they don't each build them."""
        if self._groups is None:
            from .skim_packed import group_of, packed_groups

            self._groups = packed_groups(self._store)
            for name in self._names:
                group = self._groups.get(group_of(name))
                if group is not None and name in group.place:
                    self._declared.setdefault(group_of(name), []).append(name)

    def _group(self, name: str):
        """(period, its packed skims) if the skim is packed, or None."""
        from .skim_packed import group_of

        self.prepare()
        group = self._groups.get(group_of(name))
        return None if group is None or name not in group.place else (group_of(name), group)

    def values_at(self, name: str, pairs) -> np.ndarray | None:
        found = self._group(name)
        if found is None:
            return None
        period, group = found
        key = (id(pairs), period)
        held = self._held.get(key)
        if held is not None and held.pairs() is not pairs:  # a dead pairs object's, under a reused id
            self._drop(key)
            held = None
        first = (period, name) if held is None else held.first
        asked = self._asked.setdefault(first, {})
        if held is not None and name in held.values:
            asked[name] = None
            return held.values[name]
        before = list(asked)
        asked[name] = None
        declared = self._declared.get(period, [])
        if held is None:
            names = before or declared
        else:
            names = [n for n in declared if n not in held.values]
        if name not in names:
            names = [name]
        if len(pairs) * len(names) * 4 > self.BLOCK_BYTES:
            one = group.gather(pairs.flat, [name])
            return None if one is None else one[0]
        block = group.gather(pairs.flat, names)
        if block is None:
            return None
        block.flags.writeable = False  # shared by every lookup of these pairs
        self.blocks_read += 1
        if held is None:
            held = _Unpacked(weakref.ref(pairs, lambda _ref, key=key: self._forget(key)), first)
            self._held[key] = held
        held.values.update(zip(names, block, strict=True))
        self._bytes += block.nbytes
        while self._bytes > self.KEEP_BYTES and len(self._held) > 1:
            self._drop(next(iter(self._held)))
        return block[names.index(name)]

    def values_for(self, name: str, orig: np.ndarray, dest: np.ndarray) -> np.ndarray | None:
        """One skim for positions that come without ``ZonePairs``."""
        found = self._group(name)
        if found is None:
            return None
        flat = np.asarray(orig, dtype=np.int64) * self._store.shape[1] + np.asarray(dest, dtype=np.int64)
        values = found[1].gather(flat, [name]) if flat.ndim == 1 else None
        return None if values is None else values[0]

    def _drop(self, key) -> None:
        held = self._held.pop(key, None)
        if held is not None:
            self._bytes -= sum(v.nbytes for v in held.values.values())

    def __getitem__(self, name: str) -> np.ndarray:
        return self._store[name]

    def __contains__(self, name: str) -> bool:
        return name in self._store

    def __getattr__(self, attr):
        return getattr(self._store, attr)


@register("skim_access", "packed", agreement="exact",
          description="read the skims that are mostly zeros (transit) from packed files without the zeros, built next "
                      "to the skim cache when first needed; the others as memory_map (less memory)")
def packed(store, names: Iterable[str]):
    if store.dtype != np.float32:  # (1.x's skims are float32; anything else is read as it is)
        return store
    if getattr(store, "two_zone", False):  # the TAZ skims, for each batch's TAZ pairs (MAZ tables as before)
        return store.with_taz_access(PackedSkims(store.taz, [n for n in names if n in store.taz]))
    return PackedSkims(store, names)
