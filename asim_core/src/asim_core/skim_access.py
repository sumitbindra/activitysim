"""
The ``skim_access`` seam: how a step holds the skims it reads while it runs.

asim_core keeps skims in one memory-mapped file per region, built once from
the region's OMX files and shared by every process. The reference,
``memory_map``, reads straight from it: the operating system brings a page
into the process the first time a lookup touches it, and keeps one copy of
each page for all processes.

``packed`` reads the skims that are mostly zeros (transit) from packed files
that leave the zeros out (``skim_packed.py``), and the others as
``memory_map`` does. It gives the same values in less memory: full MTC's
6 GB of transit skims take 1 GB.

The time this takes is part of the step's time.
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Iterable

import numpy as np

from .seams import register


@register("skim_access", "memory_map", reference=True,
          description="read from the memory-mapped skims; pages come in on first use")
def memory_map(store, names: Iterable[str]):
    return store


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
