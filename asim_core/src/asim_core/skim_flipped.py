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

Used by the ``skim_access`` alternative ``flipped`` (``skim_access.py``).
"""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

import numpy as np

FOLDER = "flipped"
BUILD_BLOCK_BYTES = 256 << 20  # origins copied at a time when building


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
        self.data = np.load(path, mmap_mode="r").reshape(zones * zones, self.k)
        self.itemsize = self.data.dtype.itemsize

    def gather(self, pairs) -> np.ndarray:
        """Every skim of the group for these zone pairs (rows in the pairs' order), read in file order."""
        flat = pairs.flat
        order = np.argsort(flat, kind="stable")
        out = np.empty((len(flat), self.k), self.data.dtype)
        out[order] = self.data[flat[order]]
        return out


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
