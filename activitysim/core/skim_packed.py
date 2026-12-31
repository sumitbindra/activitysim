# ActivitySim
# See full license in LICENSE.txt.
"""
Packed skims: the same skims in several times less memory, with every value exact.

SkimDict reads skims from one array of four-byte numbers, skims x origins x
destinations. Most of a region's skims are transit skims, and most of their values
are zero, as most zone pairs have no such service. PackedSkimFactory (selected with
`skim_dict_factory: PackedSkimFactory` in network_los.yaml) keeps each skim as:

- if it is mostly zeros, one bit per zone pair that says whether it has a value, and
  the values that aren't zero, one after another;
- otherwise (car times, distances) all of its values, as before.

A value takes two bytes instead of four where that loses nothing: a skim of whole
numbers, tenths, hundredths or thousandths is kept as whole numbers and a scale. The
few values of such a skim that don't fit are listed apart ("odd"). Every value comes
back bit for bit.

The packed skims are a folder of plain files in the cache directory. They are written
as the skim files are read, one skim at a time, so the full array is never in memory,
and are used again while the skim files are unchanged. They are memory-mapped: a run
only brings in the skims that it uses, and the processes of a multiprocess run share
one copy.

Two functions are compiled with numba, once per machine: nothing in them depends on a
model.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path

import numba as nb
import numpy as np

from activitysim.core import skim_dictionary
from activitysim.core.skim_dict_factory import AbstractSkimFactory, SkimData

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
FULL = 0.9  # skims with a value for more of the zone pairs than this keep all of them
SCALES = (1.0, 10.0, 100.0, 1000.0)
MOST_ODD = 1 / 500  # share of a two-byte skim's values that may be listed apart
ODD = 65535  # in place of a value that two bytes can't hold

# the files: one entry per skim ...
PER_SKIM = {
    "sparse": np.int64,  # its row in `bits` and `before`, or -1 if it keeps all of its values
    "small": np.bool_,  # whether its values take two bytes
    "start": np.int64,  # where they start in values_2 or values_4
    "scale": np.float32,  # what two-byte values are divided by
}
# ... and what is written skim by skim
BY_SKIM = {
    "bits": np.uint64,  # 64 zone pairs in each: which of them have a value
    "before": np.uint32,  # how many values the skim has before those 64 zone pairs
    "values_2": np.uint16,
    "values_4": np.float32,
}
ODDS = {
    "odd_at": np.int64,
    "odd": np.float32,
}  # skim * zone pairs + zone pair, and the value


@nb.njit(cache=True, error_model="numpy")
def _pack(values, scale, sparse, codes, odd_at, bits, before):
    """
    Values as whole numbers from 0 to 65534 that give back exactly the value when divided by
    `scale`; with `sparse`, only of those that aren't zero, with their `bits` and `before`.
    Returns how many are written, and how many have no such number (`odd_at`: where they
    are). It stops when `odd_at` is full.
    """
    raw = values.view(np.uint32)
    n = odd = 0
    for i in range(len(values)):
        if sparse and i % 64 == 0:
            bits[i // 64] = 0
            before[i // 64] = n
        if raw[i] == 0:
            if not sparse:
                codes[n] = 0
                n += 1
            continue
        # (minus zero isn't zero here: it is odd, and comes back as it was)
        q = np.rint(np.float64(values[i]) * np.float64(scale))
        if q > 0.0 and q < ODD and np.float32(np.uint16(q)) / scale == values[i]:
            codes[n] = np.uint16(q)
        else:
            if odd == len(odd_at):
                return n, odd + 1
            codes[n] = ODD
            odd_at[odd] = i
            odd += 1
        if sparse:
            bits[i // 64] |= np.uint64(1) << np.uint64(i % 64)
        n += 1
    return n, odd


@nb.njit(cache=True, error_model="numpy")
def _lookup(
    skims,
    origs,
    dests,
    zones,
    out,
    sparse,
    small,
    start,
    scale,
    bits,
    before,
    values_2,
    values_4,
    odd_at,
    odd,
):
    """
    The value of skim `skims[i]` (`skims[0]` if there is only one) for each pair of zones.
    Returns the first pair with a zone outside the skims, or -1.
    """
    one, step = np.uint64(1), 0 if len(skims) == 1 else 1
    for i in range(len(out)):
        o, d, skim = origs[i], dests[i], skims[i * step]
        if o < -zones or o >= zones or d < -zones or d >= zones:
            return i
        # a negative position counts from the end, as in an array (SkimDict replaces its value)
        pair = (o + zones if o < 0 else o) * zones + (d + zones if d < 0 else d)
        at, row = start[skim], sparse[skim]
        if row < 0:
            at += pair
        else:
            word, bit = bits[row, pair >> 6], one << np.uint64(pair & 63)
            if word & bit == 0:
                out[i] = 0.0
                continue
            x = word & (bit - one)  # how many of its bits are set:
            x = x - ((x >> one) & np.uint64(0x5555555555555555))
            x = (x & np.uint64(0x3333333333333333)) + (
                (x >> np.uint64(2)) & np.uint64(0x3333333333333333)
            )
            x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
            x = (x * np.uint64(0x0101010101010101)) >> np.uint64(56)
            at += np.int64(before[row, pair >> 6]) + np.int64(x)
        if not small[skim]:
            out[i] = values_4[at]
        elif values_2[at] == ODD:
            out[i] = odd[np.searchsorted(odd_at, skim * zones * zones + pair)]
        else:
            out[i] = np.float32(values_2[at]) / scale[skim]
    return -1


class PackedSkimData(SkimData):
    """Packed skims, indexed like the array of skims x origins x destinations that they stand for."""

    def __init__(self, folder, shape):
        super().__init__(None)
        self._shape = tuple(int(n) for n in shape)
        self._parts = []
        for name, dtype in {**PER_SKIM, **BY_SKIM, **ODDS}.items():
            path = Path(folder) / name
            if name in BY_SKIM and path.stat().st_size:
                part = np.memmap(path, dtype, mode="r")
            else:  # (an empty file can't be mapped)
                part = np.fromfile(path, dtype)
            if name in ("bits", "before"):
                part = part.reshape(-1, _words(self._shape))
            self._parts.append(part)

    @property
    def shape(self):
        return self._shape

    def __getitem__(self, indexes):
        if len(indexes) != 3:
            raise ValueError(f"number of indexes ({len(indexes)}) should be 3")
        skims, orig, dest = indexes
        if isinstance(orig, slice) or isinstance(dest, slice):  # a part of one skim
            zones = np.arange(self._shape[1])
            orig, dest = zones[orig], zones[dest]
            orig = orig.reshape(orig.shape + (1,) * dest.ndim)
        orig, dest = np.asarray(orig, np.int64), np.asarray(dest, np.int64)
        shape = np.broadcast_shapes(orig.shape, dest.shape)
        out = np.empty(int(np.prod(shape)), np.float32)

        skims = np.atleast_1d(np.asarray(skims))
        if skims.dtype.kind not in "iu" or len(skims) not in (1, len(out)):
            raise IndexError("give one skim, or one for each zone pair")
        if len(skims) and not (0 <= skims.min() and skims.max() < self._shape[0]):
            raise IndexError(f"there are {self._shape[0]} skims")
        orig, dest = (
            np.ascontiguousarray(np.broadcast_to(z, shape)).reshape(-1)
            for z in (orig, dest)
        )
        outside = _lookup(
            np.ascontiguousarray(skims, np.int64),
            orig,
            dest,
            self._shape[1],
            out,
            *self._parts,
        )
        if outside >= 0:
            raise IndexError(
                f"{orig[outside]}, {dest[outside]} is outside the skims' {self._shape[1]} zones"
            )
        return out.reshape(shape)


def _words(shape):
    return (shape[1] * shape[2] + 63) // 64


class _Packer:
    """
    Packs skims into a folder as they are read. It stands in for the array that they would be
    read into: `packer[skim, :, :][:] = values`.
    """

    def __init__(self, folder: Path, shape):
        self.folder, self.shape = folder, shape
        self.pairs = shape[1] * shape[2]
        self.per_skim = {name: np.zeros(shape[0], d) for name, d in PER_SKIM.items()}
        self.files = {name: open(folder / name, "wb") for name in BY_SKIM}
        self.odd = {}
        self.n_sparse = 0
        self.codes = np.empty(self.pairs, np.uint16)
        self.bits = np.empty(_words(shape), np.uint64)
        self.before = np.empty(_words(shape), np.uint32)

    def __getitem__(self, indexes):
        packer, skim = self, indexes[0]

        class Skim:
            def __setitem__(self, _, values):
                packer.add(skim, np.ascontiguousarray(values, np.float32).reshape(-1))

        return Skim()

    def _pack(self, values, scale, sparse, odd_at):
        into = self.codes, odd_at, self.bits, self.before
        return _pack(values, np.float32(scale), sparse, *into)

    def add(self, skim, values):
        filled = np.count_nonzero(values.view(np.uint32))
        sparse = filled <= FULL * self.pairs
        odd_at = np.empty(int(MOST_ODD * filled), np.int64)
        for scale in SCALES:
            n, odd = self._pack(values, scale, sparse, odd_at)
            if odd <= len(odd_at):
                small, values_2 = True, self.codes[:n]
                self.odd[skim] = odd_at[:odd] + skim * self.pairs, values[odd_at[:odd]]
                break
        else:
            small, scale = False, 1.0
            if sparse:  # (all of the bits, which _pack left when it stopped)
                some = values.view(np.uint32) != 0
                self._pack(some.astype(np.float32), 1.0, True, odd_at)
                values = values[some]
        name = "values_2" if small else "values_4"
        data = values_2 if small else values
        entry = {
            "sparse": self.n_sparse if sparse else -1,
            "small": small,
            "start": self.files[name].tell() // data.itemsize,
            "scale": scale,
        }
        for key, value in entry.items():
            self.per_skim[key][skim] = value
        data.tofile(self.files[name])
        if sparse:
            self.bits.tofile(self.files["bits"])
            self.before.tofile(self.files["before"])
            self.n_sparse += 1

    def close(self):
        """Write the rest; returns the size of it all in bytes."""
        for file in self.files.values():
            file.close()
        odd = [self.odd[skim] for skim in sorted(self.odd)]
        for i, (name, dtype) in enumerate(ODDS.items()):
            parts = [o[i] for o in odd]
            data = np.concatenate([np.zeros(0, dtype), *parts])
            self.per_skim[name] = data.astype(dtype)
        for name, data in self.per_skim.items():
            data.tofile(self.folder / name)
        return sum(file.stat().st_size for file in self.folder.iterdir())


class PackedSkimFactory(AbstractSkimFactory):
    """
    Skims with the values of NumpyArraySkimFactory's in several times less memory (see the
    top of this module). It makes no difference with sharrow, which has its own skims.
    """

    def prepare_for_multiprocessing(self, skim_info):
        self._packed(skim_info)  # once, so that every process finds them packed

    def get_skim_data(self, skim_tag, skim_info):
        skim_data = PackedSkimData(self._packed(skim_info), skim_info.skim_data_shape)
        logger.info(
            f"get_skim_data {skim_tag} {type(skim_data).__name__} shape {skim_data.shape}"
        )
        return skim_data

    def _packed(self, skim_info) -> Path:
        """The folder with these skims, packed now if it isn't there or the skim files have changed."""
        if skim_info.dtype_name != "float32" or not skim_dictionary.ROW_MAJOR_LAYOUT:
            raise NotImplementedError("PackedSkimFactory packs float32 skims only")
        tag, shape = skim_info.skim_tag, [int(n) for n in skim_info.skim_data_shape]
        files = [(str(path), os.stat(path)) for path in skim_info.omx_file_paths]
        made_from = [
            FORMAT_VERSION,
            shape,
            [[path, stat.st_size, stat.st_mtime_ns] for path, stat in files],
            [[str(key), int(skim)] for key, skim in skim_info.block_offsets.items()],
        ]
        digest = hashlib.sha256(json.dumps(made_from).encode()).hexdigest()[:16]
        cache_dir = Path(self.network_los.state.filesystem.get_cache_dir())
        folder = cache_dir / f"packed_{tag}_{digest}"
        if folder.exists():
            logger.info(f"packed skims {tag}: using {folder}")
            return folder

        t0 = time.perf_counter()
        building = cache_dir / f"building_{uuid.uuid4().hex[:8]}_packed_{tag}"
        building.mkdir(parents=True)
        try:
            packer = _Packer(building, shape)
            self._read_skims_from_omx(skim_info, packer)
            size = packer.close()
            try:
                os.replace(building, folder)
            except OSError:
                if not folder.exists():
                    raise  # (otherwise another process packed them meanwhile)
        finally:
            shutil.rmtree(building, ignore_errors=True)
        # those of skim files that have changed since. Windows doesn't let go of files in use:
        # moving the folder first removes all of it or, until the next time, nothing
        for old in cache_dir.glob(f"packed_{tag}_*"):
            if old != folder:
                try:
                    os.replace(old, building)
                except OSError:
                    continue
                shutil.rmtree(building, ignore_errors=True)
        logger.info(
            f"packed skims {tag}: {np.prod(shape) * 4 / 2**20:,.0f} MB in {size / 2**20:,.0f} MB, "
            f"{time.perf_counter() - t0:.1f} s, {folder}"
        )
        return folder
