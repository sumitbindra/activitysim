"""
Flipped skims on full MTC (Linux): trip mode choice's skim reads for the real trips of a full MTC run,
four ways, from disk (the files dropped from the system cache) and from memory; same values checked.

The skim file holds one skim after another; a flipped file holds, for each zone pair, all of a period's
trip mode choice skims side by side. Ways: the skim file, a skim at a time, values in the trips' order
(asim_core's default); the skim file, each skim read whole; the flipped files; the flipped files in file
order. Separate from asim_core: it uses its skim file and lookups and changes nothing.

    python probes/skim_layout/flip_mtc.py OUT_DIR [SKIM_FOLDER] [CONFIGS] [FINAL_TRIPS_CSV]

Defaults: the full MTC skim cache, configs and 1.x 50,000-household run under asim_core/work.
Writes OUT_DIR/results.json and the flipped files (6.4 GB; delete them when done).
"""

import gc
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "asim_core" / "src"))
from asim_core.lookups import skim_lookup  # noqa: E402
from asim_core.skim_access import _read_copy  # noqa: E402
from asim_core.skims import DATA, SkimStore, ZonePairs, time_periods_from_settings  # noqa: E402

W = Path(__file__).resolve().parents[2] / "asim_core" / "work"
OUT = Path(sys.argv[1])
SKIMS = Path(sys.argv[2]) if len(sys.argv) > 2 else W / "prototype_mtc_full/cache/asim_core_taz_a0c56b73ff222221"
CFG = Path(sys.argv[3]) if len(sys.argv) > 3 else W / "mtc_full/prototype_mtc_full/configs"
TRIPS = Path(sys.argv[4]) if len(sys.argv) > 4 else W / "mtc_full/asim1_50k_full/final_trips.csv"
OUT.mkdir(parents=True, exist_ok=True)
GB = 1e9


def say(*a):
    print(*a, flush=True)


def lookups():
    """(accessor, skim) pairs trip mode choice's formulas name, in order."""
    pat = re.compile(r"\b(odt_skims|dot_skims|od_skims|do_skims)\s*\[\s*['\"]([A-Za-z0-9_]+)['\"]")
    seen = []
    for f in ("trip_mode_choice.csv", "trip_mode_choice_annotate_trips_preprocessor.csv"):
        for m in pat.findall((CFG / f).read_text()):
            if m not in seen:
                seen.append(m)
    return seen


def forget(paths):
    gc.collect()
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


store = SkimStore(SKIMS)
z = store.shape[1]
trips = pd.read_csv(TRIPS, usecols=["origin", "destination", "depart"])
o, d = store.positions(trips.origin.to_numpy()), store.positions(trips.destination.to_numpy())
labels = time_periods_from_settings([CFG]).labels_for(trips.depart.to_numpy())
acc = lookups()
say(f"{store}; {len(trips):,} trips; trip mode choice names {len({s for _, s in acc})} skims "
    f"({sum(a == 'odt_skims' for a, _ in acc)} by period o-d, {sum(a == 'dot_skims' for a, _ in acc)} by period d-o, "
    f"{sum(a in ('od_skims', 'do_skims') for a, _ in acc)} without period)")

periods = {}
for p in sorted(set(labels)):
    rows = labels == p
    zp = ZonePairs(o[rows], d[rows], z)
    reads = []  # (matrix, direction)
    for a, s in acc:
        name = f"{s}__{p}" if a in ("odt_skims", "dot_skims") else s
        if name in store:
            reads.append((name, "back" if a in ("dot_skims", "do_skims") else "out"))
    cols = sorted({n for n, _ in reads})
    periods[p] = {"zp": zp, "reads": reads, "cols": cols, "back": any(dr == "back" for _, dr in reads)}
    say(f"  {p}: {rows.sum():,} trips, {len(reads)} skim reads, {len(cols)} distinct matrices")

# build the flipped files: for each period, its matrices side by side for each zone pair
t0 = time.perf_counter()
for p, info in periods.items():
    path = OUT / f"flipped_{p}.npy"
    info["path"] = path
    if path.exists():
        continue
    k = len(info["cols"])
    out = np.lib.format.open_memmap(path, mode="w+", dtype=store.dtype, shape=(z, z, k))
    for o0 in range(0, z, 128):
        o1 = min(z, o0 + 128)
        blk = np.empty((o1 - o0, z, k), store.dtype)
        for j, name in enumerate(info["cols"]):
            blk[:, :, j] = store[name][o0:o1]
        out[o0:o1] = blk
    out.flush()
    del out
build_s = time.perf_counter() - t0
flip_gb = sum(info["path"].stat().st_size for info in periods.values()) / GB
say(f"flipped files: {flip_gb:.1f} GB, built in {build_s:.0f} s")
del store


def run(way):
    """All periods' reads one way; returns seconds. Opens its own maps (dropped by the caller)."""
    st = SkimStore(SKIMS)
    flips = {p: np.load(i["path"], mmap_mode="r") for p, i in periods.items()}
    t0 = time.perf_counter()
    for p, info in periods.items():
        zp = info["zp"]
        if way == "memory_map":
            for name, dr in info["reads"]:
                skim_lookup(st[name], None, None, zp if dr == "out" else zp.reversed())
        elif way == "whole":
            for name in info["cols"]:
                m = _read_copy(st, name)
                for n2, dr in info["reads"]:
                    if n2 == name:
                        skim_lookup(m, None, None, zp if dr == "out" else zp.reversed())
        else:
            f = flips[p].reshape(z * z, -1)
            for pairs in ([zp, zp.reversed()] if info["back"] else [zp]):
                if way == "flipped":
                    f[pairs.flat]
                else:
                    order = info.setdefault(("order", id(pairs)), np.argsort(pairs.flat, kind="stable"))
                    v = np.empty((len(pairs), f.shape[1]), f.dtype)
                    v[order] = f[pairs.flat[order]]
    return time.perf_counter() - t0, st, flips


for info in periods.values():  # file order's sorting: once per set of zone pairs, not timed per way
    for pairs in ([info["zp"], info["zp"].reversed()] if info["back"] else [info["zp"]]):
        info[("order", id(pairs))] = np.argsort(pairs.flat, kind="stable")

files = [SKIMS / DATA] + [i["path"] for i in periods.values()]
results = {}
for rep in (1, 2):
    for way in ("memory_map", "whole", "flipped", "flipped_file_order"):
        forget(files)
        cold, st, flips = run(way)
        warm, st2, flips2 = run(way)
        del st, flips, st2, flips2
        results.setdefault(way, []).append((cold, warm))
        say(f"  run {rep} {way}: from disk {cold:.2f} s, from memory {warm:.2f} s")

# the same values: every read, flipped against the skim file
st = SkimStore(SKIMS)
same = True
for info in periods.values():
    f = np.load(info["path"], mmap_mode="r").reshape(z * z, -1)
    col = {n: j for j, n in enumerate(info["cols"])}
    for pairs, dr in ((info["zp"], "out"), (info["zp"].reversed(), "back")):
        vals = f[pairs.flat]
        for name, d2 in info["reads"]:
            if d2 == dr and not np.array_equal(vals[:, col[name]], skim_lookup(st[name], None, None, pairs)):
                same = False
say(f"same values every way: {same}")
json.dump({"trips": len(trips), "flipped_gb": round(flip_gb, 2), "build_s": round(build_s, 1),
           "results": results, "same": same}, open(OUT / "results.json", "w"), indent=1)
