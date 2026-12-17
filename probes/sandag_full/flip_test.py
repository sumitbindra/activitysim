#!/usr/bin/env python
"""
Does a flipped skim file make SANDAG's mode choice fast on this computer?

The skim file probe.py built holds one skim after another: each skim has
every origin and every destination. A trip in trip mode choice needs one
value from each of the 209 skims trip mode choice reads for its time
period (trip_mode_choice_skims.txt), so its values sit in 209 places, each
98 MB apart. A flipped file holds, for each origin and destination, those
209 skims side by side: a trip's values in one place, under 1 KB.

This builds the flipped file for one time period (midday by default, the
period with most trips: about 20 GB) from the skim file, then times the
skim reads of trip mode choice's trips in that period four ways, each from
disk and then again from memory:

  memory_map    the skim file, a skim at a time, values in the trips' order
                (asim_core's default)
  whole         the skim file, each skim read whole, one at a time
  flipped       the flipped file, all of a trip's values at once, in the trips' order
  flipped_file_order  the same, in the order the values sit in the file

and checks that every way gives the same values. It changes nothing in
asim_core.

    python probes/sandag_full/flip_test.py --data C:/sandag_full/data-full

Writes <work>/flip_report.md (paste it back) and <work>/flip_results.json.
The flipped file stays in <work>/flipped (delete it when done).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe  # noqa: E402  (its population, zone weights, memory watch; also puts asim_core on the path)
from asim_core.lookups import skim_lookup  # noqa: E402
from asim_core.skim_access import _read_copy  # noqa: E402
from asim_core.skims import DATA, SkimStore, ZonePairs  # noqa: E402

GB = 1e9
WAYS = {
    "memory_map": "skim file, a skim at a time, trips' order (asim_core's default)",
    "whole": "skim file, each skim read whole",
    "flipped": "flipped file, a trip's values at once, trips' order",
    "flipped_file_order": "flipped file, in file order",
}


def say(*a):
    print(*a, flush=True)


def trip_skims(store: SkimStore, period: str, limit: int | None) -> list[str]:
    """The skims trip mode choice reads, for one period: NAME__PERIOD, or NAME for skims without periods."""
    lines = (HERE / "trip_mode_choice_skims.txt").read_text(encoding="utf-8").splitlines()
    out = []
    for base in (ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")):
        name = f"{base}__{period}"
        if name in store:
            out.append(name)
        elif base in store:
            out.append(base)
    return out[:limit] if limit else out


def build_flipped(store: SkimStore, names: list[str], path: Path, block: int = 64) -> float:
    """The flipped file: for each origin and destination, the named skims side by side. Minutes taken."""
    z = store.shape[1]
    k = len(names)
    tmp = path.with_name(path.name + ".building")
    t0 = time.perf_counter()
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=store.dtype, shape=(z, z, k))
    buf = np.empty((block, z, k), dtype=store.dtype)
    for o0 in range(0, z, block):
        o1 = min(z, o0 + block)
        for j, name in enumerate(names):
            buf[: o1 - o0, :, j] = store[name][o0:o1]  # these origins' rows: one stretch of the file per skim
        out[o0:o1] = buf[: o1 - o0]
        if (o0 // block) % max(1, (z // block) // 10) == 0:
            say(f"    origins {o0:,} of {z:,}, {(time.perf_counter() - t0) / 60:.1f} min")
    out.flush()
    del out
    os.replace(tmp, path)
    return (time.perf_counter() - t0) / 60


class SkimFile:
    """Where each skim sits in the skim file, for reading other skims without a memory map."""

    def __init__(self, skims: Path):
        store = SkimStore(skims)
        self.path = skims / DATA
        self.names = list(store.names)
        self.offset = store._data.offset
        self.per = store.shape[1] * store.shape[2] * store.dtype.itemsize
        del store


def make_cold(paths: list[Path], skim_file: SkimFile, keep: set[str], evict_gb: float, evict: bool):
    """Make the next reads come from disk (every map of the files closed first). Linux: drop the files
    from the system's cache. Elsewhere (or with evict): read evict_gb of the skim file's other skims
    first, which pushes these out of the cache."""
    gc.collect()
    if not evict and all(probe.forget_cached(p) for p in paths):
        return "dropped from the system cache (Linux)"
    others = [i for i, n in enumerate(skim_file.names) if n not in keep]
    want = min(len(others), int(evict_gb * GB // skim_file.per))
    buf = bytearray(skim_file.per)
    with open(skim_file.path, "rb", buffering=0) as f:
        for i in others[:want]:
            f.seek(skim_file.offset + i * skim_file.per)
            f.readinto(buf)
    return f"{want * skim_file.per / GB:.0f} GB of other skims read first"


def run_way(way: str, skims: Path, fpath: Path, names: list[str], zp: ZonePairs, order) -> float:
    """One way's reads, with its own maps of the files, closed after."""
    store = SkimStore(skims)
    z = store.shape[1]
    flipped = np.load(fpath, mmap_mode="r").reshape(z * z, len(names))
    t0 = time.perf_counter()
    if way == "memory_map":
        for name in names:
            skim_lookup(store[name], None, None, zp)
    elif way == "whole":
        for name in names:
            skim_lookup(_read_copy(store, name), None, None, zp)
    elif way == "flipped":
        flipped[zp.flat]
    else:
        out = np.empty((len(zp), flipped.shape[1]), flipped.dtype)
        out[order] = flipped[zp.flat[order]]
    secs = time.perf_counter() - t0
    del store, flipped
    return secs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--work", type=Path, default=HERE / "work", help="the folder with probe.py's skim file")
    p.add_argument("--data", type=Path, default=None, help="the unpacked data, for the land use (default <work>/data-full)")
    p.add_argument("--period", default="MD", choices=probe.PERIODS)
    p.add_argument("--households", type=int, default=probe.HOUSEHOLDS)
    p.add_argument("--skims", type=int, default=None, help="only the first N of trip mode choice's skims (for a quick try)")
    p.add_argument("--evict-gb", type=float, default=None,
                   help="other skims read before each 'from disk' timing (default 1.5 times memory; not on Linux)")
    p.add_argument("--evict", action="store_true", help="read other skims even on Linux (to try that path)")
    args = p.parse_args(argv)
    args.work = args.work.resolve()
    args.data = (args.data or args.work / "data-full").resolve()

    store = SkimStore(args.work / "skims")
    z = store.shape[1]
    names = trip_skims(store, args.period, args.skims)
    k = len(names)
    mem_gb = probe.psutil.virtual_memory().total / GB if probe.psutil else 32.0
    evict_gb = args.evict_gb if args.evict_gb is not None else 1.5 * mem_gb
    say(f"{store}; trip mode choice reads {k} skims in period {args.period}")

    folder = args.work / "flipped"
    folder.mkdir(exist_ok=True)
    fpath = folder / f"trip_mode_choice_{args.period}_{k}.npy"
    build_min = None
    if not fpath.exists():
        size = z * z * k * store.dtype.itemsize / GB
        probe.need_space(folder, size + 1, "the flipped file")
        say(f"  building the flipped file ({size:.1f} GB): {fpath}")
        build_min = build_flipped(store, names, fpath)
        say(f"  built in {build_min:.1f} min")
    pop = probe.population(args)
    o_w, d_w, weights = probe.zone_weights(store, args.data)
    n = round(pop["trips"] * probe.TRIP_PERIODS[args.period])
    rng = np.random.default_rng(1)
    zp = ZonePairs(rng.choice(z, n, p=o_w), rng.choice(z, n, p=d_w), z)
    t0 = time.perf_counter()
    order = np.argsort(zp.flat, kind="stable")
    sort_s = time.perf_counter() - t0
    say(f"  {n:,} trips in period {args.period} ({pop['households']:,} households), zones drawn by {weights}")
    skim_file = SkimFile(args.work / "skims")
    del store

    results = {"period": args.period, "skims": k, "zones": z, "trips": n, "households": pop["households"],
               "flipped_gb": round(fpath.stat().st_size / GB, 1), "build_minutes": build_min and round(build_min, 1),
               "sort_s": round(sort_s, 2), "ways": {}}
    keep = set(names)
    for way in WAYS:
        cold_by = make_cold([skim_file.path, fpath], skim_file, keep, evict_gb, args.evict)
        with probe.Watch() as w:
            cold = run_way(way, args.work / "skims", fpath, names, zp, order)
        warm = run_way(way, args.work / "skims", fpath, names, zp, order)
        results["ways"][way] = {"from_disk_s": round(cold, 2), "from_memory_s": round(warm, 2), **w.as_dict()}
        results["cold_by"] = cold_by
        say(f"  {WAYS[way]}: from disk {cold:.2f} s, from memory {warm:.2f} s")

    # every way gives the same values: each skim's column from the flipped file against the skim file
    store = SkimStore(args.work / "skims")
    vals = np.load(fpath, mmap_mode="r").reshape(z * z, k)[zp.flat]
    same = all(np.array_equal(vals[:, j], skim_lookup(store[name], None, None, zp)) for j, name in enumerate(names))
    results["same_values"] = same
    (args.work / "flip_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    share = probe.TRIP_PERIODS[args.period]
    lines = ["# SANDAG skims, flipped: trip mode choice's reads", "",
             f"{n:,} trips in period {args.period} ({share:.0%} of the trips of {pop['households']:,} households), "
             f"each reading {k} skims of {z:,} zones. The skim file has {store.shape[0]:,} skims (one after "
             f"another); the flipped file ({results['flipped_gb']} GB) holds the {k} side by side for each zone "
             f"pair" + (f", built from the skim file in {build_min:.1f} min" if build_min else "") + ". "
             f"'From disk': {cold_by}; 'from memory': the same reads again right after.", "",
             "| Way | From disk | From memory | Memory available (lowest) | Process (highest; own) |",
             "|---|---|---|---|---|"]
    for way, r in results["ways"].items():
        lines.append(f"| {WAYS[way]} | {r['from_disk_s']} s | {r['from_memory_s']} s | "
                     f"{r.get('min_available_gb', '?')} GB | {r.get('max_working_set_gb', '?')} GB; "
                     f"{r.get('max_own_gb', '?')} GB |")
    lines += ["", f"Same values every way: {'yes' if same else 'NO'}. Sorting the trips' zone pairs for file "
                  f"order: {sort_s:.2f} s (not in the times above).", "",
              f"Only period {args.period}'s trips are timed. The ways reading the skim file read the same {k} "
              "skims whatever the number of trips, so the step's five periods take about five times as long; "
              f"the flipped files (one a period) between {1 / share:.1f} and five times as long, depending on how "
              "much of each file the trips touch."]
    (args.work / "flip_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    say("\n".join(lines))
    say(f"\nReport: {args.work / 'flip_report.md'}. The flipped file stays in {folder}; delete it when done.")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
