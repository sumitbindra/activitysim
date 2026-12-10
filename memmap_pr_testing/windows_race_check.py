#!/usr/bin/env python
"""
Worker processes that read the same skim whole at the same moment, with
``memmap_whole_skims: shared``: does each of them get the skim's file?

In a multiprocess run, the workers move through a model step at about the
same pace, so several of them can need the same skim read whole at once.
Each that doesn't find the skim's file writes it, under a temporary name,
then gives it its name, then maps it. This script makes that happen on
purpose: ``--processes`` processes, released together, for each of
``--rounds`` skims, using the installed ActivitySim's own code
(``activitysim.core.flipped_skims``).

On Windows, the code before the fix replaced a file another process had
just put in place, and a process opening the file at that moment was
refused: ``PermissionError: [Errno 13] Permission denied``, which stopped
the model run. With the fix, a file in place is never replaced, and an
open refused for a moment is tried again.

Run it with the model's Python, from any folder; it writes to ``--folder``
(by default ``race_check`` in the current folder), on the drive the model's
cache is on if you can, and deletes it at the end:

    python windows_race_check.py

It prints the code it found (before or after the fix), each process's
count of refused opens and other errors, and the opens that succeeded only
after being tried again. Exit code 0 when no process had an error.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def worker(n, args, barrier, results):
    import gc

    import numpy as np

    from activitysim.core import flipped_skims as fs

    retried, wrote = [], [0]

    class Retries(logging.Handler):
        def emit(self, record):
            if "done at try" in record.getMessage():
                retried.append(record.getMessage())
            elif record.getMessage().startswith("wrote "):
                wrote[0] += 1

    fs.logger.addHandler(Retries())
    fs.logger.setLevel(logging.INFO)
    fs.logger.propagate = False  # "wrote ..." lines aren't printed

    zones, dtype = args.zones, np.dtype("float32")
    skim = np.arange(zones * zones, dtype=dtype).reshape(zones, zones)
    source = SimpleNamespace(rows=lambda offset, o0, o1: skim[o0:o1])
    folder = Path(args.folder)
    refused, other, mapped = 0, [], []
    for r in range(args.rounds):
        path = folder / f"SKIM_{r}__AM-000000000000-000000000000.npy"
        barrier.wait()  # all processes at once, as the workers were
        try:
            # as FlippedSkims._map_whole does
            if not path.exists():
                fs._write_whole(source, 0, zones, dtype, path)
            f = fs.WholeSkimFile(path, zones)
            if f.data[zones + 1] != skim[1, 1]:
                other.append(f"round {r}: wrong values")
            mapped.append(f)  # kept mapped, as the workers keep them
        except PermissionError:
            refused += 1
        except Exception as e:  # noqa: BLE001
            other.append(f"round {r}: {type(e).__name__}: {e}")
    del mapped
    gc.collect()
    results.put((n, refused, other, retried, wrote[0]))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--processes", type=int, default=16)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument(
        "--zones", type=int, default=1840, help="a skim's zones: 1840 is 13.5 MB"
    )
    p.add_argument("--folder", default="race_check")
    p.add_argument("--keep", action="store_true", help="don't delete --folder")
    args = p.parse_args()

    import activitysim
    from activitysim.core import flipped_skims as fs

    fixed = hasattr(fs, "_retried")
    print(f"python {sys.version.split()[0]} on {sys.platform}")
    print(f"activitysim from {Path(activitysim.__file__).parent}")
    print(
        "code: "
        + (
            "with the fix (a file in place is never replaced; refused opens tried again)"
            if fixed
            else "before the fix"
        )
    )
    folder = Path(args.folder).resolve()
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    args.folder = str(folder)
    print(
        f"{args.processes} processes, {args.rounds} skims of {args.zones} zones, in {folder}"
    )

    t0 = time.time()
    ctx = mp.get_context("spawn")  # as ActivitySim's workers start, on Windows
    barrier, results = ctx.Barrier(args.processes), ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(n, args, barrier, results))
        for n in range(args.processes)
    ]
    for proc in procs:
        proc.start()
    got = [results.get() for _ in procs]
    for proc in procs:
        proc.join()
    elapsed = time.time() - t0

    refused = sum(g[1] for g in got)
    others = [e for g in got for e in g[2]]
    retried = [m for g in got for m in g[3]]
    writes = sum(g[4] for g in got)
    for n, r, o, t, w in sorted(got):
        print(
            f"  process {n:2d}: {r} refused, {len(o)} other errors, {len(t)} opens tried again"
        )
    for e in others[:10]:
        print(f"  error: {e}")
    print(
        f"{elapsed:.0f} s; each skim's file was written by {writes / args.rounds:.1f} "
        "processes on average (above 1: processes raced to write it, as the workers did)"
    )
    print(
        f"RESULT: {refused} opens refused (PermissionError), {len(others)} other errors, "
        f"{len(retried)} opens or renames that succeeded when tried again"
    )
    if not args.keep:
        shutil.rmtree(folder, ignore_errors=True)
    return 1 if refused or others else 0


if __name__ == "__main__":
    sys.exit(main())
