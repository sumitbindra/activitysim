"""
One skim looked up for N zone pairs the way 1.x's MemMapSkimFactory does it (JitMemMapSkimData.__getitem__: open
the cache file as np.memmap, index it, close it), with the cache file in each order and already in memory. Prints
the page faults and the time per lookup. Linux (counts faults with getrusage).

    python probes/skim_layout/asim1/fault_check.py OUT_DIR --zones 1475     (OUT_DIR as for run.sh)
"""

import argparse
import os
import resource
import time

import numpy as np

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
p.add_argument("out")
p.add_argument("--zones", type=int, required=True)
args = p.parse_args()
z = args.zones
path = {layout: os.path.join(args.out, f"cache_{layout}", "cached_taz.mmap") for layout in ("skim_major", "pair_major")}
n_skims = os.path.getsize(path["skim_major"]) // (4 * z * z)
shape = {"skim_major": (n_skims, z, z), "pair_major": (z, z, n_skims)}


def faults() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_minflt + r.ru_majflt


rng = np.random.default_rng(0)
skims = rng.choice(n_skims, 20, replace=False)
for n in (1_000, 100_000):
    o, d = rng.integers(0, z, n), rng.integers(0, z, n)
    for layout in ("skim_major", "pair_major"):
        for _ in range(2):  # the first pass brings the pages into memory; the second is the one reported
            f0, t0 = faults(), time.perf_counter()
            for k in skims:
                data = np.memmap(path[layout], shape=shape[layout], dtype=np.float32, mode="r")
                values = data[k, o, d] if layout == "skim_major" else data[o, d, k]
                data._mmap.close()
            t1, f1 = time.perf_counter(), faults()
        print(f"{n:>7} pairs, {layout}: {(f1 - f0) / len(skims):6.0f} page faults, {(t1 - t0) / len(skims) * 1000:6.1f} ms per skim lookup")
