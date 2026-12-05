"""
Write 1.x's pair-major skim cache file (zones, zones, skims) from its skim-major one (skims, zones, zones):
pair_major[o, d, k] = skim_major[k, o, d], the same float32 values at the same skim offsets.

    python probes/skim_layout/asim1/transpose_cache.py SKIM_MAJOR_FILE PAIR_MAJOR_FILE --zones 1475

1.x builds the pair-major file itself (with ROW_MAJOR_LAYOUT off) by writing each skim into every page of the file
in turn; on full MTC that ran over 30 minutes here without finishing. This reads the skim-major file in blocks of
origins instead (under a minute).
"""

import argparse
import os
import time

import numpy as np

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--zones", type=int, required=True)
args = p.parse_args()
z = args.zones
n_skims, rest = divmod(os.path.getsize(args.src), 4 * z * z)
assert rest == 0, f"{args.src} is not a whole number of {z} x {z} float32 skims"
t0 = time.time()
a = np.memmap(args.src, dtype=np.float32, mode="r", shape=(n_skims, z, z))
b = np.memmap(args.dst, dtype=np.float32, mode="w+", shape=(z, z, n_skims))
for o in range(0, z, 50):
    b[o : o + 50] = np.ascontiguousarray(a[:, o : o + 50, :]).transpose(1, 2, 0)
b.flush()
for o in (0, z // 2, z - 1):  # spot checks
    assert np.array_equal(b[o], a[:, o, :].T)
print(f"wrote {args.dst} ({n_skims} skims) in {time.time() - t0:.0f} s")
