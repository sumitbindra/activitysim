"""
Where trip destination's time and disk reads go: destination sampling, the
logsums (each call of the mode choice model), and choosing among the sample.
Runs asim_core/harness/profile_step.py for trip_destination with its own
arguments, with timers around those parts, then prints each part's seconds
and the MB the process read from disk during it (Linux: /proc/self/io).
Separate from asim_core: it only wraps functions while it runs.

    python probes/logsum_order/breakdown.py --engine asim_core --step trip_destination ... (profile_step's arguments)
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "asim_core" / "src"))
sys.path.insert(0, str(REPO / "asim_core" / "harness"))

TOTALS = defaultdict(lambda: [0.0, 0, 0])  # part -> [seconds, bytes read, calls]
_depth = [0]


def _read_bytes() -> int:
    with open("/proc/self/io") as f:
        for line in f:
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    return 0


def timed(part, fn):
    def wrapper(*args, **kwargs):
        if _depth[0]:  # counted in the outer part
            return fn(*args, **kwargs)
        _depth[0] += 1
        t, r = time.perf_counter(), _read_bytes()
        try:
            return fn(*args, **kwargs)
        finally:
            tot = TOTALS[part]
            tot[0] += time.perf_counter() - t
            tot[1] += _read_bytes() - r
            tot[2] += 1
            _depth[0] -= 1
    return wrapper


def main() -> int:
    import importlib

    td = importlib.import_module("asim_core.components.trip_destination")  # the modules, not their functions
    tour_mode_choice = importlib.import_module("asim_core.components.tour_mode_choice")

    td.sample_zones = timed("sampling", td.sample_zones)
    td._maz_sample = timed("sampling (MAZ)", td._maz_sample)
    td.choose_among_sample = timed("choosing", td.choose_among_sample)
    td._logsums_in_order = timed("logsums", td._logsums_in_order)  # (logsum_order: skim_file) with the sorting
    model = tour_mode_choice.TourModeChoiceModel
    model.evaluate = timed("logsums", model.evaluate)
    import profile_step

    t, r = time.perf_counter(), _read_bytes()
    code = profile_step.main(sys.argv[1:])
    wall, read = time.perf_counter() - t, _read_bytes() - r
    print(f"{'part':<16} {'seconds':>8} {'read MB':>9} {'calls':>6}")
    for part, (s, b, n) in sorted(TOTALS.items(), key=lambda kv: -kv[1][0]):
        print(f"{part:<16} {s:8.1f} {b / 2**20:9.0f} {n:6d}")
    print(f"{'whole run':<16} {wall:8.1f} {read / 2**20:9.0f}   (loading the saved state included)")
    return code


if __name__ == "__main__":
    sys.exit(main())
