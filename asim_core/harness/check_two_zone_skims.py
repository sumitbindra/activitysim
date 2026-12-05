#!/usr/bin/env python
"""
asim_core's two-zone skims against 1.x's (MazSkimDict), for every skim and
MAZ-to-MAZ measure, at random MAZ pairs (all pairs listed in the MAZ-to-MAZ
tables among them).

    python asim_core/harness/check_two_zone_skims.py --example-dir /path/to/sandag-abm3-example \\
        --configs configs/common configs/resident --data data
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "asim_core" / "src"))

from asim_core.skims import ZonePairs, prepare_skims_from_settings  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--example-dir", type=Path, required=True)
    p.add_argument("--configs", nargs="+", default=["configs/common", "configs/resident"])
    p.add_argument("--data", default="data")
    p.add_argument("--pairs", type=int, default=200_000, help="random MAZ pairs")
    args = p.parse_args(argv)
    configs = [args.example_dir / c for c in args.configs]
    data = args.example_dir / args.data

    from activitysim import abm  # noqa: F401  (registers network_los and the other tables)
    from activitysim.core import workflow

    with tempfile.TemporaryDirectory() as out:
        t0 = time.perf_counter()
        ours = prepare_skims_from_settings(configs, [data], out, read_skim_cache=False)
        print(f"asim_core: {ours} ({time.perf_counter() - t0:.0f} s)")
        state = workflow.State.make_default(configs_dir=tuple(str(c) for c in configs), data_dir=str(data),
                                            output_dir=out)
        t0 = time.perf_counter()
        los = state.get_injectable("network_los")
        theirs = los.get_default_skim_dict()
        print(f"1.x: {type(theirs).__name__}, {len(theirs.skim_info.omx_keys)} skims, "
              f"MAZ-to-MAZ measures {sorted(theirs.sparse_keys)} ({time.perf_counter() - t0:.0f} s)")

        rng = np.random.default_rng(1)
        mazs = ours.zone_ids
        o = rng.choice(mazs, args.pairs)
        d = rng.choice(mazs, args.pairs)
        listed = los.maz_to_maz_df.index.to_numpy()
        o = np.concatenate([o, listed // los.maz_ceiling])
        d = np.concatenate([d, listed % los.maz_ceiling])
        pairs = ZonePairs(ours.positions(o), ours.positions(d), ours.shape[1])
        bad = []
        checked = 0
        for name in ours.names:
            base, _, period = name.partition("__")
            key = (base, period) if period else name
            want = np.asarray(theirs.lookup(o, d, key))
            got = ours.values_at(name, pairs)
            checked += 1
            if not (got.dtype == want.dtype and np.array_equal(got, want, equal_nan=True)):
                bad.append(f"{name}: {int((got != want).sum()):,} values differ (dtypes {got.dtype}, {want.dtype})")
        print(f"{checked} skims and measures at {len(o):,} MAZ pairs ({len(listed):,} of them listed in the "
              f"MAZ-to-MAZ tables): {'all the same as 1.x' if not bad else f'{len(bad)} differ'}")
        for line in bad[:20]:
            print("  ", line)
        return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
