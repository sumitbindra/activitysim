#!/usr/bin/env python
"""
The harness's ``run_asim1.py`` with this probe's patches for 1.x's memory-mapped skims as well
(``flipped_skims.py``: ``mapped_once``, ``flipped``, ``flipped_prefetch``), given with ``--patch`` as the
harness's own. Needs ``skim_dict_factory: MemMapSkimFactory`` in the run's ``network_los.yaml``.

    python probes/skim_layout/asim1/run_flipped.py --example-dir ... --configs OVERLAY configs \\
        --set cache_dir=CACHE --patch no_numexpr flipped_prefetch --out OUT
"""

import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[3] / "asim_core" / "harness"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":  # threads for the numeric libraries, before NumPy loads, as run_asim1.py
    import _threads

    _threads.limit_from_argv()

import asim1_patches  # noqa: E402
import flipped_skims  # noqa: E402

asim1_patches.PATCHES.update(flipped_skims.PATCHES)

import run_asim1  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_asim1.main())
