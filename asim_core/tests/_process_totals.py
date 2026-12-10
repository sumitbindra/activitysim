"""Worker functions for test_processes.py (spawned processes import them by module name)."""

import numpy as np


def add_up(k, n, folder, fail_at=None):
    from asim_core import multiprocess
    from asim_core.processes import ProcessGroup

    group = ProcessGroup(k, n, multiprocess._BARRIER, folder)
    first = group.total("sizes", np.arange(4, dtype=np.int64) * (k + 1))
    if fail_at == k:
        raise RuntimeError(f"process {k} failed")
    second = group.total("pending", np.int64(k % 2))
    return first.tolist(), int(second), group.speaks


def gather_rows(k, n, folder):
    from asim_core import multiprocess
    from asim_core.processes import ProcessGroup

    group = ProcessGroup(k, n, multiprocess._BARRIER, folder)
    mine = (np.arange(k * 3, dtype=np.int64) + 10 * k).reshape(k, 3)  # process k: k rows (the first none)
    return group.gather("rows", mine).tolist()
