"""
Values added up across worker processes (processes.py), as location choice does
for its modeled sizes and shadow pricing: in real spawned processes, with the
group's barrier set up as multiprocess.py sets it up.
"""

import multiprocessing
import sys
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pytest

from asim_core.multiprocess import _set_barrier
from asim_core.processes import ONE_PROCESS

sys.path.insert(0, str(Path(__file__).parent))
import _process_totals  # noqa: E402


def _run(n, folder, fail_at=None, work=None):
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(n)
    with ProcessPoolExecutor(max_workers=n, mp_context=ctx, initializer=_set_barrier, initargs=(barrier,)) as pool:
        if work is None:
            futures = [pool.submit(_process_totals.add_up, k, n, str(folder), fail_at) for k in range(n)]
        else:
            futures = [pool.submit(work, k, n, str(folder)) for k in range(n)]
        done, _ = wait(futures, return_when=FIRST_EXCEPTION, timeout=120)
        if any(f.exception() is not None for f in done):
            barrier.abort()
        return futures


def test_one_process_keeps_its_own_values():
    assert ONE_PROCESS.total("x", [1, 2]).tolist() == [1, 2] and ONE_PROCESS.speaks
    assert ONE_PROCESS.gather("x", [[1, 2]]).tolist() == [[1, 2]]


def test_every_process_gets_every_process_rows_in_process_order(tmp_path):
    # park-and-ride capacity: each process's tours at the lots, a different number in each
    futures = _run(3, tmp_path, work=_process_totals.gather_rows)
    results = [f.result(timeout=60) for f in futures]
    assert results == [[[10, 11, 12], [20, 21, 22], [23, 24, 25]]] * 3  # none from the first, 1 row, then 2
    assert not list(tmp_path.glob("*.npy"))


def test_every_process_gets_the_same_totals(tmp_path):
    futures = _run(3, tmp_path)
    results = [f.result(timeout=60) for f in futures]
    assert [r[0] for r in results] == [[0, 6, 12, 18]] * 3  # (1 + 2 + 3) * [0, 1, 2, 3]
    assert [r[1] for r in results] == [1, 1, 1]
    assert [r[2] for r in results] == [True, False, False]  # only the first speaks for the run
    assert not list(tmp_path.glob("*.npy"))  # each deleted its files once all had read them


def test_a_failed_process_stops_the_others(tmp_path):
    futures = _run(3, tmp_path, fail_at=1)
    errors = [type(f.exception(timeout=60)).__name__ for f in futures]
    assert errors[1] == "RuntimeError"
    assert errors[0] == errors[2] == "BrokenBarrierError"  # instead of waiting for process 1 forever
