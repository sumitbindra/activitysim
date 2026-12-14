"""
The processes running a group's steps side by side (1.x's multiprocess
steps), for the steps whose results depend on every process's rows.

Location choice is one: 1.x adds up, across processes, the persons choosing
each zone (``ShadowPriceCalculator.synchronize_modeled_size``), for its
modeled size table and, with shadow pricing, after every run of the step, so
every process updates its prices from the whole population and they all
stop after the same run. A step asks ``ctx.processes.total(name, values)``:
in one process, its own values; in worker processes, every process's added
up. ``gather`` gives every process's rows one after another instead (park-
and-ride capacity: every process's tours at the lots). Every process must
make the same calls, the same number of times, in the same order.

How: each process writes its values to a file in the group's folder, then
waits at a barrier shared by the group's processes; once all have written,
each reads every file and adds them up, in process order (the same result
in every process, to the last bit), and once all have read, deletes its
own. A process that fails breaks the barrier (the main process aborts it),
so the others stop instead of waiting.

Only the first process (1.x's "locutor") writes the files 1.x writes once
for the whole run, such as shadow pricing's trace files.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class OneProcess:
    """A step run in one process: totals are its own values."""

    index = 0
    count = 1

    @property
    def speaks(self) -> bool:  # 1.x's locutor
        return True

    def total(self, name: str, values):
        return np.asarray(values)

    def gather(self, name: str, values):
        return np.asarray(values)

    def share(self, name: str, value) -> list:
        return [value]


ONE_PROCESS = OneProcess()


class ProcessGroup:
    """Process ``index`` of ``count`` running a group's steps; ``barrier``: the group's
    (a ``multiprocessing`` Barrier for ``count`` parties); ``folder``: where totals are
    exchanged (the same for every process)."""

    def __init__(self, index: int, count: int, barrier, folder: str | Path):
        self.index = index
        self.count = count
        self.barrier = barrier
        self.folder = Path(folder)
        self._calls: dict[str, int] = {}

    @property
    def speaks(self) -> bool:
        return self.index == 0

    def total(self, name: str, values):
        values = np.asarray(values)
        parts = self._exchange(name, values)
        if any(p.shape != values.shape or p.dtype != values.dtype for p in parts):
            raise ValueError(f"process {self.index}: '{name}' differs in shape or type between processes "
                             f"({[(p.shape, str(p.dtype)) for p in parts]})")
        out = parts[0].copy()
        for p in parts[1:]:
            out += p
        return out

    def gather(self, name: str, values):
        """Every process's rows (first axis) one after another, in process order."""
        values = np.asarray(values)
        parts = self._exchange(name, values)
        if any(p.shape[1:] != values.shape[1:] or p.dtype != values.dtype for p in parts):
            raise ValueError(f"process {self.index}: '{name}' differs in columns or type between processes "
                             f"({[(p.shape, str(p.dtype)) for p in parts]})")
        return np.concatenate(parts, axis=0)

    def share(self, name: str, value) -> list:
        """Every process's ``value`` (any object that pickles), in process order."""
        import pickle

        self._calls[name] = n = self._calls.get(name, 0) + 1
        key = f"{name}.{n}"
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{key}.{self.index}.pkl"
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        self.barrier.wait()
        parts = []
        for k in range(self.count):
            with open(self.folder / f"{key}.{k}.pkl", "rb") as f:
                parts.append(pickle.load(f))
        self.barrier.wait()
        path.unlink()
        return parts

    def _exchange(self, name: str, values: np.ndarray) -> list[np.ndarray]:
        self._calls[name] = n = self._calls.get(name, 0) + 1
        key = f"{name}.{n}"
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{key}.{self.index}.npy"
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.save(f, values, allow_pickle=False)
        os.replace(tmp, path)  # whole files only
        self.barrier.wait()  # everyone has written
        parts = [np.load(self.folder / f"{key}.{k}.npy", allow_pickle=False) for k in range(self.count)]
        self.barrier.wait()  # everyone has read
        path.unlink()
        return parts
