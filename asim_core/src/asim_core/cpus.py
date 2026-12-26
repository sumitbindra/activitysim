"""
How many helpers (worker processes or threads) a step in the main process may use, when nothing else runs:
as many as the run's processes, from its own settings (``num_processes``, with ``multiprocess``), and none
in a one-process run, so a run never takes more CPUs than it was given; at most ``most`` and at most the
CPUs this process may use. An environment variable, when set, decides instead (0 or 1: none).

The helpers never do a model's arithmetic: they format or compress what the main process has computed
(write_trip_matrices' OMX files, write_tables' CSV pieces), so results don't depend on how many there are,
and the numeric libraries keep one thread in every process.
"""

from __future__ import annotations

import os
from collections.abc import Mapping


def run_processes(settings: Mapping) -> int:
    """The processes a run was given: ``num_processes`` with ``multiprocess``, else 1."""
    if not settings.get("multiprocess"):
        return 1
    return max(1, int(settings.get("num_processes") or 1))


def available() -> int:
    """The CPUs this process may use."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # Windows, macOS
        return os.cpu_count() or 1


def helpers(variable: str, items: int, processes: int, most: int = 8) -> int:
    """Helpers for ``items`` pieces of work: ``variable`` if set; else none for a one-process run, else as many
    as the run's processes, at most ``most``, the CPUs available and ``items``."""
    if os.environ.get(variable):
        return max(0, min(int(os.environ[variable]), items))
    if processes <= 1:
        return 0
    return min(most, processes, available(), items)
