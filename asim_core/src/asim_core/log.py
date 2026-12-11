"""
asim_core's progress log, as 1.x's: each step as it starts and as it ends
(its time, CPU, memory, and the rows of the tables it wrote), each
multiprocess group, in the main process and in each worker process, to
standard error::

    [00:12.31] main INFO: run: 52 steps (input files only; every step computed)
    [00:12.31] main INFO: initialize_landuse: started (step 3 of 52)
    [00:12.35] main INFO: initialize_landuse: done in 0.0 s (cpu 0.0 s), peak 1,412 MB; land_use 24,333 rows
    [03:40.02] main INFO: group mp_households: av_ownership .. parking_location (43 steps) in 16 processes
    [05:12.80] mp_households_3 INFO: trip_destination: done in 195.4 s (cpu 194.8 s), peak 2,410 MB (own 1,980 MB); trips 200,352 rows

Worker processes are named as 1.x names them (``mp_households_3``: group,
then process number); the main process is ``main``. The clock starts when
the main process first logs, and worker processes read the main process's
start (``ASIM_CORE_LOG_T0``), so all the times line up.

``ASIM_CORE_LOG`` sets the level (``DEBUG``, ``INFO``, the default,
``WARNING``...); ``off`` turns the log off. A program that sets up its own
logging can attach handlers to the ``asim_core`` logger instead: once it has
one, ``setup`` adds none.
"""

from __future__ import annotations

import logging
import os
import sys
import time

logger = logging.getLogger("asim_core")
LEVEL_VARIABLE = "ASIM_CORE_LOG"
T0_VARIABLE = "ASIM_CORE_LOG_T0"
_process = "main"
_handler: logging.Handler | None = None


class _Format(logging.Formatter):
    """``[mm:ss.ss] <process> LEVEL: message``, the time since the run's start (1.x's layout)."""

    def __init__(self, t0: float):
        super().__init__()
        self.t0 = t0

    def format(self, record: logging.LogRecord) -> str:
        minutes, seconds = divmod(max(record.created - self.t0, 0.0), 60.0)
        text = f"[{int(minutes):02d}:{seconds:05.2f}] {_process} {record.levelname}: {record.getMessage()}"
        if record.exc_info:
            text += "\n" + self.formatException(record.exc_info)
        return text


def setup(process: str | None = None, stream=None) -> logging.Logger:
    """The log on for this process: once (later calls only rename the process). ``process``: the name its lines
    carry (a worker's, e.g. ``mp_households_3``)."""
    global _process, _handler
    if process:
        _process = process
    level = (os.environ.get(LEVEL_VARIABLE) or "INFO").strip().upper()
    if level == "OFF":
        logger.setLevel(logging.CRITICAL + 1)
        return logger
    numeric = logging.getLevelName(level)  # the level's number, for a level's name
    logger.setLevel(numeric if isinstance(numeric, int) else logging.INFO)
    if _handler is None and not logger.handlers:
        t0 = os.environ.get(T0_VARIABLE)
        if t0 is None:  # the main process: its start, for the workers it starts later
            t0 = repr(time.time())
            os.environ[T0_VARIABLE] = t0
        _handler = logging.StreamHandler(stream or sys.stderr)
        _handler.setFormatter(_Format(float(t0)))
        logger.addHandler(_handler)
        logger.propagate = False  # not again through a program's own root handlers
    return logger


def megabytes(value: float | None) -> str:
    return "" if value is None else f"{value:,.0f} MB"


def step_summary(record) -> str:
    """A finished step's time and memory (a ``profiler.StepProfile``)."""
    text = f"{record.wall_s:,.1f} s (cpu {record.cpu_s:,.1f} s)"
    if record.peak_mb is not None:
        text += f", peak {megabytes(record.peak_mb)}"
        if record.anon_peak_mb is not None:
            text += f" (own {megabytes(record.anon_peak_mb)})"
    return text


def tables_rows(store, names, most: int = 4) -> str:
    """``households 150 rows; persons 267 rows``, for at most ``most`` of the tables (then how many more)."""
    named = [t for t in names if t in store]
    text = "; ".join(f"{t} {len(store[t]):,} rows" for t in named[:most])
    if len(named) > most:
        text += f"; and {len(named) - most} more table{'' if len(named) - most == 1 else 's'}"
    return text
