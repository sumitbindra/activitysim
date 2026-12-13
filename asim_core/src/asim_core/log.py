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


# --- The log file, as 1.x's ------------------------------------------------------------------------------------

# 1.x's lines for a multiprocess run's progress come from this logger; programs that follow a 1.x run's log
# (a memory monitor, a performance report) look for them by its name
MP_TASKS = "activitysim.core.mp_tasks"
FILE_FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"  # 1.x's examples' fileFormatter
_file: logging.Handler | None = None


def _for_process(value, sub_task: bool):
    """1.x's choice in logging.yaml between a worker process's value and the main process's."""
    if isinstance(value, dict) and len(value) == 2:
        for yes, no in (("is_sub_task", "is_not_sub_task"), ("if_sub_task", "if_not_sub_task")):
            if yes in value and no in value:
                return _for_process(value[yes] if sub_task else value[no], sub_task)
    return value


def file_settings(configs, sub_task: bool = False) -> dict | None:
    """
    The log file the region's ``logging.yaml`` asks 1.x for (its first
    handler whose ``filename`` is ``get_log_file_path``, which 1.x puts in
    the output folder's ``log``): ``{"name", "format", "datefmt", "mode",
    "level"}``; None when it asks for none (1.x then logs to the screen only).
    ``sub_task``: for a worker process (1.x's ``if_sub_task`` choices).
    """
    from .spec.legacy import find_config_file, read_yaml

    try:
        path = find_config_file(configs, "logging.yaml")
    except FileNotFoundError:
        return None
    try:
        conf = (read_yaml(path) or {}).get("logging") or {}
    except Exception:  # (1.x stops; asim_core's own log goes on)
        logger.warning("log: can't read %s; no log file", path)
        return None
    formatters = conf.get("formatters") or {}
    for handler in (conf.get("handlers") or {}).values():
        handler = {k: _for_process(v, sub_task) for k, v in (handler or {}).items()}
        name = handler.get("filename")
        if isinstance(name, dict) and "get_log_file_path" in name:
            fmt = formatters.get(handler.get("formatter")) or {}
            return {"name": str(name["get_log_file_path"]), "format": fmt.get("format") or FILE_FORMAT,
                    "datefmt": fmt.get("datefmt"), "mode": handler.get("mode") or "a",
                    "level": handler.get("level") or "NOTSET"}
    return None


def log_file_path(output_dir, name: str):
    """1.x's get_log_file_path: a log file goes in the output folder's ``log`` folder if it has one (1.x
    doesn't make it), else in the output folder itself."""
    from pathlib import Path

    folder = Path(output_dir) / "log"
    return (folder if folder.is_dir() else Path(output_dir)) / name


def _time(seconds: float) -> str:
    """1.x's tracing.format_elapsed_time."""
    return "%s seconds (%s minutes)" % (round(seconds, 3), round(seconds / 60.0, 1))


def open_file(path, settings: dict) -> None:
    """This process's log, also to ``path`` (``settings`` from ``file_settings``), until ``close_file``."""
    global _file
    close_file()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    handler = logging.FileHandler(path, mode=settings.get("mode") or "a", encoding="utf-8")
    handler.setFormatter(logging.Formatter(settings.get("format") or FILE_FORMAT, settings.get("datefmt")))
    level = logging.getLevelName(str(settings.get("level") or "NOTSET").upper())
    handler.setLevel(level if isinstance(level, int) else logging.NOTSET)
    logger.addHandler(handler)
    _file = handler


def close_file() -> None:
    global _file
    if _file is not None:
        logger.removeHandler(_file)
        _file.close()
        _file = None


def mp_task(message: str, created: float | None = None) -> None:
    """One of 1.x's multiprocess progress lines, to the log file only (``created``: when it happened)."""
    if _file is None:
        return
    record = logging.LogRecord(MP_TASKS, logging.INFO, __file__, 0, message, None, None)
    if created is not None:
        record.created = created
        record.msecs = (created - int(created)) * 1000
    _file.handle(record)


def mp_step_done(process: str, step: str, seconds: float, created: float | None = None) -> None:
    """1.x's line as a process finishes a step: ``mp_households_3 trip_destination : 195.4 seconds (3.3 minutes)``."""
    mp_task(f"{process} {step} : {_time(seconds)}", created)
