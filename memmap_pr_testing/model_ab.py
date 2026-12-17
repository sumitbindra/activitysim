#!/usr/bin/env python
"""
A model's ActivitySim run with sharrow off, against the same run on the
five pull requests, on this computer: time, memory and disk for each, and
the results compared table by table.

Two runs by default, one after another, both with sharrow off, each with its
own outputs:

* ``in_memory``: the ActivitySim version the model runs today (``--base``, a
  commit), sharrow off, skims in memory (1.x's ``NumpyArraySkimFactory``):
  what the pull requests' run is measured against, and must match exactly.
* ``flipped``: the test build (``--branch``: the same version with the five
  pull requests merged), sharrow off, ``skim_dict_factory:
  MemMapSkimFactory``, ``memmap_skim_access: flipped`` (pull requests 1 and
  2) and ``memmap_whole_skims: shared`` (5). Pull request 4 (skim label
  lookups) needs no setting. Pull request 3 (tour scheduling logsums) needs
  none either, and does nothing for a model with a
  ``tour_departure_and_duration_segments.csv`` or whose logsum
  preprocessors read ``duration``.

``--runs as_today in_memory flipped`` adds, first, the model's run as it's
configured (the version it runs today, sharrow as it's set), for reference:
with sharrow on, its results can differ a little from the other two.

Your checkout isn't changed: the script fetches ``--branch`` from ``origin``
and writes each version's ``activitysim/`` into the work folder exactly as
committed (``git archive``), and runs from that, in the Python that runs the
script (the model's own environment: its numpy, pandas, numba, sharrow...).
The model's folder isn't changed either: its configs folders, extensions
folder and data folder are copied into the work folder first.

Stages, each written to ``report.md`` in the work folder as it ends (paste it
back). A stage already done is skipped when the script is run again;
``--again`` redoes them:

1. **check**: the computer (memory, the memory in use now and by what, disk),
   the model's settings and skims, and the disk the stages need.
2. **code**: ``--branch`` fetched; both versions written out; each checked to
   be the one Python imports; the test build's skim and park-and-ride tests
   (if pytest is installed).
3. **copy**: the model's folders copied into the work folder.
4. **small**: ``--small-households`` (5,000) households, ``in_memory``
   against ``flipped``: a quick check that the model runs with sharrow off,
   on both, and that they match, before the long runs.
5. **compile**: only with ``as_today`` and sharrow on in the model's
   settings: ``as_today`` on ``--compile-households`` (20,000) first, so
   sharrow compiles its code before the timed run (the timed run's log is
   checked for code it still had to compile).
6. **runs**: the runs, with the model's sample size (or
   ``--households``). Before ``flipped``, its files are built from the OMX
   files, once, timed: in a feedback loop, each iteration's new skims are
   built again, so that time counts once per iteration.
7. **feedback**: the OMX files' modification time moved on, as a feedback
   loop's assignment rewriting them would, and the flipped files built again:
   the report shows new files built, and the earlier ones deleted.
8. **compare**: ``flipped`` against ``in_memory`` (must match exactly), and
   ``as_today``, if run, against ``in_memory``.

Memory is sampled twice a second during each run:

* **commit**: the system's commit charge, its growth from the run's start at
  its highest. Every process's private memory, and shared memory not backed
  by a file (sharrow keeps its skims there), each page once; memory-mapped
  file pages, ``flipped``'s skims, aren't in it: Windows gives them back when
  memory is needed. Other programs' memory changes it too: close them.
* **own**: the run's processes' private bytes, at their highest.
* **working set**: what the run's processes held in physical memory, mapped
  file pages included, at its highest.
* **available**: the system's available memory, at its lowest.
* **page file**: its use, its growth at its highest.

Step times and each step's own memory come from the harness's profiler
(``asim_core_profile.csv`` in each run's folder). Disk: bytes read and
written, all drives, during each run.

Close what you can before the runs (browsers, Office, Teams, VS Code...):
other programs' memory changes the commit charge, and with little memory
free, a run's time is mostly the page file's. ``check`` lists the programs
using the most memory. A run doesn't start with less than
``--min-available-gb`` (16) available, unless ``--force``.

From the repository root (the ``memmap-pr-testing`` branch), with the
model's Python::

    <model python> memmap_pr_testing/model_ab.py --model <model folder> \\
        --configs <configs folders, first wins> --ext extensions --work <folder on a local SSD>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
HARNESS = REPO / "asim_core" / "harness"
GB = 1024.0**3
WINDOWS = sys.platform == "win32"

RUNS = ["as_today", "in_memory", "flipped"]
DEFAULT_RUNS = ["in_memory", "flipped"]  # both sharrow off: the pull requests' own effect
VERSION = {"as_today": "base", "in_memory": "base", "flipped": "test"}
# the test build's tests that touch what the model uses: skims, and park-and-ride lot choice's skim lookups
TESTS = ["activitysim/core/test/test_los.py", "activitysim/core/test/test_skim.py",
         "activitysim/core/test/test_flipped_skims.py",
         "activitysim/abm/models/util/test/test_park_and_ride_models.py",
         "activitysim/abm/models/util/test/test_pnr_skim_eligibility.py"]
# ActivitySim's main (4916024) and the memory-miser branch: the version the model pins
DEFAULT_BASE = "49c86c0115169bc956acf94700a5280c0d670b0f"
DEFAULT_BRANCH = "test-five-prs"


# --- small helpers ------------------------------------------------------------------------------


def free_gb(path: Path) -> float:
    p = path
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / GB


def folder_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / GB
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / GB


def tail(log: Path, n: int = 30) -> str:
    if not log.exists():
        return ""
    return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


def env_for(src: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def remove(path: Path) -> None:
    for attempt in range(30):  # Windows can hold a file mapped a little after its process has gone
        try:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(2)


# --- memory and disk ----------------------------------------------------------------------------


_PERFORMANCE_INFO = None


def commit_gb() -> float | None:
    """The system's commit charge, GB: every process's private memory and the shared memory not backed by a
    file, each page once (Windows: GetPerformanceInfo; Linux: Committed_AS). Mapped file pages aren't in it."""
    global _PERFORMANCE_INFO
    if not WINDOWS:
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("Committed_AS:"):
                        return int(line.split()[1]) * 1024 / GB
        except OSError:
            return None
        return None
    import ctypes

    if _PERFORMANCE_INFO is None:
        class PerformanceInformation(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32)] + [(n, ctypes.c_size_t) for n in (
                "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable", "SystemCache",
                "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [
                (n, ctypes.c_uint32) for n in ("HandleCount", "ProcessCount", "ThreadCount")]
        try:
            fn = ctypes.WinDLL("psapi").GetPerformanceInfo
        except (OSError, AttributeError):
            return None
        fn.argtypes = [ctypes.POINTER(PerformanceInformation), ctypes.c_uint32]
        fn.restype = ctypes.c_int
        _PERFORMANCE_INFO = fn, PerformanceInformation()
    fn, info = _PERFORMANCE_INFO
    info.cb = ctypes.sizeof(info)
    if not fn(ctypes.byref(info), info.cb):
        return None
    return info.CommitTotal * info.PageSize / GB


def own_bytes(p) -> int:
    """A process's own memory: private bytes (Windows), or resident memory not shared with others (Linux)."""
    m = p.memory_info()
    if WINDOWS:
        return getattr(m, "private", 0) or getattr(m, "pagefile", 0)
    return m.rss - getattr(m, "shared", 0)


def tree_memory(pid: int) -> tuple[float, float]:
    """The process and its children: own memory and working set, GB."""
    import psutil

    try:
        root = psutil.Process(pid)
        procs = [root] + root.children(recursive=True)
    except psutil.Error:
        return 0.0, 0.0
    own = ws = 0
    for p in procs:
        try:
            own += own_bytes(p)
            ws += p.memory_info().rss
        except psutil.Error:
            pass
    return own / GB, ws / GB


def disk_bytes() -> tuple[float, float] | None:
    """GB read and written, all drives, since the system started (mapped pages included)."""
    import psutil

    try:
        c = psutil.disk_io_counters()
    except (OSError, RuntimeError):
        return None
    return None if c is None else (c.read_bytes / GB, c.write_bytes / GB)


def page_file_gb() -> float:
    import psutil

    try:
        return psutil.swap_memory().used / GB
    except (OSError, RuntimeError):
        return 0.0


def top_processes(n: int = 12) -> list[tuple[str, float]]:
    """The programs using the most memory now, by name (their processes together), GB."""
    import psutil

    by_name: dict[str, float] = {}
    for p in psutil.process_iter(["name"]):
        try:
            by_name[p.info["name"] or "?"] = by_name.get(p.info["name"] or "?", 0.0) + own_bytes(p) / GB
        except (psutil.Error, OSError):
            pass
    return [(name, g) for name, g in sorted(by_name.items(), key=lambda kv: -kv[1])[:n] if g >= 0.1]


def run_watched(cmd: list, log: Path, env: dict, cwd: Path, max_hours: float) -> dict:
    """Run a command (Python), its output in ``log``, sampling memory twice a second; stopped (with its child
    processes) past ``max_hours``."""
    import psutil

    commit0, page0, avail0 = commit_gb(), page_file_gb(), psutil.virtual_memory().available / GB
    disk0 = disk_bytes()
    peak = {"commit": 0.0, "own": 0.0, "ws": 0.0, "page": 0.0, "available": avail0}
    stopped = [None]
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        proc = subprocess.Popen([sys.executable, *map(str, cmd)], cwd=cwd, env=env, stdout=f,
                                stderr=subprocess.STDOUT)

        def kill():
            try:  # the children first, and wait for them: on Windows a venv's python.exe is a launcher whose
                # child is the real interpreter, which holds the skim files mapped until it has exited
                children = psutil.Process(proc.pid).children(recursive=True)
                for c in children:
                    c.kill()
                psutil.wait_procs(children, timeout=120)
            except psutil.Error:
                pass
            proc.kill()

        def watch():
            while proc.poll() is None:
                commit = commit_gb()
                if commit is not None and commit0 is not None:
                    peak["commit"] = max(peak["commit"], commit - commit0)
                own, ws = tree_memory(proc.pid)
                peak["own"], peak["ws"] = max(peak["own"], own), max(peak["ws"], ws)
                peak["page"] = max(peak["page"], page_file_gb() - page0)
                peak["available"] = min(peak["available"], psutil.virtual_memory().available / GB)
                if time.perf_counter() - t0 > max_hours * 3600:
                    stopped[0] = f"stopped: time limit ({max_hours:g} h)"
                    kill()
                    return
                time.sleep(0.5)

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            stopped[0] = "stopped: interrupted"
            kill()
            rc = proc.wait()
        watcher.join(timeout=5)
    disk1 = disk_bytes()
    return {"rc": rc, "secs": time.perf_counter() - t0, "stopped": stopped[0],
            "commit_growth_gb": peak["commit"] if commit0 is not None else None, "commit_start_gb": commit0,
            "own_gb": peak["own"], "working_set_gb": peak["ws"], "page_file_growth_gb": peak["page"],
            "available_start_gb": avail0, "available_lowest_gb": peak["available"],
            "disk_read_gb": None if disk0 is None or disk1 is None else disk1[0] - disk0[0],
            "disk_written_gb": None if disk0 is None or disk1 is None else disk1[1] - disk0[1]}


# --- the code: each version, as committed ---------------------------------------------------------


def git(*args, capture=True) -> str:
    r = subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=capture, text=True)
    return r.stdout.strip() if capture else ""


def export(commit: str, dest: Path) -> None:
    """The commit's ``activitysim/`` (without the example models) and change log, written to ``dest`` exactly as
    committed."""
    remove(dest)
    dest.mkdir(parents=True)
    proc = subprocess.Popen(["git", "-C", str(REPO), "archive", "--format=tar", commit, "--", "activitysim",
                             "docs/dev-guide/changes.md", ":(exclude,glob)activitysim/examples/*/**"],
                            stdout=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # a Python without extraction filters
            tar.extractall(dest)
    if proc.wait():
        raise RuntimeError(f"git archive of {commit} failed")


# --- the model's settings -----------------------------------------------------------------------


def read_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def layered(config_dirs: list[Path], name: str) -> dict:
    """A settings file as 1.x reads it from the configs folders: the first one that has it, and the next ones
    while the file read last says ``inherit_settings``; a key already read wins."""
    out: dict = {}
    inheriting = True
    for d in config_dirs:
        f = d / name
        if f.exists() and inheriting:
            s = read_yaml(f)
            out = {**s, **out}
            inheriting = bool(s.get("inherit_settings", False))
    out.pop("inherit_settings", None)
    return out


def skim_files(config_dirs: list[Path], data: Path) -> list[Path]:
    los = layered(config_dirs, "network_los.yaml")
    taz = los.get("taz_skims")
    if isinstance(taz, dict):
        taz = taz.get("omx")
    names = taz if isinstance(taz, list) else [taz] if taz else []
    import fnmatch

    return sorted({f for n in names for f in data.iterdir() if fnmatch.fnmatch(f.name, n)})


def omx_info(files: list[Path]) -> dict:
    """Matrices, zones and size as 1.x holds them (float32), from the files' metadata only."""
    try:
        import openmatrix as omx
    except ImportError:
        return {"error": "openmatrix isn't installed"}
    n, zones = 0, 0
    for f in files:
        with omx.open_file(str(f), "r") as m:
            n += len(m.list_matrices())
            zones = int(m.shape()[0])
    return {"files": [f.name for f in files], "matrices": n, "zones": zones,
            "gb": n * zones * zones * 4 / GB, "on_disk_gb": sum(f.stat().st_size for f in files) / GB}


def overlay(folder: Path, run: str, cache: Path, sharrow_cache: Path) -> Path:
    """Settings on top of the model's, for a run (``as_today``, ``in_memory`` or ``flipped``)."""
    remove(folder)
    folder.mkdir(parents=True)
    lines = ["inherit_settings: True", "memory_profile: False", "checkpoint_format: parquet",
             f"cache_dir: {cache.as_posix()}"]
    if run == "as_today":
        lines.append(f"sharrow_cache_dir: {sharrow_cache.as_posix()}")
    else:
        lines.append("sharrow: False")
    (folder / "settings.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if run == "flipped":
        (folder / "network_los.yaml").write_text(
            "inherit_settings: True\nskim_dict_factory: MemMapSkimFactory\nmemmap_skim_access: flipped\n"
            "memmap_whole_skims: shared\n", encoding="utf-8")
    return folder


PREPARE = r'''
import json, os, sys, time
import activitysim.abm  # noqa: F401
from activitysim.core import los, workflow
model, data, out, cache = sys.argv[1:5]
configs = sys.argv[5:]
os.makedirs(out, exist_ok=True)
state = workflow.State()
state.initialize_filesystem(working_dir=model, configs_dir=tuple(configs), data_dir=(data,), output_dir=out,
                            cache_dir=cache)
t0 = time.perf_counter()
network = los.Network_LOS(state.load_settings())
network.load_data()
print("PREPARED " + json.dumps({"secs": time.perf_counter() - t0}))
'''


# --- the report ---------------------------------------------------------------------------------


def _read_csv(f: Path) -> list[dict]:
    if not f.exists():
        return []
    with open(f, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def profile(out: Path) -> list[dict]:
    """A row for each step: its time and memory (a multiprocess run: its slowest process's time and its largest
    process's memory)."""
    rows = _read_csv(out / "asim_core_profile.csv")
    if rows:
        return rows
    by_step: dict[str, list[dict]] = {}
    for f in sorted(out.glob("asim_core_profile.*.csv")):
        for r in _read_csv(f):
            by_step.setdefault(r["step"], []).append(r)
    merged = []
    for step, rs in by_step.items():
        row = dict(rs[0])
        for col in ("wall_s", "anon_peak_mb", "peak_mb"):
            vals = [num(r, col) for r in rs if num(r, col) is not None]
            row[col] = max(vals) if vals else ""
        merged.append(row)
    return merged


def num(r: dict, col: str) -> float | None:
    v = r.get(col)
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def steps_started(out: Path) -> list[str]:
    started = []
    for path in [out / "activitysim.log"] + sorted(out.glob("*-activitysim.log")):
        if path.exists():
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if "#run_model running step " in line:
                        started.append(line.rsplit("running step ", 1)[1].strip())
    return started


def compiled_in_run(out: Path) -> int:
    """Sharrow's cache misses in a run's log: code it compiled during the run."""
    n = 0
    for path in [out / "activitysim.log"] + sorted(out.glob("*-activitysim.log")):
        if path.exists():
            n += path.read_text(encoding="utf-8", errors="replace").count("CacheMissWarning")
    return n


def gb(v, digits=1) -> str:
    return "" if v is None else f"{v:,.{digits}f}"


def run_row(label: str, res: dict | None, out: Path) -> str:
    if res is None:
        return f"| {label} | not run |" + " |" * 10
    rows = profile(out)
    if res["rc"] == 0 and not res.get("stopped"):
        result = "finished"
    else:
        started = steps_started(out)
        result = f"{res.get('stopped') or 'failed (exit ' + str(res['rc']) + ')'}, in {started[-1] if started else '?'}"
    steps_s = sum(num(r, "wall_s") or 0 for r in rows)
    return (f"| {label} | {result} | {res['secs'] / 60:,.1f} | {len(rows)} | {steps_s / 60:,.1f} "
            f"| {gb(res.get('commit_growth_gb'))} | {gb(res.get('own_gb'))} | {gb(res.get('working_set_gb'))} "
            f"| {gb(res.get('available_lowest_gb'))} | {gb(res.get('page_file_growth_gb'))} "
            f"| {gb(res.get('disk_read_gb'))} / {gb(res.get('disk_written_gb'))} |")


def write_report(work: Path, state: dict, args) -> None:
    lines = ["# A model's run with sharrow off, and on the five pull requests", ""]
    c = state.get("check")
    if c:
        lines += [f"- {c['platform']}, Python {c['python']}, {c['cpus']} CPUs, {c['memory_gb']:.1f} GB memory "
                  f"({c['available_gb']:.1f} GB available at the check), page file {c['page_file_gb']:.1f} GB in use",
                  f"- work folder `{work}`: {c['free_gb']:.0f} GB free at the check, about {c['needed_gb']:.0f} GB "
                  "needed",
                  f"- model settings: {c['settings']}",
                  f"- skims: {c['skims']}", ""]
        if c.get("top"):
            lines += ["Using the most memory at the check (GB): " + ", ".join(f"{n} {g:.1f}" for n, g in c["top"]),
                      ""]
        for k in ("short", "warning"):
            if c.get(k):
                lines += [f"**{c[k]}**", ""]
    code = state.get("code")
    if code:
        lines += ["## Code", "",
                  f"- today's version (`as_today`, `in_memory`): {code['base']}",
                  f"- test build (`flipped`): `{code['branch']}` at {code['test']}",
                  f"- imported from: {code['imports']}",
                  f"- the test build's tests: {code['tests']}", ""]
        if code.get("tail"):
            lines += ["```", code["tail"], "```", ""]
    small = state.get("small")
    if small:
        lines += [f"## Small: {args.small_households:,} households", "",
                  "| run | exit | minutes |", "|---|---|---|"]
        for label in ("small_in_memory", "small_flipped"):
            r = small.get(label)
            if r:
                lines.append(f"| {label} | {r['rc']} | {r['secs'] / 60:.1f} |")
        lines += ["", f"small_flipped against small_in_memory: {small.get('compare', '(not compared)')}", ""]
        for label in ("small_in_memory", "small_flipped"):
            r = small.get(label)
            if r and r["rc"]:
                lines += [f"### {label} failed: end of its log", "", "```", tail(work / f"{label}.log", 40), "```",
                          ""]
    comp = state.get("compile")
    if comp:
        lines += ["## Sharrow's compiling", "",
                  f"`as_today` on {args.compile_households:,} households first, so the timed run uses compiled code: "
                  f"exit {comp['rc']}, {comp['secs'] / 60:.1f} min, {comp.get('compiled', 0)} cache misses.", ""]
    sk = state.get("skims")
    if sk:
        lines += ["## Flipped files, built from the OMX files", "",
                  f"- {sk['secs'] / 60:.1f} min, {sk.get('gb', 0):.1f} GB, {sk.get('files', 0)} files (exit "
                  f"{sk['rc']}); commit growth at its highest {gb(sk.get('commit_growth_gb'))} GB, disk read "
                  f"{gb(sk.get('disk_read_gb'))} GB, written {gb(sk.get('disk_written_gb'))} GB", ""]
    runs = state.get("runs", {})
    if runs:
        lines += ["## Whole model", "",
                  "Minutes: the whole run (1.x's start-up included) and the steps' own. Commit: the system's commit "
                  "charge, its growth from the run's start at its highest, GB (private memory and shared memory not "
                  "backed by a file; not mapped file pages). Own: the run's processes' private bytes at their "
                  "highest. Working set: with mapped file pages. Available: the system's, at its lowest. Page file: "
                  "its use's growth at its highest. Disk: GB read / written, all drives.", "",
                  "| run | result | minutes | steps | steps' minutes | commit GB | own GB | working set GB "
                  "| available, lowest GB | page file GB | disk read / written GB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        shown = [label for label in RUNS if label in runs]
        for label in shown:
            lines.append(run_row(label, runs.get(label), work / label))
        if "flipped" in runs and sk:
            lines += ["", f"In a feedback loop, `flipped` also builds its files again each iteration: "
                          f"{sk['secs'] / 60:.1f} min more."]
        if runs.get("as_today", {}).get("compiled"):
            lines += ["", f"`as_today` compiled sharrow code during the run ({runs['as_today']['compiled']} cache "
                          "misses): its time includes that."]
        profiles = {label: {r["step"]: r for r in profile(work / label)} for label in shown}
        steps = []
        for label in shown:
            steps += [s for s in profiles[label] if s not in steps]
        lines += ["", "Steps: seconds, and own memory at its highest in the step (MB).", "",
                  "| step | " + " | ".join(f"{label} s" for label in shown) + " | "
                  + " | ".join(f"{label} MB" for label in shown) + " |",
                  "|---|" + "---|" * (2 * len(shown))]
        for s in steps:
            t = [num(profiles[label].get(s, {}), "wall_s") for label in shown]
            m = [num(profiles[label].get(s, {}), "anon_peak_mb") for label in shown]
            lines.append(f"| {s} | " + " | ".join("" if v is None else f"{v:,.1f}" for v in t) + " | "
                         + " | ".join("" if v is None else f"{v:,.0f}" for v in m) + " |")
        lines += [""]
        for label, r in runs.items():
            if r["rc"] and not r.get("stopped"):
                lines += [f"### {label} failed: end of its log", "", "```", tail(work / f"{label}.log", 40), "```",
                          ""]
        whole = work / "cache" / "flipped_taz" / "whole"
        if whole.is_dir():
            files = list(whole.glob("*.npy"))
            lines += [f"Skims read whole, in files of their own (`memmap_whole_skims: shared`): {len(files)} files, "
                      f"{sum(f.stat().st_size for f in files) / GB:.2f} GB.", ""]
    fb = state.get("feedback")
    if fb:
        lines += ["## Feedback loop: the OMX files rewritten", "",
                  f"Their modification time moved on, and the flipped files built again: exit {fb['rc']}, "
                  f"{fb['secs'] / 60:.1f} min. Before: {fb['before']} files; after: {fb['after']} files, "
                  f"{fb['new']} new, {fb['deleted']} of the earlier ones deleted, {fb['kept']} kept.", ""]
    cmp = state.get("compare")
    if cmp:
        lines += ["## Results compared", ""] + [f"- {k}: {v}" for k, v in cmp.items()] + [""]
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- main ---------------------------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True,
                   help="the model's ActivitySim folder, prepared to run (its configs folders, data, extensions)")
    p.add_argument("--configs", nargs="+", default=["configs"],
                   help="configs folders inside --model, as the model's runs give them (the first wins)")
    p.add_argument("--data", default="data", help="data folder inside --model")
    p.add_argument("--ext", default=None, help="extensions folder inside --model (the model's own steps)")
    p.add_argument("--work", required=True, help="for the code, a copy of the model, skim files and runs: a "
                                                 "local SSD with about 30 GB free")
    p.add_argument("--branch", default=DEFAULT_BRANCH, help="the test build's branch, on --remote")
    p.add_argument("--remote", default="origin", help="where to fetch --branch from")
    p.add_argument("--base", default=DEFAULT_BASE, help="the commit of the version the model runs today (in the "
                                                        "test build's history)")
    p.add_argument("--households", type=int, default=None, help="sample size (default: the model's)")
    p.add_argument("--small-households", type=int, default=5000)
    p.add_argument("--compile-households", type=int, default=20000)
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, choices=RUNS,
                   help="in_memory and flipped, both sharrow off (default); as_today adds the model's run as "
                        "configured (sharrow as set)")
    p.add_argument("--stages", nargs="+",
                   default=["check", "code", "copy", "small", "compile", "runs", "feedback", "compare"])
    p.add_argument("--max-hours", type=float, default=6.0, help="a run is stopped after this long")
    p.add_argument("--min-available-gb", type=float, default=16.0,
                   help="a run doesn't start with less memory available than this (close programs first)")
    p.add_argument("--again", action="store_true", help="redo stages and runs already done")
    p.add_argument("--force", action="store_true", help="go on with too little disk or memory available")
    args = p.parse_args(argv)

    import psutil

    model = Path(args.model).resolve()
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    state_file = work / "state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    config_dirs = [model / c for c in args.configs]
    copy_model = work / "model"
    copy_data = work / "data"
    cache, sharrow_cache = work / "cache", work / "sharrow_cache"

    def save():
        state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
        write_report(work, state, args)

    def wanted(stage):
        return stage in args.stages and (args.again or not state.get(stage, {}).get("ok"))

    def interrupted(r) -> bool:
        return (r or {}).get("stopped") == "stopped: interrupted"

    for need in [*config_dirs, model / args.data] + ([model / args.ext] if args.ext else []):
        if not need.exists():
            print(f"not found: {need}")
            return 2
    settings = layered(config_dirs, "settings.yaml")
    sharrow_on = bool(settings.get("sharrow", False))
    multiprocess = bool(settings.get("multiprocess", False))

    if wanted("check"):
        print("== check", flush=True)
        info = omx_info(skim_files(config_dirs, model / args.data))
        skims_gb = info.get("gb", 0)
        data_gb = folder_gb(model / args.data)
        need = data_gb + 2 * skims_gb + 25  # the copy, the flipped files and whole skims, the runs' outputs
        vm = psutil.virtual_memory()
        keys = ("sharrow", "multiprocess", "num_processes", "households_sample_size", "use_shadow_pricing",
                "chunk_training_mode", "chunk_size")
        state["check"] = {
            "platform": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count(),
            "memory_gb": vm.total / GB, "available_gb": vm.available / GB, "page_file_gb": page_file_gb(),
            "free_gb": free_gb(work), "needed_gb": need,
            "settings": ", ".join(f"{k} {settings.get(k, '(not set)')}" for k in keys),
            "skims": (info["error"] if "error" in info else
                      f"{', '.join(info['files'])}: {info['matrices']} matrices of {info['zones']:,} zones, "
                      f"{info['gb']:.2f} GB as 1.x holds them, {info['on_disk_gb']:.2f} GB on disk"),
            "top": top_processes()}
        if state["check"]["free_gb"] < need:
            state["check"]["short"] = (f"{state['check']['free_gb']:.0f} GB free on the work folder's drive, about "
                                       f"{need:.0f} GB needed: give --work on another local drive.")
        if vm.available / GB < args.min_available_gb:
            state["check"]["warning"] = (f"{vm.available / GB:.1f} GB memory available, under "
                                         f"{args.min_available_gb:g} GB: close programs before the runs.")
        state["check"]["ok"] = "short" not in state["check"]
        save()
        print(f"   {state['check']['skims']}\n   {state['check']['settings']}\n   "
              f"{vm.available / GB:.1f} GB memory available; {state['check']['free_gb']:.0f} GB disk free, "
              f"{need:.0f} GB needed", flush=True)
        if state["check"].get("short") and not args.force:
            print("   " + state["check"]["short"])
            return 3

    src = {"base": work / "src_base", "test": work / "src_test"}
    if wanted("code") or not all(s.exists() for s in src.values()):
        print(f"== code: {args.branch} fetched, both versions written out", flush=True)
        git("fetch", "--quiet", args.remote, args.branch, capture=False)
        test = git("rev-parse", "FETCH_HEAD")
        base = git("rev-parse", args.base)
        try:
            git("merge-base", "--is-ancestor", base, test)
        except subprocess.CalledProcessError:
            print(f"{args.base} isn't in {args.branch}'s history")
            return 4
        imports = []
        for kind, commit in (("base", base), ("test", test)):
            export(commit, src[kind])
            where = subprocess.run([sys.executable, "-c", "import activitysim; print(activitysim.__file__)"],
                                   env=env_for(src[kind]), cwd=work, capture_output=True, text=True)
            got = (where.stdout or where.stderr).strip()
            imports.append(f"{kind}: `{got}`")
            if not got.startswith(str(src[kind])):
                print(f"Python imports activitysim from {got}, not {src[kind]}")
                return 4
        code = {"branch": args.branch, "base": base, "test": test, "imports": "; ".join(imports)}
        try:
            import pytest  # noqa: F401
        except ImportError:
            code.update(tests="not run (pytest isn't installed in this Python)", ok=True)
        else:
            log = work / "tests.log"
            with open(log, "w", encoding="utf-8", errors="replace") as f:
                rc = subprocess.call([sys.executable, "-m", "pytest", *TESTS, "-q", "-p", "no:cacheprovider"],
                                     cwd=src["test"], env=env_for(src["test"]), stdout=f, stderr=subprocess.STDOUT)
            summary = [ln for ln in tail(log, 5).splitlines() if "passed" in ln or "failed" in ln or "error" in ln]
            code.update(tests=f"exit {rc}, {summary[-1] if summary else '(no summary)'}", ok=rc == 0)
            if rc:
                code["tail"] = tail(log, 40)
        state["code"] = code
        save()
        print(f"   tests: {code['tests']}", flush=True)
        if not code["ok"]:
            return 4
    elif state.get("code", {}).get("branch") == args.branch:
        git("fetch", "--quiet", args.remote, args.branch, capture=False)
        if git("rev-parse", "FETCH_HEAD") != state["code"]["test"] and not args.again:
            print(f"{args.branch} has a new commit since the stages done before: run again with --again.")
            return 5

    if wanted("copy") or not copy_model.exists():
        print("== copy: the model's configs, extensions and data into the work folder", flush=True)
        t0 = time.perf_counter()
        remove(copy_model)
        copy_model.mkdir(parents=True)
        for c in args.configs + ([args.ext] if args.ext else []):
            shutil.copytree(model / c, copy_model / c, ignore=shutil.ignore_patterns("__pycache__"))
        remove(copy_data)
        shutil.copytree(model / args.data, copy_data)
        state["copy"] = {"secs": time.perf_counter() - t0, "gb": folder_gb(copy_data), "ok": True}
        save()

    def model_cmd(label: str, run: str, households: int | None, cache_dir: Path) -> list:
        cfg = overlay(work / "overlays" / label, run, cache_dir, sharrow_cache)
        return [HARNESS / "run_asim1.py", "--example-dir", copy_model, "--configs", cfg, *args.configs,
                "--data", copy_data, *(["--ext", args.ext] if args.ext else []),
                *(["--households", households] if households else []),
                "--out", work / label, "--split-memory", *(["--spawn"] if multiprocess else [])]

    def run_model(label: str, run: str, households: int | None, cache_dir: Path) -> dict:
        remove(work / label)
        sample = f"{households:,} households" if households else "the model's sample"
        print(f"== {label}: {sample}, up to {args.max_hours:g} h", flush=True)
        r = run_watched(model_cmd(label, run, households, cache_dir), work / f"{label}.log",
                        env_for(src[VERSION[run]]), REPO, args.max_hours)
        r["compiled"] = compiled_in_run(work / label)
        print(f"   exit {r['rc']}, {r['secs'] / 60:.1f} min{', ' + r['stopped'] if r['stopped'] else ''}", flush=True)
        return r

    def compare(a: Path, b: Path) -> str:
        c = subprocess.run([sys.executable, HARNESS / "compare_asim1_runs.py", a, b], cwd=REPO,
                           env=env_for(src["test"]), capture_output=True, text=True)
        return ((c.stdout + c.stderr).strip().splitlines() or ["?"])[-1]

    def enough_memory() -> bool:
        avail = psutil.virtual_memory().available / GB
        if avail >= args.min_available_gb or args.force:
            return True
        print(f"   {avail:.1f} GB memory available, under {args.min_available_gb:g} GB. Close programs (using the "
              "most now: " + ", ".join(f"{n} {g:.1f} GB" for n, g in top_processes(6))
              + ") and run again (or --force).")
        return False

    if wanted("small"):
        print(f"== small: {args.small_households:,} households, in memory and flipped", flush=True)
        small_cache = work / "small_cache"
        remove(small_cache)
        small = {}
        for label, run in (("small_in_memory", "in_memory"), ("small_flipped", "flipped")):
            small[label] = run_model(label, run, args.small_households, small_cache)
            if interrupted(small[label]):
                return 130
        small["ok"] = all(small[k]["rc"] == 0 for k in ("small_in_memory", "small_flipped"))
        small["compare"] = (compare(work / "small_in_memory", work / "small_flipped") if small["ok"]
                            else "not compared (a run failed)")
        remove(small_cache)
        state["small"] = small
        save()
        print(f"   {small['compare']}", flush=True)
        if not small["ok"]:
            return 6

    if "as_today" in args.runs and sharrow_on and wanted("compile"):
        if not enough_memory():
            return 7
        r = run_model("compile", "as_today", args.compile_households, cache)
        r["ok"] = r["rc"] == 0
        state["compile"] = r
        save()
        if interrupted(r):
            return 130

    def flipped_files() -> list[str]:
        folder = cache / "flipped_taz"
        return sorted(f.name for f in folder.glob("*.npy")) if folder.is_dir() else []

    def prepare(label: str) -> dict:
        """The flipped files built from the OMX files (unless built already), timed."""
        script = work / "prepare_skims.py"
        script.write_text(PREPARE, encoding="utf-8")
        cfg = overlay(work / "overlays" / label, "flipped", cache, sharrow_cache)
        r = run_watched([script, copy_model, copy_data, work / label, cache, cfg,
                         *[copy_model / c for c in args.configs]], work / f"{label}.log",
                        env_for(src["test"]), work, 24)
        r["files"] = len(flipped_files())
        r["gb"] = sum((cache / "flipped_taz" / f).stat().st_size for f in flipped_files()) / GB
        r["ok"] = r["rc"] == 0 and not r["stopped"]
        if not r["ok"]:
            r["tail"] = tail(work / f"{label}.log")
        return r

    if "runs" in args.stages:
        runs = state.setdefault("runs", {})
        for label in args.runs:
            done = runs.get(label)
            if done and done.get("rc") == 0 and not done.get("stopped") and not args.again:
                print(f"== {label}: done before, kept", flush=True)
                continue
            if not enough_memory():
                return 7
            if label == "flipped":
                if args.again or not state.get("skims", {}).get("ok"):
                    print("== the flipped files, built from the OMX files", flush=True)
                    remove(cache / "flipped_taz")
                    state["skims"] = prepare("prepare_flipped")
                    save()
                    print(f"   exit {state['skims']['rc']}, {state['skims']['secs'] / 60:.1f} min", flush=True)
                    if not state["skims"]["ok"]:
                        print(state["skims"]["tail"])
                        return 5
            runs[label] = run_model(label, label, args.households, cache)
            save()
            if interrupted(runs[label]):
                return 130

    if wanted("feedback"):
        print("== feedback: the OMX files rewritten (their modification time moved on), flipped files built again",
              flush=True)
        before = flipped_files()
        for f in skim_files([copy_model / c for c in args.configs], copy_data):
            st = f.stat()
            os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 60 * 10**9))
        r = prepare("prepare_feedback")
        after = flipped_files()
        r.update(before=len(before), after=len(after), new=len(set(after) - set(before)),
                 deleted=len(set(before) - set(after)), kept=len(set(before) & set(after)))
        state["feedback"] = r
        save()
        print(f"   {r['new']} new, {r['deleted']} deleted, {r['kept']} kept", flush=True)

    if "compare" in args.stages:
        runs = state.get("runs", {})
        finished = [label for label in RUNS if runs.get(label, {}).get("rc") == 0
                    and not runs[label].get("stopped")]
        cmp = {}
        for label in ("flipped", "as_today"):
            if label in finished and "in_memory" in finished:
                print(f"== compare {label} with in_memory", flush=True)
                cmp[f"{label} against in_memory"] = compare(work / "in_memory", work / label)
        if not cmp:
            cmp["(nothing to compare)"] = f"finished: {', '.join(finished) or 'none'}"
        state["compare"] = cmp
        save()

    print(f"\nreport: {work / 'report.md'}\n")
    print((work / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
