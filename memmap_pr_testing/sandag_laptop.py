#!/usr/bin/env python
"""
ActivitySim 1.x on SANDAG's full-scale model (ABM3: 4,947 TAZs, 24,333 MAZs,
172 GB of skims) on this computer, from the pull requests' branch
``memmap-flipped-v2`` (pull requests 1 and 2), with each of its skim settings:
``skim_dict_factory: MemMapSkimFactory`` and ``memmap_skim_access``
``flipped`` (pull request 2), ``map_once`` (pull request 1) and ``jit`` (1.x as
it was). Your checkout isn't changed: the script fetches the branch from
``origin`` and writes its ``activitysim/`` into the work folder exactly as
committed (``git archive``), and runs from that.

Stages, each written to ``report.md`` in the work folder as it ends (paste it
back). A stage already done is skipped when the script is run again;
``--again`` redoes them:

1. **check**: memory, disk, the skims' size, what disk the next stages need
   (one copy of the skims, 172 GB, and 10 GB for the runs). Stops here if the
   work folder's drive is short.
2. **code**: the branch fetched and written out; 1.x's skim tests on it.
3. **small**: SANDAG's example data (385 TAZs, 1 GB of skims), 2,000
   households: skims in memory against ``flipped``, compared table by table.
   About 25 minutes a run on 4 CPUs.
4. **runs**: the whole model, one process, ``--households`` (10,000), with
   each of ``--runs`` (flipped, map_once, jit), one after another. Before a
   run, the skim files it reads are built from the OMX files, once and timed:
   the flipped files for ``flipped`` (172 GB), 1.x's skim cache file for
   ``map_once`` and ``jit`` (172 GB). If the drive can't hold both, the other
   one is deleted first (they can be built again). A run is stopped after
   ``--max-hours`` (8), or if the room left for the processes' own memory
   falls below ``--min-room-gb`` (1.5 GB). Skims in memory can't run here:
   1.x would need 172 GB for them.
5. **compare**: the finished runs, table by table.

Settings changed from SANDAG's for every run: shadow pricing off, the sample
size, ``memory_profile`` off (the runs are profiled here), and 1.x's chunking
in ``explicit`` mode (SANDAG's turns chunking off: "assume enough RAM"). With
explicit chunking, the steps whose tables grow with the zones work through
their choosers a number at a time: accessibility 100 origins
(``--accessibility-chunk``), the location and destination choices and
disaggregate accessibility 2,000 choosers (``--explicit-chunk``). 1.x's
chunking doesn't change results.

The full-scale runs also have the harness's patch ``location_logsum_blocks``
(``asim_core/harness/asim1_patches.py``; ``--no-logsum-blocks`` leaves it
out): 1.x's location and tour destination choices compute their logsums for
every sampled (chooser, destination) row at once, which its chunking doesn't
reach. In SANDAG's disaggregate accessibility that is 5.5 million rows, more
than 30 GB of memory holds. The patch computes them a block of choosers at a
time; the logsums are the same numbers.

From the repository root, in the environment with ActivitySim 1.x's
requirements (numpy, pandas, numba, openmatrix, tables, psutil...)::

    python memmap_pr_testing/sandag_laptop.py

    python memmap_pr_testing/sandag_laptop.py --work D:/asim1_pr --data D:/sandag_full/data-full

If the branch gets a new commit after some stages ran, the script stops and
asks for ``--again``, so every stage runs the same code.

``--processes N`` runs the model with 1.x's own multiprocessing, as SANDAG's
``settings_mp.yaml`` sets it up (its ``multiprocess_steps``: disaggregate
accessibility split by proto households, accessibility by origin zones, the
household steps by households), with N processes for each split step (SANDAG's
file asks for 20, 10 and 40, for a server). The worker processes share the
memory-mapped skims through the operating system's file cache; 1.x's skims in
memory would put all 160 GB in shared memory. The runs are named with the
count (``flipped_mp4``), their step times and memory read from each worker's
own profile, and compared with the one-process runs like the others.
``--processes 3 4 1`` makes each run with each count, one after another, in
one report.

``--tag shared`` adds ``_shared`` to the full-scale runs' names
(``flipped_mp3_shared``), so the earlier runs are kept, and compares each
with the earlier run of the same name without it; the report's tables show
the two side by side. ``--whole-skims`` sets pull
request 5's ``memmap_whole_skims`` for the ``flipped`` runs, on a branch that
has it (``memmap-shared-whole-skims``, ``all-prs-combined``): ``private``, its
default, keeps skims read whole in each process's memory; ``shared``, in
files every process maps.

A multiprocess run's results can't be exactly a one-process run's on SANDAG,
whatever the skims: its ``adjust_auto_operating_cost`` step scales the
vehicles' operating costs to a target average, which each process takes over
its own households, so the costs differ a little (0.35% at most on the example
data in two processes), and with them the tour mode choice logsums and a few
choices; and a few disaggregate accessibility logsums differ in their last
digit (1.8e-15), computed in other batches. The comparison names the tables
and columns that differ; everything else is the same, the rows in another
order.

Plug the laptop in and keep it awake (no sleep while plugged in).
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import platform
import re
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
MB = 1024.0**2
WINDOWS = sys.platform == "win32"

# the steps whose tables grow with the zones: they get explicit_chunk (choosers at a time)
CHUNKED = ["disaggregate_accessibility", "workplace_location", "school_location", "non_mandatory_tour_destination",
           "joint_tour_destination", "atwork_subtour_destination", "external_workplace_location",
           "external_school_location", "external_non_mandatory_destination", "external_joint_tour_destination",
           "trip_destination"]
FULL_RUNS = ["flipped", "map_once", "jit"]
SKIM_FILES = {"flipped": "flipped", "map_once": "cache", "jit": "cache"}  # what each run reads
SKIM_NAMES = {"flipped": "flipped files", "cache": "skim cache file"}
TESTS = ["activitysim/core/test/test_los.py", "activitysim/core/test/test_skim.py",
         "activitysim/core/test/test_flipped_skims.py"]


# --- small helpers ------------------------------------------------------------------------------


def default_example() -> str:
    return os.environ.get("SANDAG_EXAMPLE", "C:/sandag_full/sandag-abm3-example")


def free_gb(path: Path) -> float:
    p = path
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / GB


def folder_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / GB


def tail(log: Path, n: int = 30) -> str:
    if not log.exists():
        return ""
    return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


def env_for(src: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


_PERFORMANCE_INFO = None


def commit_gb() -> float | None:
    """The system's commit charge (every process's private memory, each page once), GB; None off Windows.
    Memory-mapped file pages, the skims', aren't in it."""
    global _PERFORMANCE_INFO
    if not WINDOWS:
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


def disk_read_gb() -> float | None:
    """GB read from all drives since the system started (memory-mapped pages included)."""
    import psutil

    try:
        c = psutil.disk_io_counters()
    except (OSError, RuntimeError):
        return None
    return None if c is None else c.read_bytes / GB


def run_watched(cmd: list, log: Path, env: dict, max_hours: float, min_room_gb: float) -> dict:
    """Run a command, its output in ``log``. Stop it (and its child processes) past ``max_hours`` or when the
    room for the processes' own memory falls below ``min_room_gb``. On Windows the room is the memory available
    at the start less what the commit charge has grown by since (mapped skim pages aren't counted: Windows gives
    them back); elsewhere, the available memory."""
    import psutil

    avail0 = psutil.virtual_memory().available / GB
    commit0 = commit_gb()
    read0 = disk_read_gb()
    lowest = {"available": avail0, "room": avail0}
    stopped = [None]
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        proc = subprocess.Popen([sys.executable, *map(str, cmd)], cwd=REPO, env=env, stdout=f,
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
                avail = psutil.virtual_memory().available / GB
                commit = commit_gb()
                room = avail0 - (commit - commit0) if commit is not None and commit0 is not None else avail
                lowest["available"] = min(lowest["available"], avail)
                lowest["room"] = min(lowest["room"], room)
                if room < min_room_gb:
                    stopped[0] = f"stopped: room for own memory {room:.1f} GB"
                    kill()
                    return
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
    read1 = disk_read_gb()
    return {"rc": rc, "secs": time.perf_counter() - t0, "stopped": stopped[0],
            "lowest_available_gb": lowest["available"], "lowest_room_gb": lowest["room"],
            "disk_read_gb": None if read0 is None or read1 is None else read1 - read0}


# --- 1.x's code: the branch, as committed --------------------------------------------------------


def fetch(branch: str) -> str:
    """Fetch ``origin/<branch>``; its commit."""
    git = ["git", "-C", str(REPO)]
    subprocess.run([*git, "fetch", "--quiet", "origin", branch], check=True)
    return subprocess.run([*git, "rev-parse", "FETCH_HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def export(commit: str, dest: Path) -> None:
    """The commit's ``activitysim/`` (without the example models: 1.x's command line needs only the files
    directly in ``activitysim/examples``) and change log, written to ``dest`` exactly as committed."""
    if dest.exists():
        shutil.rmtree(dest)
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


def omx_size(example: Path, data: Path) -> tuple[float | None, int, int]:
    """The TAZ skims' size as 1.x holds them (float32), GB; the number of matrices; the zones."""
    import yaml

    los = yaml.safe_load((example / "configs" / "common" / "network_los.yaml").read_text(encoding="utf-8"))
    patterns = los["taz_skims"] if isinstance(los["taz_skims"], list) else [los["taz_skims"]]
    files = sorted({f for p in patterns for f in data.iterdir() if fnmatch.fnmatch(f.name, p)})
    try:
        import openmatrix as omx
    except ImportError:
        return None, 0, 0
    n, zones = 0, 0
    for f in files:
        with omx.open_file(str(f), "r") as m:
            n += len(m.list_matrices())
            zones = int(m.shape()[0])
    return n * zones * zones * 4 / GB, n, zones


# SANDAG's settings_mp.yaml's split of the model into multiprocess steps, each split step with --processes
MULTIPROCESS_STEPS = """multiprocess_steps:
  - name: mp_init_proto_pop
    begin: initialize_proto_population
  - name: mp_disaggregate_accessibility
    begin: compute_disaggregate_accessibility
    slice:
      tables:
        - proto_households
        - proto_persons
        - proto_tours
  - name: mp_initialize_hhs
    begin: initialize_landuse
  - name: mp_accessibility
    begin: compute_accessibility
    slice:
      tables:
        - accessibility
      exclude: True
  - name: mp_households
    begin: av_ownership
    slice:
      tables:
        - households
        - persons
  - name: mp_summarize
    begin: write_data_dictionary
"""


def overlay(folder: Path, cache: Path, access: str | None, explicit_chunk: int, accessibility_chunk: int,
            processes: int = 1, whole_skims: str | None = None) -> Path:
    """Settings on top of SANDAG's (configs/common, configs/resident): the run's own, with ``access``
    1.x's memory-mapped skims read that way (None: skims in memory, SANDAG's own), with ``processes`` > 1
    1.x's multiprocessing, and with ``whole_skims`` pull request 5's ``memmap_whole_skims`` (None: the
    branch's default)."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    multiprocess = (f"multiprocess: True\nnum_processes: {processes}\nfail_fast: True\n{MULTIPROCESS_STEPS}"
                    if processes > 1 else "")
    (folder / "settings.yaml").write_text(
        "inherit_settings: True\nuse_shadow_pricing: False\nmemory_profile: False\n"
        f"chunk_training_mode: explicit\ncache_dir: {cache.as_posix()}\n{multiprocess}", encoding="utf-8")
    if access:
        (folder / "network_los.yaml").write_text(
            f"inherit_settings: True\nskim_dict_factory: MemMapSkimFactory\nmemmap_skim_access: {access}\n"
            + (f"memmap_whole_skims: {whole_skims}\n" if whole_skims and access == "flipped" else ""),
            encoding="utf-8")
    (folder / "accessibility.yaml").write_text(
        f"inherit_settings: True\nexplicit_chunk: {accessibility_chunk}\n", encoding="utf-8")
    for name in CHUNKED:
        (folder / f"{name}.yaml").write_text(f"inherit_settings: True\nexplicit_chunk: {explicit_chunk}\n",
                                             encoding="utf-8")
    return folder


def model_steps(example: Path) -> list[str]:
    import yaml

    return yaml.safe_load((example / "configs" / "resident" / "settings.yaml").read_text(encoding="utf-8"))["models"]


PREPARE = r'''
import json, os, sys, time
import activitysim.abm  # noqa: F401  (the table loaders: a two-zone model's zones are renumbered by land_use)
from activitysim.core import los, workflow
example, data, overlay, cache, out = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
state = workflow.State()
state.initialize_filesystem(working_dir=example, configs_dir=(overlay, example + "/configs/common",
    example + "/configs/resident"), data_dir=(data,), output_dir=out, cache_dir=cache)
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
    """A row for each step: its time and memory. A multiprocess run's steps ran in 1.x's worker processes, each
    with its own profile (``asim_core_profile.<process>.csv``); a step's row then has its slowest process's time
    and its largest process's memory."""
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
        row["processes"] = len(rs)
        merged.append(row)
    return merged


def base_run(label: str) -> str:
    """``flipped_mp4`` or ``flipped_mp4_shared`` -> ``flipped``: the skims a run reads."""
    return next((b for b in FULL_RUNS + ["in_memory"] if label == b or label.startswith(b + "_")),
                label.split("_mp")[0])


def processes_of(label: str) -> int:
    """``flipped_mp4_shared`` -> 4; 1 for a run in one process."""
    m = re.search(r"_mp(\d+)", label)
    return int(m.group(1)) if m else 1


def run_label(base: str, processes: int, tag: str = "") -> str:
    """``flipped`` in 4 processes, tag ``shared`` -> ``flipped_mp4_shared``."""
    label = base if processes <= 1 else f"{base}_mp{processes}"
    return f"{label}_{tag}" if tag else label


def untagged(label: str, tag: str) -> str | None:
    """``flipped_mp4_shared`` -> ``flipped_mp4`` (the same run without the tag), or None."""
    return label[: -len(tag) - 1] if tag and label.endswith("_" + tag) else None


def num(r: dict, col: str) -> float | None:
    v = r.get(col)
    return float(v) if v not in (None, "") else None


def steps_started(out: Path) -> list[str]:
    """The steps 1.x's log says it started, in order (a stopped run's profile may have none)."""
    log = out / "activitysim.log"
    started = []
    # a multiprocess run's worker processes log to their own files (<process>-activitysim.log)
    for path in [log] + sorted(out.glob("*-activitysim.log")):
        if path.exists():
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if "#run_model running step " in line:
                        started.append(line.rsplit("running step ", 1)[1].strip())
    return started


def run_row(label: str, res: dict | None, out: Path, steps: list[str]) -> str:
    if res is None:
        return f"| {label} | not run | | | | | | | |"
    rows = profile(out)
    done = [r["step"] for r in rows]
    if res["rc"] == 0 and not res.get("stopped"):
        result = "finished"
    else:
        started = steps_started(out)
        nxt = started[-1] if started else next((s for s in steps if s not in done), "?")
        done = done or started[:-1]
        result = f"{res.get('stopped') or 'failed (exit ' + str(res['rc']) + ')'}, in {nxt}"
    steps_s = sum(num(r, "wall_s") or 0 for r in rows)

    def top(col):
        vals = [(num(r, col), r["step"]) for r in rows if num(r, col) is not None]
        return f"{max(vals)[0]:,.0f} ({max(vals)[1]})" if vals else ""
    read = f"{res['disk_read_gb']:,.0f}" if res.get("disk_read_gb") is not None else ""
    return (f"| {label} | {result} | {res['secs'] / 3600:.2f} h | {len(done)} | {steps_s:,.0f} s ({steps_s / 3600:.1f} h) "
            f"| {top('anon_peak_mb')} "
            f"| {top('peak_mb')} | {res['lowest_room_gb']:.1f} | {read} |")


def write_report(work: Path, state: dict, args, steps: list[str]) -> None:
    lines = ["# 1.x on SANDAG's full-scale model with memory-mapped skims", ""]
    c = state.get("check")
    if c:
        lines += [f"- {c['platform']}, Python {c['python']}, {c['cpus']} CPUs, {c['memory_gb']:.0f} GB memory",
                  f"- work folder `{work}`: {c['free_gb']:.0f} GB free at the check; needed then "
                  f"{c['needed_gb']:.0f} GB",
                  f"- skims: {c['matrices']} matrices of {c['zones']:,} zones, {c['skims_gb']:.0f} GB as 1.x holds them",
                  f"- households {args.households:,}; explicit chunks: accessibility {args.accessibility_chunk} "
                  f"origins, location choices {args.explicit_chunk} choosers"
                  + (f"; 1.x's multiprocessing, runs in {', '.join(map(str, args.processes))} processes"
                     if max(args.processes) > 1 else ""), ""]
        if c.get("short"):
            lines += [f"**Not enough disk:** {c['short']}", ""]
    code = state.get("code")
    if code:
        lines += [f"## 1.x: `{code['branch']}`", "", f"- commit {code['commit']}",
                  f"- imported from `{code['imports']}`", f"- tests: exit {code['rc']}, {code['summary']}", ""]
        if code["rc"]:
            lines += ["```", code["tail"], "```", ""]
    small = state.get("small")
    if small:
        lines += ["## Small: SANDAG's example data, 2,000 households", "",
                  "| run | exit | time | own memory, highest MB | working set, highest MB |", "|---|---|---|---|---|"]
        for label in [k for k in small if k.startswith("small_")]:
            r = small.get(label)
            if r:
                rows = profile(work / label)
                own = max((num(x, "anon_peak_mb") or 0 for x in rows), default=0)
                ws = max((num(x, "peak_mb") or 0 for x in rows), default=0)
                lines.append(f"| {label} | {r['rc']} | {r['secs']:.0f} s | {own:,.0f} | {ws:,.0f} |")
        flipped = next((k for k in small if k.startswith("small_flipped")), "small_flipped")
        lines += ["", f"{flipped[6:]} against in memory: {small.get('compare', '(not compared)')}", ""]
    sk = {k: v for k, v in state.get("skims", {}).items() if k in SKIM_NAMES}
    if sk:
        lines += ["## Full-scale skims, built from the OMX files", ""]
        for kind, s in sk.items():
            files = f", {s.get('files', 0)} files" if kind == "flipped" else ""
            gone = "; deleted after its runs, for room" if s.get("deleted") else ""
            lines.append(f"- {SKIM_NAMES[kind]}: {s['secs'] / 60:.1f} min, {s.get('gb', 0):.0f} GB{files} "
                         f"(exit {s['rc']}); room for own memory, lowest, {s['lowest_room_gb']:.1f} GB{gone}")
        whole = work / "cache" / "flipped_taz" / "whole"
        if whole.is_dir():  # pull request 5's memmap_whole_skims: shared, written during the runs
            files = list(whole.glob("*.npy"))
            lines.append(f"- skims read whole, in files of their own (`memmap_whole_skims: shared`): "
                         f"{len(files)} files, {sum(f.stat().st_size for f in files) / GB:.1f} GB, in the flipped "
                         f"files' folder")
        lines += [""]
    runs = state.get("runs", {})
    if runs:
        blocks = "; ".join(f"{label} {'yes' if r.get('logsum_blocks') else 'no'}" for label, r in runs.items() if r)
        lines += ["## Whole model, full scale", "",
                  f"1.x's location logsums in blocks of choosers (harness patch `location_logsum_blocks`): {blocks}.",
                  "",
                  "Whole run: from start to end, with 1.x's start-up (and, multiprocess, its worker processes' "
                  "start-up and the tables split and joined again). Steps' time: the steps' own (multiprocess, "
                  "each step's slowest process). Own memory: the process's private bytes (Windows) or anonymous "
                  "memory (Linux), the highest of any step (multiprocess: of any one process). Working set: with "
                  "the skim pages mapped. Room: for all the processes' own memory together, the lowest. Disk read: "
                  "all drives, during the run.", "",
                  "| skims | result | whole run | steps done | steps' time | own memory, highest MB (step) "
                  "| working set, highest MB (step) | room, lowest GB | disk read GB |",
                  "|---|---|---|---|---|---|---|---|---|"]
        shown = []  # this time's runs, each with its earlier twin (--tag) beside it
        for label in args.runs:
            twin = untagged(label, args.tag)
            shown += [label] + ([twin] if twin in runs and twin not in args.runs else [])
        for label in shown:
            lines.append(run_row(label, runs.get(label), work / f"full_{label}", steps))
        lines += ["", "Steps' time, seconds:", "", "| step | " + " | ".join(shown) + " |",
                  "|---|" + "---|" * len(shown)]
        by_run = {label: {r["step"]: num(r, "wall_s") for r in profile(work / f"full_{label}")} for label in shown}
        for s in steps:
            vals = [by_run[label].get(s) for label in shown]
            if any(v is not None for v in vals):
                lines.append(f"| {s} | " + " | ".join("" if v is None else f"{v:,.1f}" for v in vals) + " |")
        lines += [""]
        failed = [(label, r) for label, r in runs.items() if r["rc"] and not r.get("stopped")]
        for label, _ in failed:
            lines += [f"### full_{label} failed: end of its log", "", "```",
                      tail(work / f"full_{label}.log", 40), "```", ""]
    cmp = state.get("compare")
    if cmp:
        lines += ["## Results compared", ""] + [f"- {k}: {v}" for k, v in cmp.items()] + [""]
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- main ---------------------------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--branch", default="memmap-flipped-v2", help="the pull requests' branch, on origin")
    p.add_argument("--example-dir", default=default_example(),
                   help="clone of ActivitySim/sandag-abm3-example (configs/common, configs/resident, data, extensions)")
    p.add_argument("--data", default="C:/sandag_full/data-full", help="the full-scale data folder")
    p.add_argument("--work", default=None,
                   help="for 1.x's code, the skim files (about 185 GB) and the runs (default: next to --data, "
                        "asim1_pr); a local SSD")
    p.add_argument("--households", type=int, default=10000)
    p.add_argument("--processes", type=int, nargs="+", default=[1],
                   help="1.x's multiprocessing with this many processes (1: one process, as before); several "
                        "counts: each run with each")
    p.add_argument("--runs", nargs="+", default=FULL_RUNS, choices=FULL_RUNS + ["in_memory"],
                   help="the full-scale runs, in this order (in_memory needs memory for all the skims)")
    p.add_argument("--max-hours", type=float, default=8.0, help="a full-scale run is stopped after this long")
    p.add_argument("--min-room-gb", type=float, default=1.5,
                   help="a run is stopped when the room for the processes' own memory falls below this")
    p.add_argument("--explicit-chunk", type=int, default=2000)
    p.add_argument("--accessibility-chunk", type=int, default=100)
    p.add_argument("--small-households", type=int, default=2000)
    p.add_argument("--stages", nargs="+", default=["check", "code", "small", "runs", "compare"])
    p.add_argument("--again", action="store_true", help="redo stages and runs already done")
    p.add_argument("--force", action="store_true", help="go on even if the disk check finds too little room")
    p.add_argument("--no-logsum-blocks", action="store_true",
                   help="full-scale runs without the harness's location_logsum_blocks patch (1.x as it is)")
    p.add_argument("--tag", default="",
                   help="added to the full-scale runs' names (flipped_mp3_shared), so earlier runs are kept; "
                        "each is also compared with the earlier run of the same name without it")
    p.add_argument("--whole-skims", choices=["private", "shared"], default=None,
                   help="pull request 5's memmap_whole_skims for the flipped runs (default: the branch's own)")
    args = p.parse_args(argv)
    # flipped_mp4 with --processes 4, flipped_mp4_shared with --tag shared too
    args.runs = [run_label(label, n, args.tag) for n in args.processes for label in args.runs]

    import psutil

    example = Path(args.example_dir).resolve()
    data = Path(args.data).resolve()
    work = Path(args.work).resolve() if args.work else data.parent / "asim1_pr"
    work.mkdir(parents=True, exist_ok=True)
    src, cache = work / "src", work / "cache"
    state_file = work / "state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    steps = model_steps(example)

    def save():
        state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
        write_report(work, state, args, steps)

    def wanted(stage):  # asked for, and not done already (or --again)
        return stage in args.stages and (args.again or not state.get(stage, {}).get("ok"))

    def interrupted(results) -> bool:
        return any((r or {}).get("stopped") == "stopped: interrupted" for r in results)

    def skims_path(kind) -> Path:
        return cache / ("flipped_taz" if kind == "flipped" else "cached_taz.mmap")

    def skims_gb_on_disk(kind) -> float:
        path = skims_path(kind)
        return folder_gb(path) if path.is_dir() else path.stat().st_size / GB if path.exists() else 0.0

    def remove_skims(kind) -> None:
        path = skims_path(kind)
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

    for need in (example / "configs" / "resident" / "settings.yaml", data):
        if not need.exists():
            print(f"not found: {need}")
            return 2

    if wanted("check"):
        print("== check", flush=True)
        skims_gb, n, zones = omx_size(example, data)
        # one copy of the skims at a time, and the runs' outputs and saved steps; skim files there already
        # can be deleted for room
        need = (skims_gb or 0) + 10
        free = free_gb(work) + skims_gb_on_disk("flipped") + skims_gb_on_disk("cache")
        state["check"] = {"platform": platform.platform(), "python": platform.python_version(),
                          "cpus": os.cpu_count(), "memory_gb": psutil.virtual_memory().total / GB,
                          "free_gb": free, "needed_gb": need, "skims_gb": skims_gb or 0, "matrices": n,
                          "zones": zones}
        if skims_gb is None:
            state["check"]["short"] = "openmatrix isn't installed, so the skims' size is unknown"
        elif free < need:
            state["check"]["short"] = (f"{free:.0f} GB free on the work folder's drive, {need:.0f} GB needed. Free "
                                       "space there, or give --work on another local drive, and run again.")
        state["check"]["ok"] = "short" not in state["check"]
        save()
        print(f"   {free:.0f} GB free (with skim files there already), {need:.0f} GB needed; skims "
              f"{skims_gb or 0:.0f} GB", flush=True)
        if state["check"].get("short") and not args.force:
            print("   " + state["check"]["short"])
            return 3

    env = env_for(src)
    commit = fetch(args.branch)
    before = state.get("code", {}).get("commit")
    if before and before != commit and not args.again:
        print(f"{args.branch} is now at {commit[:10]}; the stages done before ran {before[:10]}. "
              "Run again with --again to redo them all with it.")
        return 5
    if wanted("code") or not src.exists() or before != commit:
        print(f"== code: {args.branch} ({commit[:10]}) written out, its skim tests", flush=True)
        export(commit, src)
        where = subprocess.run([sys.executable, "-c", "import activitysim; print(activitysim.__file__)"],
                               env=env, cwd=work, capture_output=True, text=True)
        log = work / "tests.log"
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            rc = subprocess.call([sys.executable, "-m", "pytest", *TESTS, "-q", "-p", "no:cacheprovider"],
                                 cwd=src, env=env, stdout=f, stderr=subprocess.STDOUT)
        summary = [ln for ln in tail(log, 5).splitlines() if "passed" in ln or "failed" in ln or "error" in ln]
        state["code"] = {"branch": args.branch, "commit": commit, "imports": (where.stdout or where.stderr).strip(),
                         "rc": rc,
                         "summary": summary[-1] if summary else "(no summary)", "tail": tail(log, 40), "ok": rc == 0}
        save()
        print(f"   tests: exit {rc}, {state['code']['summary']}", flush=True)
        if rc:
            return 4

    def model_cmd(label, cfg, data_dir, households, patches=()):
        return [HARNESS / "run_asim1.py", "--example-dir", example, "--configs", cfg, "configs/common",
                "configs/resident", "--data", data_dir, "--ext", "extensions", "--households", households,
                "--out", work / label, "--split-memory", *(["--patch", *patches] if patches else []),
                *(["--spawn"] if processes_of(label) > 1 else [])]

    def compare(a: Path, b: Path) -> str:
        c = subprocess.run([sys.executable, HARNESS / "compare_asim1_runs.py", a, b], cwd=REPO, env=env,
                           capture_output=True, text=True)
        return ((c.stdout + c.stderr).strip().splitlines() or ["?"])[-1]

    if wanted("small"):
        print("== small: SANDAG's example data, in memory and flipped", flush=True)
        small_flipped = run_label("small_flipped", args.processes[0])
        small = {}
        small_cache = work / "small_cache"
        if small_cache.exists():
            shutil.rmtree(small_cache)
        for label, access in (("small_in_memory", None), (small_flipped, "flipped")):
            cfg = overlay(work / "overlays" / label, small_cache, access, args.explicit_chunk,
                          args.accessibility_chunk, processes_of(label))
            if (work / label).exists():
                shutil.rmtree(work / label)
            small[label] = run_watched(model_cmd(label, cfg, example / "data", args.small_households),
                                       work / f"{label}.log", env, args.max_hours, args.min_room_gb)
            print(f"   {label}: exit {small[label]['rc']}, {small[label]['secs']:.0f} s", flush=True)
            if interrupted([small[label]]):
                return 130
        small["ok"] = all(small[k]["rc"] == 0 for k in ("small_in_memory", small_flipped))
        if small["ok"]:
            small["compare"] = compare(work / "small_in_memory", work / small_flipped)
        else:
            small["compare"] = "not compared (a run failed)"
        state["small"] = small
        save()
        print(f"   {small['compare']}", flush=True)

    def prepare(kind) -> dict:
        """The skim files a run reads, built from the OMX files and timed, unless built before. The other kind
        is deleted first if the drive can't hold both."""
        sk = state.setdefault("skims", {})
        if sk.get(kind, {}).get("ok") and skims_path(kind).exists():
            return sk[kind]
        remove_skims(kind)  # a build stopped part way (1.x's skim cache file would look whole)
        other = "cache" if kind == "flipped" else "flipped"
        skims_gb = state.get("check", {}).get("skims_gb", 0)
        if skims_path(other).exists() and free_gb(work) < skims_gb + 10:
            print(f"   the {SKIM_NAMES[other]} deleted for room ({free_gb(work):.0f} GB free)", flush=True)
            remove_skims(other)
            if other in sk:
                sk[other].update(ok=False, deleted=True)
        print(f"== the {SKIM_NAMES[kind]}, built from the OMX files", flush=True)
        script = work / "prepare_skims.py"
        script.write_text(PREPARE, encoding="utf-8")
        access = "flipped" if kind == "flipped" else "map_once"
        cfg = overlay(work / "overlays" / f"prepare_{kind}", cache, access, args.explicit_chunk,
                      args.accessibility_chunk)
        res = run_watched([script, example, data, cfg, cache, work / f"prepare_{kind}"],
                          work / f"prepare_{kind}.log", env, 24, args.min_room_gb)
        sk[kind] = {"rc": res["rc"], "secs": res["secs"], "lowest_room_gb": res["lowest_room_gb"],
                    "gb": skims_gb_on_disk(kind), "stopped": res["stopped"],
                    "ok": res["rc"] == 0 and not res["stopped"]}
        if kind == "flipped" and skims_path(kind).exists():
            sk[kind]["files"] = len(list(skims_path(kind).glob("*.npy")))
        if not sk[kind]["ok"]:
            sk[kind]["tail"] = tail(work / f"prepare_{kind}.log")
        save()
        print(f"   exit {res['rc']}, {res['secs'] / 60:.1f} min{', ' + res['stopped'] if res['stopped'] else ''}",
              flush=True)
        return sk[kind]

    if "runs" in args.stages:
        runs = state.setdefault("runs", {})
        blocks = not args.no_logsum_blocks
        pending = []
        for label in args.runs:  # (named with the process count, from main's start)
            done = runs.get(label)
            if done and not args.again and not interrupted([done]) and done.get("logsum_blocks") == blocks:
                print(f"== full_{label}: done before, kept", flush=True)
            else:
                pending.append(label)
        # the runs whose skim files are on disk first, so they aren't built again
        pending.sort(key=lambda label: base_run(label) != "in_memory"
                     and not skims_path(SKIM_FILES[base_run(label)]).exists())
        for label in pending:
            if base_run(label) != "in_memory":
                built = prepare(SKIM_FILES[base_run(label)])
                if interrupted([built]):
                    return 130
                if not built["ok"]:
                    print(built["tail"])
                    return 5
            print(f"== full_{label}: {args.households:,} households, up to {args.max_hours:g} h", flush=True)
            access = None if base_run(label) == "in_memory" else base_run(label)
            cfg = overlay(work / "overlays" / f"full_{label}", cache, access, args.explicit_chunk,
                          args.accessibility_chunk, processes_of(label), args.whole_skims)
            if (work / f"full_{label}").exists():
                shutil.rmtree(work / f"full_{label}")
            runs[label] = run_watched(model_cmd(f"full_{label}", cfg, data, args.households,
                                                ["location_logsum_blocks"] if blocks else []),
                                      work / f"full_{label}.log", env, args.max_hours, args.min_room_gb)
            runs[label]["logsum_blocks"] = blocks
            save()
            r = runs[label]
            print(f"   exit {r['rc']}, {r['secs'] / 3600:.2f} h{', ' + r['stopped'] if r['stopped'] else ''}",
                  flush=True)
            if interrupted([r]):
                return 130

    if "compare" in args.stages:
        order = ["in_memory", "map_once", "jit", "flipped"]
        order += sorted(label for label in state.get("runs", {}) if label not in order)
        finished = [label for label in order
                    if state.get("runs", {}).get(label, {}).get("rc") == 0
                    and not state["runs"][label].get("stopped")]
        cmp = {}
        for label in finished[1:]:
            print(f"== compare {label} with {finished[0]}", flush=True)
            cmp[f"{label} against {finished[0]}"] = compare(work / f"full_{finished[0]}", work / f"full_{label}")
        for label in finished:  # a tagged run against the same run without the tag
            twin = untagged(label, args.tag)
            if twin in finished:
                print(f"== compare {label} with {twin}", flush=True)
                cmp[f"{label} against {twin}"] = compare(work / f"full_{twin}", work / f"full_{label}")
        if len(finished) < 2:
            cmp["(nothing to compare)"] = f"finished: {', '.join(finished) or 'none'}"
        state["compare"] = cmp
        save()

    print(f"\nreport: {work / 'report.md'}\n")
    print((work / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
