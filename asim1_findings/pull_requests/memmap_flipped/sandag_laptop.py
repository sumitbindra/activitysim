#!/usr/bin/env python
"""
ActivitySim 1.x on SANDAG's full-scale model (ABM3: 4,947 TAZs, 24,333 MAZs,
172 GB of skims) on this computer, with the two draft pull requests' skim
settings: ``skim_dict_factory: MemMapSkimFactory`` and ``memmap_skim_access``
``flipped`` (pull request 2), ``map_once`` (pull request 1) and ``jit`` (1.x as
it is). Your checkout isn't changed: 1.x's code is copied into the work folder
and both diffs applied to the copy.

Stages, each written to ``report.md`` in the work folder as it ends (paste it
back). A stage already done is skipped when the script is run again;
``--again`` redoes them:

1. **check**: memory, disk, the skims' size, what disk the next stages need.
   Stops here if the work folder's drive is short.
2. **code**: 1.x copied, both diffs applied; 1.x's skim tests with them.
3. **small**: SANDAG's example data (385 TAZs, 1 GB of skims), 2,000
   households: skims in memory against ``flipped``, compared table by table.
   About 25 minutes a run on 4 CPUs.
4. **skims**: the full-scale skims as 1.x reads them, built once: 1.x's skim
   cache file from the OMX files (172 GB), then the flipped files from it
   (another 172 GB).
5. **runs**: the whole model, one process, ``--households`` (10,000), with
   each of ``--runs`` (flipped, map_once, jit), one after another. A run is
   stopped after ``--max-hours`` (8), or if the room left for the processes'
   own memory falls below ``--min-room-gb`` (1.5 GB). Skims in memory can't
   run here: 1.x would need 172 GB for them.
6. **compare**: the finished runs, table by table.

Settings changed from SANDAG's for every run: shadow pricing off, the sample
size, ``memory_profile`` off (the runs are profiled here), and 1.x's chunking
in ``explicit`` mode (SANDAG's turns chunking off: "assume enough RAM"). With
explicit chunking, the steps whose tables grow with the zones work through
their choosers a number at a time: accessibility 100 origins
(``--accessibility-chunk``), the location and destination choices and
disaggregate accessibility 2,000 choosers (``--explicit-chunk``). 1.x's
chunking doesn't change results.

From the repository root, in the environment with ActivitySim 1.x's
requirements (numpy, pandas, numba, openmatrix, tables, psutil...)::

    python asim1_findings/pull_requests/memmap_flipped/sandag_laptop.py

    python asim1_findings/pull_requests/memmap_flipped/sandag_laptop.py --work D:/asim1_pr --data D:/sandag_full/data-full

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
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DIFFS = [HERE.parent / "memmap_map_once" / "memmap_map_once.diff", HERE / "memmap_flipped.diff"]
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
            try:
                for c in psutil.Process(proc.pid).children(recursive=True):
                    c.kill()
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


# --- 1.x's code with the diffs ----------------------------------------------------------------


def _leave_out(folder: str, names: list[str]) -> set[str]:
    """Compiled files, test outputs and the example models (1.x needs the files directly in
    ``activitysim/examples``, such as its manifest, but not the models)."""
    skip = {n for n in names if n in ("__pycache__", "output") or n.endswith(".pyc")}
    here = Path(folder)
    if here.name == "examples" and here.parent.name == "activitysim":
        skip |= {n for n in names if (here / n).is_dir()}
    return skip


def apply_diff(diff: str, root: Path) -> list[str]:
    """Apply a unified diff (git's) to the files under ``root``. Each hunk's old lines must be found exactly
    once; a new file is written whole. Line endings are made LF first (a Windows checkout may have CRLF)."""
    changed = []
    for part in re.split(r"^diff --git ", diff, flags=re.M)[1:]:
        path = re.search(r"^\+\+\+ b/(\S+)", part, flags=re.M).group(1)
        target = root / path
        new_file = re.search(r"^--- /dev/null", part, flags=re.M) is not None
        text = "" if new_file else target.read_text(encoding="utf-8").replace("\r\n", "\n")
        for hunk in re.split(r"\n@@ [^\n]*", part[part.index("\n@@"):])[1:]:
            lines = hunk.split("\n")[1:]
            if lines and lines[-1] == "":
                lines.pop()
            lines = [ln for ln in lines if not ln.startswith("\\ No newline")]
            old = [ln[1:] for ln in lines if ln[:1] in (" ", "-")]
            new = [ln[1:] for ln in lines if ln[:1] in (" ", "+")]
            if new_file:
                text = "\n".join(new) + "\n"
                continue
            old_text, new_text = "\n".join(old) + "\n", "\n".join(new) + "\n"
            if text.count(old_text) != 1:
                raise RuntimeError(f"{path}: a part of the diff found {text.count(old_text)} times, not once")
            text = text.replace(old_text, new_text)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        changed.append(path)
    return changed


def copy_1x(src: Path) -> list[str]:
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(REPO / "activitysim", src / "activitysim", ignore=_leave_out)
    (src / "docs" / "dev-guide").mkdir(parents=True)
    shutil.copy2(REPO / "docs" / "dev-guide" / "changes.md", src / "docs" / "dev-guide" / "changes.md")
    changed = []
    for d in DIFFS:
        changed += apply_diff(d.read_text(encoding="utf-8"), src)
    return sorted(set(changed))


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


def overlay(folder: Path, cache: Path, access: str | None, explicit_chunk: int, accessibility_chunk: int) -> Path:
    """Settings on top of SANDAG's (configs/common, configs/resident): the run's own, and with ``access``
    1.x's memory-mapped skims read that way (None: skims in memory, SANDAG's own)."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / "settings.yaml").write_text(
        "inherit_settings: True\nuse_shadow_pricing: False\nmemory_profile: False\n"
        f"chunk_training_mode: explicit\ncache_dir: {cache.as_posix()}\n", encoding="utf-8")
    if access:
        (folder / "network_los.yaml").write_text(
            f"inherit_settings: True\nskim_dict_factory: MemMapSkimFactory\nmemmap_skim_access: {access}\n",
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


def profile(out: Path) -> list[dict]:
    f = out / "asim_core_profile.csv"
    if not f.exists():
        return []
    with open(f, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(r: dict, col: str) -> float | None:
    v = r.get(col)
    return float(v) if v not in (None, "") else None


def run_row(label: str, res: dict | None, out: Path, steps: list[str]) -> str:
    if res is None:
        return f"| {label} | not run | | | | | | |"
    rows = profile(out)
    done = [r["step"] for r in rows]
    if res["rc"] == 0 and not res.get("stopped"):
        result = "finished"
    else:
        nxt = next((s for s in steps if s not in done), "?")
        result = f"{res.get('stopped') or 'failed (exit ' + str(res['rc']) + ')'}, in {nxt}"
    steps_s = sum(num(r, "wall_s") or 0 for r in rows)

    def top(col):
        vals = [(num(r, col), r["step"]) for r in rows if num(r, col) is not None]
        return f"{max(vals)[0]:,.0f} ({max(vals)[1]})" if vals else ""
    read = f"{res['disk_read_gb']:,.0f}" if res.get("disk_read_gb") is not None else ""
    return (f"| {label} | {result} | {len(done)} | {steps_s:,.0f} s ({steps_s / 3600:.1f} h) | {top('anon_peak_mb')} "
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
                  f"origins, location choices {args.explicit_chunk} choosers", ""]
        if c.get("short"):
            lines += [f"**Not enough disk:** {c['short']}", ""]
    code = state.get("code")
    if code:
        lines += ["## 1.x with the diffs", "", f"- changed: {', '.join(code['changed'])}",
                  f"- imported from `{code['imports']}`", f"- tests: exit {code['rc']}, {code['summary']}", ""]
        if code["rc"]:
            lines += ["```", code["tail"], "```", ""]
    small = state.get("small")
    if small:
        lines += ["## Small: SANDAG's example data, 2,000 households", "",
                  "| run | exit | time | own memory, highest MB | working set, highest MB |", "|---|---|---|---|---|"]
        for label in ("small_in_memory", "small_flipped"):
            r = small.get(label)
            if r:
                rows = profile(work / label)
                own = max((num(x, "anon_peak_mb") or 0 for x in rows), default=0)
                ws = max((num(x, "peak_mb") or 0 for x in rows), default=0)
                lines.append(f"| {label} | {r['rc']} | {r['secs']:.0f} s | {own:,.0f} | {ws:,.0f} |")
        lines += ["", f"flipped against in memory: {small.get('compare', '(not compared)')}", ""]
    sk = state.get("skims")
    if sk:
        lines += ["## Full-scale skims, built once", "",
                  f"- 1.x's skim cache file: {sk.get('cache_secs', 0) / 60:.1f} min, {sk.get('cache_gb', 0):.0f} GB "
                  f"(exit {sk.get('cache_rc')})",
                  f"- flipped files from it: {sk.get('flipped_secs', 0) / 60:.1f} min, {sk.get('flipped_gb', 0):.0f} GB, "
                  f"{sk.get('flipped_files', 0)} files (exit {sk.get('flipped_rc')})",
                  f"- lowest room for own memory while building: {sk.get('lowest_room_gb', 0):.1f} GB", ""]
    runs = state.get("runs", {})
    if runs:
        lines += ["## Whole model, full scale", "",
                  "Own memory: the process's private bytes (Windows) or anonymous memory (Linux), the highest of any "
                  "step. Working set: with the skim pages mapped. Room: for the processes' own memory, the lowest. "
                  "Disk read: all drives, during the run.", "",
                  "| skims | result | steps done | steps' time | own memory, highest MB (step) "
                  "| working set, highest MB (step) | room, lowest GB | disk read GB |",
                  "|---|---|---|---|---|---|---|---|"]
        for label in args.runs:
            lines.append(run_row(label, runs.get(label), work / f"full_{label}", steps))
        lines += ["", "Steps' time, seconds:", "", "| step | " + " | ".join(args.runs) + " |",
                  "|---|" + "---|" * len(args.runs)]
        by_run = {label: {r["step"]: num(r, "wall_s") for r in profile(work / f"full_{label}")} for label in args.runs}
        for s in steps:
            vals = [by_run[label].get(s) for label in args.runs]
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
    p.add_argument("--example-dir", default=default_example(),
                   help="clone of ActivitySim/sandag-abm3-example (configs/common, configs/resident, data, extensions)")
    p.add_argument("--data", default="C:/sandag_full/data-full", help="the full-scale data folder")
    p.add_argument("--work", default=None,
                   help="for 1.x's copy, the skim files (about 345 GB) and the runs (default: next to --data, "
                        "asim1_pr); a local SSD")
    p.add_argument("--households", type=int, default=10000)
    p.add_argument("--runs", nargs="+", default=FULL_RUNS, choices=FULL_RUNS + ["in_memory"],
                   help="the full-scale runs, in this order (in_memory needs memory for all the skims)")
    p.add_argument("--max-hours", type=float, default=8.0, help="a full-scale run is stopped after this long")
    p.add_argument("--min-room-gb", type=float, default=1.5,
                   help="a run is stopped when the room for the processes' own memory falls below this")
    p.add_argument("--explicit-chunk", type=int, default=2000)
    p.add_argument("--accessibility-chunk", type=int, default=100)
    p.add_argument("--small-households", type=int, default=2000)
    p.add_argument("--stages", nargs="+", default=["check", "code", "small", "skims", "runs", "compare"])
    p.add_argument("--again", action="store_true", help="redo stages and runs already done")
    p.add_argument("--force", action="store_true", help="go on even if the disk check finds too little room")
    args = p.parse_args(argv)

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

    for need in (example / "configs" / "resident" / "settings.yaml", data):
        if not need.exists():
            print(f"not found: {need}")
            return 2

    if wanted("check"):
        print("== check", flush=True)
        skims_gb, n, zones = omx_size(example, data)
        flipped = cache / "flipped_taz"
        need = 0.0
        if skims_gb is not None:
            if not (cache / "cached_taz.mmap").exists():
                need += skims_gb
            if not (flipped.exists() and any(flipped.glob("*.npy"))):
                need += skims_gb
        need += 10  # the runs' outputs and saved steps
        free = free_gb(work)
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
        print(f"   {free:.0f} GB free, {need:.0f} GB needed; skims {skims_gb or 0:.0f} GB", flush=True)
        if state["check"].get("short") and not args.force:
            print("   " + state["check"]["short"])
            return 3

    env = env_for(src)
    if wanted("code") or not src.exists():
        print("== code: 1.x copied, the diffs applied, its skim tests", flush=True)
        changed = copy_1x(src)
        where = subprocess.run([sys.executable, "-c", "import activitysim; print(activitysim.__file__)"],
                               env=env, cwd=work, capture_output=True, text=True)
        log = work / "tests.log"
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            rc = subprocess.call([sys.executable, "-m", "pytest", *TESTS, "-q", "-p", "no:cacheprovider"],
                                 cwd=src, env=env, stdout=f, stderr=subprocess.STDOUT)
        summary = [ln for ln in tail(log, 5).splitlines() if "passed" in ln or "failed" in ln or "error" in ln]
        state["code"] = {"changed": changed, "imports": (where.stdout or where.stderr).strip(), "rc": rc,
                         "summary": summary[-1] if summary else "(no summary)", "tail": tail(log, 40), "ok": rc == 0}
        save()
        print(f"   tests: exit {rc}, {state['code']['summary']}", flush=True)
        if rc:
            return 4

    def model_cmd(label, cfg, data_dir, households):
        return [HARNESS / "run_asim1.py", "--example-dir", example, "--configs", cfg, "configs/common",
                "configs/resident", "--data", data_dir, "--ext", "extensions", "--households", households,
                "--out", work / label, "--split-memory"]

    def compare(a: Path, b: Path) -> str:
        c = subprocess.run([sys.executable, HARNESS / "compare_asim1_runs.py", a, b], cwd=REPO, env=env,
                           capture_output=True, text=True)
        return ((c.stdout + c.stderr).strip().splitlines() or ["?"])[-1]

    if wanted("small"):
        print("== small: SANDAG's example data, in memory and flipped", flush=True)
        small = {}
        small_cache = work / "small_cache"
        if small_cache.exists():
            shutil.rmtree(small_cache)
        for label, access in (("small_in_memory", None), ("small_flipped", "flipped")):
            cfg = overlay(work / "overlays" / label, small_cache, access, args.explicit_chunk,
                          args.accessibility_chunk)
            if (work / label).exists():
                shutil.rmtree(work / label)
            small[label] = run_watched(model_cmd(label, cfg, example / "data", args.small_households),
                                       work / f"{label}.log", env, args.max_hours, args.min_room_gb)
            print(f"   {label}: exit {small[label]['rc']}, {small[label]['secs']:.0f} s", flush=True)
            if interrupted([small[label]]):
                return 130
        small["ok"] = all(small[k]["rc"] == 0 for k in ("small_in_memory", "small_flipped"))
        if small["ok"]:
            small["compare"] = compare(work / "small_in_memory", work / "small_flipped")
        else:
            small["compare"] = "not compared (a run failed)"
        state["small"] = small
        save()
        print(f"   {small['compare']}", flush=True)

    if wanted("skims"):
        print("== skims: 1.x's skim cache file, then the flipped files", flush=True)
        script = work / "prepare_skims.py"
        script.write_text(PREPARE, encoding="utf-8")
        sk = {}
        lowest = []
        for what, access in (("cache", "map_once"), ("flipped", "flipped")):
            cfg = overlay(work / "overlays" / f"prepare_{access}", cache, access, args.explicit_chunk,
                          args.accessibility_chunk)
            res = run_watched([script, example, data, cfg, cache, work / f"prepare_{access}"],
                              work / f"prepare_{what}.log", env, 24, args.min_room_gb)
            sk[f"{what}_rc"], sk[f"{what}_secs"] = res["rc"], res["secs"]
            lowest.append(res["lowest_room_gb"])
            print(f"   {what}: exit {res['rc']}, {res['secs'] / 60:.1f} min", flush=True)
            if interrupted([res]):
                return 130
            if res["rc"]:
                sk[f"{what}_tail"] = tail(work / f"prepare_{what}.log")
                break
        sk["cache_gb"] = (cache / "cached_taz.mmap").stat().st_size / GB if (cache / "cached_taz.mmap").exists() else 0
        sk["flipped_gb"] = folder_gb(cache / "flipped_taz")
        sk["flipped_files"] = len(list((cache / "flipped_taz").glob("*.npy"))) if (cache / "flipped_taz").exists() else 0
        sk["lowest_room_gb"] = min(lowest)
        sk["ok"] = not (sk.get("cache_rc") or sk.get("flipped_rc"))
        state["skims"] = sk
        save()
        if sk.get("cache_rc") or sk.get("flipped_rc"):
            print(tail(work / "prepare_cache.log" if sk.get("cache_rc") else work / "prepare_flipped.log"))
            return 5

    if "runs" in args.stages:
        runs = state.setdefault("runs", {})
        for label in args.runs:
            done = runs.get(label)
            if done and not args.again and not interrupted([done]):
                print(f"== full_{label}: done before, kept", flush=True)
                continue
            print(f"== full_{label}: {args.households:,} households, up to {args.max_hours:g} h", flush=True)
            cfg = overlay(work / "overlays" / f"full_{label}", cache, None if label == "in_memory" else label,
                          args.explicit_chunk, args.accessibility_chunk)
            if (work / f"full_{label}").exists():
                shutil.rmtree(work / f"full_{label}")
            runs[label] = run_watched(model_cmd(f"full_{label}", cfg, data, args.households),
                                      work / f"full_{label}.log", env, args.max_hours, args.min_room_gb)
            save()
            r = runs[label]
            print(f"   exit {r['rc']}, {r['secs'] / 3600:.2f} h{', ' + r['stopped'] if r['stopped'] else ''}",
                  flush=True)
            if interrupted([r]):
                return 130

    if "compare" in args.stages:
        finished = [label for label in ["in_memory", "map_once", "jit", "flipped"]
                    if state.get("runs", {}).get(label, {}).get("rc") == 0
                    and not state["runs"][label].get("stopped")]
        cmp = {}
        for label in finished[1:]:
            print(f"== compare {label} with {finished[0]}", flush=True)
            cmp[f"{label} against {finished[0]}"] = compare(work / f"full_{finished[0]}", work / f"full_{label}")
        if len(finished) < 2:
            cmp["(nothing to compare)"] = f"finished: {', '.join(finished) or 'none'}"
        state["compare"] = cmp
        save()

    print(f"\nreport: {work / 'report.md'}\n")
    print((work / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
