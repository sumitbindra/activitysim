#!/usr/bin/env python
"""
SANDAG's full-scale model (ABM3) in asim_core, at a ladder of household
samples: time and memory per step, default skims against flipped, one
process against several (--processes).

Each run (a rung) goes in its own process (the child). The parent watches it:
if the room left for the processes' own memory falls below
--min-available-gb (1.5 GB), it stops the child, because Windows pages to
disk rather than failing. The room, on Windows: the memory available when
the run started, less what the system's commit charge (every process's
private memory, each page once) has grown by since. Memory-mapped skim
pages aren't counted against it: they are pages of a file, which Windows
drops when memory is short, however many processes have them mapped.
Elsewhere: the available memory (Linux counts the page cache in it).

    python probes/sandag_full/run_scale.py --households 1000 --skims default
    python probes/sandag_full/run_scale.py --report        # rewrite scale_report.md only

The child runs every step of SANDAG's model list from the input files
(``Runner(save_outputs=False)``), on asim_core's skim cache built from the
example's network_los.yaml (reused, never imported here: see --work).
The only settings changed from SANDAG's: shadow pricing off (kept with
--shadow-pricing) and the sample size (an overlay settings.yaml with ``inherit_settings: True``). One thread
per process. With ``--processes N``: SANDAG's own multiprocess groups
(``configs/resident/settings_mp.yaml``), every group in N processes, run by
asim_core's ``run_in_groups``.

    python probes/sandag_full/run_scale.py --households 100000 --skims flipped --processes 4

Each run is appended to scale_results.json and scale_report.md is rewritten
(both next to this file). The run's output files are measured, then deleted.

Disk reads are the drives' own counters (all drives, the whole system), per
step, per group run in processes, and in the memory trace: they count the
memory-mapped skim pages read, which a process's own I/O counters leave out
on Windows, and anything else reading at the time.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HARNESS = REPO / "asim_core" / "harness"
RESULTS = HERE / "scale_results.json"
REPORT = HERE / "scale_report.md"
REGION_HOUSEHOLDS = 1_276_883
MB = 1024.0 * 1024.0
GB = 1024.0 * MB


def disk_read_mb() -> float | None:
    """MB read from all drives since the system started, by the drives' own counters (None where there are
    none): memory-mapped skim pages included, and anything else reading at the time."""
    import psutil

    try:
        c = psutil.disk_io_counters()
    except (OSError, RuntimeError):
        return None
    return None if c is None else c.read_bytes / MB


_PERFORMANCE_INFO = None


def commit_mb() -> float | None:
    """The system's commit charge, MB: every process's private memory, each page once, in memory or in the page
    file (Windows' GetPerformanceInfo; None elsewhere). Memory-mapped file pages, the skims', aren't in it."""
    global _PERFORMANCE_INFO
    if sys.platform != "win32":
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
        except (OSError, AttributeError):  # the stop rule then goes by available memory alone
            return None
        fn.argtypes = [ctypes.POINTER(PerformanceInformation), ctypes.c_uint32]
        fn.restype = ctypes.c_int
        _PERFORMANCE_INFO = fn, PerformanceInformation()
    fn, info = _PERFORMANCE_INFO
    info.cb = ctypes.sizeof(info)
    if not fn(ctypes.byref(info), info.cb):
        return None
    return info.CommitTotal * info.PageSize / MB


def read_since(start: float | None) -> float | None:
    now = disk_read_mb()
    return None if start is None or now is None else now - start


def read_text(e: dict) -> str:
    """', read 12.3 GB (45 MB/s)' for a step or group event that recorded its disk reads, else ''."""
    mb = e.get("disk_read_mb")
    if mb is None:
        return ""
    return f", read {mb / 1024:,.1f} GB ({mb / e['wall_s']:,.0f} MB/s)" if e.get("wall_s") else \
        f", read {mb / 1024:,.1f} GB"


def default_example() -> Path:
    return Path(os.environ.get("SANDAG_EXAMPLE", "C:/sandag_full/sandag-abm3-example"))


def common_args(p):
    p.add_argument("--example-dir", default=str(default_example()),
                   help="clone of ActivitySim/sandag-abm3-example at 68b23d4 (configs/common, configs/resident)")
    p.add_argument("--data", default="C:/sandag_full/data-full", help="the full-scale data folder (data-full)")
    p.add_argument("--work", default=str(HERE / "work"),
                   help="the probe's work folder: the skim cache is <work>/cache/asim_core_taz_<fingerprint> "
                        "(on the laptop, a junction to <work>/skims, the probe's skim file); runs go in "
                        "<work>/scale_runs")
    p.add_argument("--households", type=int, help="households sample size (0: the whole region)")
    p.add_argument("--processes", type=int, default=1,
                   help="worker processes for SANDAG's multiprocess groups (1: the model in one process)")
    p.add_argument("--skims", choices=list(SKIM_SEAMS), default="default")
    p.add_argument("--shadow-pricing", action="store_true",
                   help="keep SANDAG's shadow pricing (its own settings); without it, shadow pricing is off")


# --- the child: one run -------------------------------------------------------------------------


def child(args) -> int:
    sys.path.insert(0, str(HARNESS))
    import _threads

    _threads.limit_from_argv([])  # one thread, the harness's default (before NumPy loads)
    sys.path.insert(0, str(REPO / "asim_core" / "src"))
    import psutil

    from asim_core.model import build_steps
    from asim_core.profiler import Profiler
    from asim_core.runner import Runner
    from asim_core.seams import Engine
    from asim_core.skims import fingerprint, omx_files_from_settings, prepare_skims_from_settings
    from asim_core.spec.legacy import load_top_settings, read_settings
    from asim_core.store import Store

    run_dir = Path(args.run_dir)
    events = Path(args.events)
    if args.stack_every:  # where the child is, every so often, into its log (a diagnosis aid)
        import faulthandler

        faulthandler.dump_traceback_later(args.stack_every, repeat=True)

    def event(**kw):
        kw["t"] = time.strftime("%H:%M:%S")
        with open(events, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, default=str) + "\n")

    example = Path(args.example_dir)
    overlay = run_dir / "overlay"
    overlay.mkdir(parents=True, exist_ok=True)
    text = f"inherit_settings: True\nhouseholds_sample_size: {args.households}\n"
    if not args.shadow_pricing:
        text += "use_shadow_pricing: False\n"
    if args.processes > 1:  # SANDAG's own groups, every one in this many processes
        import yaml

        mp = yaml.safe_load((example / "configs" / "resident" / "settings_mp.yaml").read_text(encoding="utf-8"))
        groups_mp = [{k: v for k, v in e.items() if k != "num_processes"} for e in mp["multiprocess_steps"]]
        text += yaml.safe_dump({"multiprocess": True, "num_processes": args.processes, "fail_fast": True,
                                "multiprocess_steps": groups_mp}, sort_keys=False)
    (overlay / "settings.yaml").write_text(text, encoding="utf-8")
    configs = [overlay, example / "configs" / "common", example / "configs" / "resident"]
    data_dirs = [Path(args.data)]
    settings = load_top_settings(configs)
    steps = list(settings["models"])
    seams = dict(SKIM_SEAMS[args.skims])

    t0 = time.perf_counter()
    # the skim cache must already exist: never import 172 GB here
    los = read_settings(configs, "network_los.yaml")
    fp = fingerprint(omx_files_from_settings(configs, data_dirs), "float32", "omx",
                     (los.get("skim_time_periods") or {}).get("labels"))
    cache = Path(args.work) / "cache" / f"asim_core_taz_{fp}"
    if not (cache / "skims.json").exists():
        event(kind="error", step="(skims)", error=f"no skim cache at {cache}; build it first (not done here)")
        return 4
    skims = prepare_skims_from_settings(configs, data_dirs, Path(args.work), read_skim_cache=True)
    if Path(skims.taz.path).resolve() != cache.resolve():
        event(kind="error", step="(skims)", error=f"skims prepared at {skims.taz.path}, not {cache}")
        return 4
    skims_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    not_built: dict[str, str] = {}
    components = {c.name: c for c in build_steps(configs, data_dirs, args.households, not_built)}
    build_s = time.perf_counter() - t1
    missing = [s for s in steps if s not in components]
    if missing:
        event(kind="error", step="(build)", error=f"steps asim_core can't build: "
                                                   f"{ {s: not_built.get(s, 'not ported') for s in missing} }")
        return 5
    flipped_dir = Path(skims.taz.path) / "flipped"
    flipped_before = {p.name for p in flipped_dir.glob("*.npy")} if flipped_dir.exists() else set()
    event(kind="ready", skims_s=skims_s, build_s=build_s, steps=len(steps), mazs=len(skims.zone_ids),
          tazs=int(skims.taz.shape[1]), skim_cache=str(cache))

    class StepLog(Profiler):
        """The Profiler's records, plus the system's lowest available memory, and a line per step."""

        def step(self, name, mode="computed"):
            from contextlib import contextmanager

            @contextmanager
            def wrapped():
                lowest = [psutil.virtual_memory().available]
                stop = threading.Event()

                def watch():
                    while not stop.wait(0.05):
                        lowest[0] = min(lowest[0], psutil.virtual_memory().available)

                th = threading.Thread(target=watch, daemon=True)
                event(kind="start", step=name)
                th.start()
                n = len(self.records)
                d0 = disk_read_mb()
                try:
                    with Profiler.step(self, name, mode):
                        yield
                finally:
                    read = read_since(d0)
                    stop.set()
                    th.join()
                    lowest[0] = min(lowest[0], psutil.virtual_memory().available)
                    if len(self.records) > n:
                        r = self.records[-1]
                        # a step's own counts (e.g. trip_destination's failed trips), as it left them
                        st = (components[name].info or {}).get("stats") if name in components else None
                        stats = json.loads(json.dumps(st, default=str)) if isinstance(st, dict) else None
                        event(kind="step", step=name, wall_s=r.wall_s, cpu_s=r.cpu_s, own_peak_mb=r.anon_peak_mb,
                              process_peak_mb=r.peak_mb, min_available_mb=lowest[0] / MB, disk_read_mb=read,
                              stats=stats)
                        if name == "trip_destination" and stats and stats.get("failed"):
                            save_failed_trips()

            return wrapped()

    store = Store()

    def save_failed_trips():
        """The trips that failed in trip_destination, and their tours' other trips, to <work>/scale_runs."""
        try:
            trips = store["trips"].to_pandas()
            bad = trips[trips["failed"].astype(bool)]
            out = trips[trips["tour_id"].isin(bad["tour_id"])].sort_values(["tour_id", "outbound", "trip_num"],
                                                                            ascending=[True, False, True])
            out.to_csv(events.with_name(events.name.replace(".events.jsonl", ".failed_trips.csv")))
        except Exception as err:  # noqa: BLE001 - a diagnosis aid only
            event(kind="note", note=f"failed trips not saved: {err}")

    base_seed = int(settings.get("rng_base_seed") or 0)
    run_t0 = time.perf_counter()
    try:
        if args.processes > 1:
            store = run_groups(args, configs, data_dirs, skims, seams, base_seed, components, steps, settings,
                               StepLog(split_memory=True), event, run_dir)
        else:
            runner = Runner([components[s] for s in steps], run_dir / "run", base_seed=base_seed,
                            save_outputs=False, engine=Engine(seams), skims=skims, output_dir=run_dir / "output")
            runner.run(steps, store, StepLog(split_memory=True), start_note="input files only; every step computed")
    except BaseException as err:  # noqa: BLE001
        event(kind="error", error=f"{type(err).__name__}: {err}", traceback=traceback.format_exc())
        return 3
    run_s = time.perf_counter() - run_t0
    rows = {t: len(store[t]) for t in ("households", "persons", "tours", "trips", "vehicles") if t in store}
    built = sorted({p.name for p in flipped_dir.glob("*.npy")} - flipped_before) if flipped_dir.exists() else []
    event(kind="done", rows=rows, run_s=run_s, processes=args.processes, declared_skims=len(getattr(skims, "declared", None) or getattr(skims.taz, "declared", None) or ()),
          flipped_built=built,
          flipped_gb=sum(p.stat().st_size for p in flipped_dir.glob("*.npy")) / GB if flipped_dir.exists() else 0)
    return 0


def run_groups(args, configs, data_dirs, skims, seams, base_seed, components, steps, settings, profiler, event,
               run_dir):
    """The model in SANDAG's multiprocess groups. The main process's steps are logged as they run (the
    profiler); a group run in processes as it ends: each step's slowest process, and its CPU and own memory
    summed over the processes (they run at the same time)."""
    import psutil

    from asim_core.multiprocess import ModelFiles, plan_groups, run_in_groups
    from asim_core.seams import Engine
    from asim_core.store import Store

    groups = plan_groups(settings, steps)
    model = ModelFiles(tuple(str(c) for c in configs), tuple(str(d) for d in data_dirs), str(skims.path),
                       tuple(sorted(seams.items())), base_seed, args.households)
    lowest = [float("inf")]
    stop = threading.Event()
    group_disk0: dict[str, float | None] = {}
    group_read: dict[str, float | None] = {}  # every group's disk reads (all its processes together)

    def watch():  # the system's lowest available memory while a group runs in processes
        while not stop.wait(0.05):
            lowest[0] = min(lowest[0], psutil.virtual_memory().available)

    def on_group(g, timing):
        if timing is None:
            group_disk0[g.name] = disk_read_mb()
        else:
            group_read[g.name] = read_since(group_disk0.get(g.name))
        if not g.sliced or g.num_processes < 2:
            return
        if timing is None:
            lowest[0] = psutil.virtual_memory().available
            event(kind="start", step=g.name)
            return
        if not timing["process_steps"]:  # run in the main process (split by zones): its steps were logged
            return
        event(kind="group", group=g.name, wall_s=timing["wall_s"], processes=g.num_processes,
              process_wall_s=timing["process_wall_s"], process_own_peak_mb=timing["process_own_peak_mb"],
              min_available_mb=lowest[0] / MB, disk_read_mb=group_read[g.name])
        by_step: dict[str, list] = {}
        for prof in timing["process_steps"]:
            for r in prof:
                by_step.setdefault(r["step"], []).append(r)
        for name, rs in by_step.items():
            event(kind="step", step=name, group=g.name, wall_s=max(r["wall_s"] for r in rs),
                  cpu_s=sum(r["cpu_s"] for r in rs), own_peak_mb=sum(r["own_peak_mb"] or 0 for r in rs),
                  process_peak_mb=sum(r["peak_mb"] or 0 for r in rs), min_available_mb=lowest[0] / MB,
                  processes=len(rs), process_wall_s=[round(r["wall_s"], 1) for r in rs], stats=None)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        store, _, timings = run_in_groups(groups, components, model, Store(), run_dir, skims, Engine(seams), profiler,
                                          save_outputs=False, on_group=on_group)
    finally:
        stop.set()
        th.join()
    event(kind="groups", groups=[{**{k: t[k] for k in ("group", "where", "wall_s", "process_wall_s",
                                                       "process_own_peak_mb")},
                                  "disk_read_mb": group_read.get(t["group"])} for t in timings])
    return store


# --- the parent: watch, measure, record ---------------------------------------------------------


def keep_awake(on: bool):
    if sys.platform == "win32":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def load_results() -> list[dict]:
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []


def hh(n: int) -> int:
    return REGION_HOUSEHOLDS if n == 0 else n


# --skims: the asim_core options each choice runs with
SKIM_SEAMS = {
    "default": {},
    "flipped": {"skim_access": "flipped"},
    "flipped_prefetch": {"skim_access": "flipped_prefetch"},  # each batch's pages asked for at once first
}  # (flipped_sorted, in earlier runs: flipped with trip destination's logsums in the skim files' order, removed)


def procs(r) -> int:
    return r.get("processes") or 1


def project(results, households, skims, processes=1):
    """Peak process memory (MB) and steps' time (s) for this rung, straight from the two largest finished
    rungs below it with the same skims (the default's, if flipped has fewer than two) and processes."""
    for which in (skims, "default"):
        done = sorted({hh(r["households"]): r for r in results
                       if r["status"] == "finished" and r["skims"] == which and procs(r) == processes
                       and hh(r["households"]) < hh(households)}.items())
        if len(done) >= 2:
            (x0, a), (x1, b) = done[-2], done[-1]
            x = hh(households)

            def line(k):
                return a[k] + (b[k] - a[k]) * (x - x0) / (x1 - x0)

            return {"from": [x0, x1], "skims": which, "process_peak_mb": line("process_peak_mb"),
                    "own_peak_mb": line("own_peak_mb"), "steps_s": line("steps_s")}
    return None


def parent(args) -> int:
    import psutil

    work = Path(args.work)
    label = f"{args.households or 'all'}_{args.skims}" + (f"_p{args.processes}" if args.processes > 1 else "")
    runs = work / "scale_runs"
    run_dir = runs / label
    events = runs / f"{label}.events.jsonl"
    if not args.recover:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        events.unlink(missing_ok=True)
    log = runs / f"{label}.log"

    results = load_results()
    proj = project(results, args.households, args.skims, args.processes)
    slower = [r for r in results if r["skims"] == args.skims and r["status"].startswith("stopped: over")
              and procs(r) == args.processes and hh(r["households"]) < hh(args.households)]
    if slower and not args.force and not args.recover:  # a smaller sample already ran past the time limit
        print(f"{label}: not started: {hh(slower[0]['households']):,} households with {args.skims} skims "
              f"already {slower[0]['status']}")
        return 6
    if proj:
        print(f"projection from {proj['from']} ({proj['skims']}): process peak "
              f"{proj['process_peak_mb'] / 1024:.1f} GB, own {proj['own_peak_mb'] / 1024:.1f} GB, "
              f"steps {proj['steps_s'] / 3600:.2f} h")
        # own memory: the process's working set also holds skim pages, which fill whatever memory is free
        if (proj["own_peak_mb"] > args.max_projected_gb * 1024 or proj["steps_s"] > args.max_projected_h * 3600) \
                and not args.force:
            print("over the limits: not started (--force to run anyway)")
            return 6
    battery = psutil.sensors_battery()
    disk_free = shutil.disk_usage(work).free / GB
    print(f"{time.strftime('%H:%M:%S')} {label}: start; plugged in: {None if battery is None else battery.power_plugged}; "
          f"{disk_free:.1f} GB free on the work drive; {psutil.virtual_memory().available / GB:.1f} GB available")

    if args.recover:  # the watching parent was lost: record the run from the child's events
        class proc:  # noqa: N801
            returncode = 0
        started, t0, killed, trace = "(recovered)", time.perf_counter(), False, []
        disk0 = None
        timed_out = False
        lowest = lowest_room = float("nan")
        tree_own_peak = None
    else:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--households", str(args.households),
               "--skims", args.skims, "--example-dir", args.example_dir, "--data", args.data, "--work", str(work),
               "--run-dir", str(run_dir), "--events", str(events), "--stack-every", str(args.stack_every),
               "--processes", str(args.processes), *(["--shadow-pricing"] if args.shadow_pricing else [])]
        keep_awake(True)
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        t0 = time.perf_counter()
        disk0 = disk_read_mb()
        lowest = psutil.virtual_memory().available
        # the room for the processes' own memory: what's available now, less what the commit charge grows by
        room0, commit0 = lowest, commit_mb()
        lowest_room = room0
        killed = False
        timed_out = False
        seen = 0
        tree_own_peak = 0  # the child's and its worker processes' private bytes together, at most
        with open(log, "w", encoding="utf-8") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(REPO))
            child_proc = psutil.Process(proc.pid)
            # the child's memory every few seconds: working set, private bytes, system available; and the MB read
            # from all drives since the start
            trace = []
            last_trace = 0.0
            try:
                while proc.poll() is None:
                    time.sleep(0.25)
                    avail = psutil.virtual_memory().available
                    lowest = min(lowest, avail)
                    now = time.perf_counter() - t0
                    try:  # the child and its own children (a venv's python.exe is a launcher for the real one)
                        procs = [child_proc] + child_proc.children(recursive=True)
                        mis = [q.memory_info() for q in procs]
                        # (working sets added up count the skim pages several processes share once per process)
                        ws = sum(m.rss for m in mis)
                        own_now = sum(getattr(m, "private", m.rss) for m in mis)
                    except psutil.Error:
                        ws = own_now = 0
                    tree_own_peak = max(tree_own_peak, own_now)
                    # The room for the processes' own memory. Windows: what was available at the start, less the
                    # commit charge's growth (any process's private memory, each page once; it pages out only
                    # when that doesn't fit). The skim pages the processes have mapped aren't in it: Windows
                    # drops them when memory is short, without writing them to the page file. Elsewhere: the
                    # available memory (Linux counts the page cache, mapped skim pages included).
                    commit = commit_mb()
                    room = avail if commit is None or commit0 is None else room0 - (commit - commit0) * MB
                    lowest_room = min(lowest_room, room)
                    if now - last_trace >= args.trace_s or room < args.min_available_gb * GB:
                        sample = {"s": round(now, 1), "working_set_mb": round(ws / MB), "own_mb": round(own_now / MB),
                                  "available_mb": round(avail / MB), "room_mb": round(room / MB)}
                        if commit is not None:
                            sample["commit_mb"] = round(commit)
                        read = read_since(disk0)
                        if read is not None:
                            sample["disk_read_mb"] = round(read)
                        trace.append(sample)
                        if args.verbose_trace:
                            print(f"    {sample}", flush=True)
                        last_trace = now
                    if now > args.max_hours * 3600:  # never past the time limit unasked
                        timed_out = True
                        for c in psutil.Process(proc.pid).children(recursive=True):
                            c.kill()
                        proc.kill()
                        proc.wait()
                        break
                    if room < args.min_available_gb * GB:
                        killed = True
                        for c in psutil.Process(proc.pid).children(recursive=True):
                            c.kill()
                        proc.kill()
                        proc.wait()
                        break
                    evs = read_events(events)
                    for e in evs[seen:]:  # a line per step as it goes
                        if e["kind"] == "step":
                            where = (f" (slowest of {e['processes']} processes: {e['process_wall_s']})"
                                     if e.get("processes") else "")
                            print(f"  {e['t']} {e['step']}: {e['wall_s']:.1f} s{where}, own {e['own_peak_mb'] or 0:,.0f} "
                                  f"MB, process {e['process_peak_mb'] or 0:,.0f} MB, lowest available "
                                  f"{e['min_available_mb'] / 1024:.1f} GB{read_text(e)}", flush=True)
                        elif e["kind"] == "group":
                            print(f"  {e['t']} {e['group']} in {e['processes']} processes: {e['wall_s']:.1f} s "
                                  f"(each {', '.join(f'{w:.0f}' for w in e['process_wall_s'])} s; own peak MB "
                                  f"{', '.join(f'{m or 0:,.0f}' for m in e['process_own_peak_mb'])})"
                                  f"{read_text(e)}", flush=True)
                        elif e["kind"] == "ready":
                            print(f"  {e['t']} ready: skims {e['skims_s']:.1f} s, steps built {e['build_s']:.1f} s; "
                                  f"{e['mazs']:,} MAZs, {e['tazs']:,} TAZs, {e['steps']} steps", flush=True)
                        elif e["kind"] == "error":
                            print(f"  {e['t']} error: {e['error']}", flush=True)
                    seen = len(evs)
            finally:
                keep_awake(False)
    elapsed = time.perf_counter() - t0
    evs = read_events(events)
    if args.recover and evs:  # elapsed from the events' clock times
        h0, h1 = (time.strptime(evs[i]["t"], "%H:%M:%S") for i in (0, -1))
        elapsed = ((h1.tm_hour - h0.tm_hour) * 3600 + (h1.tm_min - h0.tm_min) * 60 + h1.tm_sec - h0.tm_sec) % 86400
    step_rows = [e for e in evs if e["kind"] == "step"]
    started_steps = [e["step"] for e in evs if e["kind"] == "start"]
    ready = next((e for e in evs if e["kind"] == "ready"), {})
    done = next((e for e in evs if e["kind"] == "done"), None)
    error = next((e for e in evs if e["kind"] == "error"), None)
    last = started_steps[-1] if started_steps else None
    if timed_out:
        status = f"stopped: over {args.max_hours:g} h in {last}"
    elif killed:
        status = f"stopped: out of memory in {last}"
    elif done is not None and proc.returncode == 0:
        status = "finished"
    elif error is not None:
        status = f"failed in {error.get('step') or last}"
    else:
        status = f"failed in {last} (exit code {proc.returncode}, no error recorded)"

    outputs = {}
    out_dir = run_dir / "output" if args.processes == 1 else run_dir / "run" / "output"
    if out_dir.exists():
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                outputs[str(p.relative_to(out_dir)).replace("\\", "/")] = p.stat().st_size / MB

    def top(key):
        rows = [r for r in step_rows if r.get(key) is not None]
        return max(rows, key=lambda r: r[key]) if rows else {}

    own, procpk = top("own_peak_mb"), top("process_peak_mb")
    low = min(step_rows, key=lambda r: r["min_available_mb"]) if step_rows else {}
    rec = {
        "label": label, "households": args.households, "skims": args.skims, "processes": args.processes,
        "status": status, "started": started, "elapsed_s": round(elapsed, 1),
        "skims_s": ready.get("skims_s"), "build_s": ready.get("build_s"),
        # several processes: the groups' wall time (workers' start, tables split and put back included)
        "steps_s": (done or {}).get("run_s") if args.processes > 1 and done else sum(r["wall_s"] for r in step_rows),
        "cpu_s": sum(r["cpu_s"] for r in step_rows),
        "all_processes_own_peak_mb": None if tree_own_peak is None else tree_own_peak / MB,
        "groups": next((e["groups"] for e in evs if e["kind"] == "groups"), None),
        "steps_done": len(step_rows),
        "own_peak_mb": own.get("own_peak_mb"), "own_peak_step": own.get("step"),
        "process_peak_mb": procpk.get("process_peak_mb"), "process_peak_step": procpk.get("step"),
        "min_available_mb": min(x for x in (low.get("min_available_mb"), lowest / MB) if x is not None and x == x),
        "min_available_step": low.get("step"),
        "min_room_mb": None if args.recover else lowest_room / MB,  # the stopping rule's (see the parent)
        "rows": (done or {}).get("rows"), "declared_skims": (done or {}).get("declared_skims"),
        "flipped_built": (done or {}).get("flipped_built"), "flipped_gb": (done or {}).get("flipped_gb"),
        "output_mb": sum(outputs.values()), "outputs": outputs,
        "error": None if error is None else error.get("error"),
        "traceback": None if error is None else error.get("traceback"),
        "disk_read_mb": read_since(disk0),  # all drives, from the child's start to its end
        "projection": proj, "steps": step_rows, "memory_trace": trace,
        "at_stop": trace[-1] if killed and trace else None,
        "note": (args.note or "") + (" recorded from the child's events: its watching parent was lost (no memory trace)"
                                     "" if args.recover else "") or None,
        "disk_free_gb_before": round(disk_free, 1),
        "asim_core_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO), capture_output=True,
                                           text=True).stdout.strip(),
    }
    if error and error.get("traceback"):
        print(error["traceback"])
    shutil.rmtree(run_dir, ignore_errors=True)
    results = load_results()
    results.append(rec)
    RESULTS.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    write_report(results)
    print(f"{time.strftime('%H:%M:%S')} {label}: {status}; steps {rec['steps_s']:.0f} s "
          f"({elapsed / 60:.1f} min in all); own peak {rec['own_peak_mb'] or 0:,.0f} MB in {rec['own_peak_step']}; "
          f"process peak {rec['process_peak_mb'] or 0:,.0f} MB in {rec['process_peak_step']}; lowest available "
          f"{rec['min_available_mb'] / 1024:.1f} GB, lowest room {fmt_gb(rec['min_room_mb'])} GB; outputs {rec['output_mb']:,.0f} MB (deleted)")
    return 0 if status == "finished" else 1


# --- the report ---------------------------------------------------------------------------------


def fmt(x, nd=0):
    return "" if x is None else f"{x:,.{nd}f}"


def fmt_gb(mb):
    return "" if mb is None or mb != mb else f"{mb / 1024:,.1f}"


def md(rows, header):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_report(results=None):
    results = results if results is not None else load_results()
    L = ["# SANDAG at full scale: the whole model in asim_core", "",
         "Written by `run_scale.py`; every number is in `scale_results.json`. SANDAG's ABM3 example (commit "
         "68b23d4) on its full-scale data: 4,947 TAZs, 24,333 MAZs, 1,276,883 households. One thread per "
         "process; SANDAG's settings with shadow pricing off and the sample size changed. Skims: asim_core's "
         "skim file (172 GB, memory-mapped), read the default way or flipped (`skim_access: flipped`). Runs "
         "in several processes (`--processes`) use SANDAG's own multiprocess groups, each process one thread; "
         "they are in their own section, the others are runs in one process.", "",
         "- **Steps' time**: the sum of the 52 steps' wall times (opening the skims, 5 s, and building the steps, "
         "about 10 s, are not in it).",
         "- **Own memory**: the process's private bytes. **Process**: its working set, which also holds the "
         "skim file's pages it has mapped; those fill whatever memory is free, so the process peak says more "
         "about the laptop's memory than about the model.",
         "- **Lowest available**: the system's, during the run. **Lowest room**: the room left for the "
         "processes' own memory, which stops a run when it falls below 1.5 GB: the memory available at the "
         "run's start less what the system's commit charge (every process's private memory, each page once) has "
         "grown by since. The skim pages the processes have mapped aren't counted against it: Windows drops them "
         "when memory is short. Earlier runs (no room recorded) were stopped by another rule: available memory "
         "plus the processes' working sets beyond their own memory, which counted skim pages several processes "
         "share once per process, so a run in 6 processes went on with no room left.", ""]
    rows = []
    for r in results:
        rows.append([f"{hh(r['households']):,}" + (" (all)" if r["households"] == 0 else ""), r["skims"],
                     procs(r), r["status"], fmt(r["steps_s"]), f"{fmt(r['own_peak_mb'])} ({r['own_peak_step']})",
                     f"{fmt(r['process_peak_mb'])} ({r['process_peak_step']})",
                     fmt(r.get("all_processes_own_peak_mb")),
                     fmt((r["min_available_mb"] or 0) / 1024, 1), fmt_gb(r.get("min_room_mb")),
                     r.get("asim_core_commit") or "before 292d387"])
    L += ["Every run, in order (several processes: a step's own memory is its processes' peaks added up; "
          "all processes' own peak is the parent's reading of the processes' private bytes together, every "
          "quarter second; earlier runs didn't record it):", "",
          md(rows, ["households", "skims", "processes", "result", "steps' time, s", "own peak MB (step)",
                    "process peak MB (step)", "all processes' own peak MB", "lowest available GB",
                    "lowest room GB", "asim_core"]), ""]
    # below: the latest run of each sample, skims and processes
    latest = {}
    for r in results:
        latest[(r["households"], r["skims"], procs(r))] = r
    every = sorted(latest.values(), key=lambda r: (hh(r["households"]), r["skims"], procs(r)))
    results = [r for r in every if procs(r) == 1]

    def stats_of(r, name):
        e = next((e for e in r["steps"] if e["step"] == name), None)
        return (e or {}).get("stats") or {}

    rows = []
    for r in results:
        td, tpd = stats_of(r, "trip_destination"), stats_of(r, "trip_purpose_and_destination")
        if not td and not tpd:
            continue
        rows.append([f"{hh(r['households']):,}", r["skims"], fmt(td.get("failed")), fmt(tpd.get("retried")),
                     fmt(tpd.get("iterations")), fmt(tpd.get("failed")),
                     ", ".join(r.get("flipped_built") or []) or ("none" if r["skims"].startswith("flipped") else "")])
    if rows:
        L += ["## Failed trips, and flipped files built", "",
              "Trips with no destination in trip_destination; trip_purpose_and_destination chooses them and their "
              "half-tour's other trips again (SANDAG: `MAX_ITERATIONS: 2`), then drops those still failed.", "",
              md(rows, ["households", "skims", "failed in trip_destination", "chosen again (with leg mates)",
                        "iterations", "dropped at the end", "flipped files built in this run"]), ""]

    def step_of(r, name):
        return next((e for e in r["steps"] if e["step"] == name), None)

    # the two accessibility steps at every rung
    rows = []
    for r in results:
        a, d = step_of(r, "compute_accessibility"), step_of(r, "compute_disaggregate_accessibility")
        rows.append([f"{hh(r['households']):,}", r["skims"],
                     fmt(d and d["wall_s"]), fmt(d and d["own_peak_mb"]),
                     fmt(a and a["wall_s"], 1), fmt(a and a["own_peak_mb"])])
    L += ["## The accessibility steps", "",
          "Both are fixed costs: disaggregate accessibility's 5,000 sampled origins and compute_accessibility's "
          "24,333 x 24,333 MAZ pairs (in batches of about a million pairs) don't depend on the sample.", "",
          md(rows, ["households", "skims", "disaggregate accessibility s", "its own peak MB",
                    "compute_accessibility s", "its own peak MB"]), ""]
    dd = {r["skims"]: step_of(r, "compute_disaggregate_accessibility")["wall_s"] for r in results
          if step_of(r, "compute_disaggregate_accessibility")}
    pairs = [(step_of(a, "compute_disaggregate_accessibility"), step_of(b, "compute_disaggregate_accessibility"),
              hh(a["households"])) for a in results for b in results
             if a["skims"] == "default" and b["skims"] == "flipped" and a["households"] == b["households"]]
    pairs = [(x["wall_s"], y["wall_s"], n) for x, y, n in pairs if x and y]
    if pairs:
        L += ["Disaggregate accessibility, default against flipped skims: " + "; ".join(
            f"{n:,} households {x:,.0f} s against {y:,.0f} s" for x, y, n in pairs) + ".", ""]

    finished = [r for r in results if r["status"] == "finished"]
    if finished:
        big = max(finished, key=lambda r: (hh(r["households"]), r["skims"] == "default"))
        steps = big["steps"]
        L += [f"## The largest rung that finished: {hh(big['households']):,} households, {big['skims']} skims", "",
              f"Steps {big['steps_s']:,.0f} s ({big['steps_s'] / 3600:.2f} h), CPU {big['cpu_s']:,.0f} s. Rows at "
              f"the end: " + ", ".join(f"{k} {v:,}" for k, v in (big.get("rows") or {}).items()) +
              f". Output files {big['output_mb']:,.0f} MB (deleted after measuring).", "",
              "The five slowest steps:", "",
              md([[e["step"], fmt(e["wall_s"]), f"{e['wall_s'] / big['steps_s']:.0%}"]
                  for e in sorted(steps, key=lambda e: -e["wall_s"])[:5]], ["step", "s", "of the steps' time"]), "",
              "The five with the most own memory:", "",
              md([[e["step"], fmt(e["own_peak_mb"]), fmt(e["process_peak_mb"])]
                  for e in sorted(steps, key=lambda e: -(e["own_peak_mb"] or 0))[:5]],
                 ["step", "own peak MB", "process peak MB"]), ""]

    # memory per household between rungs
    for which in ("default", "flipped"):
        done = sorted((hh(r["households"]), r) for r in finished if r["skims"] == which)
        if len(done) < 2:
            continue
        fixed = ("compute_accessibility", "compute_disaggregate_accessibility", "initialize_proto_population")

        def hh_peak(r):  # own peak of the steps that depend on the households
            e = max((e for e in r["steps"] if e["step"] not in fixed), key=lambda e: e["own_peak_mb"] or 0)
            return e["own_peak_mb"], e["step"]

        rows = []
        for (x0, a), (x1, b) in zip(done, done[1:]):
            (pa, sa), (pb, sb) = hh_peak(a), hh_peak(b)
            rows.append([f"{x0:,} to {x1:,}", f"{pa:,.0f} ({sa}) to {pb:,.0f} ({sb})",
                         fmt((pb - pa) * 1024 / (x1 - x0), 1),
                         fmt((b["own_peak_mb"] - a["own_peak_mb"]) * 1024 / (x1 - x0), 1),
                         fmt((b["steps_s"] - a["steps_s"]) / (x1 - x0) * 1000, 1)])
        L += [f"## Per household between rungs, {which} skims", "",
              "Fixed: the accessibility steps (about 1,180 s; own peak about 7.4 GB in compute_accessibility), "
              "whatever the sample.", "",
              md(rows, ["between", "household steps' own peak MB (step)", "household steps' own peak, KB per "
                        "household", "overall own peak, KB per household", "steps' time, ms per household"]), ""]
        (x0, a), (x1, b) = done[-2], done[-1]
        (pa, _), (pb, _) = hh_peak(a), hh_peak(b)
        kb = (pb - pa) / (x1 - x0)  # MB per household
        sec = (b["steps_s"] - a["steps_s"]) / (x1 - x0)

        def at(n):
            return max(pb + kb * (n - x1), b["own_peak_mb"]), b["steps_s"] + sec * (n - x1)

        proj = [[f"{n:,}" + (" (all)" if n == REGION_HOUSEHOLDS else ""), fmt(at(n)[0] / 1024, 1),
                 fmt(at(n)[1] / 3600, 1)] for n in (250_000, 500_000, 750_000, 1_000_000, REGION_HOUSEHOLDS)]
        n28 = x1 + (28 * 1024 - pb) / kb if kb > 0 else None
        n6 = x1 + (6 * 3600 - b["steps_s"]) / sec if sec > 0 else None
        L += [f"A straight line through {x0:,} and {x1:,} households (two points only; the whole region's "
              f"households may not behave like a sample's):", "",
              md(proj, ["households", "own peak GB", "steps' time h"]), "",
              f"28 GB of own memory at about {n28:,.0f} households; 6 hours of steps at about {n6:,.0f}.", ""]

    # several processes against one
    rows = []
    for r in every:
        if procs(r) == 1:
            continue
        one = next((b for b in results if b["households"] == r["households"] and b["skims"] == r["skims"]), None)
        faster = (f"{one['steps_s'] / r['steps_s']:.2f}x" if one and one["status"] == r["status"] == "finished"
                  and r["steps_s"] else "")
        g = {x["group"]: x for x in (r.get("groups") or [])}
        main_s = sum(x["wall_s"] for x in g.values() if not x["process_wall_s"])
        rows.append([f"{hh(r['households']):,}", r["skims"], procs(r), r["status"], fmt(r["steps_s"]),
                     fmt(one and one["steps_s"]), faster,
                     fmt(g.get("mp_disaggregate_accessibility", {}).get("wall_s")),
                     fmt(g.get("mp_households", {}).get("wall_s")), fmt(main_s),
                     fmt(r.get("all_processes_own_peak_mb")), fmt((r["min_available_mb"] or 0) / 1024, 1),
                     fmt_gb(r.get("min_room_mb"))])
    if rows:
        L += ["## Several processes", "",
              "SANDAG's multiprocess groups: disaggregate accessibility and the households' steps in N processes; "
              "the rest (initialising, compute_accessibility, the output steps) in the main process. Steps' time "
              "is the groups' wall time: workers starting, tables split and put back together included.", "",
              md(rows, ["households", "skims", "processes", "result", "steps' time s", "one process s",
                        "faster", "disaggregate accessibility group s", "households group s",
                        "main process's groups s", "all processes' own peak MB", "lowest available GB",
                        "lowest room GB"]), ""]

    # disk reads, in the runs that recorded them
    hh_steps = {e["step"] for r in every for e in r["steps"] if e.get("group") == "mp_households"}

    def steps_read(r, names):  # (seconds, MB) of these steps in one process
        es = [e for e in r["steps"] if e["step"] in names]
        if procs(r) > 1 or not es or any(e.get("disk_read_mb") is None for e in es):
            return None
        return sum(e["wall_s"] for e in es), sum(e["disk_read_mb"] for e in es)

    def group_read(r, name):  # (seconds, MB) of a group in processes
        g = next((x for x in (r.get("groups") or []) if x["group"] == name), None)
        return None if g is None or g.get("disk_read_mb") is None else (g["wall_s"], g["disk_read_mb"])

    def read_cell(x):
        return "" if x is None else f"{x[0]:,.0f} s, {x[1] / 1024:,.1f} GB ({x[1] / max(x[0], 1e-9):,.0f} MB/s)"

    rows = []
    for r in every:
        if r.get("disk_read_mb") is None:
            continue
        many = procs(r) > 1
        rows.append([f"{hh(r['households']):,}", r["skims"], procs(r), r["status"], fmt(r["steps_s"]),
                     fmt(r["disk_read_mb"] / 1024, 1),
                     read_cell(group_read(r, "mp_disaggregate_accessibility") if many
                               else steps_read(r, {"compute_disaggregate_accessibility"})),
                     read_cell(group_read(r, "mp_households") if many else steps_read(r, hh_steps)),
                     read_cell(None if many else steps_read(r, {"trip_destination"}))])
    if rows:
        L += ["## Disk reads", "",
              "Read from all drives, by the drives' own counters: the memory-mapped skim pages count (a process's "
              "own counters leave them out on Windows), and so does anything else reading at the time. Seconds, "
              "GB read and the average rate. Several processes: a group's reads are all its processes' together "
              "(a step's in processes isn't recorded). One process: the households' steps are those SANDAG runs "
              "in its households group. Earlier runs didn't record disk reads.", "",
              md(rows, ["households", "skims", "processes", "result", "steps' time s", "read in the run GB",
                        "disaggregate accessibility", "households' steps", "trip_destination"]), ""]

    # default against flipped at each rung
    rows = []
    for a in results:
        if a["skims"] != "default":
            continue
        b = next((r for r in results if r["skims"] == "flipped" and r["households"] == a["households"]), None)
        if b is None:
            continue
        faster = (f"{a['steps_s'] / b['steps_s']:.2f}x" if a["status"] == b["status"] == "finished" and b["steps_s"]
                  else "")
        rows.append([f"{hh(a['households']):,}", a["status"], b["status"], fmt(a["steps_s"]), fmt(b["steps_s"]),
                     faster, fmt(a["own_peak_mb"]), fmt(b["own_peak_mb"])])
    if rows:
        L += ["## Default against flipped skims", "",
              md(rows, ["households", "default", "flipped", "default s", "flipped s", "default / flipped",
                        "default own MB", "flipped own MB"]), ""]

    for r in every:
        if r["status"] == "finished":
            continue
        in_procs = f" in {procs(r)} processes" if procs(r) > 1 else ""
        L += [f"## {hh(r['households']):,} households, {r['skims']} skims{in_procs}: {r['status']}", ""]
        if r.get("at_stop"):
            a = r["at_stop"]
            room = (f"room for own memory {a['room_mb']:,} MB" if "room_mb" in a else
                    f"{a.get('with_skim_pages_mb', a['available_mb']):,} MB counting the skim pages, once per process")
            L += [f"At the stop ({a['s']:.0f} s into the run): own memory {a['own_mb']:,} MB, working set "
                  f"{a['working_set_mb']:,} MB, available {a['available_mb']:,} MB ({room}).", ""]
        if r.get("traceback"):
            L += ["```", r["traceback"].rstrip(), "```", ""]
    L += ["## Per step, every run", "",
          "Wall seconds / own peak MB, per step and run (several processes: the slowest process's seconds, "
          "the processes' own peaks added up).", ""]
    names = []
    for r in every:
        for e in r["steps"]:
            if e["step"] not in names:
                names.append(e["step"])
    head = ["step"] + [f"{hh(r['households']):,} {r['skims']}" + (f" {procs(r)} processes" if procs(r) > 1 else "")
                       for r in every]
    rows = []
    for n in names:
        row = [n]
        for r in every:
            e = step_of(r, n)
            row.append("" if e is None else f"{e['wall_s']:,.1f} / {fmt(e['own_peak_mb'])}")
        rows.append(row)
    L += [md(rows, head), ""]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    common_args(p)
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run-dir", help=argparse.SUPPRESS)
    p.add_argument("--events", help=argparse.SUPPRESS)
    p.add_argument("--min-available-gb", type=float, default=1.5,
                   help="stop a run when the room for the processes' own memory falls below this (see the top)")
    p.add_argument("--max-projected-gb", type=float, default=28.0)
    p.add_argument("--max-hours", type=float, default=6.0, help="stop a run that goes on longer than this")
    p.add_argument("--max-projected-h", type=float, default=6.0)
    p.add_argument("--trace-s", type=float, default=5.0, help="seconds between samples of the child's memory")
    p.add_argument("--verbose-trace", action="store_true", help="print every memory sample")
    p.add_argument("--stack-every", type=float, default=0, help="dump the child's stack to its log every N s")
    p.add_argument("--note", default=None, help="a note kept with the run")
    p.add_argument("--force", action="store_true", help="run even if projected over the limits")
    p.add_argument("--recover", action="store_true",
                   help="record a run whose watching parent was lost, from the child's events")
    p.add_argument("--report", action="store_true", help="only rewrite scale_report.md")
    args = p.parse_args(argv)
    if args.report:
        write_report()
        return 0
    if args.households is None:
        p.error("--households is needed")
    return child(args) if args.child else parent(args)


if __name__ == "__main__":
    sys.exit(main())
