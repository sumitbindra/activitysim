#!/usr/bin/env python
"""
SANDAG's full-scale model (ABM3) on a Modal machine: the work done inside one
Modal container. A plain script, so it runs (and is checked) anywhere;
``modal_runs/app.py`` starts it in a fresh clone of this repository, at the
branch a run asks for, so a change here needs a push, not a new deploy.

    python modal_runs/run_in_container.py prepare-data --vol /vol --work /work
    python modal_runs/run_in_container.py run --spec spec.json --vol /vol --work /work

On the volume (``--vol``)::

    sandag/sandag-abm3-example/   SANDAG's example at 68b23d4: configs, extensions, its small data
    sandag/data-full/             the full-scale data, downloaded and unpacked once (31 GB)
    sandag/data_ready.json        what prepare-data did
    runs/<run_id>/                one run: spec.json, status.json, log_tail.txt, then at the end
                                  summary.json, log.txt.gz, memory.csv, the program's own profile files,
                                  and outputs/ (its output files, gzip'ed)

``status.json`` is rewritten every 20 seconds while a run goes: its phase,
memory, and where the model is: ``steps_done`` (each step's time) and
``step_going`` for both programs; for 1.x also ``groups_done`` and
``processes_on`` (each worker process's step), read from 1.x's own log files.

A run, in order (each timed apart, so the model's own time isn't mixed with
setting up):

1. the example's configs, and the data unless ``copy_data`` is off, copied to
   the container's own disk (``--work``);
2. the skims the program reads, built: asim_core's skim file (172 GB at full
   scale) for asim_core; 1.x's memory-mapped files for a 1.x run with
   ``asim1_skims: flipped`` (the pull requests' build); nothing for 1.x as
   SANDAG runs it (skims read into memory by its first step, so in its time);
3. the model, every step of SANDAG's list, from the input files: asim_core
   through ``probes/sandag_full/run_scale.py``'s run (the one the laptop
   tests used), 1.x through ``asim_core/harness/run_asim1.py``.

All the while, the container's memory is sampled (``memory.csv``): the
cgroup's total (the processes' memory and the file pages they have read,
which the system drops when short), its anonymous and shared memory (what
can't be dropped: the processes' own memory, and 1.x's skims in shared
memory), and the processes' resident memory added up.

Settings changed from SANDAG's: the households sample size, shadow pricing
(off unless ``shadow_pricing``), the number of processes (SANDAG's own
multiprocess groups, every one in ``processes`` processes), ``memory_profile``
off for 1.x; nothing else, unless the spec asks (1.x's ``explicit_chunk``,
``patches``).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GB = 1024.0**3
MB = 1024.0**2

EXAMPLE_URL = "https://github.com/ActivitySim/sandag-abm3-example.git"
EXAMPLE_COMMIT = "68b23d4"
FORK_URL = "https://github.com/sumitbindra/activitysim.git"

# SANDAG's multiprocess groups (configs/resident/settings_mp.yaml), every one in the run's processes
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

# 1.x's steps whose tables grow with the zones: they get explicit_chunk when a run asks for chunking
CHUNKED = ["disaggregate_accessibility", "workplace_location", "school_location", "non_mandatory_tour_destination",
           "joint_tour_destination", "atwork_subtour_destination", "external_workplace_location",
           "external_school_location", "external_non_mandatory_destination", "external_joint_tour_destination",
           "trip_destination"]

PREPARE_ASIM1 = r'''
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

PREPARE_ASIM_CORE = r'''
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from asim_core.skims import prepare_skims_from_settings
configs, data, work = [Path(sys.argv[2]) / "configs" / "common", Path(sys.argv[2]) / "configs" / "resident"], \
    [Path(sys.argv[3])], Path(sys.argv[4])
t0 = time.perf_counter()
skims = prepare_skims_from_settings(configs, data, work, read_skim_cache=True)
print("PREPARED " + json.dumps({"secs": time.perf_counter() - t0, "path": str(skims.taz.path)}))
'''


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def folder_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / GB if path.exists() else 0.0


def tail_lines(path: Path, n: int) -> str:
    if not path.exists():
        return ""
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 200_000))
        return b"\n".join(f.read().splitlines()[-n:]).decode("utf-8", "replace")


# --- memory ------------------------------------------------------------------------------------------


def _cgroup_dir() -> Path | None:
    """The container's memory cgroup: version 2 (memory.current) or version 1 (memory/memory.usage_in_bytes)."""
    for d in (Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/memory")):
        if (d / "memory.current").exists() or (d / "memory.usage_in_bytes").exists():
            return d
    return None


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
        return None if text == "max" else int(text)
    except (OSError, ValueError):
        return None


def _memory_stat(d: Path) -> dict[str, int]:
    try:
        out = {}
        for line in (d / "memory.stat").read_text().splitlines():
            k, _, v = line.partition(" ")
            if v.strip().isdigit():
                out[k] = int(v)
        return out
    except OSError:
        return {}


class MemoryWatch:
    """The container's memory every ``every`` seconds, to a CSV, and the peaks. Columns (MB):
    cgroup_total (memory.current: everything charged to the container, file pages too), cgroup_anon and
    cgroup_shmem (from memory.stat; anon + shmem is the memory that can't be dropped), tree_rss (the run's
    processes' resident memory added up: shared pages count once per process), available (the system's)."""

    def __init__(self, csv: Path, every: float = 2.0):
        import psutil

        self.psutil = psutil
        self.csv = csv
        self.every = every
        self.cg = _cgroup_dir()
        self.peak: dict[str, float] = {}
        self.phase = "start"
        self.phase_peak: dict[str, dict[str, float]] = {}
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.t0 = time.perf_counter()
        self.root_pid = os.getpid()

    def start(self):
        with open(self.csv, "w", encoding="utf-8") as f:
            f.write("t_s,phase,cgroup_total_mb,cgroup_anon_mb,cgroup_shmem_mb,cgroup_file_mb,tree_rss_mb,"
                    "processes,available_mb\n")
        self.th.start()
        return self

    def set_phase(self, name: str):
        self.phase = name

    def sample(self) -> dict[str, float | None]:
        ps = self.psutil
        row: dict[str, float | None] = {}
        if self.cg is not None:
            total = _read_int(self.cg / "memory.current")
            if total is None:
                total = _read_int(self.cg / "memory.usage_in_bytes")  # cgroup v1
            st = _memory_stat(self.cg)
            row["cgroup_total_mb"] = None if total is None else total / MB
            # version 2's names first; version 1's hierarchical totals (total_*) next
            def first(*names):
                return next((st[n] / MB for n in names if n in st), None)

            row["cgroup_anon_mb"] = first("anon", "total_rss", "rss")
            row["cgroup_shmem_mb"] = first("shmem", "total_shmem")
            row["cgroup_file_mb"] = first("file", "total_cache", "cache")
        rss, n = 0, 0
        try:
            me = ps.Process(self.root_pid)
            for p in [me, *me.children(recursive=True)]:
                try:
                    rss += p.memory_info().rss
                    n += 1
                except (ps.NoSuchProcess, ps.AccessDenied):
                    pass
        except ps.NoSuchProcess:
            pass
        row["tree_rss_mb"] = rss / MB
        row["processes"] = n
        row["available_mb"] = ps.virtual_memory().available / MB
        return row

    def _loop(self):
        keys = ["cgroup_total_mb", "cgroup_anon_mb", "cgroup_shmem_mb", "cgroup_file_mb", "tree_rss_mb", "processes",
                "available_mb"]
        while not self.stop.is_set():
            try:
                row = self.sample()
                a, s = row.get("cgroup_anon_mb"), row.get("cgroup_shmem_mb")
                if a is not None:
                    row["cgroup_anon_shmem_mb"] = a + (s or 0)
                for k, v in row.items():
                    if v is None or k == "available_mb":
                        continue
                    self.peak[k] = max(self.peak.get(k, 0.0), v)
                    pp = self.phase_peak.setdefault(self.phase, {})
                    pp[k] = max(pp.get(k, 0.0), v)
                if row.get("available_mb") is not None:
                    self.peak["lowest_available_mb"] = min(self.peak.get("lowest_available_mb", float("inf")),
                                                           row["available_mb"])
                with open(self.csv, "a", encoding="utf-8") as f:
                    f.write(",".join([f"{time.perf_counter() - self.t0:.1f}", self.phase]
                                     + ["" if row.get(k) is None else f"{row[k]:.1f}" for k in keys]) + "\n")
            except Exception as err:  # noqa: BLE001 - a sampler must not stop the run
                print(f"memory sample failed: {err}", file=sys.stderr, flush=True)
            self.stop.wait(self.every)

    def close(self):
        self.stop.set()
        self.th.join(timeout=10)


# --- status, written to the volume as the run goes ---------------------------------------------------


class Status:
    def __init__(self, run_vol: Path, log: Path, spec: dict, mem: MemoryWatch | None):
        self.run_vol = run_vol
        self.log = log
        self.spec = spec
        self.mem = mem
        self.t0 = time.time()
        self.state = "starting"
        self.phase = "start"
        self.phases: dict[str, float] = {}
        self.extra: dict = {}
        self.events: Path | None = None  # asim_core's step records (run_scale.py's events), for the live status
        self.asim1: Asim1Progress | None = None  # 1.x's logs and profiles, for the live status
        self.lock = threading.Lock()  # the loop and set() both write
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.write()
        self.th.start()
        return self

    def set(self, state=None, phase=None, **extra):
        if state:
            self.state = state
        if phase:
            self.phase = phase
            if self.mem:
                self.mem.set_phase(phase)
        self.extra.update(extra)
        self.write()

    def write(self):
        now = self.mem.sample() if self.mem else {}
        steps = {}
        if self.events is not None and self.events.exists():  # the steps done so far, and the one going
            done, going = [], None
            for line in self.events.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("kind") == "start":
                    going = e.get("step")
                elif e.get("kind") in ("step", "group"):
                    done.append([e.get("step") or e.get("group"), round(e.get("wall_s") or 0, 1)])
                    going = None if going in (e.get("step"), e.get("group")) else going
            steps = {"steps_done": done, "step_going": going}
        if self.asim1 is not None:
            try:
                with self.lock:  # the loop and set() both write; the progress reads each log from where it stopped
                    steps = self.asim1.update()
            except Exception as err:  # noqa: BLE001 - the live status is a convenience; never stop the run for it
                steps = {"progress_error": f"{type(err).__name__}: {err}"}
        write_json(self.run_vol / "status.json", {
            "run_id": self.spec.get("run_id"), "state": self.state, "phase": self.phase,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(self.t0)) + " UTC",
            "elapsed_s": round(time.time() - self.t0), "phases_s": self.phases,
            "memory_now_mb": now, "memory_peak_mb": dict(self.mem.peak) if self.mem else {},
            "updated": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC", **steps, **self.extra})
        try:
            (self.run_vol / "log_tail.txt").write_text(tail_lines(self.log, 80), encoding="utf-8")
        except OSError:
            pass

    def _loop(self):
        while not self.stop.wait(20):
            try:
                self.write()
            except Exception as err:  # noqa: BLE001
                print(f"status write failed: {err}", file=sys.stderr, flush=True)

    def close(self):
        self.stop.set()
        self.th.join(timeout=10)
        self.write()


def run_logged(cmd: list, log: Path, env: dict | None = None, cwd: Path | None = None) -> int:
    """A command, its output appended to ``log`` (and echoed, for Modal's own log)."""
    with open(log, "a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n$ {' '.join(str(c) for c in cmd)}\n")
        f.flush()
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, cwd=cwd, text=True, errors="replace", bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            f.write(line)
            f.flush()
            sys.stdout.write(line)
        return proc.wait()


def last_json(log: Path, tag: str) -> dict | None:
    for line in reversed(tail_lines(log, 400).splitlines()):
        if line.startswith(tag + " "):
            return json.loads(line[len(tag) + 1:])
    return None


# --- prepare-data ------------------------------------------------------------------------------------


class Tee:
    """Standard output to a file as well (prepare-data's log)."""

    def __init__(self, path: Path, stream):
        self.f = open(path, "a", encoding="utf-8", errors="replace")
        self.stream = stream

    def write(self, text):
        self.f.write(text)
        self.f.flush()
        return self.stream.write(text)

    def flush(self):
        self.f.flush()
        self.stream.flush()


def prepare_data(args) -> int:
    """SANDAG's example (configs) and its full-scale data on the volume; with ``--run-id``, its status and log
    in runs/<run_id>, as a run's."""
    vol, work = Path(args.vol), Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    if not args.run_id:
        return _prepare_data(args, vol, work)
    run_vol = vol / "runs" / args.run_id
    run_vol.mkdir(parents=True, exist_ok=True)
    log = work / "log.txt"
    sys.stdout = Tee(log, sys.stdout)
    status = Status(run_vol, log, {"run_id": args.run_id}, None).start()
    status.set(state="running", phase="prepare-data")
    rc = 1
    try:
        rc = _prepare_data(args, vol, work)
    except BaseException:  # noqa: BLE001 - recorded, then the run ends
        print(traceback.format_exc(), flush=True)
        rc = 1
    finally:
        status.set(state="finished" if rc == 0 else "failed", phase="done", exit=rc)
        status.close()
        with open(log, "rb") as fi, gzip.open(run_vol / "log.txt.gz", "wb") as fo:
            shutil.copyfileobj(fi, fo)
    return rc


def _prepare_data(args, vol: Path, work: Path) -> int:
    sandag = vol / "sandag"
    ready = sandag / "data_ready.json"
    if ready.exists() and not args.again:
        say(f"already prepared: {ready.read_text()}")
        return 0
    sys.path.insert(0, str(REPO / "probes" / "sandag_full"))
    import probe  # the laptop probe's download and unpack, with their checksums

    out: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.perf_counter()
    example = sandag / "sandag-abm3-example"
    if not (example / "configs" / "resident" / "settings.yaml").exists():
        tmp = work / "sandag-abm3-example"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.check_call(["git", "clone", "--quiet", EXAMPLE_URL, str(tmp)])
        subprocess.check_call(["git", "-C", str(tmp), "checkout", "--quiet", EXAMPLE_COMMIT])
        shutil.rmtree(tmp / ".git")
        shutil.rmtree(example, ignore_errors=True)
        shutil.copytree(tmp, example)
    out["example_s"] = round(time.perf_counter() - t0, 1)

    data = sandag / "data-full"
    if not (data / ".checked").exists():
        parts_dir = work / "download"
        parts_dir.mkdir(parents=True, exist_ok=True)
        t1 = time.perf_counter()
        parts = []
        for i, expected in probe.PART_SHA256.items():
            path = parts_dir / f"data-full.tar.zst.part{i:03}"
            say(f"part {i + 1} of {len(probe.PART_SHA256)}: {probe.download(probe.URL.format(i), path, expected)}")
            parts.append(path)
        out["download_s"] = round(time.perf_counter() - t1, 1)
        out["download_gb"] = round(sum(p.stat().st_size for p in parts) / GB, 2)
        t2 = time.perf_counter()
        shutil.rmtree(data, ignore_errors=True)
        probe.unpack(parts, data)
        bad = [n for n, h in probe.DATA_SHA256.items() if not (data / n).exists() or probe.sha256(data / n) != h]
        if bad:
            raise SystemExit(f"unpacked files missing or different: {bad}")
        (data / ".checked").write_text("all files match their checksums\n")
        out["unpack_s"] = round(time.perf_counter() - t2, 1)
        for p in parts:
            p.unlink()
    out["data_gb"] = round(folder_gb(data), 2)
    out["files"] = sorted(p.name for p in data.iterdir())
    out["total_s"] = round(time.perf_counter() - t0, 1)
    write_json(ready, out)
    say(f"prepared: {out}")
    return 0


# --- run ---------------------------------------------------------------------------------------------


# sharrow's compile run: households (SANDAG's own settings.yaml samples 100 for its test runs; more on the
# full data, so that rarer segments' formulas are compiled there and not in the timed run)
SHARROW_COMPILE_HOUSEHOLDS = {"example": 100, "full": 5000}


def sharrow_compiles(log: Path, start: int) -> dict:
    """Sharrow's compiles in the log from byte ``start`` on: each is a cache miss (``CacheMissWarning``) and a
    ``Compile Time: <s> s`` line. In several processes each process compiles its own copy, at the same time,
    so the seconds add up the processes' (the run's wall time loses about their sum / the processes)."""
    misses, seconds, n = 0, 0.0, 0
    try:
        with open(log, "rb") as f:
            f.seek(start)
            for line in f:
                if b"CacheMissWarning" in line:
                    misses += 1
                m = re.match(rb"\s*Compile Time: ([\d.]+) s", line)
                if m:
                    n += 1
                    seconds += float(m.group(1))
    except OSError:
        pass
    return {"cache_misses": misses, "compiles": n, "compile_s_summed": round(seconds, 1)}


def keep_sharrow_cache(src: Path, dest: Path) -> None:
    """Sharrow's compiled code to the volume, for later runs (the next run loads it before its compile)."""
    try:
        shutil.copytree(src, dest, dirs_exist_ok=True)
    except OSError as err:  # a convenience for later runs; never this run's failure
        say(f"could not keep sharrow's compiled code on the volume: {err}")


def wants_sharrow(spec: dict) -> bool:
    """1.x with sharrow on: ``sharrow: true`` in the spec, or ``sharrow`` among its patches (how a run asks
    for it from an app deployed before the field existed; the runner, cloned at each run, knows it)."""
    return bool(spec.get("sharrow")) or "sharrow" in (spec.get("patches") or [])


def settings_overlay(folder: Path, spec: dict, program: str, cache: Path | None,
                     sharrow_cache: Path | None = None) -> Path:
    """Settings on top of SANDAG's configs/common and configs/resident. With ``sharrow_cache``, 1.x with
    sharrow on as SANDAG's settings_mp_sharrow.yaml has it (``sharrow: require``, recoded pipeline columns),
    its compiled code kept in that folder."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["inherit_settings: True", f"households_sample_size: {spec['households']}"]
    if not spec.get("shadow_pricing"):
        lines.append("use_shadow_pricing: False")
    if program == "asim1":
        lines.append("memory_profile: False")  # the run is profiled by the harness and the memory watch
        if cache is not None:
            lines.append(f"cache_dir: {cache.as_posix()}")
        if sharrow_cache is not None:
            lines += ["sharrow: require", "recode_pipeline_columns: True",
                      f"sharrow_cache_dir: {sharrow_cache.as_posix()}"]
        if spec.get("explicit_chunk"):
            lines.append("chunk_training_mode: explicit")
        if spec["processes"] > 1:
            lines += ["multiprocess: True", f"num_processes: {spec['processes']}", "fail_fast: True",
                      MULTIPROCESS_STEPS]
        else:
            lines.append("multiprocess: False")
    (folder / "settings.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if program == "asim1":
        if spec.get("asim1_skims") == "flipped":
            (folder / "network_los.yaml").write_text(
                "inherit_settings: True\nskim_dict_factory: MemMapSkimFactory\nmemmap_skim_access: flipped\n"
                + (f"memmap_whole_skims: {spec['asim1_whole_skims']}\n" if spec.get("asim1_whole_skims") else ""),
                encoding="utf-8")
        if spec.get("explicit_chunk"):
            (folder / "accessibility.yaml").write_text(
                f"inherit_settings: True\nexplicit_chunk: {spec.get('accessibility_chunk') or 100}\n", encoding="utf-8")
            for name in CHUNKED:
                (folder / f"{name}.yaml").write_text(
                    f"inherit_settings: True\nexplicit_chunk: {spec['explicit_chunk']}\n", encoding="utf-8")
    return folder


def asim1_source(spec: dict, work: Path, log: Path) -> Path:
    """The folder whose ``activitysim/`` package the 1.x run imports: this checkout's, or another branch's of
    the fork (``asim1_ref``), written out with ``git archive``."""
    ref = spec.get("asim1_ref") or "self"
    if ref == "self":
        return REPO
    dest = work / "asim1_src"
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    rc = run_logged(["git", "-C", REPO, "fetch", "--quiet", "--depth", "1", FORK_URL, ref], log)
    if rc:
        raise SystemExit(f"could not fetch {ref} from the fork")
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "FETCH_HEAD"], text=True).strip()
    archive = subprocess.Popen(["git", "-C", str(REPO), "archive", "FETCH_HEAD", "activitysim"],
                               stdout=subprocess.PIPE)
    subprocess.check_call(["tar", "-x", "-C", str(dest)], stdin=archive.stdout)
    if archive.wait():
        raise SystemExit(f"git archive of {ref} failed")
    (dest / "ASIM1_COMMIT").write_text(commit + "\n")
    return dest


def package_record(src: Path, commit: str | None) -> None:
    """1.x run from a checkout, not installed, finds no record of its package, and ``activitysim run`` asks for its
    version (``importlib.metadata.version``, for its log): a minimal record next to the package, unless 1.x is
    installed here."""
    import importlib.metadata

    try:
        importlib.metadata.version("activitysim")
        return
    except importlib.metadata.PackageNotFoundError:
        pass
    version = f"0.0.0+g{(commit or 'unknown')[:10]}"
    record = src / f"activitysim-{version}.dist-info"
    record.mkdir(exist_ok=True)
    (record / "METADATA").write_text(f"Metadata-Version: 2.1\nName: activitysim\nVersion: {version}\n",
                                     encoding="utf-8")


def asim_core_steps(events: Path) -> tuple[list[dict], dict]:
    rows, info = [], {}
    if not events.exists():
        return rows, info
    for line in events.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("kind") == "step":
            rows.append({k: e.get(k) for k in ("step", "group", "wall_s", "cpu_s", "own_peak_mb", "process_peak_mb",
                                               "processes", "process_wall_s")})
        elif e.get("kind") in ("ready", "done", "error", "groups"):
            info[e["kind"]] = {k: v for k, v in e.items() if k not in ("kind", "t")}
    return rows, info


def asim1_steps(out: Path) -> list[dict]:
    """1.x's steps from the harness's profiles: the main process's, and in a multiprocess run each worker's
    (asim_core_profile.<process>.csv); a step in several processes: its slowest process's time, the CPU and
    own memory added up."""
    import csv

    by_step: dict[str, list[dict]] = {}
    order: list[str] = []
    for f in sorted(out.glob("asim_core_profile*.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                name = r.get("step")
                if not name:
                    continue
                if name not in by_step:
                    order.append(name)
                by_step.setdefault(name, []).append(r)

    def num(r, k):
        try:
            return float(r.get(k) or "nan")
        except ValueError:
            return float("nan")

    rows = []
    for name in order:
        rs = by_step[name]
        rows.append({"step": name, "processes": len(rs), "wall_s": max(num(r, "wall_s") for r in rs),
                     "cpu_s": sum(num(r, "cpu_s") for r in rs),
                     "own_peak_mb": sum(num(r, "anon_peak_mb") for r in rs if r.get("anon_peak_mb")) or None,
                     "process_peak_mb": sum(num(r, "peak_mb") for r in rs)})
    return rows


class Asim1Progress:
    """Where a 1.x run is, read as it goes, for the live status: the steps done (the harness's profiles, a row per
    step as each process ends it) and the step each process is on (1.x's own log files: ``activitysim.log`` for
    the main process, ``<process>-activitysim.log`` for each worker, each read from where the last look stopped,
    so a look reads only what was written since)."""

    LINE = re.compile(
        rb"Time to execute run_sub_simulations step (?P<group_done>\S+) : (?P<group_s>[\d.]+) seconds"
        rb"|run_sub_simulations step (?P<group>\S+) models"
        rb"|Time to execute #run_model sub_process (?P<sub_done>\S+) : (?P<sub_s>[\d.]+) seconds"
        rb"|#run_model running sub_process (?P<sub>\S+)"
        rb"|#run_model running step (?P<step>\S+)"
        rb"|start process (?P<started>\S+)"
        rb"|Process (?P<ended>\S+) completed with exitcode")

    def __init__(self, out: Path):
        self.out = out
        self.offsets: dict[Path, int] = {}
        self.on: dict[str, str] = {}  # each process still running: the step it is on
        self.ended: set[str] = set()
        self.going: str | None = None  # the main process's group, sub-process or step
        self.groups_done: list[list] = []

    def _new_lines(self, path: Path) -> bytes:
        start = self.offsets.get(path, 0)
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(256 << 20)  # at most 256 MB a look; the rest the next time
        end = data.rfind(b"\n") + 1  # whole lines only; the rest next time
        self.offsets[path] = start + end
        return data[:end]

    def _read_logs(self) -> None:
        # the workers' logs first, then the main process's, whose start and end of each process are the last word:
        # a worker's last lines can be read in the same look as its end, or after it (``ended``)
        paths = sorted(self.out.glob("*activitysim.log"), key=lambda p: (p.name == "activitysim.log", p.name))
        for path in paths:
            proc = "main" if path.name == "activitysim.log" else path.name[: -len("-activitysim.log")]
            for m in self.LINE.finditer(self._new_lines(path)):
                g = {k: v.decode(errors="replace") for k, v in m.groupdict().items() if v is not None}
                if "group_done" in g:
                    self.groups_done.append([g["group_done"], round(float(g["group_s"]), 1)])
                    self.going = None
                elif "group" in g:
                    self.going = g["group"]
                elif "sub_done" in g:  # a one-process piece: setting up skims, splitting, putting back together
                    self.groups_done.append([g["sub_done"], round(float(g["sub_s"]), 1)])
                    self.going = None
                elif "sub" in g:
                    self.going = g["sub"]
                elif "started" in g:
                    self.on.setdefault(g["started"], "starting")  # its own log may already have been read
                elif "ended" in g:
                    self.on.pop(g["ended"], None)
                    self.ended.add(g["ended"])
                elif "step" in g:
                    if proc == "main":  # a run in one process
                        self.going = g["step"]
                    elif proc not in self.ended:
                        self.on[proc] = g["step"]

    def _steps_done(self) -> list[list]:
        import csv

        by_step: dict[str, list[float]] = {}
        for f in sorted(self.out.glob("asim_core_profile*.csv")):
            with open(f, newline="", encoding="utf-8", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    try:
                        secs = float(r["wall_s"])
                    except (KeyError, TypeError, ValueError):  # a row still being written
                        continue
                    by_step.setdefault(r["step"], []).append(secs)
        return [[step, round(max(secs), 1), len(secs)] for step, secs in by_step.items()]

    def update(self) -> dict:
        self._read_logs()
        counts: dict[str, int] = {}
        for step in self.on.values():
            counts[step] = counts.get(step, 0) + 1
        workers = ", ".join(f"{step} ×{n}" for step, n in counts.items())
        going = (f"{self.going}: {workers}" if self.going and workers else self.going or workers) or None
        return {"steps_done": self._steps_done(), "groups_done": self.groups_done, "step_going": going,
                "processes_on": dict(sorted(self.on.items()))}


def copy_outputs(src: Path, dest: Path) -> dict:
    """The run's output files, gzip'ed (CSV, TXT, YAML) or as they are (OMX, parquet); not 1.x's pipeline (every
    step's tables: tens of GB at full scale), traces or caches."""
    n, size = 0, 0
    for f in sorted(src.rglob("*")):
        if not f.is_file() or f.suffix in (".log", ".prof"):
            continue
        rel = f.relative_to(src)
        if any("pipeline" in part or part in ("trace", "cache") for part in rel.parts):
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in (".csv", ".txt", ".yaml"):
            with open(f, "rb") as fi, gzip.open(str(target) + ".gz", "wb", compresslevel=6) as fo:
                shutil.copyfileobj(fi, fo, 1 << 24)
            size += Path(str(target) + ".gz").stat().st_size
        else:
            shutil.copy2(f, target)
            size += target.stat().st_size
        n += 1
    return {"files": n, "gb": round(size / GB, 3)}


def run(args) -> int:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    vol, work = Path(args.vol), Path(args.work)
    run_vol = vol / "runs" / spec["run_id"]
    attempt = 1
    while (run_vol / f"attempt{attempt}").exists():  # a run Modal started again (preempted)
        attempt += 1
    if attempt > 1:
        # Modal stopped this run (it takes preemptible machines back) and started it again from the beginning;
        # not run again: a run of hours started over each time is time and money for nothing. The first
        # attempt's status (its time) and summary (its error, KeyboardInterrupt) stay; the run is marked failed.
        before = {}
        try:
            before = json.loads((run_vol / "status.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        # Modal also starts a run again after its machine ran out of memory: the first attempt's last memory
        # reading tells the two apart (little left: out of memory, most likely)
        now = before.get("memory_now_mb") or {}
        total, free = now.get("cgroup_total_mb"), now.get("available_mb")
        out_of_memory = free is not None and total is not None and free < 0.05 * (total + free)
        why = (f"out of memory, most likely (last reading: {total / 1024:.0f} GB used, {free / 1024:.0f} GB free)"
               if out_of_memory else "preempted")
        write_json(run_vol / "status.json", {
            **before, "state": "failed", "phase": "out_of_memory" if out_of_memory else "preempted",
            "error": f"stopped during attempt {attempt - 1}: {why}; not started again",
            "updated": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC"})
        say(f"{spec['run_id']}: attempt {attempt - 1} was stopped ({why}); not started again")
        return 1
    (run_vol / f"attempt{attempt}").mkdir(parents=True)
    write_json(run_vol / "spec.json", spec)
    work.mkdir(parents=True, exist_ok=True)
    log = work / "log.txt"
    mem = MemoryWatch(work / "memory.csv").start()
    status = Status(run_vol, log, spec, mem).start()
    status.set(state="running", attempt=attempt)
    program = spec["program"]
    summary: dict = {"spec": spec, "attempt": attempt, "program": program, "phases_s": status.phases,
                     "machine": machine_info()}
    rc = 1
    try:
        rc = _run(spec, vol, work, log, status, summary)
    except BaseException as err:  # noqa: BLE001 - recorded, then the run ends
        summary["error"] = f"{type(err).__name__}: {err}"
        summary["traceback"] = traceback.format_exc()
        with open(log, "a", encoding="utf-8") as f:
            f.write(summary["traceback"])
        rc = 1
    finally:
        mem.close()
        summary["exit"] = rc
        summary["memory_peak_mb"] = {k: round(v, 1) for k, v in mem.peak.items()}
        summary["memory_peak_by_phase_mb"] = {p: {k: round(v, 1) for k, v in d.items()}
                                             for p, d in mem.phase_peak.items()}
        status.set(state="finished" if rc == 0 else "failed", phase="done", exit=rc)
        status.close()
        try:
            write_json(run_vol / "summary.json", summary)
            shutil.copy2(work / "memory.csv", run_vol / "memory.csv")
            with open(log, "rb") as fi, gzip.open(run_vol / "log.txt.gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
        except OSError as err:
            print(f"could not save the run's files: {err}", file=sys.stderr, flush=True)
    return rc


def machine_info() -> dict:
    import platform

    import psutil

    info = {"python": platform.python_version(), "cpu_count": os.cpu_count(),
            "memory_gb": round(psutil.virtual_memory().total / GB, 1)}
    try:
        info["cpus_usable"] = len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    cg = _cgroup_dir()
    if cg is not None:
        limit = _read_int(cg / "memory.max")
        if limit is None:
            limit = _read_int(cg / "memory.limit_in_bytes")  # version 1 (a huge number when there's none)
        info["cgroup_memory_max_gb"] = None if limit is None or limit > 1 << 60 else round(limit / GB, 1)
        try:
            info["cgroup_cpu_max"] = (cg / "cpu.max").read_text().strip()
        except OSError:
            pass
    try:
        info["cpu_model"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                                 if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    try:
        info["code_commit"] = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    du = shutil.disk_usage("/")
    info["disk_free_gb_at_start"] = round(du.free / GB, 1)
    return info


def _run(spec: dict, vol: Path, work: Path, log: Path, status: Status, summary: dict) -> int:
    program = spec["program"]
    phases = status.phases
    sandag = vol / "sandag"
    if not (sandag / "sandag-abm3-example" / "configs").exists():
        raise SystemExit("the example isn't on the volume: run prepare-data first")

    # 1. configs (and data) on the container's own disk
    status.set(phase="copy")
    t = time.perf_counter()
    example = work / "example"
    if not example.exists():
        shutil.copytree(sandag / "sandag-abm3-example", example)
    if spec.get("data", "full") == "example":
        data = example / "data"
    else:
        src = sandag / "data-full"
        if not (src / ".checked").exists():
            raise SystemExit("the full-scale data isn't on the volume: run prepare-data first")
        if spec.get("copy_data", True):
            data = work / "data-full"
            if not data.exists():
                shutil.copytree(src, data)
        else:
            data = src
    phases["copy_s"] = round(time.perf_counter() - t, 1)
    summary["data"] = {"folder": str(data), "gb": round(folder_gb(data), 2)}

    env = dict(os.environ)
    run_dir = work / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_vol = vol / "runs" / spec["run_id"]
    py = sys.executable

    if program == "asim_core":
        # 2. asim_core's skim file
        status.set(phase="skims")
        asim_work = work / "asim_core_work"
        rc = run_logged([py, "-c", PREPARE_ASIM_CORE, REPO / "asim_core" / "src", example, data, asim_work], log,
                        env=env)
        if rc:
            return rc
        prepared = last_json(log, "PREPARED") or {}
        phases["skims_s"] = round(prepared.get("secs", float("nan")), 1)
        summary["skims"] = {"path": prepared.get("path"), "gb": round(folder_gb(asim_work / "cache"), 1)}
        # 3. the model
        status.set(phase="model")
        events = run_dir / "events.jsonl"
        status.events = events
        t = time.perf_counter()
        rc = run_logged([py, REPO / "probes" / "sandag_full" / "run_scale.py", "--child",
                         "--run-dir", run_dir, "--events", events, "--example-dir", example, "--data", data,
                         "--work", asim_work, "--households", spec["households"], "--processes", spec["processes"],
                         "--skims", spec.get("skims") or "default",
                         *(["--shadow-pricing"] if spec.get("shadow_pricing") else [])], log, env=env)
        phases["model_s"] = round(time.perf_counter() - t, 1)
        steps, info = asim_core_steps(events)
        summary["steps"] = steps
        summary["asim_core"] = info
        if events.exists():
            shutil.copy2(events, run_vol / "events.jsonl")
        # one process: Runner(output_dir=<run>/output); several: run_in_groups' Runner, <run>/run/output
        outputs = run_dir / "output" if (run_dir / "output").exists() else run_dir / "run" / "output"
    elif program == "asim1":
        src = asim1_source(spec, work, log)
        summary["asim1_source"] = {"ref": spec.get("asim1_ref") or "self",
                                   "commit": (src / "ASIM1_COMMIT").read_text().strip()
                                   if (src / "ASIM1_COMMIT").exists() else summary["machine"].get("code_commit")}
        env["PYTHONPATH"] = str(src) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        package_record(src, summary["asim1_source"]["commit"])
        cache = work / "asim1_cache"
        cache.mkdir(parents=True, exist_ok=True)
        sharrow = wants_sharrow(spec)
        sharrow_cache = work / "sharrow_cache" if sharrow else None
        overlay = settings_overlay(work / "overlay", spec, "asim1", cache, sharrow_cache)
        patches = [p for p in spec.get("patches") or [] if p != "sharrow"]  # "sharrow" isn't a harness patch
        if spec.get("asim1_skims") == "flipped":  # 2. the memory-mapped skim files (the pull requests' build)
            status.set(phase="skims")
            script = work / "prepare_asim1.py"
            script.write_text(PREPARE_ASIM1, encoding="utf-8")
            rc = run_logged([py, script, example, data, overlay, cache, work / "prepare_asim1"], log, env=env)
            if rc:
                return rc
            prepared = last_json(log, "PREPARED") or {}
            phases["skims_s"] = round(prepared.get("secs", float("nan")), 1)
            summary["skims"] = {"gb": round(folder_gb(cache), 1)}
        if sharrow:  # 2b. sharrow's one-time compile: the model on a few households in one process
            status.set(phase="sharrow_compile")
            n = SHARROW_COMPILE_HOUSEHOLDS["example" if spec.get("data") == "example" else "full"]
            compile_spec = {**spec, "households": n, "processes": 1}
            compile_overlay = settings_overlay(work / "overlay_compile", compile_spec, "asim1", cache, sharrow_cache)
            compile_out = run_dir / "asim1_sharrow_compile"
            status.asim1 = Asim1Progress(compile_out)
            kept = vol / "sharrow_cache"  # compiled code an earlier run left: sharrow uses what still matches
            from_volume = 0
            if kept.exists():
                shutil.copytree(kept, sharrow_cache, dirs_exist_ok=True)
                from_volume = sum(1 for f in sharrow_cache.rglob("*") if f.is_file())
            t = time.perf_counter()
            log_at = log.stat().st_size if log.exists() else 0
            rc = run_logged([py, REPO / "asim_core" / "harness" / "run_asim1.py", "--example-dir", example,
                             "--configs", compile_overlay, "configs/common", "configs/resident", "--data", data,
                             "--ext", "extensions", "--households", n, "--out", compile_out, "--split-memory",
                             *(["--patch", *patches] if patches else [])], log, env=env, cwd=REPO)
            phases["sharrow_compile_s"] = round(time.perf_counter() - t, 1)
            summary["sharrow"] = {"compile_households": n, "compile_processes": 1, "compile_exit": rc,
                                  "cache_files_from_volume": from_volume,
                                  "compiled_in_compile_run": sharrow_compiles(log, log_at),
                                  "compile_steps": asim1_steps(compile_out),
                                  "cache_mb": round(folder_gb(sharrow_cache) * 1024, 1) if sharrow_cache.exists() else 0}
            for f in compile_out.glob("asim_core_profile*.csv"):
                shutil.copy2(f, run_vol / ("sharrow_compile." + f.name))
            if rc:
                return rc
            keep_sharrow_cache(sharrow_cache, kept)
            shutil.rmtree(compile_out, ignore_errors=True)  # its pipeline: not needed, and the disk is shared
        # 3. the model
        status.set(phase="model")
        out = run_dir / "asim1"
        status.asim1 = Asim1Progress(out)
        t = time.perf_counter()
        log_at = log.stat().st_size if log.exists() else 0
        rc = run_logged([py, REPO / "asim_core" / "harness" / "run_asim1.py", "--example-dir", example,
                         "--configs", overlay, "configs/common", "configs/resident", "--data", data,
                         "--ext", "extensions", "--households", spec["households"], "--out", out, "--split-memory",
                         *(["--patch", *patches] if patches else []),
                         *(["--spawn"] if spec["processes"] > 1 and spec.get("spawn", True) else [])],
                        log, env=env, cwd=REPO)
        phases["model_s"] = round(time.perf_counter() - t, 1)
        if sharrow:
            summary["sharrow"]["cache_mb_after_run"] = round(folder_gb(sharrow_cache) * 1024, 1)
            # formulas the compile run didn't reach, compiled in the run itself (by each process that needs one)
            summary["sharrow"]["compiled_in_run"] = sharrow_compiles(log, log_at)
            keep_sharrow_cache(sharrow_cache, vol / "sharrow_cache")  # what the run itself compiled, too
        summary["steps"] = asim1_steps(out)
        for f in out.glob("asim_core_profile*.csv"):
            shutil.copy2(f, run_vol / f.name)
        outputs = out
    else:
        raise SystemExit(f"unknown program {program!r}")

    summary["steps_total_s"] = round(sum(r["wall_s"] or 0 for r in summary.get("steps", [])
                                         if r.get("wall_s") == r.get("wall_s")), 1)
    if spec.get("keep_outputs", True) and outputs.exists():
        status.set(phase="save")
        t = time.perf_counter()
        summary["outputs"] = copy_outputs(outputs, run_vol / "outputs")
        phases["save_s"] = round(time.perf_counter() - t, 1)
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare-data")
    a.add_argument("--vol", required=True)
    a.add_argument("--work", required=True)
    a.add_argument("--again", action="store_true")
    a.add_argument("--run-id", default="")
    b = sub.add_parser("run")
    b.add_argument("--spec", required=True)
    b.add_argument("--vol", required=True)
    b.add_argument("--work", required=True)
    args = p.parse_args(argv)
    return prepare_data(args) if args.cmd == "prepare-data" else run(args)


if __name__ == "__main__":
    sys.exit(main())
