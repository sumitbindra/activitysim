#!/usr/bin/env python
"""
Can this computer run SANDAG's full-scale model with asim_core?

SANDAG's skims (about 1,750 matrices of 4,947 x 4,947 zones, ~160 GB as
float32) are several times bigger than a workstation's memory, so the
answer depends on reading them from disk fast enough. This times exactly
that, on ActivitySim's full-scale SANDAG ABM3 example data. It doesn't run
the model.

Separate from asim_core: it uses asim_core's skim file and lookups as they
are and changes nothing in them.

Stages, each skipped when already done (``--stages`` picks some, ``--redo``
redoes them):

  check     this computer: memory, cores, power, free disk where the data goes
  download  the data (16 parts, 28 GB), each part checked against its checksum;
            an interrupted download resumes
  unpack    the parts, streamed in order (no temporary files), ~50 GB; every
            file checked against its checksum
  skims     asim_core's skim file from the 10 skim files (~160 GB)
  reads     the skims read the way three model steps read them, three ways

From the repository root, in the environment with asim_core's requirements
(and ``pip install zstandard`` for unpacking)::

    python probes/sandag_full/probe.py
    python probes/sandag_full/probe.py --work D:/sandag_full    # the ~240 GB elsewhere
    python probes/sandag_full/probe.py --stages reads --households 200000

Writes ``<work>/report.md`` (paste it back) and ``<work>/results.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "asim_core" / "src"))

from asim_core.lookups import skim_lookup  # noqa: E402  (asim_core's lookup, as its steps use it)
from asim_core.skim_access import _read_copy  # noqa: E402  (one skim read whole from the file)
from asim_core.skims import SkimStore, ZonePairs, import_omx  # noqa: E402

# --- settings: change these, or pass them on the command line -------------------------------------------
WORK = HERE / "work"            # where the data, the skim file and the report go (~240 GB)
HOUSEHOLDS = 100_000            # households the timed steps stand for (0: the whole region)
MATRICES = 30                   # skims timed per step and way of reading; the rest are estimated
WHOLE_STEP_LIMIT_MIN = 45       # time a whole trip mode choice step too, if estimated under this
# from the example's own 100-household reference run (test/regress/final_*.csv)
TOURS_PER_PERSON = 237 / 173
TRIPS_PER_TOUR = 641 / 237
WORKER_SHARE = 0.5              # persons choosing a work location (estimate)
SAMPLE_SIZE = 30                # destinations sampled per chooser (SANDAG's SAMPLE_SIZE)
# share of trips, and of tours' outbound and return legs, in each skim time period (reference run)
PERIODS = ["EA", "AM", "MD", "PM", "EV"]
TRIP_PERIODS = {"EA": 0.01, "AM": 0.20, "MD": 0.43, "PM": 0.26, "EV": 0.10}
TOUR_OUT = {"EA": 0.01, "AM": 0.30, "MD": 0.44, "PM": 0.16, "EV": 0.09}
TOUR_BACK = {"EA": 0.00, "AM": 0.04, "MD": 0.40, "PM": 0.35, "EV": 0.21}
# ---------------------------------------------------------------------------------------------------------

URL = "https://github.com/ActivitySim/sandag-abm3-example/releases/download/v0.2.0/data-full.tar.zst.part{:03}"
# from the example's exercise.py
PART_SHA256 = {
    0: "adeae9915a0402b87937ba19e6732396d29813cec64bb1b1d2c66e336ca349a4",
    1: "4322559d96c7c1521760f875da7aeb92b9dae7a19824717f5c1ae086623f15a0",
    2: "ee1cdab914dcba7a0feb01b65822c6160be3f60aba29f797259c7dd0a2a40d3a",
    3: "a6751f10aee9deec531582862368519f70f6d6f03f344bf82397d099d36537e1",
    4: "13f04db524324b48b9244e872cc997c97a0a920548ce5d5ef3fe4af7f09e9517",
    5: "1663dfaf6eda027850f7c79a783d646bdc58a6a588bc1308fc31ea9cb3f85f2d",
    6: "a204166e2875368314cae7070fcd77591603c75565986dfb4b171b1e08400c4f",
    7: "3df78f56eb383c4adba4e32ccf78700151e71a8271f3f525317574cdcb61adbb",
    8: "7dfb447beaf4e5fc2f9656c7e6427a1149f3a0f3c5f6f7c285b508a279d7eab5",
    9: "6e49b3738acfd0778becaf984f570906cfbc600e14f2de0d03c627f95c61afde",
    10: "c35b7c7f83be21159b20da8185cb5bd78b812378b424c20bdc1f5df51b283921",
    11: "5b0c7ad009115830fbedaee9dd33981b3bab23b3b7177a7a0a8f3c871decf989",
    12: "35b664eedaece82b9ae0167664e618a7daa4079ca99ebf8cc01dd61d7ff4a51b",
    13: "767cc029fe36e0a67446cf822c4e34525053a0857228efb2f50c17785e88a7a1",
    14: "0cce0a90ac662e2d40d89abd28640dd5457e74f0b1a4eabd5f53f747955fe335",
    15: "776fed4a3bd01e98caa4aea4f36c99465af252d5ae1a66d66897496271805e35",
}
DATA_SHA256 = {
    "households.parquet": "c75156d739ae71b01e0d3be7563b04a115b987bd8e8587173d7957aab58f4a89",
    "persons.parquet": "f41434b49d87aa9bb19296c5ae271c25a07356e3e370659a6230017c82c881b7",
    "land_use.parquet": "a2b41246fbfed8250e9fcda0853da1bd33a05cf5d0699f965a93759e39c8071b",
    "maz_maz_walk.parquet": "8759bdae920e6f507120e68eab3ead2e7738e240c22512469bc734cc95bb7c59",
    "maz_maz_bike.parquet": "9ad9f5108b5dd88d893bc2cb56354400fe29749310d39919bc9e88e9b5ddb036",
    "maz_stop_walk.parquet": "f94fe8690db2342546be3592da4f20088bce7b026749f626a66ce2126555946e",
    "traffic_skims_EA.omx": "fe097d769c373bd37ab24f57ff102c70213055aae73be9a5a9c3d5d762bf2f0e",
    "traffic_skims_AM.omx": "e31e1005897eaf30e3415b12c93696d88fbc42ee6c9b75f35178ad196f0eb80f",
    "traffic_skims_MD.omx": "5cdd041d4324f7898b17b22555af65201ed323cebaf7ba34a0351df981db733c",
    "traffic_skims_PM.omx": "434996674399cdfd1073c4d24cd8b3a5691c541f97386a8d29c4833b9ce85c7f",
    "traffic_skims_EV.omx": "91c762df3288867a050395691cf1f13b9850f6e8ea55163730f8fceb4f8fca98",
    "transit_skims_EA.omx": "96111a202d4d2630fd2e749f9a3f96dbc6f314d4a3abb4d5cb92f0ff1337d6d0",
    "transit_skims_AM.omx": "7fc26ce47bfc4c6844a6fcd193d4808dda711bf2a8e02a788b33ba21d000b88f",
    "transit_skims_MD.omx": "535309745b79ad8a71601228b4bb6824e2996632fe177fe9e8cd7b56693eef4d",
    "transit_skims_PM.omx": "20d9af6f6be2f78ce81f817aca01eb05611a7a1702e9de896db8a918af11421f",
    "transit_skims_EV.omx": "6fcec702b5d4ebc01e88b5dec075fcc9b7ee6c26d32a751dc3b99536e80a336d",
}
STAGES = ["check", "download", "unpack", "skims", "reads"]
GB = 1e9
# disk, from the run on a Windows laptop: 30.0 GB of parts, 31.0 GB unpacked, a 171.8 GB skim file
PARTS_GB = 31
UNPACKED_GB = 33
SKIMS_GB = 175  # the skim file and the 2 GB its build keeps spare

try:
    import psutil
except ImportError:  # memory columns are left out
    psutil = None


def say(*a):
    print(*a, flush=True)


# --- results kept between runs ------------------------------------------------------------------------


class Results:
    def __init__(self, work: Path):
        self.path = work / "results.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def __getitem__(self, k):
        return self.data.get(k, {})

    def __setitem__(self, k, v):
        self.data[k] = v
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")


# --- memory and disk ----------------------------------------------------------------------------------


class Watch:
    """While it runs: the lowest memory the system had available and the highest this process held."""

    def __init__(self, every: float = 0.2):
        self.every = every
        self.min_available = None
        self.max_working_set = 0
        self.max_own = 0
        self._stop = threading.Event()

    def _sample(self):
        vm = psutil.virtual_memory()
        mi = psutil.Process().memory_info()
        self.min_available = vm.available if self.min_available is None else min(self.min_available, vm.available)
        self.max_working_set = max(self.max_working_set, mi.rss)  # includes mapped skim pages
        own = getattr(mi, "private", None)  # Windows: private bytes
        if own is None:
            own = mi.rss - getattr(mi, "shared", 0)  # Linux: less the file pages
        self.max_own = max(self.max_own, own)

    def _loop(self):
        while not self._stop.wait(self.every):
            self._sample()

    def __enter__(self):
        if psutil is not None:
            self._sample()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if psutil is not None:
            self._stop.set()
            self._thread.join()
            self._sample()

    def as_dict(self):
        if psutil is None:
            return {}
        return {"min_available_gb": round(self.min_available / GB, 1),
                "max_working_set_gb": round(self.max_working_set / GB, 2),
                "max_own_gb": round(self.max_own / GB, 2)}


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / GB


def need_space(path: Path, gb: float, what: str):
    free = free_gb(path)
    if free < gb:
        raise SystemExit(f"not enough disk for {what}: {gb:.0f} GB needed, {free:.0f} GB free at {path}. "
                         f"Free some space, pass --delete-parts after unpacking, or pass --work on another drive.")


def drive_kind(path: Path) -> str:
    if os.name != "nt":
        return "n/a"
    import ctypes

    root = os.path.splitdrive(str(path.resolve()))[0] + "\\"
    kinds = {2: "removable", 3: "local disk", 4: "NETWORK DRIVE", 5: "CD", 6: "RAM disk"}
    return kinds.get(ctypes.windll.kernel32.GetDriveTypeW(root), "unknown")


def forget_cached(path: Path) -> bool:
    """Linux: drop the file's pages from the system's cache, so the next reads come from disk. Elsewhere
    nothing is done: the skim file, several times bigger than memory, doesn't stay in the cache anyway."""
    if not hasattr(os, "posix_fadvise"):
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return True


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


# --- check --------------------------------------------------------------------------------------------


def _device(path: Path) -> int:
    """The disk a path is on (its nearest existing folder's)."""
    while not path.exists():
        path = path.parent
    return os.stat(path).st_dev


def disk_needed(args) -> dict[str, int]:
    """GB needed in each place still to fill: the data (parts and unpacked files together while unpacking),
    then the skim file; at the peak when both are on one disk."""
    unpacked = (args.data / ".checked").exists()
    data_peak = 0 if unpacked else PARTS_GB + UNPACKED_GB
    data_after = 0 if unpacked else UNPACKED_GB + (0 if args.delete_parts else PARTS_GB)
    skims = 0 if (args.work / "skims").exists() else SKIMS_GB
    if _device(args.work) == _device(args.data):
        return {str(args.work): max(data_peak, data_after + skims)}
    return {str(args.work): skims, str(args.data): data_peak}


def stage_check(args, res: Results):
    info = {"computer": platform.platform(), "python": platform.python_version(), "logical_cpus": os.cpu_count(),
            "work": str(args.work), "drive": drive_kind(args.work), "free_disk_gb": round(free_gb(args.work)),
            "data": str(args.data), "data_drive": drive_kind(args.data), "data_free_disk_gb": round(free_gb(args.data))}
    if psutil is not None:
        vm = psutil.virtual_memory()
        info.update(physical_cores=psutil.cpu_count(logical=False), memory_gb=round(vm.total / GB, 1),
                    available_gb=round(vm.available / GB, 1))
        battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
        info["power"] = "n/a" if battery is None else ("plugged in" if battery.power_plugged else "ON BATTERY")
    else:
        info["note"] = "psutil not installed: no memory figures (pip install psutil)"
    for mod in ("numpy", "tables", "pyarrow", "zstandard"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = "MISSING"
    info["disk_needed_gb"] = disk_needed(args)
    for k, v in info.items():
        say(f"  {k}: {v}")
    warnings = []
    if "NETWORK DRIVE" in (info["drive"], info["data_drive"]):
        warnings.append("a network drive: pass --work (and --data) on a local SSD")
    if info.get("power") == "ON BATTERY":
        warnings.append("on battery: plug in, and use the best-performance power mode")
    for folder, gb in info["disk_needed_gb"].items():
        free = free_gb(Path(folder))
        if free < gb:
            warnings.append(f"{folder}: {free:.0f} GB free, about {gb} GB needed"
                            + ("" if args.delete_parts else " (less with --delete-parts)")
                            + "; --data puts the data on another drive")
    if info["zstandard"] == "MISSING":
        warnings.append("pip install zstandard (needed to unpack)")
    info["warnings"] = warnings
    for w in warnings:
        say(f"  WARNING: {w}")
    res["check"] = info


# --- download -----------------------------------------------------------------------------------------


def download(url: str, path: Path, expected: str, tries: int = 4):
    """Download to ``path``, resuming a partial file; check the checksum. A ``.ok`` file marks it checked."""
    ok = path.with_name(path.name + ".ok")
    if ok.exists() and path.exists() and ok.read_text().strip() == expected:
        return "already there"
    for attempt in range(1, tries + 1):
        have = path.stat().st_size if path.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:  # the server sent it all again
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                with open(path, "ab" if have else "wb") as f:
                    got, last = have, time.time()
                    while chunk := r.read(1 << 22):
                        f.write(chunk)
                        got += len(chunk)
                        if time.time() - last > 15:
                            say(f"    {got / GB:.2f} of {total / GB:.2f} GB")
                            last = time.time()
        except urllib.error.HTTPError as err:
            if err.code == 416 and have:  # already complete
                pass
            elif attempt == tries:
                raise
            else:
                say(f"    {err}; retrying")
                time.sleep(5 * attempt)
                continue
        except OSError as err:
            if attempt == tries:
                raise
            say(f"    {err}; resuming")
            time.sleep(5 * attempt)
            continue
        if sha256(path) == expected:
            ok.write_text(expected)
            return "downloaded"
        say("    checksum differs: downloading it again")
        path.unlink()
    raise SystemExit(f"could not download {url} intact")


def parts_folder(args) -> Path:
    return args.data.parent / "download"  # next to the data


def stage_download(args, res: Results):
    folder = parts_folder(args)
    if (args.data / ".checked").exists():
        say("  the data is already unpacked and checked")
        return
    t0 = time.perf_counter()
    for i, expected in PART_SHA256.items():
        path = folder / f"data-full.tar.zst.part{i:03}"
        if not (path.with_name(path.name + ".ok")).exists():
            need_space(folder, 2.0, f"part {i}")  # one part
        say(f"  part {i + 1} of {len(PART_SHA256)}: {download(URL.format(i), path, expected)}")
    res["download"] = {"minutes": round((time.perf_counter() - t0) / 60, 1),
                       "gb": round(sum(p.stat().st_size for p in folder.glob("*.part*") if p.suffix != ".ok") / GB, 1)}


# --- unpack -------------------------------------------------------------------------------------------


class Parts:
    """The parts, one after another, read as one file (they are slices of one .tar.zst)."""

    def __init__(self, paths):
        self.paths = list(paths)
        self.f = None

    def read(self, n=-1):
        out = b""
        while n < 0 or len(out) < n:
            if self.f is None:
                if not self.paths:
                    break
                self.f = open(self.paths.pop(0), "rb")
            chunk = self.f.read(-1 if n < 0 else n - len(out))
            if not chunk:
                self.f.close()
                self.f = None
                continue
            out += chunk
        return out

    def close(self):
        if self.f is not None:
            self.f.close()


def unpack(parts, out: Path):
    """Stream the archive into ``out``: regular files only, nothing outside ``out``."""
    import zstandard

    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    src = Parts(parts)
    try:
        reader = zstandard.ZstdDecompressor().stream_reader(src, read_across_frames=True)
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for m in tar:
                target = (out / m.name).resolve()
                if root not in target.parents and target != root:
                    raise SystemExit(f"archive entry outside the folder: {m.name}")
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    say(f"    {m.name} ({m.size / GB:.2f} GB)")
                    with tar.extractfile(m) as fsrc, open(target, "wb") as fdst:
                        shutil.copyfileobj(fsrc, fdst, 1 << 24)
    finally:
        src.close()


def stage_unpack(args, res: Results):
    data = args.data
    marker = data / ".checked"
    if not marker.exists():
        need_space(data.parent, UNPACKED_GB, "the unpacked data")
        parts = [parts_folder(args) / f"data-full.tar.zst.part{i:03}" for i in PART_SHA256]
        missing = [p.name for p in parts if not p.exists()]
        if missing:
            raise SystemExit(f"parts missing (run the download stage): {missing}")
        t0 = time.perf_counter()
        unpack(parts, data)
        say("  checking the files")
        bad = [n for n, h in DATA_SHA256.items() if not (data / n).exists() or sha256(data / n) != h]
        if bad:
            raise SystemExit(f"unpacked files missing or different: {bad}")
        marker.write_text("all files match their checksums\n")
        res["unpack"] = {"minutes": round((time.perf_counter() - t0) / 60, 1),
                         "gb": round(sum(f.stat().st_size for f in data.iterdir()) / GB, 1)}
    else:
        say("  already unpacked and checked")
    if args.delete_parts:
        for p in parts_folder(args).glob("data-full.tar.zst.part*"):
            p.unlink()
        say("  parts deleted")


# --- skims --------------------------------------------------------------------------------------------


def skim_files(data: Path) -> list[Path]:
    return sorted(data.glob("traffic_skims_*.omx")) + sorted(data.glob("transit_skims_*.omx"))


def stage_skims(args, res: Results):
    import tables

    out = args.work / "skims"
    if out.exists():
        say(f"  already built: {SkimStore(out)}")
        return
    files = skim_files(args.data)
    if not files:
        raise SystemExit(f"no skim files in {args.data}")
    n, shape = 0, None
    for f in files:
        with tables.open_file(str(f)) as h:
            nodes = h.list_nodes("/data")
            n += len(nodes)
            shape = tuple(int(x) for x in nodes[0].shape)
    size = n * shape[0] * shape[1] * 4 / GB
    say(f"  {n} matrices of {shape[0]:,} x {shape[1]:,} zones: a {size:.0f} GB file")
    need_space(args.work, size + 2, "the skim file")
    source = sum(f.stat().st_size for f in files)
    stop = threading.Event()
    t0 = time.perf_counter()

    def progress():  # the skim files read so far
        proc = psutil.Process() if psutil is not None else None
        start = _read_bytes(proc)
        while not stop.wait(60):
            done = (_read_bytes(proc) - start) / source if proc is not None else None
            pct = "" if done is None else f", about {min(done, 1):.0%} of the skim files read"
            say(f"    {(time.perf_counter() - t0) / 60:.0f} min{pct}")

    th = threading.Thread(target=progress, daemon=True)
    th.start()
    try:
        with Watch() as w:
            store = import_omx(files, out, periods=PERIODS, zone_ids="omx")  # asim_core's own import
    finally:
        stop.set()
    minutes = (time.perf_counter() - t0) / 60
    say(f"  built in {minutes:.1f} min: {store}")
    res["skims"] = {"minutes": round(minutes, 1), "matrices": store.shape[0], "zones": store.shape[1],
                    "file_gb": round(store.shape[0] * store.shape[1] * store.shape[2] * 4 / GB, 1), **w.as_dict()}


def _read_bytes(proc) -> int:
    if proc is None:
        return 0
    io = proc.io_counters()
    return getattr(io, "read_chars", 0) or io.read_bytes  # Linux counts cached reads in read_chars


# --- reads --------------------------------------------------------------------------------------------


class Step:
    """A model step as skim reads: (skim name, zone pairs) for each lookup."""

    def __init__(self, name: str, rows: str):
        self.name, self.rows, self.reads = name, rows, []


def zone_weights(store: SkimStore, data: Path):
    """Households (origins) and households plus jobs (destinations) by skim zone, from the land use; equal
    weights if it can't be read."""
    try:
        import pandas as pd

        lu = pd.read_parquet(data / "land_use.parquet")
        cols = {c.lower(): c for c in lu.columns}
        taz = cols.get("taz")
        hh, emp = cols.get("hh") or cols.get("households"), cols.get("emp_total")
        by = lu.groupby(lu[taz])[[hh, emp]].sum()
        zones = store.omx_zone_numbers
        pos = pd.Index(zones if zones is not None else np.arange(1, store.shape[1] + 1))
        idx = pos.get_indexer(by.index)
        o = np.zeros(store.shape[1])
        d = np.zeros(store.shape[1])
        o[idx[idx >= 0]] = by[hh].to_numpy()[idx >= 0]
        d[idx[idx >= 0]] = (by[hh] + by[emp]).to_numpy()[idx >= 0]
        if o.sum() > 0 and d.sum() > 0:
            return o / o.sum(), d / d.sum(), "the land use: origins by households, destinations by households and jobs"
    except Exception as err:  # noqa: BLE001
        say(f"  land use not used ({type(err).__name__}: {err}); zones weighted equally")
    z = store.shape[1]
    return np.full(z, 1 / z), np.full(z, 1 / z), "every zone equally likely"


def population(args) -> dict:
    hh_full = persons_full = None
    try:
        import pyarrow.parquet as pq

        hh_full = pq.ParquetFile(args.data / "households.parquet").metadata.num_rows
        persons_full = pq.ParquetFile(args.data / "persons.parquet").metadata.num_rows
    except Exception:  # noqa: BLE001
        pass
    per_hh = persons_full / hh_full if hh_full else 2.7
    households = args.households or hh_full or HOUSEHOLDS
    persons = round(households * per_hh)
    tours = round(persons * TOURS_PER_PERSON)
    return {"households": households, "region_households": hh_full, "persons": persons, "tours": tours,
            "trips": round(tours * TRIPS_PER_TOUR), "workers": round(persons * WORKER_SHARE)}


def build_steps(store: SkimStore, pop: dict, o_w, d_w, seed: int = 1) -> list[Step]:
    rng = np.random.default_rng(seed)
    z = store.shape[1]
    names = store.names
    of_period = {p: [n for n in names if n.endswith("__" + p)] for p in PERIODS}
    plain = [n for n in names if "__" not in n]

    def pairs(n):
        return rng.choice(z, n, p=o_w), rng.choice(z, n, p=d_w)

    steps = []
    trip = Step("trip mode choice", f"{pop['trips']:,} trips, each its period's skims")
    o, d = pairs(pop["trips"])
    period = rng.choice(PERIODS, len(o), p=[TRIP_PERIODS[p] for p in PERIODS])
    for p in PERIODS:
        zp = ZonePairs(o[period == p], d[period == p], z)
        trip.reads += [(n, zp) for n in of_period[p] + plain]
    steps.append(trip)

    tour = Step("tour mode choice", f"{pop['tours']:,} tours, both legs' periods' skims")
    o, d = pairs(pop["tours"])
    out = rng.choice(PERIODS, len(o), p=[TOUR_OUT[p] for p in PERIODS])
    back = rng.choice(PERIODS, len(o), p=[TOUR_BACK[p] for p in PERIODS])
    for p in PERIODS:
        zp = ZonePairs(o[out == p], d[out == p], z)
        tour.reads += [(n, zp) for n in of_period[p] + plain]
        zp = ZonePairs(d[back == p], o[back == p], z)
        tour.reads += [(n, zp) for n in of_period[p]]
    steps.append(tour)

    loc = Step("work location logsums", f"{pop['workers']:,} workers x {SAMPLE_SIZE} sampled destinations, "
                                        "AM and PM skims")
    home = rng.choice(z, pop["workers"], p=o_w).repeat(SAMPLE_SIZE)
    dest = rng.choice(z, len(home), p=d_w)
    zp = ZonePairs(home, dest, z)
    loc.reads += [(n, zp) for n in of_period["AM"] + plain] + [(n, zp.reversed()) for n in of_period["PM"]]
    steps.append(loc)
    return steps


class Ways:
    """Three ways to read one skim at a step's zone pairs; all give the same values."""

    def __init__(self, store: SkimStore):
        self.store = store
        self._order = {}

    def rows(self, name, zp):
        """As asim_core's steps read skims today: memory-mapped, in the rows' order."""
        return skim_lookup(self.store[name], None, None, zp)

    def order(self, zp):
        if id(zp) not in self._order:
            self._order[id(zp)] = (zp, np.argsort(zp.flat, kind="stable"))
        return self._order[id(zp)][1]

    def file_order(self, name, zp):
        """Memory-mapped, in the file's order, values then put back in the rows' order."""
        srt = self.order(zp)
        out = np.empty(len(srt), self.store.dtype)
        out[srt] = self.store[name].reshape(-1).take(zp.flat[srt])
        return out

    def whole(self, name, zp):
        """The skim read whole (one plain read), looked up in memory, then let go."""
        return skim_lookup(_read_copy(self.store, name), None, None, zp)


WAYS = {"rows": "memory-mapped, rows' order (asim_core today)",
        "file_order": "memory-mapped, file order",
        "whole": "each skim read whole, one at a time"}


def time_reads(store_path: Path, reads, way: str) -> tuple[float, dict]:
    store = SkimStore(store_path)  # a fresh mapping, let go after
    ways = Ways(store)
    fn = getattr(ways, way)
    for _, zp in reads:  # sorting is per set of zone pairs, shared by the step's skims: not timed per skim
        if way == "file_order":
            ways.order(zp)
    with Watch() as w:
        t0 = time.perf_counter()
        for name, zp in reads:
            fn(name, zp)
        secs = time.perf_counter() - t0
    del ways, store
    return secs, w.as_dict()


def sequential_pass(path: Path) -> dict:
    """Every byte of the skim file read in order: the disk's own speed, and the least a step reading every
    skim could take."""
    forget_cached(path)
    buf = bytearray(1 << 26)
    total, t0 = 0, time.perf_counter()
    with open(path, "rb", buffering=0) as f:
        while n := f.readinto(buf):
            total += n
    secs = time.perf_counter() - t0
    forget_cached(path)
    return {"gb": round(total / GB, 1), "seconds": round(secs, 1), "gb_per_s": round(total / GB / secs, 2)}


def stage_reads(args, res: Results):
    from asim_core.skims import DATA

    skims = args.work / "skims"
    store = SkimStore(skims)
    data_file = skims / DATA
    n = store.shape[0]
    file_gb = data_file.stat().st_size / GB
    mem_gb = psutil.virtual_memory().total / GB if psutil is not None else None
    say(f"  {store}; {file_gb:.0f} GB" + (f", memory {mem_gb:.0f} GB" if mem_gb else ""))
    linux_cold = hasattr(os, "posix_fadvise")
    pop = population(args)
    o_w, d_w, weights = zone_weights(store, args.data)
    say(f"  {pop['households']:,} households: {pop['persons']:,} persons, {pop['tours']:,} tours, "
        f"{pop['trips']:,} trips; zones drawn by {weights}")
    out = {"households": pop, "zone_weights": weights, "file_gb": round(file_gb, 1), "memory_gb": mem_gb,
           "matrices": args.matrices,
           "cold_by": "dropping the file from the system cache (Linux)" if linux_cold else
           "reading skims not read since more than memory's worth of the file"}

    say("  reading the whole file in order")
    out["sequential"] = sequential_pass(data_file)
    say(f"    {out['sequential']}")

    # the skims not read since more than memory's worth of the file: the file's start, after the pass
    index = {nm: i for i, nm in enumerate(store.names)}
    cold_limit = n if linux_cold or not mem_gb else int(n * max(0.0, 1 - 1.3 * mem_gb / file_gb))
    if cold_limit < args.matrices * 3:
        say("  WARNING: the skim file isn't much bigger than memory; 'cold' reads may come partly from memory")
        cold_limit = n
    used: set[str] = set()
    steps = build_steps(store, pop, o_w, d_w)
    out["steps"] = []
    for step in steps:
        say(f"  {step.name}: {step.rows}; {len(step.reads):,} skim reads")
        srow = {"step": step.name, "rows": step.rows, "reads": len(step.reads), "ways": {}}
        # the same values every way (a skim not timed after)
        name, zp = step.reads[-1]
        check = Ways(SkimStore(skims))
        same = all(np.array_equal(check.rows(name, zp), getattr(check, w)(name, zp)) for w in ("file_order", "whole"))
        srow["same_values"] = bool(same)
        used.add(name)
        del check
        # file order sorts each set of zone pairs once, for all the step's skims
        distinct = {id(zp): zp for _, zp in step.reads}
        t0 = time.perf_counter()
        for zp in distinct.values():
            np.argsort(zp.flat, kind="stable")
        sort_s = time.perf_counter() - t0
        for way in WAYS:
            pool = [r for r in step.reads if r[0] not in used and index[r[0]] < cold_limit]
            take = pool[:: max(1, len(pool) // args.matrices)][: args.matrices]
            used.update(nm for nm, _ in take)
            forget_cached(data_file)
            cold, mem = time_reads(skims, take, way)
            warm, _ = time_reads(skims, take, way)  # right after: from memory
            per = cold / len(take)
            est = (per * len(step.reads) + (sort_s if way == "file_order" else 0)) / 60
            srow["ways"][way] = {"skims_timed": len(take), "cold_s_per_read": round(per, 4),
                                 "warm_s_per_read": round(warm / len(take), 4), "step_minutes_estimate": round(est, 1),
                                 **mem}
            say(f"    {WAYS[way]}: {per:.3f} s per skim from disk, {warm / len(take):.3f} from memory; "
                f"whole step about {est:.1f} min")
        out["steps"].append(srow)
        res["reads"] = out

    trip = out["steps"][0]
    best = min(trip["ways"], key=lambda w: trip["ways"][w]["step_minutes_estimate"])
    est = trip["ways"][best]["step_minutes_estimate"]
    if args.whole_step and est <= args.whole_step_limit:
        say(f"  a whole trip mode choice step, {WAYS[best]} (about {est:.0f} min)")
        forget_cached(data_file)
        secs, mem = time_reads(skims, steps[0].reads, best)
        out["whole_step"] = {"way": best, "minutes": round(secs / 60, 1), "estimate_minutes": est, **mem}
        say(f"    {secs / 60:.1f} min")
    elif args.whole_step:
        out["whole_step"] = {"skipped": f"estimated {est:.0f} min, over the {args.whole_step_limit} min limit"}
    res["reads"] = out


# --- report -------------------------------------------------------------------------------------------


def write_report(work: Path, res: Results):
    c, r = res["check"], res["reads"]
    lines = ["# SANDAG full scale: can this computer read the skims?", ""]
    if c:
        lines += [f"- {c['computer']}, Python {c['python']}, {c.get('physical_cores', '?')} cores "
                  f"({c['logical_cpus']} logical), memory {c.get('memory_gb', '?')} GB "
                  f"({c.get('available_gb', '?')} available at the start), power: {c.get('power', '?')}",
                  f"- work folder {c['work']} ({c['drive']}), {c['free_disk_gb']} GB free at the start"
                  + (f"; data {c['data']} ({c['data_drive']}), {c['data_free_disk_gb']} GB free"
                     if c.get("data") and Path(c["data"]).parent != Path(c["work"]) else ""),
                  *[f"- WARNING: {w}" for w in c.get("warnings", [])], ""]
    rows = [(s, res[s]) for s in ("download", "unpack", "skims") if res[s]]
    if rows:
        lines += ["| Stage | Minutes | Notes |", "|---|---|---|"]
        for s, v in rows:
            note = {"download": lambda v: f"{v['gb']} GB", "unpack": lambda v: f"{v['gb']} GB",
                    "skims": lambda v: f"{v['matrices']} matrices of {v['zones']:,} zones, {v['file_gb']} GB file; "
                                       f"own memory up to {v.get('max_own_gb', '?')} GB"}[s](v)
            lines.append(f"| {s} | {v['minutes']} | {note} |")
        lines.append("")
    if r:
        pop, seq = r["households"], r["sequential"]
        lines += [f"Skim file {r['file_gb']} GB, memory {r['memory_gb'] and round(r['memory_gb'])} GB. "
                  f"Whole file read in order: {seq['seconds']} s ({seq['gb_per_s']} GB/s).", "",
                  f"Steps for {pop['households']:,} households ({pop['persons']:,} persons, {pop['tours']:,} tours, "
                  f"{pop['trips']:,} trips; the region has "
                  f"{format(pop['region_households'], ',') if pop['region_households'] else 'an unknown number of'} "
                  f"households), random zone pairs, zones drawn by {r['zone_weights']}. Each way of reading timed on {r['matrices']} "
                  f"skims not in memory ('from disk', made so by {r['cold_by']}), then the same skims again "
                  "('from memory'); the whole step estimated from the first.", "",
                  "| Step | Skim reads | Way | Per skim from disk | Per skim from memory | Whole step (estimate) | "
                  "Memory available (lowest) | Process (highest; own) | Same values |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for s in r["steps"]:
            for w, v in s["ways"].items():
                lines.append(f"| {s['step']} ({s['rows']}) | {s['reads']:,} | {WAYS[w]} | {v['cold_s_per_read']:.3f} s "
                             f"| {v['warm_s_per_read']:.3f} s | {v['step_minutes_estimate']} min | "
                             f"{v.get('min_available_gb', '?')} GB | {v.get('max_working_set_gb', '?')} GB; "
                             f"{v.get('max_own_gb', '?')} GB | {'yes' if s['same_values'] else 'NO'} |")
        ws = r.get("whole_step")
        if ws:
            lines += ["", ("Whole trip mode choice step, " + WAYS[ws["way"]] + f": {ws['minutes']} min (estimated "
                           f"{ws['estimate_minutes']}); memory available down to {ws.get('min_available_gb', '?')} GB.")
                      if "minutes" in ws else f"Whole trip mode choice step not timed: {ws['skipped']}."]
        lines += ["", "A step's time here is only its skim reads (no model computing). 1.x as SANDAG runs it holds "
                  "every skim in memory (the skim file's size, plus its tables); asim_core reads them from the file "
                  "as a step needs them, and the computer keeps what fits."]
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--work", type=Path, default=WORK, help="where the data, skim file and report go")
    p.add_argument("--data", type=Path, default=None,
                   help="where the data is unpacked (default <work>/data-full; the parts go next to it)")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    p.add_argument("--redo", nargs="+", choices=["skims"], default=[],
                   help="rebuild the skim file (download and unpack check their own work)")
    p.add_argument("--households", type=int, default=HOUSEHOLDS, help="households the steps stand for (0: all)")
    p.add_argument("--matrices", type=int, default=MATRICES, help="skims timed per step and way")
    p.add_argument("--no-whole-step", dest="whole_step", action="store_false",
                   help="don't time a whole trip mode choice step")
    p.add_argument("--whole-step-limit", type=float, default=WHOLE_STEP_LIMIT_MIN,
                   help="time the whole step only if estimated under this many minutes")
    p.add_argument("--delete-parts", action="store_true", help="delete the downloaded parts once unpacked")
    args = p.parse_args(argv)
    args.work = args.work.resolve()
    args.data = (args.data or args.work / "data-full").resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    res = Results(args.work)
    if "skims" in args.redo and (args.work / "skims").exists():
        shutil.rmtree(args.work / "skims")
    stages = {"check": stage_check, "download": stage_download, "unpack": stage_unpack,
              "skims": stage_skims, "reads": stage_reads}
    for name in STAGES:
        if name in args.stages:
            say(f"== {name}")
            t0 = time.perf_counter()
            stages[name](args, res)
            say(f"   {name}: {(time.perf_counter() - t0) / 60:.1f} min")
            write_report(args.work, res)
    say("\n".join(write_report(args.work, res)))
    say(f"\nReport: {args.work / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
