"""
SANDAG's full-scale model on Modal, 1.x and asim_core side by side, started
and watched over HTTPS.

Deploy once, from a computer with Modal set up (``pip install modal``, then
``modal token new`` or ``modal token set``)::

    modal deploy modal_runs/app.py

``modal deploy`` prints the control address, ``https://<workspace>--sandag-runs-control.modal.run``.
Every request to it must carry a Modal proxy token (``Modal-Key`` and
``Modal-Secret`` headers; made in Modal's settings, Proxy Auth Tokens). The
client is ``modal_runs/client.py``.

What the address does (all of it JSON, except files and logs):

    GET  /info                    limits, prices, the spending so far, whether the data is ready
    POST /prepare-data            download SANDAG's full-scale data to the volume, once (about an hour)
    POST /runs                    start a run (the body: a run spec, see RunSpec below)
    GET  /runs                    every run, newest first
    GET  /runs/{id}               a run's status, and its summary once finished
    GET  /runs/{id}/log?lines=N   the end of a run's log
    GET  /runs/{id}/files         the files a run saved
    GET  /runs/{id}/file?path=P   one of them (at most 50 MB)
    POST /runs/{id}/cancel        stop a run

Each run is a fresh container that clones the fork at ``code_ref`` and runs
``modal_runs/run_in_container.py`` from it, so changes to the run itself need
a push, not a new deploy. Results go to the Modal volume ``sandag-runs``.

**Limits** (below; change them and deploy again): the largest machine a run
may ask for, its longest run time, how many run at once, and a budget. The
budget is checked when a run starts: the estimated cost of every run so far
(finished ones by their time, unfinished ones at their full time limit) plus
the new run's at its full time limit must stay within it. The estimate uses
Modal's list prices; Modal's bill is what counts.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

APP_NAME = "sandag-runs"
VOLUME_NAME = "sandag-runs"
FORK_URL = "https://github.com/sumitbindra/activitysim.git"
DEFAULT_CODE_REF = "modal-sandag-runs"

# --- limits: change these before deploying ------------------------------------------------------------
MAX_CPU = 64             # physical cores a run may ask for (Modal's most for a CPU-only container: 64)
MAX_MEMORY_GIB = 336     # memory a run may ask for (Modal's most for a CPU-only container: 336 GiB)
MAX_HOURS = 24           # a run's longest time (Modal's most: 24 hours)
MAX_RUNNING = 3          # runs at once, preparing the data included
BUDGET_USD = 100.0       # estimated spending, all runs together, at Modal's list prices
DISK_GIB = 512           # each run's own disk (Modal's least: 512 GiB; data 31 GB, skim file 172 GB, outputs)
# Modal's list prices (modal.com/pricing): per physical core and per GiB of memory, per second. Disk is billed
# as memory at 20 GiB of disk to 1 GiB of memory; nonpreemptible machines cost 3 times as much.
CPU_USD_PER_CORE_S = 0.0000131
MEM_USD_PER_GIB_S = 0.00000222
NONPREEMPTIBLE_FACTOR = 3.0
# -------------------------------------------------------------------------------------------------------

# the versions this repository's tests ran with (there on Python 3.10; Modal's client builds images for 3.11 and
# newer only, and every one of these has a 3.11 wheel)
PINS = [
    'annotated-types==0.7.0', 'blosc2==2.7.1', 'certifi==2025.8.3', 'charset-normalizer==3.4.3', 'click==8.3.0',
    'cloudpickle==3.1.1', 'cytoolz==1.0.1', 'dask==2023.11.0', 'exceptiongroup==1.3.0', 'filelock==3.25.2',
    'fsspec==2025.9.0', 'h5py==3.16.0', 'hdf5plugin==7.0.0', 'idna==3.10', 'importlib-metadata==8.7.0',
    'iniconfig==2.1.0', 'joblib==1.5.2', 'llvmlite==0.45.0', 'locket==1.0.0', 'msgpack==1.1.1',
    'multimethod==1.12', 'mypy-extensions==1.1.0', 'ndindex==1.10.0', 'networkx==3.4.2', 'numba==0.62.0',
    'numexpr==2.13.0', 'numpy==2.2.6', 'openmatrix==0.3.5.0', 'packaging==25.0', 'pandas==2.3.2',
    'pandera==0.30.1', 'partd==1.4.2', 'platformdirs==4.4.0', 'pluggy==1.6.0', 'psutil==7.1.0',
    'py-cpuinfo==9.0.0', 'pyarrow==21.0.0', 'pydantic==2.11.9', 'pydantic-core==2.33.2', 'pygments==2.19.2',
    'pypyr==5.9.1', 'pytest==9.0.3', 'python-dateutil==2.9.0.post0', 'pytz==2025.2', 'pyyaml==6.0.3',
    'requests==2.32.5', 'ruamel.yaml==0.18.15', 'ruamel.yaml.clib==0.2.14', 'scikit-learn==1.7.2', 'scipy==1.15.3',
    'setuptools==80.9.0', 'sharrow==2.16.2', 'six==1.17.0', 'sparse==0.17.0', 'tables==3.10.1',
    'threadpoolctl==3.6.0', 'tomli==2.2.1', 'tomli-w==1.2.0', 'toolz==1.0.0', 'typeguard==4.4.4',
    'typing-extensions==4.15.0', 'typing-inspect==0.9.0', 'typing-inspection==0.4.1', 'tzdata==2025.2',
    'urllib3==2.5.0', 'xarray==2025.6.1', 'zipp==3.23.0', 'zstandard==0.25.0',
]

model_image = modal.Image.debian_slim(python_version="3.11").apt_install("git").pip_install(*PINS)
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]==0.115.12")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
VOL = "/vol"
REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")
NAME_RE = re.compile(r"^[A-Za-z0-9_]{1,60}$")


# --- the work containers --------------------------------------------------------------------------------


def _checkout(ref: str) -> str:
    """This repository at ``ref`` (a branch or tag of the fork), in /code; its commit. (Each run has a machine of
    its own, single_use_containers; anything an earlier input left is cleared all the same.)"""
    if not REF_RE.match(ref) or ".." in ref:
        raise ValueError(f"not a branch name: {ref!r}")
    for leftover in ("/code", "/work"):
        shutil.rmtree(leftover, ignore_errors=True)
    subprocess.check_call(["git", "clone", "--quiet", "--depth", "1", "--single-branch", "--branch", ref,
                           FORK_URL, "/code"])
    return subprocess.check_output(["git", "-C", "/code", "rev-parse", "HEAD"], text=True).strip()


def _in_container(args: list[str]) -> int:
    cmd = [sys.executable, "/code/modal_runs/run_in_container.py", *args, "--vol", VOL, "--work", "/work"]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    volume.commit()
    return rc


@app.function(image=model_image, volumes={VOL: volume}, cpu=4, memory=16 * 1024, ephemeral_disk=DISK_GIB * 1024,
              timeout=6 * 3600, single_use_containers=True)
def prepare_data(code_ref: str = DEFAULT_CODE_REF, again: bool = False, run_id: str = "") -> int:
    print(f"code: {code_ref} at {_checkout(code_ref)}", flush=True)
    return _in_container(["prepare-data", *(["--again"] if again else []), *(["--run-id", run_id] if run_id else [])])


def _run_model(spec: dict) -> int:
    print(f"code: {spec['code_ref']} at {_checkout(spec['code_ref'])}", flush=True)
    path = Path("/tmp/spec.json")
    path.write_text(json.dumps(spec), encoding="utf-8")
    return _in_container(["run", "--spec", str(path)])


@app.function(image=model_image, volumes={VOL: volume}, cpu=2, memory=4096, ephemeral_disk=DISK_GIB * 1024,
              timeout=MAX_HOURS * 3600, single_use_containers=True)
def run_model(spec: dict) -> int:
    return _run_model(spec)


@app.function(image=model_image, volumes={VOL: volume}, cpu=2, memory=4096, ephemeral_disk=DISK_GIB * 1024,
              timeout=MAX_HOURS * 3600, nonpreemptible=True, single_use_containers=True)
def run_model_np(spec: dict) -> int:
    return _run_model(spec)


# --- what a run asks for, and what it may cost ----------------------------------------------------------

SKIMS = ("default", "flipped", "flipped_prefetch")


def check_spec(body: dict) -> dict:
    """A run spec from a request, checked and with its defaults; ValueError says what is wrong."""
    allowed = {"program", "households", "processes", "shadow_pricing", "skims", "asim1_ref", "asim1_skims",
               "asim1_whole_skims", "patches", "explicit_chunk", "accessibility_chunk", "spawn", "data", "copy_data",
               "keep_outputs", "cpu", "memory_gib", "max_hours", "nonpreemptible", "code_ref", "label", "note"}
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise ValueError(f"unknown fields: {unknown}")
    s = {"program": body.get("program"), "households": body.get("households", 0),
         "processes": body.get("processes", 1), "shadow_pricing": bool(body.get("shadow_pricing", False)),
         "data": body.get("data", "full"), "copy_data": bool(body.get("copy_data", True)),
         "keep_outputs": bool(body.get("keep_outputs", True)), "cpu": body.get("cpu"),
         "memory_gib": body.get("memory_gib"), "max_hours": body.get("max_hours", 4),
         "nonpreemptible": bool(body.get("nonpreemptible", False)),
         "code_ref": body.get("code_ref") or DEFAULT_CODE_REF, "label": body.get("label") or "",
         "note": str(body.get("note") or "")[:500]}
    if s["program"] not in ("asim_core", "asim1"):
        raise ValueError("program: asim_core or asim1")
    for k in ("households", "processes"):
        if not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 0:
            raise ValueError(f"{k}: a whole number")
    if not 1 <= s["processes"] <= MAX_CPU:
        raise ValueError(f"processes: 1 to {MAX_CPU}")
    if s["cpu"] is None:
        s["cpu"] = s["processes"]
    if not isinstance(s["cpu"], (int, float)) or not 0.25 <= s["cpu"] <= MAX_CPU:
        raise ValueError(f"cpu: 0.25 to {MAX_CPU}")
    if not isinstance(s["memory_gib"], (int, float)) or not 1 <= s["memory_gib"] <= MAX_MEMORY_GIB:
        raise ValueError(f"memory_gib: 1 to {MAX_MEMORY_GIB} (required)")
    if not isinstance(s["max_hours"], (int, float)) or not 0.1 <= s["max_hours"] <= MAX_HOURS:
        raise ValueError(f"max_hours: 0.1 to {MAX_HOURS}")
    if s["data"] not in ("full", "example"):
        raise ValueError("data: full (the region) or example (SANDAG's small example data)")
    if not REF_RE.match(s["code_ref"]) or ".." in s["code_ref"]:
        raise ValueError("code_ref: a branch of the fork")
    if s["label"] and not NAME_RE.match(s["label"]):
        raise ValueError("label: letters, digits and _")
    if s["program"] == "asim_core":
        s["skims"] = body.get("skims") or "default"
        if s["skims"] not in SKIMS:
            raise ValueError(f"skims: one of {SKIMS}")
        for k in ("asim1_ref", "asim1_skims", "asim1_whole_skims", "patches", "explicit_chunk",
                  "accessibility_chunk", "spawn"):
            if body.get(k) not in (None, [], False):
                raise ValueError(f"{k} is for 1.x runs")
    else:
        if body.get("skims") not in (None, ""):
            raise ValueError("skims is for asim_core runs (1.x: asim1_skims)")
        s["asim1_ref"] = body.get("asim1_ref") or "self"
        if s["asim1_ref"] != "self" and (not REF_RE.match(s["asim1_ref"]) or ".." in s["asim1_ref"]):
            raise ValueError("asim1_ref: self (1.x as in code_ref) or a branch of the fork")
        s["asim1_skims"] = body.get("asim1_skims")
        if s["asim1_skims"] not in (None, "flipped"):
            raise ValueError("asim1_skims: null (skims in memory, SANDAG's own) or flipped (the pull requests')")
        s["asim1_whole_skims"] = body.get("asim1_whole_skims")
        if s["asim1_whole_skims"] not in (None, "private", "shared"):
            raise ValueError("asim1_whole_skims: null, private or shared")
        s["patches"] = list(body.get("patches") or [])
        if not all(isinstance(p, str) and NAME_RE.match(p) for p in s["patches"]):
            raise ValueError("patches: names from asim_core/harness/asim1_patches.py")
        for k in ("explicit_chunk", "accessibility_chunk"):
            v = body.get(k)
            if v is not None and (not isinstance(v, int) or v < 1):
                raise ValueError(f"{k}: a positive whole number or null")
            s[k] = v
        s["spawn"] = bool(body.get("spawn", True))
    return s


def hourly_usd(cpu: float, memory_gib: float, nonpreemptible: bool, disk_gib: float = DISK_GIB) -> float:
    """A machine's estimated price per hour at Modal's list prices (disk as memory, 20 to 1)."""
    rate = cpu * CPU_USD_PER_CORE_S + max(memory_gib, disk_gib / 20.0) * MEM_USD_PER_GIB_S
    return rate * 3600 * (NONPREEMPTIBLE_FACTOR if nonpreemptible else 1.0)


def run_cost(control: dict, status: dict | None) -> tuple[float, bool]:
    """(estimated USD, finished): a finished run at its time, an unfinished one at its full time limit."""
    rate = hourly_usd(control["cpu"], control["memory_gib"], control.get("nonpreemptible", False),
                      control.get("disk_gib", DISK_GIB))
    finished = bool(status) and status.get("state") in ("finished", "failed", "cancelled")
    if finished:
        return rate * (status.get("elapsed_s") or 0) / 3600.0, True
    return rate * control["max_hours"], False


# --- the control address ---------------------------------------------------------------------------------


class ModalBackend:
    """What the control address does with Modal: start, look at and stop runs, and the volume."""

    root = Path(VOL)

    def reload(self):
        try:
            volume.reload()
        except Exception as err:  # noqa: BLE001 - a busy volume: read what is there
            print(f"volume reload: {err}", flush=True)

    def commit(self):
        volume.commit()

    def spawn_run(self, spec: dict) -> str:
        fn = run_model_np if spec["nonpreemptible"] else run_model
        mib = int(spec["memory_gib"] * 1024)
        cpu = float(spec["cpu"])
        timeout = int(spec["max_hours"] * 3600)
        try:  # limits equal to the requests: the run is billed for what it asked for, never more
            call = fn.with_options(cpu=(cpu, cpu), memory=(mib, mib), timeout=timeout).spawn(spec)
        except Exception as err:  # noqa: BLE001 - if Modal refuses a limit equal to the request
            print(f"spawn with limits failed ({err}); with requests only", flush=True)
            call = fn.with_options(cpu=cpu, memory=mib, timeout=timeout).spawn(spec)
        return call.object_id

    def spawn_prepare(self, code_ref: str, again: bool, run_id: str) -> str:
        return prepare_data.spawn(code_ref, again, run_id).object_id

    def call_state(self, call_id: str) -> str:
        try:
            result = modal.FunctionCall.from_id(call_id).get(timeout=0)
            return f"done (exit {result})"
        except TimeoutError:
            return "running"
        except Exception as err:  # noqa: BLE001
            return f"ended: {type(err).__name__}: {str(err)[:200]}"

    def cancel(self, call_id: str) -> None:
        modal.FunctionCall.from_id(call_id).cancel()


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def make_api(backend):
    """The control address's FastAPI app, on ``backend`` (ModalBackend, or a stand-in for tests)."""
    import gzip

    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import PlainTextResponse, Response

    api = FastAPI(title="SANDAG runs")
    runs_dir = backend.root / "runs"

    def run_folder(run_id: str) -> Path:
        if not re.match(r"^[A-Za-z0-9._-]{1,120}$", run_id):
            raise HTTPException(404, "no such run")
        folder = runs_dir / run_id
        if not (folder / "control.json").exists():
            raise HTTPException(404, "no such run")
        return folder

    def all_runs() -> list[tuple[Path, dict, dict | None]]:
        out = []
        for d in sorted(runs_dir.glob("*"), reverse=True) if runs_dir.exists() else []:
            c = _read_json(d / "control.json")
            if c:
                out.append((d, c, _read_json(d / "status.json")))
        return out

    def spending() -> dict:
        """Finished runs at their time; runs going (or waiting for a machine) at their full time limit; a run
        whose container ended without saying so (killed: out of memory, its time limit) at its last status's
        time, or its full time limit if it never wrote one."""
        spent = reserved = 0.0
        going = 0
        for _, c, st in all_runs():
            usd, finished = run_cost(c, st)
            if finished:
                spent += usd
            elif not c.get("call_id") or backend.call_state(c["call_id"]) == "running":
                going += 1
                reserved += usd
            elif st is not None:
                spent += run_cost(c, {**st, "state": "finished"})[0]
            else:
                spent += usd
        return {"spent_usd": round(spent, 2), "reserved_usd": round(reserved, 2), "running": going,
                "budget_usd": BUDGET_USD}

    def admit(control: dict) -> dict:
        s = spending()
        new = hourly_usd(control["cpu"], control["memory_gib"], control["nonpreemptible"],
                         control.get("disk_gib", DISK_GIB)) * control["max_hours"]
        if s["running"] >= MAX_RUNNING:
            raise HTTPException(429, f"{s['running']} runs going; at most {MAX_RUNNING} at once")
        if s["spent_usd"] + s["reserved_usd"] + new > BUDGET_USD:
            raise HTTPException(402, f"over the budget: spent about ${s['spent_usd']}, reserved ${s['reserved_usd']} "
                                     f"for unfinished runs, this run up to ${new:.2f}; budget ${BUDGET_USD}")
        return {**s, "this_run_up_to_usd": round(new, 2)}

    def start(spec: dict, kind: str, spawn) -> dict:
        stamp = time.strftime("%m%d-%H%M%S", time.gmtime())
        run_id = "-".join(x for x in (stamp, kind, spec.get("label"), uuid.uuid4().hex[:4]) if x)
        spec = {**spec, "run_id": run_id}
        control = {"run_id": run_id, "kind": kind, "cpu": spec["cpu"], "memory_gib": spec["memory_gib"],
                   "max_hours": spec["max_hours"], "nonpreemptible": spec["nonpreemptible"],
                   "disk_gib": spec.get("disk_gib", DISK_GIB),
                   "submitted": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC", "spec": spec}
        budget = admit(control)
        folder = runs_dir / run_id
        folder.mkdir(parents=True, exist_ok=True)
        # written before the run starts (its container writes the run's other files to this folder)
        (folder / "control.json").write_text(json.dumps(control, indent=1), encoding="utf-8")
        backend.commit()
        control["call_id"] = spawn(spec)
        (folder / "control.json").write_text(json.dumps(control, indent=1), encoding="utf-8")
        backend.commit()
        return {"run_id": run_id, "call_id": control["call_id"], "budget": budget}

    @api.get("/info")
    def info():
        backend.reload()
        return {"limits": {"max_cpu": MAX_CPU, "max_memory_gib": MAX_MEMORY_GIB, "max_hours": MAX_HOURS,
                           "max_running": MAX_RUNNING, "disk_gib": DISK_GIB, "budget_usd": BUDGET_USD},
                "prices": {"cpu_usd_per_core_h": CPU_USD_PER_CORE_S * 3600,
                           "memory_usd_per_gib_h": MEM_USD_PER_GIB_S * 3600,
                           "nonpreemptible_factor": NONPREEMPTIBLE_FACTOR},
                "spending": spending(), "data": _read_json(backend.root / "sandag" / "data_ready.json"),
                "default_code_ref": DEFAULT_CODE_REF}

    @api.post("/prepare-data")
    def prepare(code_ref: str = DEFAULT_CODE_REF, again: bool = False):
        backend.reload()
        if not REF_RE.match(code_ref) or ".." in code_ref:
            raise HTTPException(400, "code_ref: a branch of the fork")
        spec = {"cpu": 4, "memory_gib": 16, "max_hours": 6, "nonpreemptible": False, "disk_gib": DISK_GIB,
                "code_ref": code_ref, "label": "", "program": "prepare_data"}
        return start(spec, "prepare", lambda s: backend.spawn_prepare(code_ref, again, s["run_id"]))

    @api.post("/runs")
    def new_run(body: dict = Body(...)):
        backend.reload()
        try:
            spec = check_spec(body)
        except ValueError as err:
            raise HTTPException(400, str(err)) from err
        return start(spec, spec["program"], backend.spawn_run)

    @api.get("/runs")
    def list_runs():
        backend.reload()
        out = []
        for _, c, st in all_runs():
            sp = c.get("spec", {})
            usd, _ = run_cost(c, st)
            out.append({"run_id": c["run_id"], "kind": c["kind"], "households": sp.get("households"),
                        "processes": sp.get("processes"), "cpu": c["cpu"], "memory_gib": c["memory_gib"],
                        "state": (st or {}).get("state", "queued"), "phase": (st or {}).get("phase"),
                        "elapsed_s": (st or {}).get("elapsed_s"), "submitted": c.get("submitted"),
                        "cost_usd_estimate": round(usd, 2), "note": sp.get("note")})
        return out

    @api.get("/runs/{run_id}")
    def get_run(run_id: str):
        backend.reload()
        folder = run_folder(run_id)
        control = _read_json(folder / "control.json")
        call = backend.call_state(control["call_id"]) if control.get("call_id") else "starting"
        return {"control": control, "call": call,
                "status": _read_json(folder / "status.json"), "summary": _read_json(folder / "summary.json")}

    @api.get("/runs/{run_id}/log", response_class=PlainTextResponse)
    def get_log(run_id: str, lines: int = 200):
        backend.reload()
        folder = run_folder(run_id)
        lines = max(1, min(lines, 5000))
        full = folder / "log.txt.gz"
        if full.exists():
            with gzip.open(full, "rt", encoding="utf-8", errors="replace") as f:
                return "\n".join(f.read().splitlines()[-lines:])
        tail = folder / "log_tail.txt"
        return tail.read_text(encoding="utf-8", errors="replace") if tail.exists() else "(no log yet)"

    @api.get("/runs/{run_id}/files")
    def list_files(run_id: str):
        backend.reload()
        folder = run_folder(run_id)
        return [{"path": str(f.relative_to(folder)), "bytes": f.stat().st_size}
                for f in sorted(folder.rglob("*")) if f.is_file()]

    @api.get("/runs/{run_id}/file")
    def get_file(run_id: str, path: str):
        backend.reload()
        folder = run_folder(run_id).resolve()
        target = (folder / path).resolve()
        if folder not in target.parents or not target.is_file():
            raise HTTPException(404, "no such file")
        if target.stat().st_size > 50 * 1024 * 1024:
            raise HTTPException(413, "over 50 MB")
        return Response(target.read_bytes(), media_type="application/octet-stream")

    @api.post("/runs/{run_id}/cancel")
    def cancel(run_id: str):
        backend.reload()
        folder = run_folder(run_id)
        control = _read_json(folder / "control.json")
        if not control.get("call_id"):
            raise HTTPException(409, "the run is still starting; try again in a moment")
        backend.cancel(control["call_id"])
        st = _read_json(folder / "status.json") or {"run_id": run_id}
        if st.get("state") not in ("finished", "failed"):
            st["state"] = "cancelled"
            st["cancelled"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC"
            if "elapsed_s" not in st:
                st["elapsed_s"] = 0
            (folder / "status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
            backend.commit()
        return {"cancelled": run_id}

    return api


@app.function(image=web_image, volumes={VOL: volume}, timeout=300)
@modal.asgi_app(requires_proxy_auth=True)
def control():
    return make_api(ModalBackend())
