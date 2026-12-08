#!/usr/bin/env python
"""
Run ActivitySim 1.x with every step saved, profiling each step with
asim_core's profiler so the numbers are directly comparable with asim_core runs.

This is a harness script: unlike the asim_core package itself, it imports
ActivitySim 1.x.

Examples (from the repository root)::

    # legacy engine (sharrow off), single process
    python asim_core/harness/run_asim1.py --out asim_core/work/asim1_legacy

    # sharrow: compile once (warm-up), then a timed run that uses the compiled code
    python asim_core/harness/run_asim1.py --configs configs_sh_compile configs \\
        --out asim_core/work/asim1_sharrow_compile
    python asim_core/harness/run_asim1.py --configs configs_sh configs \\
        --out asim_core/work/asim1_sharrow

Outputs in ``--out``: ActivitySim's usual outputs, the saved state after every
step (``pipeline.parquetpipeline``), ``asim_core_profile.csv`` (one row per
step) and ``run_info.json``.
"""

from __future__ import annotations

if __name__ == "__main__":  # threads for the numeric libraries, before NumPy loads (--threads, default 1; --fast)
    import _threads

    _threads.limit_from_argv()

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "asim_core" / "src"))

from asim_core.profiler import Profiler  # noqa: E402

# for 1.x's worker processes (multiprocess runs): the run's --patch, the folder for their profiles, --split-memory
WORKER_PATCHES, WORKER_PROFILES, WORKER_SPLIT_MEMORY = "ASIM1_PATCHES", "ASIM1_PROFILE_DIR", "ASIM1_SPLIT_MEMORY"


def _profile_steps(profiler: Profiler) -> None:
    """Profile each step 1.x runs in this process (``Runner.by_name``)."""
    from activitysim.core.workflow.runner import Runner

    original_by_name = Runner.by_name
    owner = os.getpid()

    def profiled_by_name(self, model_name, **kwargs):
        if os.getpid() != owner:  # a forked worker process: its steps aren't this process's
            return original_by_name(self, model_name, **kwargs)
        with profiler.step(model_name, mode="asim1"):
            return original_by_name(self, model_name, **kwargs)

    Runner.by_name = profiled_by_name


if __name__ == "__mp_main__" and WORKER_PROFILES in os.environ:
    # A worker process of 1.x's multiprocessing started fresh (spawn: always on Windows, --spawn elsewhere) runs this
    # file again under this name, without main(): the run's patches, and a profile of the steps it runs
    # (asim_core_profile.<process name>.csv), set up here.
    import multiprocessing

    from activitysim import abm  # noqa: F401  (registers the model steps)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import asim1_patches

    _patches = [name for name in os.environ.get(WORKER_PATCHES, "").split(",") if name]
    asim1_patches.apply(_patches)
    print(f"run_asim1: worker process {multiprocessing.current_process().name}, patches: {_patches or 'none'}",
          file=sys.stderr, flush=True)
    _profile_steps(Profiler(
        live_csv=Path(os.environ[WORKER_PROFILES]) / f"asim_core_profile.{multiprocessing.current_process().name}.csv",
        split_memory=os.environ.get(WORKER_SPLIT_MEMORY) == "1"))


def _write_overlay(out: Path, overrides: dict) -> Path:
    """A settings overlay directory, placed first in the configs list."""
    overlay = out / "_overlay_configs"
    overlay.mkdir(parents=True, exist_ok=True)
    lines = ["inherit_settings: True"]
    lines += [f"{k}: {v}" for k, v in overrides.items()]
    (overlay / "settings.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return overlay


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--example-dir",
        default=str(REPO / "activitysim" / "examples" / "prototype_mtc"),
        help="ActivitySim example folder (default: prototype_mtc)",
    )
    p.add_argument(
        "--configs",
        nargs="+",
        default=["configs"],
        help="config folders inside the example folder; the first takes precedence",
    )
    p.add_argument("--data", default="data", help="data folder inside the example")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--households", type=int, default=None, help="household sample size")
    p.add_argument("--trace-hh-id", type=int, default=None, help="household to trace")
    p.add_argument("--stop-after", default=None, help="run the model list only up to this step")
    p.add_argument("--resume-after", default=None,
                   help="start after this step, from the saved run already in --out (1.x's resume_after)")
    p.add_argument("--patch", nargs="*", default=[], help="optional changes to 1.x (see asim1_patches.py)")
    p.add_argument("--ext", default=None,
                   help="the example's extensions folder (its own model steps), inside the example (SANDAG: extensions)")
    p.add_argument("--data-model", default=None,
                   help="the example's data model folder (input checks), inside the example (MTC extended: data_model)")
    p.add_argument("--split-memory", action="store_true",
                   help="also record each step's own memory and mapped-file pages apart (sampled)")
    p.add_argument("--spawn", action="store_true",
                   help="start 1.x's worker processes fresh, as Windows does (multiprocess runs; the default "
                        "elsewhere forks them), so each records its own profile")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="settings.yaml values to override, e.g. use_shadow_pricing=False "
                        "cleanup_pipeline_after_run=False")
    import _threads

    _threads.add_arguments(p)
    args = p.parse_args(argv)

    import activitysim
    from activitysim import abm  # noqa: F401  (registers the model steps)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import asim1_patches

    asim1_patches.apply(args.patch)
    from activitysim.cli.run import add_run_args, run

    out_early = Path(args.out).resolve()
    out_early.mkdir(parents=True, exist_ok=True)
    # written step by step, so a run killed partway (e.g. out of memory) keeps its profile
    profiler = Profiler(live_csv=out_early / "asim_core_profile.csv", split_memory=args.split_memory)
    _profile_steps(profiler)
    # a multiprocess run's worker processes, when started fresh, set up the same (see __mp_main__ above)
    os.environ[WORKER_PATCHES] = ",".join(args.patch)
    os.environ[WORKER_PROFILES] = str(out_early)
    os.environ[WORKER_SPLIT_MEMORY] = "1" if args.split_memory else ""
    if args.spawn:
        import multiprocessing

        multiprocessing.set_start_method("spawn", force=True)

    example = Path(args.example_dir).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    config_dirs = [example / c for c in args.configs]
    overrides = {}
    if args.trace_hh_id is not None:
        overrides["trace_hh_id"] = args.trace_hh_id
    if args.resume_after:
        overrides["resume_after"] = args.resume_after
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key.strip()] = value.strip()
    if args.stop_after:
        import yaml

        from asim_core.spec.legacy import load_top_settings

        models = load_top_settings(config_dirs)["models"]
        models = models[: models.index(args.stop_after) + 1]
        overrides["models"] = yaml.safe_dump(models, default_flow_style=True).strip()
    if overrides:
        config_dirs.insert(0, _write_overlay(out, overrides))

    cli_args = []
    for c in config_dirs:
        cli_args += ["-c", str(c)]
    cli_args += ["-d", str(example / args.data), "-o", str(out)]
    if args.ext:
        cli_args += ["--ext", str(example / args.ext)]
    if args.data_model:
        cli_args += ["--data_model", str(example / args.data_model)]
    if args.households is not None:
        cli_args += ["--households_sample_size", str(args.households)]

    cli = argparse.ArgumentParser()
    add_run_args(cli)
    ns = cli.parse_args(cli_args)

    t0 = time.perf_counter()
    error = None
    try:
        rc = run(ns)
    except Exception as err:  # keep the profile and saved state of the steps that ran
        rc, error = 1, f"{type(err).__name__}: {err}"
    total = time.perf_counter() - t0

    profile_path = profiler.write_csv(out / "asim_core_profile.csv")
    info = {
        "engine": "activitysim-1.x",
        "activitysim_version": activitysim.__version__,
        "example": str(example),
        "configs": args.configs,
        "households_sample_size": args.households,
        "trace_hh_id": args.trace_hh_id,
        "patches": args.patch,
        "spawn": args.spawn,
        "settings_overridden": args.set,
        "extensions": args.ext,
        "threads": _threads.describe(),
        "exit_code": rc,
        "error": error,
        "steps_completed": len(profiler.records),
        "total_wall_s": round(total, 3),
        "steps_wall_s": round(profiler.total_wall_s(), 3),
        "max_peak_mb": profiler.max_peak_mb(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"profile written to {profile_path}")
    print(json.dumps(info, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
