"""
asim_core's command line: a model run from the same folders and settings as
ActivitySim 1.x's ``activitysim run``.

    asim_core run -w <model folder> -c configs -d data -o output [-e extensions] [-m [N]]
    asim_core check -w <model folder> -c configs -d data [-e extensions]
    asim_core verify -w <model folder> -c configs -d data -e extensions [-o folder] [--steps STEP ...]

``run`` reads the model's settings (the ``models`` list, ``multiprocess`` and
its ``multiprocess_steps``, ``households_sample_size``, ``rng_base_seed``)
and writes the output files where 1.x writes them. Each step runs in
asim_core where asim_core has it; every other step (a region's own steps
from its extensions, a 1.x step asim_core doesn't have, an option it doesn't
support yet, or a step named with ``--bridge``) runs with ActivitySim 1.x's
own code through the bridge (``bridge.py``), which needs 1.x installed.

``check`` says, for each step, which of the two will run it, without running
anything.

``verify`` checks a region's steps written for asim_core (its extensions
folder's ``asim_core_steps``, ``extension.py``) against the same steps run
by 1.x's code: it runs the model both ways and compares every output file.

1.x's options that only tune 1.x itself (``--chunk_size``,
``--chunk_training_mode``, ``--persist-sharrow-cache``) are accepted and
ignored: asim_core doesn't chunk, and runs without sharrow.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")


def _add_model_args(p: argparse.ArgumentParser) -> None:
    """The arguments that say where a model is, as 1.x's command line names them."""
    p.add_argument("-w", "--working_dir", metavar="PATH", help="the model's folder (default: the current folder)")
    p.add_argument("-c", "--config", action="append", metavar="PATH",
                   help="a configs folder, first one first (default: configs)")
    p.add_argument("-d", "--data", action="append", metavar="PATH", help="a data folder (default: data)")
    p.add_argument("-e", "--ext", action="append", metavar="PATH",
                   help="a package (folder) or module of extension steps, as 1.x's --ext")
    p.add_argument("-s", "--settings_file", metavar="FILE", default="settings.yaml",
                   help="settings file name (only settings.yaml)")
    p.add_argument("-m", "--multiprocess", default=False, const=-1, nargs="?", type=int, metavar="(N)",
                   help="run in processes, as 1.x's -m: adds configs_mp first if there is one; "
                        "N sets the number of processes")
    p.add_argument("--households_sample_size", type=int, metavar="N", help="households sample size (0: all)")
    p.add_argument("--bridge", action="append", metavar="STEP", default=[],
                   help="run this step with ActivitySim 1.x's own code even where asim_core has it "
                        "(e.g. a step a region's own build of 1.x changes); repeat for more")
    p.add_argument("--no-bridge", action="store_true",
                   help="never run a step with 1.x's code: stop instead if asim_core can't run one")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="asim_core", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a model, as activitysim run")
    _add_model_args(run)
    run.add_argument("-o", "--output", metavar="PATH", help="output folder (default: output)")
    run.add_argument("--fast", action="store_true",
                     help="no thread limit for the numeric libraries (1.x's --fast); default one thread")
    run.add_argument("--threads-per-process", type=int, default=None, metavar="N",
                     help="threads for the numeric libraries in each worker process")
    run.add_argument("-g", "--chunk_size", type=int, help=argparse.SUPPRESS)
    run.add_argument("--chunk_training_mode", help=argparse.SUPPRESS)
    run.add_argument("--persist-sharrow-cache", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("--data_model", action="append", metavar="PATH",
                     help="the data model folder, with input_checker's checks (default: data_model)")
    run.add_argument("-r", "--resume", metavar="STEP", help="resume after a step (not supported yet)")
    run.add_argument("-p", "--pipeline", metavar="FILE", help=argparse.SUPPRESS)
    check = sub.add_parser("check", help="say which steps asim_core runs and which run with 1.x's code")
    _add_model_args(check)
    check.add_argument("--out", metavar="FILE", help="also write the report to this file (UTF-8)")
    verify = sub.add_parser("verify", help="check a region's steps written for asim_core against 1.x's code")
    _add_model_args(verify)
    verify.add_argument("-o", "--output", metavar="PATH", default="output/verify",
                        help="where the two runs write (default: output/verify)")
    verify.add_argument("--steps", nargs="+", metavar="STEP",
                        help="the steps to check (default: every step asim_core_steps defines that the model runs)")
    args = parser.parse_args(argv)
    if args.command == "run":
        if not args.fast:  # one thread, as 1.x's command line (before NumPy loads)
            for v in THREAD_VARIABLES:
                os.environ.setdefault(v, "1")
        return run_model(args)
    if args.command == "verify":
        return verify_model(args)
    return check_model(args)


def verify_model(args) -> int:
    """``asim_core verify``: the region's asim_core steps against the same steps run by 1.x's code."""
    from .extension import verify_steps
    from .spec.legacy import load_top_settings

    working, configs, _, ext = _model_paths(args)
    model_args = ["-w", str(working)]
    for c in args.config or ["configs"]:
        model_args += ["-c", c]
    for d in args.data or ["data"]:
        model_args += ["-d", d]
    for e in args.ext or []:
        model_args += ["-e", e]
    if args.multiprocess is not False:
        model_args += ["-m"] + ([str(args.multiprocess)] if args.multiprocess not in (None, -1) else [])
    if args.households_sample_size is not None:
        model_args += ["--households_sample_size", str(args.households_sample_size)]
    for s in args.bridge:
        model_args += ["--bridge", s]
    output = Path(args.output) if Path(args.output).is_absolute() else working / args.output
    models = list(load_top_settings(configs).get("models") or [])
    try:
        result = verify_steps(model_args, output, steps=args.steps, ext=ext, models=models)
    except (ValueError, RuntimeError) as err:
        print(f"asim_core verify: {err}", file=sys.stderr)
        return 2
    print(result.report())
    return 0 if result.same else 1


def _model_paths(args):
    """The model's folders as 1.x resolves them: relative to the working folder."""
    working = Path(args.working_dir).resolve() if args.working_dir else Path.cwd()
    configs = [working / c for c in (args.config or ["configs"])]
    if args.multiprocess is not False:  # 1.x's -m: configs_mp first, if there is one and it isn't named
        mp = working / "configs_mp"
        if mp.is_dir() and mp.resolve() not in {c.resolve() for c in configs}:
            configs.insert(0, mp)
    data_dirs = [working / d for d in (args.data or ["data"])]
    ext = [str(working / e) if (working / e).exists() else e for e in (args.ext or [])]
    if args.settings_file != "settings.yaml":
        raise SystemExit("asim_core: only settings.yaml is supported as the settings file")
    for c in configs:
        if not c.is_dir():
            raise SystemExit(f"asim_core: no configs folder {c}")
    return working, configs, data_dirs, ext


def _data_model(args) -> list[Path]:
    """1.x's --data_model folders (input_checker's checks), relative to the working folder."""
    working = Path(args.working_dir).resolve() if args.working_dir else Path.cwd()
    return [working / d for d in (getattr(args, "data_model", None) or [])]


def _plan(args, configs, data_dirs, ext, output_dir):
    """The settings, the models list, and the steps: asim_core's, and 1.x's code through the bridge."""
    from .bridge import BridgeSpec
    from .model import build_steps
    from .spec.legacy import load_top_settings

    settings = load_top_settings(configs)
    models = list(settings.get("models") or [])
    if not models:
        raise SystemExit("asim_core: the settings have no models list")
    households = args.households_sample_size
    if households is None:
        households = settings.get("households_sample_size")
    spec = None if args.no_bridge else BridgeSpec(
        configs=tuple(str(c) for c in configs), data_dirs=tuple(str(d) for d in data_dirs),
        ext=tuple(ext), output_dir=str(output_dir), steps=tuple(args.bridge),
        households_sample_size=households)
    not_built: dict[str, str] = {}
    components = {c.name: c for c in build_steps(configs, data_dirs, households, not_built, bridge=spec,
                                                 models=models, ext=ext, data_model_dirs=_data_model(args))}
    return settings, models, households, spec, components, not_built


def _worker_steps(settings, models, args) -> set[str]:
    """The steps a multiprocess run runs in worker processes (groups sliced by households)."""
    if not (bool(settings.get("multiprocess")) or args.multiprocess not in (False, None)):
        return set()
    from .multiprocess import IN_PROCESSES, plan_groups

    forced = args.multiprocess if args.multiprocess not in (False, None, -1) else None
    return {s for g in plan_groups(settings, models)
            if g.sliced and g.slice_tables[0] in IN_PROCESSES and (forced or g.num_processes) > 1
            for s in g.steps}


def _cross_process(configs, models, components, worker_steps) -> dict[str, str]:
    """Bridged steps that can't run with 1.x's code in worker processes, and why (bridge.py)."""
    from .bridge import cross_process_reason

    out = {}
    for step in models:
        comp = components.get(step)
        if comp is not None and comp.info.get("bridged") and step in worker_steps:
            why = cross_process_reason(step, configs, models)
            if why:
                out[step] = why
    return out


def _cross_process_message(step, why, reason) -> str:
    return (f"runs in worker processes, where 1.x's code can't run it: {why}. It needs asim_core to run it "
            f"({reason or 'not in asim_core'}), or the model in one process (multiprocess: False)")


def check_model(args) -> int:
    from .bridge import asim1_available

    working, configs, data_dirs, ext = _model_paths(args)
    settings, models, _, spec, components, not_built = _plan(args, configs, data_dirs, ext, working / "output")
    blocked = _cross_process(configs, models, components, _worker_steps(settings, models, args))
    rows = []
    for step in models:
        comp = components.get(step)
        if comp is None:
            rows.append((step, "can't run", "asim_core can't build it, and the bridge is off (--no-bridge)"))
        elif step in blocked:
            rows.append((step, "can't run", _cross_process_message(step, blocked[step], comp.info.get("reason"))))
        elif comp.info.get("bridged"):
            rows.append((step, "1.x (bridge)", comp.info.get("reason", "")))
        elif comp.info.get("extension"):
            rows.append((step, "asim_core", f"the region's own, from {comp.info['extension']}"))
        else:
            rows.append((step, "asim_core", ""))
    width = max(len(s) for s, _, _ in rows)
    lines = [f"{step:<{width}}  {who:<12}  {why if len(why) <= 100 else why[:99] + '…'}" for step, who, why in rows]
    bridged = sum(w == "1.x (bridge)" for _, w, _ in rows)
    missing = sum(w == "can't run" for _, w, _ in rows)
    own = sum(w == "asim_core" and why.startswith("the region's own") for _, w, why in rows)
    lines.append(f"\n{len(rows)} steps: {len(rows) - bridged - missing} in asim_core"
                 + (f" ({own} the region's own, from its extensions)" if own else "")
                 + f", {bridged} with 1.x's code" + (f", {missing} can't run" if missing else ""))
    long = [(step, why) for step, _, why in rows if len(why) > 100]
    if long:
        lines.append("\nIn full:")
        lines += [f"\n{step}: {why}" for step, why in long]
    status = 1 if missing else 0
    from .skims import skim_setup_problems

    skim_problems = skim_setup_problems(configs, data_dirs)
    if skim_problems:
        lines.append("\nSkims (network_los.yaml): " + "; ".join(skim_problems))
        status = 1
    startup, status_startup = _startup_check(models, components)
    lines += startup
    status = max(status, status_startup)
    if bridged and not asim1_available():
        lines.append("\nActivitySim 1.x isn't installed here: the bridged steps need it (pip install activitysim, "
                     "or the region's own build)")
        status = 1
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return status


def _startup_check(models, components) -> tuple[list[str], int]:
    """
    The run's startup check, without running: each step's formulas bound to the columns there will be
    (from the input files on), so problems show now, and the formulas evaluated as 1.x does (slower)
    are listed. Skims aren't checked (the run does that). Steps after one with 1.x's code are checked
    when the run gets there: what that step writes is only known then.
    """
    import tempfile
    from types import SimpleNamespace

    from .runner import Runner, StartupCheckError
    from .spec import fallback
    from .store import Store

    steps = [s for s in models if s in components]
    before = len(fallback.FALLBACK_ROWS)
    lines, status = ["", "Startup check (each step's formulas bound to the run's columns; skims not checked):"], 0
    with tempfile.TemporaryDirectory() as tmp:
        runner = Runner([components[s] for s in steps], tmp, save_outputs=False, skims=SimpleNamespace(names=None))
        try:
            runner.check(runner.plan(steps), Store())
            lines.append("  no problems")
        except StartupCheckError as err:
            lines.append("  " + str(err).replace("\n", "\n  "))
            status = 1
        except Exception as err:  # noqa: BLE001  (a step that stops the check: reported, as a run would stop)
            lines.append(f"  {type(err).__name__}: {err}")
            status = 1
    first_bridged = next((s for s in steps if components[s].info.get("bridged")), None)
    if first_bridged and first_bridged != steps[-1]:
        later = steps[steps.index(first_bridged) + 1:]
        lines.append(f"  {len(later)} steps after {first_bridged} (1.x's code) are checked when the run gets there")
    rows = fallback.FALLBACK_ROWS[before:]
    if rows:
        lines.append(f"\n{len(rows)} formulas the translator doesn't take, evaluated as 1.x does (slower):")
        lines += [f"  {spec} row {row} ({target}): {formula}" for spec, row, target, formula, _ in rows]
    return lines, status


def _write_fallbacks(output_dir: Path) -> None:
    """The formulas this run evaluated as 1.x does (log/formula_fallbacks.csv), if any."""
    import csv

    from .spec.fallback import FALLBACK_ROWS

    if not FALLBACK_ROWS:
        return
    path = output_dir / "log" / "formula_fallbacks.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["spec", "row", "target", "formula", "translator"])
        w.writerows(FALLBACK_ROWS)


def run_model(args) -> int:
    from . import log
    from .bridge import asim1_available
    from .profiler import Profiler
    from .runner import Runner
    from .seams import Engine
    from .skims import prepare_skims_from_settings
    from .store import Store

    logger = log.setup()
    if args.resume:
        raise SystemExit("asim_core: resuming after a step isn't supported yet")
    working, configs, data_dirs, ext = _model_paths(args)
    os.chdir(working)  # relative paths in the settings (e.g. network_cache_dir) as 1.x reads them
    output_dir = working / (args.output or "output")
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    settings, models, households, spec, components, not_built = _plan(args, configs, data_dirs, ext, output_dir)
    missing = [s for s in models if s not in components]
    if missing:
        raise SystemExit(f"asim_core: these steps can't run (the bridge is off): {missing}")
    blocked = _cross_process(configs, models, components, _worker_steps(settings, models, args))
    if blocked:
        raise SystemExit("asim_core: " + "\n".join(
            f"{step} {_cross_process_message(step, why, components[step].info.get('reason'))}"
            for step, why in blocked.items()))
    bridged = [s for s in models if components[s].info.get("bridged")]
    if bridged:
        logger.info("run: %d of %d steps with ActivitySim 1.x's own code (bridge): %s", len(bridged), len(models),
                    ", ".join(bridged))
        if not asim1_available():
            raise SystemExit("asim_core: steps " + ", ".join(bridged) + " need ActivitySim 1.x's own code, but "
                             "ActivitySim isn't installed here (pip install activitysim, or the region's build)")
    skims = prepare_skims_from_settings(configs, data_dirs, output_dir)
    logger.info("run: skims ready in %.1f s", time.perf_counter() - t0)
    base_seed = int(settings.get("rng_base_seed") or 0)
    # 1.x's skip_failed_choices (on by default): households whose choices fail are set aside (skipped.py)
    skip_settings = {"skip_failed_choices": bool(settings.get("skip_failed_choices", True)),
                     "fraction_of_failed_choices_allowed": float(settings.get("fraction_of_failed_choices_allowed",
                                                                              0.001))}
    engine = Engine()
    profiler = Profiler(split_memory=True)
    run_dir = output_dir / "asim_core"
    store = Store()
    multiprocess = bool(settings.get("multiprocess")) or args.multiprocess not in (False, None)
    run_t0 = time.perf_counter()
    if multiprocess:
        from .multiprocess import ModelFiles, plan_groups, run_in_groups

        groups = plan_groups(settings, models)
        if args.multiprocess not in (False, None, -1):
            for g in groups:  # 1.x's -m N: every group's processes
                g.num_processes = args.multiprocess
        model = ModelFiles(tuple(str(c) for c in configs), tuple(str(d) for d in data_dirs), str(skims.path),
                           (), base_seed, households, bridge=spec, ext=tuple(ext),
                           data_model=tuple(str(d) for d in _data_model(args)), **skip_settings)
        store, history, timings = run_in_groups(groups, components, model, store, run_dir, skims, engine,
                                                profiler, args.threads_per_process, save_outputs=False,
                                                output_dir=output_dir)
    else:
        # 1.x's trace_od: [origin, destination] traces that pair in compute_accessibility; asim_core writes the
        # origin's every destination, with each formula's value (asim_core/trace/compute_accessibility.*)
        trace_od = settings.get("trace_od")
        trace_ids = {"accessibility": [int(trace_od[0])]} if trace_od else None
        runner = Runner([components[s] for s in models], run_dir, base_seed=base_seed, save_outputs=False,
                        trace_ids=trace_ids,
                        engine=engine, skims=skims, output_dir=output_dir, **skip_settings)
        runner.run(models, store, profiler, start_note="every step from the input files")
        if runner.skipped.ids:  # as 1.x's run summary
            logger.warning("run: %s", runner.skipped.summary())
        timings = None
    _write_timing_log(output_dir, profiler, timings)
    _write_fallbacks(output_dir)
    logger.info("run: done in %.1f s (%s)", time.perf_counter() - run_t0, log.tables_rows(
        store, [t for t in ("households", "persons", "tours", "trips") if t in store]) or "no tables")
    return 0


def _write_timing_log(output_dir: Path, profiler, timings) -> None:
    """Each step's time, as 1.x's timing_log.csv (process_name, model_name, seconds, minutes); in a
    multiprocess run, a step run in processes by its slowest process."""
    import csv

    rows = [("MainProcess", r.step, r.wall_s) for r in profiler.records]
    for t in timings or ():
        per_step: dict[str, float] = {}
        for steps in t.get("process_steps") or ():
            for s in steps:
                per_step[s["step"]] = max(per_step.get(s["step"], 0.0), s["wall_s"] or 0.0)
        rows += [(t["group"], step, secs) for step, secs in per_step.items()]
    path = output_dir / "log" / "timing_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["process_name", "model_name", "seconds", "minutes", "notes"])
        for proc, step, secs in rows:
            w.writerow([proc, step, round(secs, 1), round(secs / 60, 1), ""])


if __name__ == "__main__":
    sys.exit(main())
