"""
asim_core's command line: a model run from the same folders and settings as
ActivitySim 1.x's ``activitysim run``.

    asim_core run -w <model folder> -c configs -d data -o output [-e extensions] [-m [N]]
    asim_core check -w <model folder> -c configs -d data [-e extensions] [--trial [N]]
    asim_core find WORD ... -w <model folder> -c configs -d data [--add NUMBER --min X --max Y]
    asim_core verify -w <model folder> -c configs -d data -e extensions [-o folder] [--steps STEP ...]

``run`` reads the model's settings (the ``models`` list, ``multiprocess`` and
its ``multiprocess_steps``, ``households_sample_size``, ``rng_base_seed``)
and writes the output files where 1.x writes them. Each step runs in
asim_core where asim_core has it; every other step (a region's own steps
from its extensions, a 1.x step asim_core doesn't have, an option it doesn't
support yet, or a step named with ``--bridge``) runs with ActivitySim 1.x's
own code through the bridge (``bridge.py``), which needs 1.x installed.

``check`` says, for each step, which of the two will run it, without running
anything. With ``--trial``, it also runs each input of the model's sensitivity
tests (sensitivity.yaml) at its lowest and highest, with few households.

``find`` lists the inputs and outputs that sensitivity tests can have, by a
word in their names or in what the model's formulas say they are for, and
writes the one chosen into sensitivity.yaml.

``verify`` checks a region's steps written for asim_core (its extensions
folder's ``asim_core_steps``, ``extension.py``) against the same steps run
by 1.x's code: it runs the model both ways and compares every output file.

1.x's options that only tune 1.x itself (``--chunk_size``,
``--chunk_training_mode``, ``--persist-sharrow-cache``) are accepted and
ignored: asim_core doesn't chunk, and runs without sharrow.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import logging
import os
import sys
import time
from pathlib import Path

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")
# why a calibration isn't followed by sensitivity tests
NO_TESTS = "no sensitivity.yaml in the configs folders has inputs to test (docs/calibrate_and_test.md)"


def _add_model_args(p: argparse.ArgumentParser) -> None:
    """The arguments that say where a model is, as 1.x's command line names them."""
    p.add_argument("-w", "--working_dir", metavar="PATH", help="the model's folder (default: the current folder)")
    p.add_argument("-c", "--config", action="append", metavar="PATH",
                   help="a configs folder, first one first (default: configs)")
    p.add_argument("-d", "--data", action="append", metavar="PATH", help="a data folder (default: data)")
    p.add_argument("-e", "--ext", action="append", metavar="PATH",
                   help="a package (folder) or module of extension steps, as 1.x's --ext")
    p.add_argument("-s", "--settings_file", metavar="FILE", default="settings.yaml",
                   help="settings file name, as 1.x's -s (default: settings.yaml)")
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
    add_run_args(sub.add_parser("run", help="run a model, as activitysim run"))
    check = sub.add_parser("check", help="say which steps asim_core runs and which run with 1.x's code, "
                                         "and check the input data and skims")
    _add_model_args(check)
    check.add_argument("--out", metavar="FILE", help="also write the report to this file (UTF-8)")
    check.add_argument("--no-input-checks", action="store_true",
                       help="don't check the input tables and skims (only the steps and their formulas)")
    check.add_argument("--no-skim-checks", action="store_true",
                       help="check the input tables but not the skims (reading every skim value takes a "
                            "while at full scale)")
    check.add_argument("--sensitivity", action="store_true",
                       help="check the sensitivity tests in sensitivity.yaml also with enable: False, as "
                            "run --sensitivity")
    check.add_argument("--trial", type=int, nargs="?", const=1000, metavar="N",
                       help="run each input of the sensitivity tests at its lowest and highest too, with N households "
                            "(default: 1000), and say which values the model doesn't run with and which inputs do "
                            "nothing")
    check.add_argument("-o", "--output", metavar="PATH", help="output folder, for the trial (default: output)")
    find = sub.add_parser("find", help="list the inputs and outputs that sensitivity tests can have, by a word, and "
                                       "write one into sensitivity.yaml")
    find.add_argument("words", nargs="+", metavar="WORD",
                      help="a word in its name or in what a formula says it is for, such as parking; or several")
    _add_model_args(find)
    find.add_argument("--add", type=_numbers, nargs="+", metavar="NUMBER",
                      help="write these from the list into sensitivity.yaml: 1 3, or 1-4 for all from 1 to 4. Several "
                           "inputs become one, which changes them all")
    find.add_argument("--name", help="what the input is called in the report (default: the words)")
    find.add_argument("--min", type=_number, metavar="X", help="its lowest value")
    find.add_argument("--max", type=_number, metavar="Y", help="its highest value")
    verify = sub.add_parser("verify", help="check a region's steps written for asim_core against 1.x's code")
    _add_model_args(verify)
    verify.add_argument("-o", "--output", metavar="PATH", default="output/verify",
                        help="where the two runs write (default: output/verify)")
    verify.add_argument("--steps", nargs="+", metavar="STEP",
                        help="the steps to check (default: every step asim_core_steps defines that the model runs)")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args)
    if args.command == "verify":
        return verify_model(args)
    if args.command == "find":
        return find_inputs(args)
    return check_model(args)


def _numbers(text: str) -> range:
    """The numbers from a list that "3" or "1-4" stands for."""
    first, _, last = text.partition("-")
    try:
        numbers = range(int(first), int(last or first) + 1)
    except ValueError:
        numbers = range(0)
    if not numbers:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a number from the list, such as 3, or several, such as 1-4")
    return numbers


def _number(text: str) -> float:
    value = float(text)
    return int(value) if value.is_integer() else value


def add_run_args(parser: argparse.ArgumentParser, multiprocess: bool = True) -> None:
    """
    1.x's ``activitysim.cli.run.add_run_args``: the run command's arguments,
    added to ``parser``. With ``run`` below, a program that runs 1.x in its
    own process (``from activitysim.cli.run import add_run_args, run``) runs
    asim_core by changing that import to ``from asim_core.cli import
    add_run_args, run``. (``multiprocess``: as 1.x's; asim_core's ``-m`` is
    always there.)
    """
    _add_model_args(parser)
    parser.add_argument("-o", "--output", metavar="PATH", help="output folder (default: output)")
    parser.add_argument("--fast", action="store_true",
                        help="no thread limit for the numeric libraries (1.x's --fast); default one thread")
    parser.add_argument("--threads-per-process", type=int, default=None, metavar="N",
                        help="threads for the numeric libraries in each worker process")
    parser.add_argument("-g", "--chunk_size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--chunk_training_mode", help=argparse.SUPPRESS)
    parser.add_argument("--persist-sharrow-cache", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--data_model", action="append", metavar="PATH",
                        help="the data model folder, with input_checker's checks (default: data_model)")
    parser.add_argument("--sensitivity", action="store_true",
                        help="run only the sensitivity tests in sensitivity.yaml, of the model as it is now: nothing "
                             "is calibrated")
    parser.add_argument("-r", "--resume", metavar="STEP",
                        help="resume after a step (_: the last one done), from the checkpoints an earlier run left "
                             "in the output folder")
    parser.add_argument("-p", "--pipeline", metavar="FILE", help=argparse.SUPPRESS)


def run(args: argparse.Namespace) -> int:
    """
    1.x's ``activitysim.cli.run.run``: run the model in this process, with
    ``args`` from a parser ``add_run_args`` set up (arguments it doesn't
    have take their defaults); returns the exit code, 0. As in 1.x, the
    extension steps a program imported before calling it are used: with no
    ``--ext``, the folders of the modules that added 1.x steps (e.g. an
    ``extensions`` package imported with ``importlib.import_module``) are the
    extensions folders, for their ``asim_core_steps`` and, for a step run
    with 1.x's code, for 1.x. And as 1.x's run sets up logging, the
    program's own messages (Python's root logger) go to the screen, unless
    the program set up its logging itself.
    """
    defaults = argparse.ArgumentParser()
    add_run_args(defaults)
    for name, value in vars(defaults.parse_args([])).items():
        if not hasattr(args, name):
            setattr(args, name, value)
    if not args.ext:
        args.ext = imported_extensions() or None
    root = logging.getLogger()
    if not root.handlers:  # 1.x's run sets up the root logger (logging.yaml): the program's own messages show
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))  # 1.x's simpleFormatter
        root.addHandler(console)
        root.setLevel(logging.INFO)
    if not args.fast:  # one thread, as 1.x's command line (takes effect for libraries not loaded yet)
        for v in THREAD_VARIABLES:
            os.environ.setdefault(v, "1")
    return run_model(args)


def imported_extensions() -> list[str]:
    """
    The folders (a package's) or names (a single module's) of the modules this
    process imported that added steps to 1.x's workflow, other than 1.x's
    own: the extensions a program imported before calling 1.x's run.
    """
    steps = sys.modules.get("activitysim.core.workflow.steps")
    library = getattr(steps, "_STEP_LIBRARY", None) or {}
    found: list[str] = []
    for func in list(library.values()):
        try:  # 1.x registers a wrapper around the step's own function
            wrapped = inspect.getclosurevars(func).nonlocals.get("wrapped_func", func)
        except (TypeError, ValueError):
            wrapped = func
        top = (getattr(wrapped, "__module__", None) or "").split(".")[0]
        if not top or top in ("activitysim", "asim_core", "__main__"):
            continue
        module = sys.modules.get(top)
        path = getattr(module, "__file__", None)
        if not path:
            continue
        # a package by its folder; a single module by its name, as 1.x's --ext takes them
        place = os.path.dirname(path) if os.path.basename(path) == "__init__.py" else top
        if place not in found:
            found.append(place)
    return found


def verify_model(args) -> int:
    """``asim_core verify``: the region's asim_core steps against the same steps run by 1.x's code."""
    from .extension import verify_steps
    from .spec.legacy import read_settings

    working, configs, _, ext = _model_paths(args)
    model_args = ["-w", str(working), "-s", args.settings_file]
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
    models = list(_read_settings_file(args, configs).get("models") or [])
    if _calibration(configs, models) != (None, []):
        print("asim_core verify: calibration.yaml is on, so the first run would change the model for the second: "
              "leave its folder out, or say enable: False in it", file=sys.stderr)
        return 2
    if read_settings(configs, "sensitivity.yaml", mandatory=False).get("enable"):
        print("asim_core verify: sensitivity.yaml is on, so each of the two runs would be all of its tests: "
              "leave its folder out, or say enable: False in it", file=sys.stderr)
        return 2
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
    for c in configs:
        if not c.is_dir():
            raise SystemExit(f"asim_core: no configs folder {c}")
    return working, configs, data_dirs, ext


def _read_settings_file(args, configs: list[Path]) -> dict:
    """The run's settings (1.x's ``-s``: the file they are in), with those they inherit."""
    from .spec.legacy import read_settings

    try:
        return read_settings(configs, args.settings_file)
    except FileNotFoundError as err:
        raise SystemExit(f"asim_core: settings file {err}") from None


def _with_settings_file(args, configs: list[Path], folder: Path) -> list[Path]:
    """
    The configs folders for 1.x's ``-s``, a settings file other than settings.yaml. What it says, with
    everything it inherits or includes, is written to ``folder`` as settings.yaml, and that folder goes
    first, so all that reads the run's settings gets them: each step, the worker processes, 1.x's code.
    """
    if args.settings_file == "settings.yaml":
        return configs
    import yaml

    text = yaml.safe_dump(_read_settings_file(args, configs), sort_keys=False, allow_unicode=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.yaml").write_text(
        f"# {args.settings_file}'s settings, with those it inherits, as asim_core's run reads them (-s)\n" + text,
        encoding="utf-8")
    return [folder, *configs]


def _data_model(args) -> list[Path]:
    """1.x's --data_model folders (input_checker's checks), relative to the working folder."""
    working = Path(args.working_dir).resolve() if args.working_dir else Path.cwd()
    return [working / d for d in (getattr(args, "data_model", None) or [])]


def _plan(args, configs, data_dirs, ext, output_dir):
    """The settings, the models list, and the steps: asim_core's, and 1.x's code through the bridge."""
    from .bridge import BridgeSpec
    from .day_state_settings import SettingsError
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
    try:
        components = _build(args, configs, data_dirs, households, spec, models, ext, not_built)
    except SettingsError as err:
        raise SystemExit(f"asim_core: {err}") from None
    return settings, models, households, spec, components, not_built


def _build(args, configs, data_dirs, households, spec, steps, ext, not_built=None) -> dict:
    """These steps, by name, from the model's files as they are now."""
    from .model import build_steps

    return {c.name: c for c in build_steps(configs, data_dirs, households, not_built, only=set(steps), bridge=spec,
                                           models=steps, ext=ext, data_model_dirs=_data_model(args))}


def _calibration(configs, models, output_dir=None) -> tuple:
    """The run's calibration (calibration.yaml), or None, and what is wrong with it."""
    from .calibration import calibration_problems, read_calibration_settings

    try:
        config = read_calibration_settings(configs)
    except ValueError as err:
        return None, [str(err)]
    return config, [] if config is None else calibration_problems(config, configs, models, output_dir)


def _day_state(configs, components, models) -> tuple[list[str], list[str]]:
    """
    Is ``day_state.yaml`` there, with the steps it needs and the modes tour and trip mode choice have: (problems,
    notes). The rest of the file was checked as the steps were built.
    """
    from . import day_state_settings
    from .components.tour_mode_choice import STEP as TOUR_MODES
    from .components.trip_mode_choice import STEP as TRIP_MODES
    from .spec.legacy import read_settings

    none = day_state_settings.missing(configs)
    if none:
        return [none], []
    settings = day_state_settings.read(configs)
    if settings is None or not settings.on:
        return [], ["turns nothing on: the results are ActivitySim 1.x's"]
    modes = [getattr(components[step].info.get("model"), "alternatives", None) if step in components else None
             for step in (TOUR_MODES, TRIP_MODES)]
    problems, notes = day_state_settings.mode_problems(settings, *modes)
    periods = read_settings([Path(c) for c in configs], "network_los.yaml", mandatory=False).get("skim_time_periods")
    notes = notes + day_state_settings.clock(settings, day_state_settings.period_minutes(periods or {}))
    return day_state_settings.step_problems(settings, models) + problems, notes


def _check_calibration(args, configs, settings: dict, output_dir) -> None:
    """Stop if the run's calibration couldn't start."""
    from .calibration import starts_partway
    from .checkpoints import Checkpoints

    models = list(settings.get("models") or [])
    calibration, wrong = _calibration(configs, models, output_dir)
    if wrong:
        raise SystemExit("asim_core: the calibration can't run:\n  " + "\n  ".join(wrong))
    after = args.resume or settings.get("resume_after")
    if after and starts_partway(calibration, output_dir):
        try:
            _check_resume(Checkpoints(output_dir / "asim_core" / "checkpoints"), after, models, calibration)
        except ValueError as err:
            raise SystemExit(f"asim_core: {err}") from None


def _sensitivity(args, configs, data_dirs):
    """The run's sensitivity tests (sensitivity.yaml), as (what runs them, the model, their settings), or None."""
    from .sensitivity import SENSITIVITY_SETTINGS_FILE_NAME, read_sensitivity_settings

    trial = getattr(args, "trial", None) is not None
    asked = trial or getattr(args, "sensitivity", False)
    if asked and not any((c / SENSITIVITY_SETTINGS_FILE_NAME).exists() for c in configs):
        raise RuntimeError(f"--{'trial' if trial else 'sensitivity'}: there is no {SENSITIVITY_SETTINGS_FILE_NAME} in "
                           "the configs folders")
    try:
        config = read_sensitivity_settings(configs, _calibrates(args, configs), asked)
    except ValueError as err:
        raise RuntimeError(str(err)) from err
    if config is None:
        return None
    try:
        from .sensitivity import orchestrator
        from .sensitivity.inputs import Model
    except ImportError as err:
        raise RuntimeError(f"they need {err.name}: uv pip install 'asim_core[sensitivity]'") from None
    ext = _model_paths(args)[3]
    return orchestrator, Model(configs, data_dirs, args.settings_file, config.settings, ext), config


def find_inputs(args) -> int:
    """``asim_core find``: what the model's files have for a word, and the one chosen written into sensitivity.yaml."""
    working, configs, data_dirs, ext = _model_paths(args)
    try:
        from .sensitivity import find
        from .sensitivity.inputs import Model
    except ModuleNotFoundError as err:
        raise SystemExit(f"asim_core: find needs {err.name}: uv pip install 'asim_core[sensitivity]'") from None
    from .sensitivity import SENSITIVITY_SETTINGS_FILE_NAME

    words = " ".join(args.words)
    try:
        model = Model(configs, data_dirs, args.settings_file, ext=ext)
        outputs, inputs, more = find.find(model, words)
    except (RuntimeError, FileNotFoundError) as err:
        raise SystemExit(f"asim_core: {err}") from None
    if not outputs and not inputs:
        print(f"Nothing in the model's files or formulas has {words!r} in its name or description. Try one word of it.")
        return 1
    if not args.add:
        print("\n".join(find.listing(outputs, inputs, more)))
        print("\nTo write one into sensitivity.yaml, add its number to this command: --add 1. An input needs its range "
              "too: --min 0.5 --max 2.\nA column or matrix is multiplied by the value. Anything else is set to it.")
        return 0
    found = [*outputs, *inputs]
    chosen = [n for some in args.add for n in some]
    if wrong := [n for n in chosen if not 1 <= n <= len(found)]:
        raise SystemExit(f"asim_core: --add {wrong[0]}: the list has 1 to {len(found)}")
    # the file that a run would read, or a new one in the first folder that was named
    folder = next((c for c in configs if (c / SENSITIVITY_SETTINGS_FILE_NAME).exists()),
                  working / (args.config or ["configs"])[0])
    try:
        said = find.add(model, folder / SENSITIVITY_SETTINGS_FILE_NAME, words, [found[n - 1] for n in chosen],
                        args.name, args.min, args.max)
    except RuntimeError as err:
        raise SystemExit(f"asim_core: {err}") from None
    print("\n".join(said))
    return 0


def _trial(args, tests, output: Path) -> tuple[list[str], int]:
    """The short trial of the sensitivity tests' inputs, for ``check``."""
    from . import log
    from .sensitivity.mistakes import trial

    _, model, config = tests
    log.setup()
    failed, notes = trial(model, config, args, output / "sensitivity" / "trial", os.getcwd(), args.trial)
    lines = [f"\nTrial: each input at its lowest and highest, with {args.trial:,} households"]
    lines += [f"  the model doesn't run with {f}" for f in failed] + [f"  {n}" for n in notes]
    if not failed and not notes:
        lines.append("  the model runs with all of them, and every input changes an output")
    return lines, int(bool(failed))


def _calibrates(args, configs) -> bool:
    """Whether the run calibrates the model: calibration.yaml is on, and the run isn't only the tests."""
    from .calibration import FILE_NAME
    from .spec.legacy import read_settings

    if getattr(args, "sensitivity", False):
        return False
    return bool(read_settings(configs, FILE_NAME, mandatory=False).get("enable"))


def _run_untested(args, configs, output_dir, run, calibrates: bool) -> int:
    """Run the model (``run``) without sensitivity tests, and say so if it was calibrated."""
    from . import log

    logger = log.setup()
    if not calibrates:
        from .sensitivity.record import say_what_was_tested

        say_what_was_tested(configs, args.settings_file)
        return run()
    logger.warning("calibration: how the model responds won't be tested: %s", NO_TESTS)
    status = run()
    if status:
        return status
    try:
        from .sensitivity.orchestrator import report_without_tests
    except ImportError:  # the page needs the sensitivity extra; the calibration doesn't
        logger.warning("calibration: how the model responds wasn't tested: %s", NO_TESTS)
    else:
        logger.warning("calibration: how the model responds wasn't tested: %s. The report is %s", NO_TESTS,
                       report_without_tests(configs, output_dir))
    return 0


def _run_sensitivity(args, configs, data_dirs, output_dir, start_dir, run) -> int:
    """Run the model (``run``), or its sensitivity tests in its place. A run that calibrates the model tests it
    too: before the calibration and after it, with one report of both."""
    calibrates = _calibrates(args, configs)
    try:
        tests = _sensitivity(args, configs, data_dirs)
        if tests is None:
            return _run_untested(args, configs, output_dir, run, calibrates)
        orchestrator, model, config = tests
        if calibrates:  # (and what would stop it, or the tests after it, is found now, before the long part)
            _check_calibration(args, configs, model.settings(model.settings_file), output_dir)
            orchestrator.before_calibration(model, config, args, output_dir, start_dir,
                                           _processes(args, model.top, config.settings))
    except RuntimeError as err:
        raise SystemExit(f"asim_core: sensitivity tests: {err}") from err
    if calibrates:
        status = run()
        if status:
            return status
    try:
        orchestrator, model, config = _sensitivity(args, configs, data_dirs)  # a calibration changed the model's files
        orchestrator.run_sensitivity_tests(model, config, args, output_dir, start_dir,
                                           _processes(args, model.top, config.settings), calibrates)
    except RuntimeError as err:
        raise SystemExit(f"asim_core: sensitivity tests: {err}") from err
    return 0


def _processes(args, settings, own) -> int:
    """How many processes a sensitivity test uses. ``own``: sensitivity.yaml's settings, which win over -m."""
    from .cpus import run_processes

    if args.multiprocess in (False, None) or not own.get("multiprocess", True):
        return run_processes(settings)
    if args.multiprocess == -1 or "num_processes" in own:
        return run_processes({**settings, "multiprocess": True})
    return args.multiprocess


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
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:  # (for another settings file's settings)
        return _check_model(args, Path(tmp))


def _check_model(args, settings_dir: Path) -> int:
    from .bridge import asim1_available

    working, folders, data_dirs, ext = _model_paths(args)
    configs = _with_settings_file(args, folders, settings_dir)
    settings, models, households, spec, components, not_built = _plan(args, configs, data_dirs, ext, working / "output")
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
            what = f": {comp.description}" if comp.description else ""
            rows.append((step, "asim_core", f"the region's own, from {comp.info['extension']}{what}"))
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
    from .components.initialize import household_list
    from .skims import skim_setup_problems
    from .spec.legacy import left_out

    _, note = household_list(settings, configs, data_dirs, int(households or 0))
    if note:
        lines.append(f"\nHouseholds: {note}")
    lines += [f"\nsettings.yaml's {what} (asim_core doesn't have this setting)" for what in left_out(settings)]

    skim_problems = skim_setup_problems(configs, data_dirs)
    if skim_problems:
        lines.append("\nSkims (network_los.yaml): " + "; ".join(skim_problems))
        status = 1
    problems, notes = _day_state(configs, components, models)
    lines += ["", "Each household's day (day_state.yaml):", *(f"  {p}" for p in problems or ["no problems"]),
              *(f"  note: {n}" for n in notes)]
    status = max(status, int(bool(problems)))
    calibration, wrong = (None, []) if args.sensitivity else _calibration(configs, models)
    if wrong:
        lines.append("\nCalibration (calibration.yaml): " + "\n  ".join(["it can't run:", *wrong]))
        status = 1
    elif calibration is not None:
        lines.append("\nCalibration (calibration.yaml) is on: a run changes the coefficients of "
                     + ", ".join(calibration.run.calibrate_models) + " in the configs folders"
                     + (", and ends with the whole model once more" if calibration.run.final_run else ""))
    try:
        tests = _sensitivity(args, folders, data_dirs)
        if tests is not None:
            orchestrator, model, config = tests
            calibrates = _calibrates(args, configs)
            said = orchestrator.check(model, config, _processes(args, model.top, config.settings),
                                      calibrates=calibrates)
            runs = f"up to {orchestrator.number_of_runs(config)} runs of the model"
            if calibrates:
                runs += " after the calibration"
                if config.expect:
                    first = orchestrator.number_of_runs(config.before_calibration())
                    runs = f"{first} runs of the model before the calibration, and {runs}"
            lines.append(f"\nSensitivity tests (sensitivity.yaml) are on: {runs}" + "".join(f"\n  {s}" for s in said))
            if args.trial is not None:
                trial, failed = _trial(args, tests, working / (args.output or "output"))
                lines += trial
                status = max(status, failed)
        elif calibration is not None:
            lines.append(f"\nSensitivity tests: how the calibrated model responds won't be tested: {NO_TESTS}")
    except RuntimeError as err:
        lines.append(f"\nSensitivity tests (sensitivity.yaml) can't run: {err}")
        status = 1
    startup, status_startup = _startup_check(models, components)
    lines += startup
    status = max(status, status_startup)
    if not getattr(args, "no_input_checks", False):
        inputs, status_inputs = _input_checks(configs, data_dirs, skims=not getattr(args, "no_skim_checks", False))
        lines += inputs
        status = max(status, status_inputs)
    if bridged and not asim1_available():
        lines.append("\nActivitySim 1.x isn't installed here: the bridged steps need it (uv pip install activitysim, "
                     "or the region's own build)")
        status = 1
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return status


def _input_checks(configs, data_dirs, skims: bool = True) -> tuple[list[str], int]:
    """
    The input tables and skims against their definitions (inputs/standard_tables.yaml and the
    region's input_tables.yaml), the model files and each other (inputs/checks.py). Errors make
    the check fail; warnings are listed.
    """
    from .inputs import DefinitionError, check_inputs

    try:
        report = check_inputs(configs, data_dirs, skims=skims)
    except DefinitionError as e:
        return [f"\nInput checks: the table definitions can't be read: {e}"], 1
    except Exception as e:  # a check that can't run says so; the steps above are still checked
        return [f"\nInput checks couldn't finish ({type(e).__name__}: {e}); "
                "python -m asim_core.inputs runs them on their own"], 0
    lines = ["", report.text(show_undefined=False)]
    undefined = sum(len(c) for c in report.undefined_columns.values())
    if undefined:
        lines.append(f"\n{undefined} input column{'s' * (undefined != 1)} {'have' if undefined != 1 else 'has'} "
                     "no definition, so only their use as size terms is checked: describe them in "
                     "input_tables.yaml to check their values (python -m asim_core.inputs lists them)")
    if not skims:
        lines.append("Skims not checked (--no-skim-checks)")
    return lines, 0 if report.ok else 1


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
    from . import log

    path = log.log_file_path(output_dir, "formula_fallbacks.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["spec", "row", "target", "formula", "translator"])
        w.writerows(FALLBACK_ROWS)


def run_model(args) -> int:
    from . import log

    logger = log.setup()
    working, configs, data_dirs, ext = _model_paths(args)
    folders, start_dir = configs, os.getcwd()
    os.chdir(working)  # relative paths in the settings (e.g. network_cache_dir) as 1.x reads them
    output_dir = working / (args.output or "output")
    output_dir.mkdir(parents=True, exist_ok=True)
    configs = _with_settings_file(args, configs, output_dir / "asim_core" / "settings")
    log_file = log.file_settings(configs)  # the log file the region's logging.yaml asks 1.x for, if any
    if log_file:
        log.open_file(log.log_file_path(output_dir, log_file["name"]), log_file)
    try:
        return _run_sensitivity(args, folders, data_dirs, output_dir, start_dir,
                                run=lambda: _run(args, working, configs, data_dirs, ext, output_dir))
    except SystemExit as stop:
        if isinstance(stop.code, str):
            logger.error("%s", stop.code)
        raise
    except BaseException:
        logger.exception("run: stopped")  # (1.x: "activitysim run encountered an unrecoverable error")
        raise
    finally:
        log.close_file()


def _run(args, working, configs, data_dirs, ext, output_dir) -> int:
    from . import log
    from .bridge import asim1_available
    from .checkpoints import Checkpoints
    from .day_state import load as load_day_state
    from .model_run import ModelRun
    from .seams import Engine
    from .skims import prepare_skims_from_settings, remove_skim_cache, wants_skim_cache
    from .spec.legacy import left_out
    from .store import Store

    logger = log.setup()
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
    problems, notes = _day_state(configs, components, models)
    if problems:
        raise SystemExit("asim_core: day_state.yaml:\n" + "\n".join(f"  {p}" for p in problems))
    for note in notes:
        logger.info("run: day_state.yaml: %s", note)
    bridged = [s for s in models if components[s].info.get("bridged")]
    if bridged:
        logger.info("run: %d of %d steps with ActivitySim 1.x's own code (bridge): %s", len(bridged), len(models),
                    ", ".join(bridged))
        if not asim1_available():
            raise SystemExit("asim_core: steps " + ", ".join(bridged) + " need ActivitySim 1.x's own code, but "
                             "ActivitySim isn't installed here (uv pip install activitysim, or the region's build)")
    calibration, wrong = _calibration(configs, models, output_dir)
    if wrong:
        raise SystemExit("asim_core: the calibration can't run:\n  " + "\n  ".join(wrong))
    for what in left_out(settings):
        logger.warning("run: settings.yaml's %s (asim_core doesn't have this setting)", what)
    # asim_core's own setting. True, the default: mostly-zero skims are read from packed files (skim_packed.py), in
    # less memory. False: every skim is read from the skim cache as it is. The values are the same
    seams = {"skim_access": "packed"} if settings.get("packed_skims", True) else {}
    skims_t0 = time.perf_counter()
    skims = prepare_skims_from_settings(configs, data_dirs, output_dir)
    skims_s = time.perf_counter() - skims_t0
    logger.info("run: skims ready in %.1f s", time.perf_counter() - t0)
    base_seed = int(settings.get("rng_base_seed") or 0)
    # 1.x's skip_failed_choices (on by default): households whose choices fail are set aside (skipped.py)
    choice_settings = {"skip_failed_choices": bool(settings.get("skip_failed_choices", True)),
                       "fraction_of_failed_choices_allowed": float(
                           settings.get("fraction_of_failed_choices_allowed", 0.001)),
                       "explicit_error_terms": bool(settings.get("use_explicit_error_terms"))}
    groups = files = None
    if bool(settings.get("multiprocess")) or args.multiprocess not in (False, None):
        from .multiprocess import ModelFiles, plan_groups

        groups = plan_groups(settings, models)
        if args.multiprocess not in (False, None, -1):
            for g in groups:  # 1.x's -m N: every group's processes
                g.num_processes = args.multiprocess
        files = ModelFiles(tuple(str(c) for c in configs), tuple(str(d) for d in data_dirs), str(skims.path),
                           tuple(seams.items()), base_seed, households, bridge=spec, ext=tuple(ext),
                           data_model=tuple(str(d) for d in _data_model(args)), **choice_settings)
    # 1.x's trace_od: [origin, destination] traces that pair in compute_accessibility; asim_core writes the
    # origin's every destination, with each formula's value (asim_core/trace/compute_accessibility.*)
    trace_od = settings.get("trace_od")
    checkpoints = Checkpoints(output_dir / "asim_core" / "checkpoints", settings.get("checkpoints", True))
    model = ModelRun(models, lambda steps: _build(args, configs, data_dirs, households, spec, steps, ext),
                     components, output_dir / "asim_core", output_dir, skims=skims, engine=Engine(seams),
                     base_seed=base_seed, trace_ids={"accessibility": [int(trace_od[0])]} if trace_od else None,
                     groups=groups, model_files=files, threads_per_process=args.threads_per_process,
                     checkpoints=checkpoints, day_state=lambda: load_day_state(configs), **choice_settings)
    run_t0 = time.perf_counter()
    try:
        after, start = _start(model, args.resume or settings.get("resume_after"), calibration)
    except ValueError as err:
        raise SystemExit(f"asim_core: {err}") from None
    if calibration is not None:
        from .calibration import run_calibration

        end = run_calibration(calibration, model, configs, spec, after, start)
    else:
        end = model.run(after, start)
    if settings.get("cleanup_pipeline_after_run"):  # as 1.x, once a run has succeeded
        checkpoints.start_over()
    store = Store() if end is None else end.store
    if end is not None and end.skipped is not None and end.skipped.ids:  # as 1.x's run summary
        logger.warning("run: %s", end.skipped.summary())
    _write_timing_log(output_dir, model.timings, skims_s if groups is not None else None)
    _write_fallbacks(output_dir)
    done = (time.perf_counter() - run_t0, log.tables_rows(
        store, [t for t in ("households", "persons", "tours", "trips") if t in store]) or "no tables")
    if not wants_skim_cache(configs):  # as 1.x, which leaves a skim cache only where network_los.yaml asks
        cache = skims.path
        skims = store = end = model = None  # (what holds the cache open)
        gc.collect()  # (a calibration's formulas and skims refer to each other)
        if remove_skim_cache(cache):
            logger.info("run: skim cache removed (network_los.yaml asks 1.x for none)")
    logger.info("run: done in %.1f s (%s)", *done)
    return 0


def _start(model, resume_after: str | None, calibration) -> tuple[list[str], object]:
    """The steps to run and the point to run them from: the whole list from the input files, or, as 1.x's
    ``resume_after``, those after the step of a checkpoint."""
    from . import log

    if calibration is not None:  # it starts the checkpoints over itself, as one that is done keeps them
        from .calibration import starts_partway

        if not resume_after or not starts_partway(calibration, model.output_dir):
            return model.models, None
    elif not resume_after:
        model.checkpoints.start_over()
        return model.models, None
    _check_resume(model.checkpoints, resume_after, model.models, calibration)
    step, steps, point = model.resume(resume_after)
    log.setup().info("run: resuming after %s: %s", step, log.tables_rows(point.store, list(point.store.tables)))
    model.check_all()  # (the skims the whole model declares)
    return steps, point


def _check_resume(checkpoints, resume_after: str, models: list[str], calibration) -> None:
    """Stop if there is nothing to resume from, or if a calibration changes a step before that point."""
    step = checkpoints.find(resume_after)
    before = models[:models.index(step) + 1] if step in models else []
    done = [s for s in calibration.run.calibrate_models if s in before] if calibration is not None else []
    if done:
        raise ValueError(f"can't resume after {step}: the calibration changes {', '.join(done)}, which "
                         "is before it")


def _write_timing_log(output_dir: Path, timings, skims_s: float | None = None) -> None:
    """
    1.x's timing_log.csv (process_name, model_name, seconds, minutes, notes),
    added to as 1.x adds to it, so each run's rows follow the last run's. In
    one process, each step by MainProcess. In a multiprocess run, as 1.x's:
    first MainProcess's mp_setup_skims (here, the skims made ready:
    ``skims_s``), then each group's steps by the group's name (1.x: by its
    first process, e.g. mp_initialize); a step run in processes, by its
    slowest process.
    """
    import csv

    from . import log

    rows = [] if skims_s is None else [("MainProcess", "mp_setup_skims", skims_s)]
    path = log.log_file_path(output_dir, "timing_log.csv")
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["process_name", "model_name", "seconds", "minutes", "notes"])
        for proc, step, secs in [*rows, *timings]:
            w.writerow([proc, step, round(secs, 1), round(secs / 60, 1), ""])


if __name__ == "__main__":
    sys.exit(main())
