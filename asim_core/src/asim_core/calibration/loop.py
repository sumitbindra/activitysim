"""
The order a calibration runs things in, 1.x's:

1. the steps before the first calibrated one, once;
2. round after round (``global_iterations``), always from the tables as they
   were then: each calibrated step in the models list's order, with the steps
   between them. A step runs up to ``submodel_max_iterations`` times from the
   same tables with the same random numbers, its coefficients moved after
   each run (``targets.py``), and once more with the last of them; it stops
   as soon as every target is met;
3. the steps after the last calibrated one, in the last round (in every
   round with ``complete_steps``). A round where every step meets its targets
   is the last.

Coefficients are written to the model's own files after every move, and the
model's steps read them from there. ``calibration_progress.json`` says how
far it is: a run that stopped starts again with the round it was in, from the
coefficients in the files then (nothing is rolled back); one that is done
does nothing more unless ``global_iterations`` asks for more rounds.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..day_state_settings import last_to_change
from ..model_run import ModelRun, Point
from ..spec.legacy import read_settings
from .expressions import Names
from .reports import PROGRESS, Reports, read_progress
from .settings import FILE_NAME, CalibrationConfig
from .targets import (
    Coefficients,
    add_missing,
    evaluate,
    read_targets,
    unused_coefficients,
    utility_coefficients,
    warn_outside_bounds,
)

logger = logging.getLogger("asim_core")


@dataclass
class Restart:
    """What to do given how far an earlier run got (1.x's rules): ``run`` rounds from ``first_round`` on,
    ``finish`` (only the model, with the coefficients as they are), or ``nothing``."""

    action: str
    first_round: int = 1
    attempt: int = 1  # how many times the first round has been started, this time included
    completed: int = 0  # rounds done before


def plan_restart(progress: dict | None, rounds: int) -> Restart:
    if not progress:
        return Restart("run")
    completed = int(progress.get("last_completed_global_iteration", 0))
    if progress.get("complete"):
        asked = int(progress.get("configured_global_iterations", completed))
        if rounds == asked or rounds <= completed:
            return Restart("nothing", completed=completed)
        return Restart("run", completed + 1, 1, completed)
    stopped_in = progress.get("in_progress_iteration")
    if stopped_in is not None:
        if rounds < int(stopped_in):
            raise ValueError(
                f"global_iterations is {rounds}, but an earlier run stopped in round {stopped_in}, and "
                f"its coefficients may already be in the model's files. Ask for at least {stopped_in} to go on from "
                f"there; to start over, put the coefficient files back and delete {PROGRESS}")
        return Restart("run", int(stopped_in), int(progress.get("attempt", 1)) + 1, completed)
    following = int(progress.get("next_global_iteration", completed + 1))
    return Restart("finish" if following > rounds else "run", following, 1, completed)


class StepCalibration:
    """One step's calibration: its targets, its coefficients and the names its formulas see."""

    def __init__(self, step: str, settings, configs: Sequence[Path], output_dir: Path | None, skims, bridge_spec):
        self.step = step
        self.settings = settings
        model_settings = read_settings(configs, settings.settings_file(step))
        self.targets = read_targets(configs, settings.calibration_spec)
        self.coefficients = Coefficients(configs, model_settings)
        unused = unused_coefficients(self.targets, utility_coefficients(configs, model_settings))
        if unused:
            raise ValueError(f"{settings.calibration_spec} has targets for coefficients that {step}'s utilities don't "
                             f"use: {unused}")
        self.names = Names(configs, settings, output_dir, skims, bridge_spec)

    def run(self, model: ModelRun, steps: Sequence[str], start: Point, reports: Reports, round_: int,
            attempt: int) -> tuple[Point, dict]:
        """Run the step (``steps``: with the one that can change its results) until its targets are met, or as
        often as asked; the point after it, and what the progress file says of it."""
        if add_missing(self.step, self.targets, self.coefficients):
            model.files_changed()
        warn_outside_bounds(self.step, self.targets, self.coefficients)
        most = self.settings.submodel_max_iterations
        moved = True
        for iteration in range(1, most + 2):
            last = iteration > most  # the run with the coefficients the last move left: looked at, not moved
            if moved:  # (else, e.g. all at their bounds, it would give the same tables again)
                after = model.run(steps, start)
            context = self.names.context(after.store, calibration_global_iteration=round_,
                                         calibration_attempt=attempt, calibration_component_iteration=iteration)
            records, summary, met = evaluate(
                self.step, self.targets, self.coefficients, context,
                {"global_iter": round_, "attempt": attempt, "component_iter": iteration}, update=not last)
            moved = any(r["coef_delta"] for r in records)
            if moved:
                self.coefficients.write()
                model.files_changed()
            reports.iteration(self.step, records, summary, self.settings.reports.generic)
            logger.info("calibration: %s: round %d, run %d%s: %d of %d targets met; furthest off: %s, by %.4g",
                        self.step, round_, iteration, " (the last coefficients)" if last else "",
                        summary["num_converged_iter"], len(records), summary["max_difference_coefficient"],
                        summary["max_difference"])
            if self.names.bespoke is not None:
                self.names.bespoke(context)
            if met:
                break
        reports.plots(self.step)
        return after, {"attempt": attempt, "converged": met, "component_iterations": min(iteration, most)}


def calibration_problems(config: CalibrationConfig, configs: Sequence[str | Path], models: Sequence[str],
                         output_dir: str | Path | None = None) -> list[str]:
    """What would stop a calibration, found before anything runs, every step's together. ``output_dir``: the
    run's, where an earlier one may have stopped."""
    configs = [Path(c) for c in configs]
    problems = []
    if output_dir is not None:
        try:
            plan_restart(read_progress(output_dir), config.run.global_iterations)
        except ValueError as err:
            problems.append(str(err))
    for step in config.run.calibrate_models:
        if step not in models:
            problems.append(f"{step} isn't in settings.yaml's models")
            continue
        try:
            StepCalibration(step, config.model_settings[step], configs, None, None, None)
        except Exception as err:  # noqa: BLE001  (a helper module can fail in any way when it is loaded)
            problems.append(f"{step}: {err if isinstance(err, ValueError) else f'{type(err).__name__}: {err}'}")
    return problems


def run_calibration(config: CalibrationConfig, model: ModelRun, configs: Sequence[str | Path],
                    bridge_spec=None, steps: Sequence[str] | None = None, start: Point | None = None) -> Point | None:
    """Calibrate ``model`` and run it to its end; the point there (None: it was calibrated already, nothing run).
    ``steps``, ``start``: the steps after a checkpoint and the point there, to begin with it (1.x's
    ``resume_after``); None: the whole model, from the input files."""
    configs = [Path(c) for c in configs]
    models = list(model.models if steps is None else steps)
    calibrated = sorted(config.run.calibrate_models, key=models.index)
    first = models.index(calibrated[0])
    # each step's stretch of the list: the step, and the car step that chooses again for some of its tours or trips
    # (day_state.yaml), so that the targets are compared with the modes the model ends with
    ends = {step: last_to_change(step, models) + 1 for step in calibrated}
    ends.update({a: min(ends[a], models.index(b)) for a, b in itertools.pairwise(calibrated)})
    rounds = config.run.global_iterations
    reports = Reports(model.output_dir)
    progress = read_progress(model.output_dir)
    restart = plan_restart(progress, rounds)
    if restart.action == "nothing":
        logger.info("calibration: already done (%d rounds, %s asked for): nothing run. Ask for more global_iterations "
                    "to go on, or delete %s to start over", restart.completed, rounds, reports.folder / PROGRESS)
        return None
    model.check_all()

    def step_calibration(step):
        return StepCalibration(step, config.model_settings[step], configs, reports.step_folder(step), model.skims,
                               bridge_spec)

    def finish(completed: int, met: bool, attempt: int, done: dict) -> None:
        reports.final_coefficients({s: step_calibration(s).coefficients.table for s in calibrated})
        reports.write_progress(complete=True, in_progress_iteration=None, next_global_iteration=completed + 1,
                               last_completed_global_iteration=completed, converged=met,
                               configured_global_iterations=rounds, attempt=attempt, completed_components=done)

    if restart.action == "finish":
        logger.info("calibration: %d rounds done, %d asked for: running the model with its coefficients as they are",
                    restart.completed, rounds)
        end = model.run(models, start)
        finish(restart.completed, bool(progress.get("converged")), int(progress.get("attempt", 1)), {})
        return end
    if restart.attempt > 1:
        logger.warning("calibration: an earlier run stopped in round %d: starting it again, with the coefficients in "
                       "the model's files now", restart.first_round)

    before = model.run(models[:first], start)
    for round_ in range(restart.first_round, rounds + 1):
        attempt = restart.attempt if round_ == restart.first_round else 1
        done: dict = {}

        def in_progress(round_=round_, attempt=attempt, done=done):
            reports.write_progress(in_progress_iteration=round_, next_global_iteration=round_,
                                   last_completed_global_iteration=round_ - 1, attempt=attempt,
                                   completed_components=done)

        in_progress()
        logger.info("calibration: round %d of %d: %s", round_, rounds, ", ".join(calibrated))
        at, met = before, True
        for k, step in enumerate(calibrated):
            if k:
                at = model.run(models[ends[calibrated[k - 1]]:models.index(step)], at)
            one = step_calibration(step)
            at, done[step] = one.run(model, models[models.index(step):ends[step]], at, reports, round_, attempt)
            met = met and done[step]["converged"]
            in_progress()
        is_last = met or round_ == rounds
        if is_last or config.run.complete_steps:
            at = model.run(models[ends[calibrated[-1]]:], at)
        if is_last:
            break
        reports.write_progress(in_progress_iteration=None, next_global_iteration=round_ + 1,
                               last_completed_global_iteration=round_, converged=met, attempt=0,
                               completed_components={})
    finish(round_, met, attempt, done)
    logger.info("calibration: done after round %d of %d: %s", round_, rounds,
                "every target met" if met else "not every target met (calibration_iteration_summary.csv)")
    return at
