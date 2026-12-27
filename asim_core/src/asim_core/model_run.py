"""
Running a model's steps: all of them, or a stretch at a time.

``asim_core run`` runs the whole models list in one stretch. Calibration
(``calibration/``) runs the steps before the first calibrated one once, and
then a calibrated step again and again from the same tables, so it needs to
run any stretch of the list from any point it kept (a ``Point``: the tables,
the steps that made them, the households set aside so far).

A point is cheap to keep: steps add columns or replace them, and never change
a stored column in place, so a point's tables share their columns with the
tables of the stretches run from it.

In a multiprocess run, a stretch runs in the same groups as the whole list
does (``multiprocess.plan_groups``), each with only the stretch's steps; its
tables are split and put back together for every stretch, as 1.x's
calibration does.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from .component import Component, StepRecord
from .day_state import write_checks
from .profiler import Profiler
from .runner import Runner
from .skipped import SkippedHouseholds
from .spec.legacy import files_found
from .store import Store


@dataclass
class Point:
    """Where a run has got to: its tables, the records of the steps that made them (``StepRecord``), and,
    in one process, the households set aside so far (in a multiprocess run each group starts again with none)
    and the day checks' counts (``day_state.py``)."""

    store: Store = field(default_factory=Store)
    history: list = field(default_factory=list)
    skipped: SkippedHouseholds | None = None
    day_checks: list = field(default_factory=list)


class ModelRun:
    def __init__(self, models: Sequence[str], build: Callable[[Sequence[str]], dict[str, Component]],
                 components: dict[str, Component], run_dir: str | Path, output_dir: str | Path, skims=None,
                 engine=None, base_seed: int = 0, skip_failed_choices: bool = True,
                 fraction_of_failed_choices_allowed: float = 0.001, explicit_error_terms: bool = False,
                 trace_ids: dict | None = None,
                 groups=None, model_files=None, threads_per_process: int | None = None, checkpoints=None,
                 day_state: Callable | None = None):
        """
        ``components``: the ``models``' steps, by name; ``build(steps)`` makes
        some of them again from the model's files (after ``files_changed``).
        ``groups`` and ``model_files``: a multiprocess run's
        (``multiprocess.Group``, ``ModelFiles``); None: one process.
        ``checkpoints`` (``checkpoints.py``): keeps the tables after the
        steps it is asked to.
        ``day_state()`` reads ``day_state.yaml`` (``day_state.load``), again
        for each stretch.
        """
        self.models = list(models)
        self.build = build
        self.components = dict(components)
        self.run_dir = Path(run_dir)
        self.output_dir = Path(output_dir)
        self.skims = skims
        self.engine = engine
        self.base_seed = base_seed
        self.skip_settings = {"skip_failed_choices": skip_failed_choices,
                              "fraction_of_failed_choices_allowed": fraction_of_failed_choices_allowed}
        self.explicit_error_terms = explicit_error_terms
        self.trace_ids = trace_ids
        self.groups = groups
        self.model_files = model_files
        self.threads_per_process = threads_per_process
        self.checkpoints = checkpoints
        self.day_state = day_state
        self.timings: list[tuple[str, str, float]] = []  # (process, step, seconds), every step run
        self.declared: frozenset[str] | None = None  # the skims the whole model declares (check_all)
        self._stale: set[str] = set()  # steps built before the model's files last changed

    def check_all(self) -> None:
        """
        The startup check of the whole models list, which running it in stretches would do a stretch at a
        time, and the skims all of its steps declare, so each stretch holds its skims as a whole run does.
        """
        from .multiprocess import Group, whole_model_skims

        self.declared = whole_model_skims([Group("all", self.models)], self.components, Store(), self.skims,
                                          self.run_dir)

    def files_changed(self) -> None:
        """The model's files changed (e.g. a coefficient): each step is made again before it next runs."""
        self._stale = set(self.models)

    def files_of(self, step: str) -> set[Path]:
        """The files of the configs folders that a step is made from (it is made again, to see them)."""
        with files_found() as files:
            self._rebuild([step])
        return files

    def run(self, steps: Sequence[str], start: Point | None = None) -> Point:
        """Run ``steps`` (a stretch of the models list) from ``start``, which stays as it is; the point after them."""
        start = start or Point()
        steps = list(steps)
        if not steps:
            return start
        self._rebuild([s for s in steps if s in self._stale])
        store = start.store.copy()
        profiler = Profiler(split_memory=True)
        if self.groups is not None:
            from .multiprocess import run_in_groups

            store, history, timings = run_in_groups(
                self._groups(steps), self.components, self.model_files, store, self.run_dir, self.skims, self.engine,
                profiler, self.threads_per_process, save_outputs=False, output_dir=self.output_dir,
                history=start.history or None, declared=self.declared, checkpoints=self.checkpoints)
            self.timings += _group_timings(profiler, timings)
            day_checks = start.day_checks + [c for t in timings for c in t["day_checks"]]
            if day_checks:
                write_checks(day_checks, self.run_dir)
            return Point(store, history, day_checks=day_checks)
        runner = Runner([self.components[s] for s in steps], self.run_dir, base_seed=self.base_seed,
                        save_outputs=False, trace_ids=self.trace_ids, engine=self.engine, skims=self.skims,
                        output_dir=self.output_dir, declared_skims=self.declared, checkpoints=self.checkpoints,
                        explicit_error_terms=self.explicit_error_terms, **self.skip_settings,
                        day_state=self.day_state() if self.day_state else None)
        if start.skipped is not None:
            runner.skipped = copy.deepcopy(start.skipped)
        runner.day_checks = list(start.day_checks)
        note = ("every step from the input files" if steps == self.models else steps[0] if len(steps) == 1 else
                f"{steps[0]} to {steps[-1]}")
        runner.run(steps, store, profiler, start_note=note, history=start.history)
        self.timings += [("MainProcess", r.step, r.wall_s) for r in profiler.records]
        return Point(store, runner.history, runner.skipped, runner.day_checks)

    def resume(self, step: str) -> tuple[str, list[str], Point]:
        """The checkpoint of ``step`` (``_``: the last): its step, the steps after it, and the point there."""
        skipped = SkippedHouseholds(self.skip_settings["skip_failed_choices"],
                                    self.skip_settings["fraction_of_failed_choices_allowed"])
        step, store, history, skipped = self.checkpoints.load(step, skipped)
        for g in self.groups or ():
            if not g.sliced and step == g.steps[-1] == history[-1].step:  # the group was done too
                history.append(StepRecord(g.name, history[-1].finished, {}, group_end=True))
        after = self.models[self.models.index(step) + 1:] if step in self.models else self.models  # as 1.x
        return step, after, Point(store, history, skipped if self.groups is None else None)

    def _groups(self, steps: list[str]) -> list:
        """The multiprocess groups with the stretch's steps, each with only those. A group that runs in
        processes ends where a checkpoint is asked for by name, and goes on after it, as it does in the next
        stretch if this one ends within it."""
        wanted = set(steps)
        named = self.checkpoints.steps if self.checkpoints is not None else None
        groups = []
        for g in self.groups:
            kept = [s for s in g.steps if s in wanted]
            ends = [i + 1 for i, s in enumerate(kept) if g.sliced and named not in (None, True, False) and s in named]
            for start, end in zip([0, *ends], [*ends, len(kept)], strict=True):
                if kept[start:end]:
                    groups.append(replace(g, steps=kept[start:end], goes_on=kept[end - 1] != g.steps[-1]))
        return groups

    def _rebuild(self, steps: list[str]) -> None:
        if not steps:
            return
        built = self.build(steps)
        missing = [s for s in steps if s not in built]
        if missing:
            raise ValueError(f"steps that can't run with the model's files as they are now: {missing}")
        self.components.update({s: built[s] for s in steps})
        self._stale.difference_update(steps)


def _group_timings(profiler: Profiler, timings: list[dict]) -> list[tuple[str, str, float]]:
    """Each step's time by its group's name; a step run in processes, by its slowest process."""
    rows: list[tuple[str, str, float]] = []
    owner = {step: t["group"] for t in timings for step in t.get("steps") or ()}
    for t in timings:
        if t.get("process_steps"):
            per_step: dict[str, float] = {}
            for steps in t["process_steps"]:
                for s in steps:
                    per_step[s["step"]] = max(per_step.get(s["step"], 0.0), s["wall_s"] or 0.0)
            rows += [(t["group"], step, secs) for step, secs in per_step.items()]
        else:
            rows += [(t["group"], r.step, r.wall_s) for r in profiler.records if owner.get(r.step) == t["group"]]
    return rows
