"""
The runner: runs a list of steps in order.

Each step is either

* **computed** by a registered component, or
* **replayed**: its outputs are copied from an ActivitySim 1.x run, so a model
  can run end to end before every step has been ported.

Before anything runs, ``check`` walks the step list and confirms that every
column each component needs is provided by the starting data or an earlier
step. Problems are reported all at once, before any work is done.

After each computed step, the columns it produced are saved as Parquet under
``<out_dir>/state/<step>/<table>.parquet`` (``.pickle.gz`` for a table Parquet
can't hold). Every step is profiled.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .asim1 import Asim1State
from .compare import ColumnComparison, compare_column
from . import log
from .component import SKIMS, Component, ContractError, MissingInputError, StepContext, StepRecord, Tracer
from .leave_later import leave_later
from .profiler import Profiler
from .seams import Engine
from .store import Store, Table, write_frame
from .trip_times import trip_times

COMPUTED = "computed"
REPLAYED = "replayed"


class _AnyName(set):
    """Every name is in it (skims not checked)."""

    def __contains__(self, name) -> bool:
        return True


class StartupCheckError(Exception):
    pass


def declared_skims(resolved: dict) -> frozenset[str]:
    """Every skim the resolved steps declare (``Runner.check``'s result)."""
    return frozenset(n for needs in resolved.values() for n in needs.get(SKIMS, ()))


@dataclass
class RunReport:
    plan: list[tuple[str, str]]
    profiler: Profiler
    # comparisons of our computed columns against 1.x's copies of them,
    # found when later 1.x tables are replayed
    carried_over: list[ColumnComparison] = field(default_factory=list)
    # problems the steps reported without stopping ({"step", "message"})
    warnings: list[dict] = field(default_factory=list)


class Runner:
    def __init__(
        self,
        components: Iterable[Component],
        out_dir: str | Path,
        replay: Asim1State | None = None,
        trace_ids: dict[str, list] | None = None,
        base_seed: int = 0,
        save_outputs: bool = True,
        engine: Engine | None = None,
        step_engines: dict[str, Engine] | None = None,
        skims=None,
        output_dir: str | Path | None = None,
        declared_skims: frozenset[str] | None = None,
        processes=None,
        skip_failed_choices: bool = False,
        fraction_of_failed_choices_allowed: float = 0.001,
        explicit_error_terms: bool = False,
        on_step_done=None,
        checkpoints=None,
        day_state=None,
    ):
        """
        ``engine`` picks the implementation of each swappable piece for all
        steps (default: the reference implementations); ``step_engines``
        overrides it for individual steps. ``skims`` is a ``SkimStore`` for
        components that declare skims. Steps write their files (output
        tables, trip matrices, ...) to ``output_dir`` (default:
        ``<out_dir>/output``). ``declared_skims``: the skims the whole run
        declares, when these steps are part of a bigger run (a multiprocess
        group); default: the skims these steps declare. ``processes``: the
        worker processes running these steps side by side (``processes.py``;
        default: this one alone). ``skip_failed_choices``: a household with a
        failed choice is set aside instead of stopping the run (1.x's setting,
        on by default there; skipped.py), up to
        ``fraction_of_failed_choices_allowed`` of the households.
        ``explicit_error_terms``: 1.x's use_explicit_error_terms (choices.py).
        ``on_step_done(step, seconds)``: called as each step finishes.
        ``checkpoints``: where the tables are kept after each step
        (``checkpoints.py``; None: they aren't).
        ``day_state``: each person's day checked after the steps that change
        tours or trips (``day_state.py``; None: not checked).
        """
        from .skipped import SkippedHouseholds

        # the households set aside in this process (1.x: in a multiprocess run, each group's own)
        self.skipped = SkippedHouseholds(skip_failed_choices, fraction_of_failed_choices_allowed)
        self.explicit_error_terms = explicit_error_terms
        self.on_step_done = on_step_done
        self.checkpoints = checkpoints
        self.skims = skims
        self.declared_skims = declared_skims
        self.processes = processes
        self.components = {c.name: c for c in components}
        self.out_dir = Path(out_dir)
        self.output_dir = Path(output_dir) if output_dir else self.out_dir / "output"
        self.history: list[StepRecord] = []  # one record per step run, in order
        self._skims_read: set[str] = set()  # the last computed step's skim lookups
        self.replay = replay
        self.tracer = Tracer(self.out_dir / "trace", trace_ids)
        self.base_seed = base_seed
        self.save_outputs = save_outputs
        self.engine = engine or Engine()
        self.step_engines = dict(step_engines or {})
        self._zones_checked = False
        self.day = day_state
        self.day_checks: list[dict] = []  # each check's count after each step checked

    # --- planning and startup checks ---------------------------------------------

    def plan(self, steps: Iterable[str]) -> list[tuple[str, str]]:
        plan = []
        for s in steps:
            if s in self.components:
                plan.append((s, COMPUTED))
            elif self.replay is not None and s in self.replay.steps:
                plan.append((s, REPLAYED))
            else:
                raise StartupCheckError(
                    f"step '{s}' has no component and no ActivitySim 1.x output to replay"
                )
        return plan

    def check(self, plan: list[tuple[str, str]], store: Store) -> dict[str, dict]:
        """
        Confirm every component's inputs are available when it runs.
        Returns the resolved needs per computed step; raises listing all problems.
        """
        available = {t: set(cols) for t, cols in store.columns().items()}
        if self.skims is not None:
            names = getattr(self.skims, "names", None)
            # names None: a check without the skims at hand (asim_core check): every skim taken as there
            available[SKIMS] = _AnyName() if names is None else set(names)
        computed_cols: dict[str, set[str]] = defaultdict(set)
        resolved = {}
        problems = []
        # after a step whose outputs are known only once it has run (``Component.dynamic``), the later steps'
        # inputs can't be checked yet: they are checked again after it runs (see run)
        deferred: list[str] = []
        after_dynamic = False
        for step, mode in plan:
            sink = deferred if after_dynamic else problems
            if mode == COMPUTED:
                comp = self.components[step]
                needs_known = True
                try:
                    needs = comp.needs_given(available)
                except MissingInputError as err:
                    sink.append(f"{step}: {err}")
                    needs, needs_known = {}, False
                except (ValueError, NotImplementedError) as err:
                    # a formula or setting it can't take: reported with every other step's, not one at a
                    # time (after a dynamic step: maybe its inputs, worked out once that step has run)
                    sink.append(f"{step}: {type(err).__name__}: {err}")
                    needs, needs_known = {}, False
                except Exception as err:  # noqa: BLE001
                    if not after_dynamic:
                        raise
                    # its inputs come from a step whose outputs aren't known yet: worked out after it runs
                    sink.append(f"{step}: {type(err).__name__}: {err}")
                    needs, needs_known = {}, False
                for table, cols in needs.items():
                    missing = [c for c in cols if c not in available.get(table, set())]
                    if table == SKIMS and self.skims is None:
                        sink.append(f"{step}: needs skims, but the runner was given no skim store")
                    elif table not in available:
                        sink.append(f"{step}: needs table '{table}', which does not exist yet")
                    elif missing:
                        sink.append(f"{step}: needs {table}.{missing}, not provided by any earlier step")
                resolved[step] = needs
                # this run's columns (see Component): worked out with its inputs, so not when those
                # couldn't be (what it declares stands until then)
                if comp.resolve_provides is not None and needs_known:
                    try:
                        comp.provides = comp.provides_given(available)
                    except Exception as err:  # noqa: BLE001
                        if not after_dynamic:
                            raise
                        sink.append(f"{step}: {type(err).__name__}: {err}")
                for table, cols in comp.provides.items():
                    if table in comp.replaces:  # returned whole: its columns are those provided, no others
                        available[table] = set()
                    if comp.optional.get(table, ()) is not None:  # (no later step can need optional ones)
                        available.setdefault(table, set()).update(c for c in cols if not comp.is_optional(table, c))
                    computed_cols[table].update(cols)
                after_dynamic = after_dynamic or comp.dynamic
            else:
                cols_after = self.replay.columns_at(step)
                for table in self.replay.written_at(step):
                    available[table] = set(cols_after[table]) | computed_cols.get(table, set())
                for table in list(available):
                    if table not in cols_after and table not in computed_cols and table != SKIMS:
                        del available[table]
        if problems:
            raise StartupCheckError(
                f"{len(problems)} problem(s) found before running:\n  " + "\n  ".join(problems)
            )
        return resolved

    # --- running -----------------------------------------------------------------

    def run(self, steps: Iterable[str], store: Store, profiler: Profiler | None = None,
            start_note: str = "", history: Iterable[StepRecord] = (), reloaded: bool = False) -> RunReport:
        """
        Run ``steps`` on ``store``. ``history``: the records of steps run
        before these elsewhere (e.g. in worker processes), which the output
        steps read as part of the run (the checkpoints, skim usage).
        ``reloaded``: the tables were reloaded before these steps, as when 1.x
        starts a multiprocess group in a fresh process; the first step's
        checkpoint then saves every table again.
        """
        logger = log.setup()
        plan = self.plan(steps)
        resolved = self.check(plan, store)
        if self.skims is not None:  # every skim this run's steps declare
            self.skims.declared = self._declared(resolved)
        profiler = profiler or Profiler()
        report = RunReport(plan=plan, profiler=profiler)
        # table -> column -> IDs of the rows asim_core computed (a later
        # replayed 1.x step may add rows, whose values then come from 1.x)
        computed_cols: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.history = list(history)
        logger.info("run: %d step%s%s", len(plan), "" if len(plan) == 1 else "s", f" ({start_note})" if start_note else "")
        run_t0 = time.perf_counter()

        for i, (step, mode) in enumerate(plan):
            logger.info("%s: started (step %d of %d)%s", step, i + 1, len(plan),
                        "" if mode == COMPUTED else ", replayed from 1.x")
            t0 = time.perf_counter()
            try:
                settles = self.day is not None and step == self.day.last_trip_step
                with profiler.step(step, mode):
                    if mode == COMPUTED:
                        written = self._run_component(step, store, resolved[step], computed_cols, report.warnings)
                        if self.skipped.pending:  # 1.x: the step's add_table drops them from every table
                            from .skipped import drop_skipped

                            written = list(dict.fromkeys(written + drop_skipped(store, self.skipped)))
                            logger.warning("%s: %s so far in this process", step, self.skipped.summary())
                        if settles:
                            written = list(dict.fromkeys(written + self._settle_times(step, store)))
                    else:
                        report.carried_over += self._replay_step(step, store, computed_cols)
                        written = [t for t in self.replay.written_at(step) if t in store]
            except BaseException as err:
                logger.error("%s: failed after %.1f s: %s: %s", step, time.perf_counter() - t0, type(err).__name__,
                             err)
                raise
            rec = profiler.records[-1] if profiler.records and profiler.records[-1].step == step else None
            rows = log.tables_rows(store, written)
            logger.info("%s: done in %s%s", step,
                        log.step_summary(rec) if rec is not None else f"{time.perf_counter() - t0:,.1f} s",
                        f"; {rows}" if rows else "")
            if self.day is not None and self.day.checks and {"tours", "trips"} & set(written):
                self._check_day(step, store)
            if self.on_step_done is not None:
                self.on_step_done(step, rec.wall_s if rec is not None else time.perf_counter() - t0)
            if (mode == COMPUTED and (self.components[step].optional or self.components[step].dynamic or settles)
                    and i + 1 < len(plan)):
                # the optional tables and columns it made: the later steps' needs worked out again with
                # them (e.g. write_tables writes every column there is)
                resolved.update(self.check(plan[i + 1:], store))
                if self.skims is not None:
                    self.skims.declared = self._declared(resolved)
            skims = tuple(sorted(self._skims_read)) if mode == COMPUTED else ()
            if reloaded:
                written = list(store.tables) + [t for t in written if t not in store.tables]
                reloaded = False
            self.history.append(StepRecord(step, datetime.now(), {t: list(store[t].column_names) for t in written},
                                           skims))
            if self.checkpoints is not None:
                self.checkpoints.save(step, store, self.history, self.skipped)

        manifest = {
            "start": start_note,
            "steps": [
                {"step": s, "mode": m,
                 **({"engine": self.step_engines.get(s, self.engine).changed or "reference"}
                    if m == COMPUTED else {})}
                for s, m in plan
            ],
            "computed_columns": {t: sorted(c) for t, c in computed_cols.items()},
            "warnings": report.warnings,
        }
        (self.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        profiler.write_csv(self.out_dir / "profile.csv")
        if self.day_checks:
            pd.DataFrame(self.day_checks).to_csv(self.out_dir / "day_checks.csv", index=False)
        logger.info("run: %d step%s done in %s s", len(plan), "" if len(plan) == 1 else "s",
                    f"{time.perf_counter() - run_t0:,.1f}")
        return report

    def _day_context(self, name, store: Store) -> StepContext:
        """What reads the day state's travel times."""
        names = self.day.travel.skim_names()
        return StepContext(Component(name, lambda c: None), store, {SKIMS: names}, self.engine,
                           self.tracer, self.base_seed, skims=self.engine.skim_access(self.skims, names),
                           skim_names=_skim_file_names(self.skims), processes=self.processes)

    def _settle_times(self, step, store: Store) -> list[str]:
        """After the last trip step, LATE_TRIPS_LEAVE_LATER (``leave_later``), then TRIP_TIMES (``trip_times``):
        the tables they changed."""
        if self.skims is None or "trip_mode" not in store["trips"].column_names:
            return []
        written = []
        for on, name, what, times in ((self.day.schedules is not None, f"{step} (late trips)",
                                       "late trips leave later", leave_later),
                                      (self.day.trip_times, "trip_times", "a time of day for every trip", trip_times)):
            if not on:
                continue
            t0 = time.perf_counter()
            changed, counts = times(self._day_context(name, store), self.day, store)
            for table, columns in changed.items():
                for column, values in columns.items():
                    store[table].set_column(column, values)
            written += changed
            log.setup().info("%s: %s (%.1f s): %s", step, what, time.perf_counter() - t0,
                             ", ".join(f"{k} {v:,}" for k, v in counts.items()))
        return list(dict.fromkeys(written))

    def _check_day(self, step, store: Store) -> None:
        """Every person's day after ``step`` (day_state.py): each check's count, logged and kept."""
        from .day_state import check_day

        if self.skims is None:
            return
        t0 = time.perf_counter()
        counts = check_day(self._day_context(f"{step} (day checks)", store), self.day, store)
        for check, n in counts.items():
            self.day_checks.append({"step": step, "check": check, "count": n})
        if counts:
            log.setup().info("%s: day checks (%.1f s): %s", step, time.perf_counter() - t0,
                             ", ".join(f"{k} {v:,}" for k, v in counts.items()))

    def _declared(self, resolved: dict) -> frozenset[str]:
        if self.declared_skims is not None:
            return self.declared_skims
        return declared_skims(resolved)

    def _run_component(self, step, store: Store, needs, computed_cols, warnings=None) -> list[str]:
        comp = self.components[step]
        if SKIMS in needs and not self._zones_checked and "land_use" in store:
            from .skims import check_zone_order

            problem = check_zone_order(self.skims, store["land_use"])
            if problem:
                raise StartupCheckError(f"{step}: {problem}")
            self._zones_checked = True
        engine = self.step_engines.get(step, self.engine)
        # how the step holds its skims (swappable: memory-mapped, mapped up front, or in memory)
        skims = None if self.skims is None else engine.skim_access(self.skims, needs.get(SKIMS, ()))
        ctx = StepContext(comp, store, needs, engine, self.tracer, self.base_seed, skims=skims,
                          skipped=self.skipped, explicit_error_terms=self.explicit_error_terms,
                          warnings=warnings, output_dir=self.output_dir, history=self.history,
                          skim_names=_skim_file_names(self.skims), processes=self.processes)
        try:
            outputs = comp.run(ctx) or {}
        finally:
            self._skims_read = set(ctx.skims_read)
        # a step can make a new table (e.g. 1.x's workplace_modeled_size): it
        # returns the whole Table, which replaces any table of that name
        for table, value in list(outputs.items()):
            if value is None and comp.dynamic:  # a table the step dropped
                store.tables.pop(table, None)
                del outputs[table]
            elif isinstance(value, Table):
                store.add(value)
                outputs[table] = {c: value[c] for c in value.column_names}
        if comp.dynamic:  # what it wrote is what it provides
            comp.provides = {t: list(cols) for t, cols in outputs.items()}
        # optional tables and columns the step didn't make are no longer among what it provides
        comp.provides = {t: [c for c in cols if c in outputs.get(t, {}) or not comp.is_optional(t, c)]
                         for t, cols in comp.provides.items()
                         if t in outputs or comp.optional.get(t, ()) is not None}
        declared = {(t, c) for t, cols in comp.provides.items() for c in cols}
        produced = {(t, c) for t, cols in outputs.items() for c in cols}
        if produced != declared:
            raise ContractError(
                f"step '{step}' produced {sorted(produced)} but declared {sorted(declared)}"
            )
        for table, cols in outputs.items():
            ids = store[table].index.copy()  # one copy for all the columns the step wrote (only read later)
            for column, values in cols.items():
                store[table].set_column(column, values)
                computed_cols[table][column] = ids
            if self.save_outputs:  # (copy=False: the table's own arrays written, no copy of them)
                write_frame(store[table].to_pandas(list(cols), copy=False), self.out_dir / "state" / step, table)
        return list(outputs)  # the tables the step wrote

    def _replay_step(self, step, store: Store, computed_cols) -> list[ColumnComparison]:
        """
        Copy the tables 1.x's ``step`` wrote. For columns asim_core computed
        earlier: rows 1.x's step changed take 1.x's new values (e.g. joint
        tour scheduling books joint tours into timetables asim_core filled);
        rows it left alone keep asim_core's values, and are compared with
        1.x's. Rows the step added take 1.x's values.
        """
        comparisons = []
        before_step = self.replay.previous_step(step)
        for table in self.replay.written_at(step):
            df = self.replay.read(table, step)
            new = Table.from_pandas(table, df)
            old = store.tables.get(table)
            before = None
            for column, ids in sorted(computed_cols.get(table, {}).items()):
                if old is None or column not in old:
                    continue
                # rows we computed that the replayed table still has
                ids = ids[np.isin(ids, new.index)]
                ours = old[column][old.positions(ids)]
                if column in df.columns:
                    if before is None and before_step is not None:
                        try:
                            before = self.replay.read(table, before_step)
                        except KeyError:
                            before = pd.DataFrame()
                    changed = _changed_by_step(df[column], before, column, ids)
                    keep = ~changed
                    result = compare_column(
                        step, Table(table, ids[keep], old.index_name,
                                    {column: _widened(_take(ours, keep), df[column], before, column)}),
                        column, df[column].loc[ids[keep]],
                    )
                    if changed.any():
                        result.note = (f"{int(changed.sum())} rows changed by this 1.x step: "
                                       f"1.x's values used for them")
                    comparisons.append(result)
                    values = new[column]
                    ids, ours = ids[keep], _take(ours, keep)
                elif len(ids) == len(new):
                    values = ours
                else:
                    raise ValueError(
                        f"replaying '{step}': table '{table}' gained rows, and 1.x has no "
                        f"'{column}' for them"
                    )
                # keep our computed values, aligned to the replayed rows
                values = _with_values(values, new.positions(ids), ours)
                new.set_column(column, values)
            store.add(new)
        still_there = set(self.replay.tables_at(step))
        for table in list(store.tables):
            if table not in still_there and table not in computed_cols:
                del store.tables[table]
        return comparisons


def _skim_file_names(skims) -> tuple[str, ...]:
    """The skim file's names (skim usage reports): for a two-zone model its TAZ skims, not the
    MAZ-to-MAZ measures, which 1.x lists only when a step reads them."""
    if skims is None:
        return ()
    return tuple(skims.taz.names if getattr(skims, "two_zone", False) else skims.names)


def _take(values, mask):
    return values[np.asarray(mask)]


def _widened(ours, after, before, column):
    """
    Our categorical column under 1.x's categories after its step, if that step
    changed them (1.x's extend_table unites a column's categories with the new
    rows') and ours were 1.x's before it; else as it is.
    """
    import pandas as pd

    if not (isinstance(ours, pd.Categorical) and isinstance(after.dtype, pd.CategoricalDtype)
            and before is not None and column in getattr(before, "columns", ())
            and isinstance(before[column].dtype, pd.CategoricalDtype)):
        return ours
    old_cats, new_cats = list(before[column].cat.categories), list(after.cat.categories)
    if list(ours.categories) == old_cats and old_cats != new_cats:
        return pd.Categorical(np.asarray(ours, dtype=object), categories=after.cat.categories)
    return ours


def _changed_by_step(after, before, column, ids) -> np.ndarray:
    """Rows (``ids``) whose ``column`` 1.x's step changed (missing before counts as changed)."""
    if before is None or column not in getattr(before, "columns", ()):
        return np.zeros(len(ids), dtype=bool)
    present = np.isin(ids, before.index)
    a = after.loc[ids].astype(object).to_numpy()
    b = np.full(len(ids), None, dtype=object)
    b[present] = before[column].loc[ids[present]].astype(object).to_numpy()
    same = (a == b) | (pd.isna(a) & pd.isna(b))
    return ~(same & present)


def _with_values(values, positions, ours):
    """``values`` with ``ours`` written at ``positions`` (categoricals keep their categories)."""
    import pandas as pd

    if isinstance(values, pd.Categorical) or isinstance(ours, pd.Categorical):
        cats = values.categories if isinstance(values, pd.Categorical) else ours.categories
        if isinstance(ours, pd.Categorical) and isinstance(values, pd.Categorical):
            cats = values.categories.union(ours.categories)
        mine = np.asarray(ours, dtype=object)
        extra = pd.Index(pd.unique(mine[~pd.isna(mine)])).difference(cats)
        if len(extra):  # values of ours 1.x's column doesn't have (they differ, as the comparison shows)
            cats = cats.append(extra)
        out = pd.Categorical(np.asarray(values, dtype=object), categories=cats)
        out[positions] = np.asarray(ours, dtype=object)
        return out
    out = np.array(values, copy=True)
    out[positions] = ours
    return out
