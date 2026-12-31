"""
The component contract.

A component is one model step. It declares:

* ``name``      the step name. Random streams are seeded from it, so use the
                ActivitySim 1.x step name when matching 1.x results.
* ``needs``     the tables and columns it reads
* ``provides``  the tables and columns it writes
* ``run``       a function that receives a ``StepContext`` and returns its
                outputs as ``{table: {column: values}}``

The context only hands out columns the component declared, and the runner
only accepts outputs the component declared. That keeps every dependency
between steps visible, so a region can add or drop components and get a clear
error at startup if something a later step needs is missing.

Components can be written in anything that can be called from Python; the
contract is only about data in and data out.

Skims are declared like a table named ``skims``: ``needs={"skims": ["DIST",
"SOVTOLL_TIME__AM"]}``.
"""

from __future__ import annotations

import logging

import csv
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .choices import Choice, Numbered, by_probabilities, with_error_terms
from .seams import Engine
from .store import Store

Needs = dict[str, list[str]]
Outputs = dict[str, dict[str, object]]
SKIMS = "skims"  # the name skims are declared under in ``needs``


class ContractError(Exception):
    """A component read or wrote something it did not declare."""


@dataclass(frozen=True)
class StepRecord:
    """
    What a step left behind, as 1.x's checkpoint records it: when it
    finished, and each table it wrote with the table's columns then.
    """

    step: str
    finished: datetime
    tables: dict[str, list[str]]
    skims: tuple[str, ...] = ()  # the skims the step looked up, as 1.x records them (computed steps)
    # the end of a multiprocess group: 1.x runs the next group in a new process, whose skims have looked
    # nothing up yet (what track_skim_usage lists)
    group_end: bool = False


class MissingInputError(Exception):
    """A component needs a column that no earlier step or input provides."""


@dataclass
class Component:
    name: str
    run: Callable[[StepContext], Outputs]
    needs: Needs = field(default_factory=dict)
    provides: Needs = field(default_factory=dict)
    # Optional: work out ``needs`` from the columns available at this point in
    # the run (used by components whose inputs come from a joined view of
    # several tables). Receives {table: set(columns)}; returns ``Needs``.
    resolve_needs: Callable[[Mapping[str, set[str]]], Needs] | None = None
    # Optional: work out ``provides`` from the columns available at this point
    # (for a step that returns a whole table whose columns depend on earlier
    # steps, e.g. tours with rows added). The runner sets ``provides`` to it.
    resolve_provides: Callable[[Mapping[str, set[str]]], Needs] | None = None
    description: str = ""
    # anything component-specific worth inspecting (e.g. generated code)
    info: dict = field(default_factory=dict)
    # tables (None: the whole table) or columns in ``provides`` the step makes
    # only when the data gives it rows for them (1.x's disaggregate
    # accessibility skips a model without choosers): no later step can need
    # them before the run; once the step has run, the later steps' needs are
    # worked out again with those it made (e.g. write_tables writes them)
    optional: Mapping[str, Sequence[str] | None] = field(default_factory=dict)
    # what the step writes is known only once it has run (a step run with ActivitySim 1.x's own code,
    # bridge.py): it returns whole tables (and None for a table it dropped), and the runner checks the
    # later steps' inputs again after it
    dynamic: bool = False
    # tables the step returns whole (``Table``s): after it, they have exactly the columns it provides, so a
    # column it leaves out (e.g. trips' ``failed`` once failed trips are cleaned up) is gone for later steps
    replaces: Collection[str] = ()

    def is_optional(self, table: str, column: str) -> bool:
        cols = self.optional.get(table, ())
        return cols is None or column in cols

    def needs_given(self, available: Mapping[str, set[str]]) -> Needs:
        if self.resolve_needs is not None:
            return self.resolve_needs(available)
        return self.needs

    def provides_given(self, available: Mapping[str, set[str]]) -> Needs:
        if self.resolve_provides is not None:
            return self.resolve_provides(available)
        return self.provides


class Tracer:
    """Writes detailed values for a few chosen rows (e.g. one household)."""

    def __init__(self, out_dir: Path | None, ids: Mapping[str, list] | None):
        self.out_dir = Path(out_dir) if out_dir else None
        self.ids = {k: list(v) for k, v in (ids or {}).items()}

    def targets(self, table: str, ids: np.ndarray) -> np.ndarray:
        """Positions in ``ids`` of the rows being traced for ``table``."""
        wanted = self.ids.get(table)
        if not wanted or self.out_dir is None:
            return np.array([], dtype=np.int64)
        return np.flatnonzero(np.isin(ids, wanted))

    def write(self, step: str, label: str, header: list[str], rows: list[list]) -> Path | None:
        if self.out_dir is None:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{step}.{label}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        return path


class StepContext:
    """
    What a component sees while it runs: its declared columns, the random
    streams for this step, the tracer, and ``engine``, the implementations
    chosen for each swappable piece (see ``seams.py``).
    """

    def __init__(
        self,
        component: Component,
        store: Store,
        needs: Needs,
        engine: Engine,
        tracer: Tracer,
        base_seed: int = 0,
        skims=None,
        warnings: list | None = None,
        output_dir: Path | None = None,
        history: list | None = None,
        skim_names: tuple = (),
        processes=None,
        skipped=None,
        explicit_error_terms: bool = False,
    ):
        # the processes running this step side by side (processes.py; default: this one alone)
        from .processes import ONE_PROCESS

        self.processes = processes if processes is not None else ONE_PROCESS
        # 1.x's skip_failed_choices: households whose choices fail, set aside (skipped.py); None: off
        self._skipped = skipped
        self.explicit_error_terms = explicit_error_terms  # 1.x's use_explicit_error_terms (see ``choose``)
        # where steps write their files (output steps: tables, trip matrices, ...)
        self.output_dir = Path(output_dir) if output_dir else None
        # the steps run before this one, in order (``StepRecord``s; read only)
        self.history = tuple(history or ())
        self._skim_names = tuple(skim_names)  # every skim the run has (skim usage)
        self.skims_read: set[str] = set()  # the skims looked up, as 1.x records them (see skim)
        self.component = component
        self.step = component.name
        # problems worth a look that don't stop the step (see ``warn``)
        self.warnings = warnings if warnings is not None else []
        self._store = store
        self._needs = {t: set(cols) for t, cols in needs.items()}
        self.engine = engine
        self.random = engine.random(component.name, base_seed, engine.random_positions())
        self.tracer = tracer
        self._skims = skims

    def _check(self, table: str, column: str | None = None) -> None:
        if table not in self._needs:
            raise ContractError(
                f"step '{self.step}' read table '{table}' but did not declare it in needs"
            )
        if column is not None and column not in self._needs[table]:
            raise ContractError(
                f"step '{self.step}' read '{table}.{column}' but did not declare it in needs"
            )

    def create_table(self, table) -> None:
        """
        Add a table the step makes (e.g. reading its input), so the rest of the
        step can read it. It replaces any table of that name; the step still
        returns it (whole) among its outputs.
        """
        self._store.add(table)
        self._needs[table.name] = set(table.column_names)

    @property
    def skipping_failed_choices(self) -> bool:
        """Whether a failed choice sets its household aside (1.x's skip_failed_choices) instead of stopping."""
        return self._skipped is not None and self._skipped.enabled

    @property
    def skipped_households(self) -> set:
        """The households set aside in this process so far (1.x's skipped_household_ids)."""
        return set(self._skipped.ids) if self._skipped is not None else set()

    def in_skipped_households(self, table: str, ids) -> np.ndarray:
        """Whether each row (by ID) belongs to a household set aside so far."""
        skipped = np.array(list(self.skipped_households))
        t = self._store[table]
        hh = np.asarray(ids) if t.index_name == "household_id" else np.asarray(t["household_id"])[t.positions(ids)]
        return np.isin(hh, skipped) if len(skipped) else np.zeros(len(hh), dtype=bool)

    def record_skipped(self, household_ids) -> None:
        """Households set aside elsewhere (1.x's own code, through the bridge), recorded with this step's."""
        if self._skipped is not None and len(household_ids):
            self._skipped.record(list(household_ids), self.step)

    def failed_choices(self, message: str, *, table: str | None = None, ids=None, household_ids=None) -> None:
        """
        Choices that failed (no alternative with a usable probability), as 1.x's
        ``report_bad_choices``: with skip_failed_choices (1.x's default) their households
        are recorded and the step goes on (the runner drops them from every table after
        the step, skipped.py); otherwise the step stops with ``message``. The rows are
        given by ``table`` and their ``ids`` (the household is looked up), or by
        ``household_ids``.
        """
        if not self.skipping_failed_choices:
            raise ValueError(message)
        if household_ids is None:
            t = self._store[table]
            if t.index_name == "household_id":
                household_ids = np.asarray(ids)
            elif "household_id" in t.column_names:
                household_ids = np.asarray(t["household_id"])[t.positions(ids)]
            else:
                raise ValueError(f"{message} (and table '{table}' has no household_id to skip them by)")
        n = self._skipped.record(household_ids, self.step)
        self.warn(f"{message}: their households are skipped (1.x's skip_failed_choices; {n} so far)")

    def choose(self, utils: np.ndarray, channel: str, ids, *, shift: bool = False, alternatives=None, nests=None,
               logsums: bool = False, numbered: Numbered | None = None, draw: bool = True, drawn=None) -> Choice:
        """
        An alternative (a column of ``utils``) for each chooser, by its
        ``ids``' random streams in ``channel``, in the way the run's settings
        ask for: by probabilities, or with explicit error terms
        (``choices.py``). ``shift``: overflow protection for the
        probabilities; ``alternatives`` and ``nests``: a nested logit's;
        ``numbered``: for a table of each chooser's own alternatives, which
        of all of them each cell holds, so that each keeps its error term;
        ``draw`` False: the logsums only, without a choice or random numbers;
        ``drawn``: an earlier choice's random numbers (``Choice.drawn``), to
        choose again with, among fewer alternatives, instead of new ones.
        Choosers with nothing to choose from are ``bad`` and get column 0:
        report them (``failed_choices``) unless the step allows it.
        """
        if self.explicit_error_terms:
            return with_error_terms(self.engine, self.random, utils, channel, ids, alternatives, nests, logsums,
                                    numbered, draw, drawn)
        return by_probabilities(self.engine, self.random, utils, channel, ids, shift, alternatives, nests, logsums,
                                draw, drawn)

    def warn(self, message: str) -> None:
        """Report something worth a look that doesn't stop the step: collected in the
        run's report and its run_manifest.json, and logged."""
        self.warnings.append({"step": self.step, "message": message})
        logging.getLogger("asim_core").warning(f"{self.step}: {message}")

    def has(self, table: str) -> bool:
        """True if the step declared it reads this table."""
        return table in self._needs

    def table_frame(self, table: str, columns: Iterable[str] | None = None):
        """A declared table's declared columns (or those of them in ``columns``), in the table's
        order, as a pandas DataFrame (for 1.x code that works on whole tables, e.g. adding rows)."""
        names = self.column_names(table)
        if columns is not None:
            wanted = set(columns)
            names = [c for c in names if c in wanted]
        return self._store[table].to_pandas(names)

    def column_names(self, table: str) -> list[str]:
        """A declared table's declared columns, in the table's order."""
        self._check(table)
        return [c for c in self._store[table].column_names if c in self._needs[table]]

    def declared(self, table: str) -> list[str]:
        """The columns of a table the step declared it reads."""
        self._check(table)
        return sorted(self._needs[table])

    def ids(self, table: str) -> np.ndarray:
        """The row IDs of a table the component declared."""
        self._check(table)
        return self._store[table].index

    def output_path(self, name: str) -> Path:
        """A file in the run's output folder (the folders made if needed)."""
        if self.output_dir is None:
            raise ContractError(f"step '{self.step}' writes files, but the runner has no output folder")
        path = self.output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)  # also a subfolder (summarize/...)
        return path

    def skim_names(self) -> tuple[str, ...]:
        """Every skim in the run's skim file, read or not (skim usage reports)."""
        return self._skim_names

    def index_name(self, table: str) -> str | None:
        """The name of a declared table's row IDs (e.g. zone_id)."""
        self._check(table)
        return self._store[table].index_name

    def table_names(self) -> list[str]:
        """The tables there are now, in the order they were made (output steps write them all)."""
        return list(self._store.tables)

    def column(self, table: str, column: str):
        """A declared column, in the table's row order."""
        self._check(table, column)
        return self._store[table][column]

    def column_for(self, table: str, column: str, ids) -> object:
        """A declared column of ``table``, looked up for the given IDs (a join without a merged copy)."""
        self._check(table, column)
        t = self._store[table]
        return self.engine.lookup(t[column], t.positions(ids))

    def positions(self, table: str, ids) -> np.ndarray:
        """Row positions in a declared table for the given IDs (raises if an ID is missing)."""
        self._check(table)
        return self._store[table].positions(ids)

    def column_at(self, table: str, column: str, positions) -> object:
        """A declared column's values at the given row positions (see ``positions``)."""
        self._check(table, column)
        return self.engine.lookup(self._store[table][column], positions)

    def skim_positions(self, zone_ids) -> np.ndarray:
        """Matrix row/column positions for zone IDs (use with ``skim``)."""
        self._check(SKIMS)
        return self._skims.positions(zone_ids)

    def zone_pairs(self, orig_positions, dest_positions):
        """Origin/destination positions to look up several skims for (see ``skim``):
        what the lookups work out from them is shared (``skims.ZonePairs``)."""
        from .skims import ZonePairs

        self._check(SKIMS)
        return ZonePairs(orig_positions, dest_positions, self._skims.shape[1])

    # --- two-zone models: the TAZ skims themselves (1.x's network_los.get_skim_dict('taz')) ---------

    @property
    def two_zone(self) -> bool:
        """Whether the run's zones are MAZs on TAZ skims (network_los.yaml's zone_system: 2)."""
        return bool(getattr(self._skims, "two_zone", False))

    def taz_of(self, maz_ids) -> np.ndarray:
        """Two-zone models: each MAZ's TAZ ID."""
        self._check(SKIMS)
        return self._skims.taz_of(maz_ids)

    def taz_pairs(self, orig_taz_ids, dest_taz_ids):
        """Two-zone models: TAZ pairs (by TAZ ID) to look TAZ skims up for (``taz_skim``)."""
        from .skims import ZonePairs

        self._check(SKIMS)
        taz = self._skims.taz
        return ZonePairs(taz.positions(orig_taz_ids), taz.positions(dest_taz_ids), taz.shape[1])

    def taz_skim(self, name: str, pairs) -> np.ndarray:
        """Two-zone models: a declared skim's values between TAZs (``taz_pairs``), as 1.x's
        destination presampling reads them. Like 1.x (whose skim usage report lists the MAZ
        skims' lookups only), these lookups aren't in the skim usage record."""
        self._check(SKIMS, name)
        return self.engine.skim_lookup(self._skims.taz[name], pairs.orig, pairs.dest, pairs=pairs)

    def skim(self, name: str, orig_positions, dest_positions=None, by_period: str | None = None) -> np.ndarray:
        """Values of a declared skim for origin/destination positions, or for
        ``zone_pairs`` (then ``dest_positions`` is not given). ``by_period``:
        the skim's name without its period, when each row has its own period
        (1.x's 3-d lookup), for the skim usage record."""
        from .skims import ZonePairs

        self._check(SKIMS, name)
        # skim usage as 1.x's skim_dict records it: the name for a lookup by each row's period,
        # (name, period) for one period's skim named in full, the name for a skim without periods
        self.skims_read.add(by_period if by_period is not None else name)
        # skims that give values for zone pairs themselves: two-zone skims (by MAZ), or skim access
        # reading several skims for the same pairs at once (skim_access: flipped)
        values_at = getattr(self._skims, "values_at", None)
        if isinstance(orig_positions, ZonePairs):
            pairs = orig_positions
            if values_at is not None:
                values = values_at(name, pairs)
                if values is not None:
                    return values
            return self.engine.skim_lookup(self._skims[name], pairs.orig, pairs.dest, pairs=pairs)
        if getattr(self._skims, "two_zone", False):
            return values_at(name, ZonePairs(orig_positions, dest_positions, self._skims.shape[1]))
        values_for = getattr(self._skims, "values_for", None)  # (skim_access: packed)
        if values_for is not None:
            values = values_for(name, orig_positions, dest_positions)
            if values is not None:
                return values
        return self.engine.skim_lookup(self._skims[name], orig_positions, dest_positions)
