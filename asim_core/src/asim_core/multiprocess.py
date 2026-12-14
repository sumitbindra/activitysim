"""
Running a model in several processes, as ActivitySim 1.x does.

The plan is 1.x's own settings (``multiprocess``, ``num_processes`` and
``multiprocess_steps`` in settings.yaml), so a region's multiprocess configs
work unchanged. Each ``multiprocess_steps`` entry is a group of steps:

* a group without ``slice`` runs in the main process (1.x's
  ``mp_initialize``, ``mp_summarize``);
* a group sliced by households (1.x's ``mp_households``), or by the proto
  population (``mp_disaggregate_accessibility``: proto households, persons
  and tours), runs in ``num_processes`` worker processes. As 1.x: process k
  gets every ``num_processes``-th household starting at the k-th, in table
  order; each other table follows if its index, or one of its columns, is
  the index of a table already split (persons by ``household_id``, tours by
  ``household_id``, ...); tables that don't (land use, accessibility) go
  whole to every process. Afterwards the split tables, and the tables the
  steps made that follow them, are put back together in process order, and
  the others are taken from process 0, so the tables come out in 1.x's
  order;
* a group sliced by another table (1.x's ``mp_accessibility``, by zone) runs
  once in the main process: its values don't depend on the split. Its rows
  are then put in the order 1.x's split leaves them.

The checkpoints a run leaves (``final_checkpoints.csv``, the data dictionary)
are named as 1.x names them in multiprocess runs: the steps of a group run
in the main process by step, a group run in processes by the group's name.

Worker processes are started fresh on every system (``spawn``, the only way
Windows starts them): each rebuilds the steps from the configs
(``model.build_steps``), opens the skim file itself (memory-mapped: the
operating system keeps one copy for all processes), reads its tables from
Parquet files the main process wrote and writes its tables back the same
way. Nothing relies on memory inherited from the main process, so a run
behaves the same on Windows, Linux and macOS. A two-zone model's workers
read its MAZ lookups and MAZ-to-MAZ tables as the main process does
(``skims.open_skims``). Every process keeps the skims the whole model
declares (``whole_model_skims``), so with ``skim_access: flipped`` they all
read the flipped files a run in one process would; the main process builds
any missing before workers start (``prepare_skims``).

Every row's random numbers come from its own stream, seeded by its ID, so a
household's results don't depend on which process ran it, or with which
other households.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .component import StepRecord
from .profiler import Profiler, StepProfile
from .store import Store, Table, read_frame, release_arrow_memory, use_system_arrow_allocator, write_frame

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


@dataclass(frozen=True)
class ModelFiles:
    """Everything a worker process needs to rebuild the model: plain values, so it pickles."""

    configs: tuple[str, ...]
    data_dirs: tuple[str, ...]
    skims: str | None = None  # the skim cache folder (a two-zone model's TAZ skims)
    seams: tuple[tuple[str, str], ...] = ()
    base_seed: int = 0
    households_sample_size: int | None = None
    bridge: object = None  # a bridge.BridgeSpec: steps run with ActivitySim 1.x's own code (bridge.py)
    ext: tuple[str, ...] = ()  # the region's extensions folders: its steps written for asim_core (extension.py)
    data_model: tuple[str, ...] = ()  # 1.x's --data_model (input_checker; default: data_model next to configs)
    # 1.x's skip_failed_choices and fraction_of_failed_choices_allowed (skipped.py; 1.x's defaults)
    skip_failed_choices: bool = True
    fraction_of_failed_choices_allowed: float = 0.001


@dataclass
class Group:
    """One of 1.x's multiprocess_steps: a name, its steps, and how its tables are split (None: not split)."""

    name: str
    steps: list[str]
    slice_tables: list[str] | None = None
    exclude: list[str] | bool | None = None
    num_processes: int = 1

    @property
    def sliced(self) -> bool:
        return bool(self.slice_tables)


@dataclass
class GroupResult:
    """What a group run in processes left: per process, its step profiles and wall time."""

    group: str
    processes: int
    wall_s: float
    process_wall_s: list[float] = field(default_factory=list)
    profiles: list[list[StepProfile]] = field(default_factory=list)
    # output steps whose share every process did: step -> the processes' folders (run_partials)
    partials: dict[str, list[Path]] = field(default_factory=dict)


def plan_groups(settings: dict, models: Sequence[str]) -> list[Group]:
    """1.x's multiprocess_steps, each with its steps from the models list (a group runs until the next begins)."""
    mp_steps = settings.get("multiprocess_steps") or []
    if not mp_steps:
        raise ValueError("settings.yaml has multiprocess: True but no multiprocess_steps")
    num = int(settings.get("num_processes") or 1)
    starts = []
    for entry in mp_steps:
        begin = entry["begin"]
        if begin not in models:
            raise ValueError(f"multiprocess step {entry['name']} begins at {begin}, which is not in models")
        starts.append(models.index(begin))
    if starts != sorted(starts) or starts[0] != 0:
        raise ValueError("multiprocess_steps must start at the first model and be in the models' order")
    groups = []
    for i, entry in enumerate(mp_steps):
        end = starts[i + 1] if i + 1 < len(starts) else len(models)
        sl = entry.get("slice") or {}
        groups.append(Group(entry["name"], list(models[starts[i]:end]), sl.get("tables"),
                            sl.get("exclude", sl.get("except")), int(entry.get("num_processes") or num)))
    return groups


# --- splitting and putting tables back together, as 1.x ------------------------------


def slice_rules(store: Store, slice_tables: Sequence[str], exclude=None) -> dict[str, tuple]:
    """
    1.x's build_slice_rules: for each table (the slice tables first, then the
    store's tables in order) how it is split: ("primary",), ("index", source),
    ("column", column, source) or None (whole to every process).
    """
    exclude = exclude or []
    order = list(slice_tables) + [t for t in store.tables if t not in slice_tables]
    if exclude is True or exclude == "*":
        exclude = [t for t in order if t not in slice_tables]
    primary = slice_tables[0]
    ref_cols: dict[str, str] = {}  # split table -> its index name
    rules: dict[str, tuple | None] = {}
    for name in order:
        if name not in store:
            continue
        t = store[name]
        rule = None
        if name == primary:
            rule = ("primary",)
        elif name not in exclude:
            for source, index_name in ref_cols.items():  # as 1.x: the last source decides
                if t.index_name == index_name:
                    rule = ("index", source)
                else:
                    hit = next(((s, c) for s, c in ref_cols.items() if c in t.column_names), None)
                    rule = ("column", hit[1], hit[0]) if hit else None
        if rule:
            ref_cols[name] = t.index_name
        rules[name] = rule
    return rules


def split_store(store: Store, rules: dict[str, tuple | None], n: int) -> list[dict[str, np.ndarray | None]]:
    """For each process, the rows (positions) of each split table it gets; None for a table it gets whole."""
    parts: list[dict[str, np.ndarray | None]] = [{} for _ in range(n)]
    for name, rule in rules.items():
        t = store[name]
        for k in range(n):
            if rule is None:
                parts[k][name] = None
            elif rule[0] == "primary":
                if n > len(t):
                    raise ValueError(f"{name} has fewer rows ({len(t)}) than processes ({n})")
                parts[k][name] = np.arange(k, len(t), n)
            elif rule[0] == "index":
                source = store[rule[1]]
                parts[k][name] = t.positions(source.index[parts[k][rule[1]]])
            else:
                _, column, source_name = rule
                source = store[source_name]
                keep = source.index[parts[k][source_name]]
                parts[k][name] = np.flatnonzero(np.isin(np.asarray(t[column]), keep))
    return parts


def take_rows(table: Table, rows: np.ndarray | None) -> Table:
    if rows is None:
        return table
    cols = {}
    for c in table.column_names:
        v = table[c]
        cols[c] = v.take(rows) if isinstance(v, pd.Categorical) else np.asarray(v)[rows]
    return Table(table.name, table.index[rows], table.index_name, cols)


def write_tables(store: Store, folder: Path) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    for name, t in store.tables.items():
        write_frame(t.to_pandas(copy=False), folder, name)
    release_arrow_memory()  # what writing the files took
    return list(store.tables)


def read_tables(folder: Path, names: Sequence[str]) -> Store:
    store = Store()
    for name in names:
        store.add(Table.from_pandas(name, read_frame(folder, name)))
    release_arrow_memory()  # on Windows, SANDAG full scale: 0.2 GB less per households worker
    return store


def coalesce(parts: list[Store], rules_after: dict[str, tuple | None], before: Sequence[str] = ()) -> Store:
    """
    1.x's coalesce_pipelines: split tables concatenated in process order, the others taken from process 0.
    The tables' order is 1.x's: 1.x reopens the pipeline and adds the tables to it, so those there before
    the group (``before``, in their order) keep their places, and the group's new tables follow, those
    taken whole first, then the split ones (each in process 0's order). Later steps list tables in this
    order (write_data_dictionary).
    """
    out = Store()
    first = parts[0]
    mirrored = [t for t, r in rules_after.items() if r is None]
    omnibus = [t for t, r in rules_after.items() if r is not None]
    tables: dict[str, Table] = {}
    for name in mirrored:
        tables[name] = first[name]
    for name in omnibus:
        frames = [p[name].to_pandas() for p in parts]
        tables[name] = Table.from_pandas(name, pd.concat(frames, sort=False))
    order = [t for t in before if t in tables]
    order += [t for t in first.tables if t in mirrored and t not in order]
    order += [t for t in first.tables if t in omnibus and t not in order]
    order += [t for t in tables if t not in order]
    for name in order:
        out.add(tables[name])
    return out


# --- the worker ------------------------------------------------------------------------


_BARRIER = None  # the group's barrier, given to each worker process as it starts (it can't be a task argument)
_QUEUE = None  # where a worker process says it finished a step, for the main process's log (1.x's queue)


def _set_barrier(barrier, queue=None) -> None:
    global _BARRIER, _QUEUE
    _BARRIER = barrier
    _QUEUE = queue


def _step_done(process: str):
    """What a worker process does as it finishes a step: tell the main process (for 1.x's line in its log)."""
    if _QUEUE is None:
        return None

    def done(step: str, seconds: float) -> None:
        _QUEUE.put((process, step, seconds, time.time()))

    return done


def _relay(queue) -> None:
    """In the main process: 1.x's line in the log as each worker process finishes a step, until None comes."""
    from . import log

    while True:
        item = queue.get()
        if item is None:
            return
        log.mp_step_done(*item)


def _worker(k: int, model: ModelFiles, steps: list[str], in_dir: str, out_dir: str, names: list[str],
            declared: frozenset[str] | None = None, count: int = 1, sync_dir: str | None = None,
            output_dir: str | None = None, name: str | None = None, after: tuple[str, ...] = (),
            slicing: tuple = ()):
    """One process: rebuild the steps, read its tables, run the steps, write its tables. ``declared``: the
    skims the whole model declares (so the flipped files are the main process's). ``count``, ``sync_dir``:
    the group's processes and where they add up values (processes.py); ``output_dir``: the run's (the
    first process writes there what 1.x's first process writes for the run); ``name``: the process's, in
    the log (1.x's, e.g. mp_households_3). ``after``: the output steps the main process runs once the group is
    done, whose share of the work this process does first (``run_partials``); ``slicing``: the group's slice
    tables and exclusions (which tell the tables the steps leave split between the processes)."""
    t0 = time.perf_counter()
    from . import log

    logger = log.setup(process=name or f"process_{k}")
    log_file = log.file_settings(model.configs, sub_task=True) if output_dir and name else None
    if log_file:  # as 1.x's: each process's own log, e.g. log/mp_households_3-activitysim.log
        log.open_file(log.log_file_path(output_dir, f"{name}-{log_file['name']}"), log_file)
    try:
        return _work(k, model, steps, in_dir, out_dir, names, declared, count, sync_dir, output_dir, name, t0, logger,
                     after, slicing)
    finally:
        log.close_file()


def _work(k, model, steps, in_dir, out_dir, names, declared, count, sync_dir, output_dir, name, t0, logger,
          after=(), slicing=()):
    from . import log
    from .model import build_steps
    from .processes import ProcessGroup
    from .runner import Runner
    from .seams import Engine
    from .skims import open_skims

    components = {c.name: c for c in build_steps(model.configs, model.data_dirs, model.households_sample_size,
                                                 only=set(steps) | set(after), bridge=model.bridge, ext=model.ext,
                                                 data_model_dirs=model.data_model)}
    missing = [s for s in steps if s not in components]
    if missing:
        raise ValueError(f"process {k}: steps asim_core can't run for these configs: {missing}")
    skims = open_skims(model.skims, model.configs, model.data_dirs) if model.skims else None  # as the main's
    store = read_tables(Path(in_dir), names)
    logger.info("process %d of %d: %s", k + 1, count, log.tables_rows(store, names, most=2) or "no tables")
    profiler = Profiler(split_memory=True)
    group = ProcessGroup(k, count, _BARRIER, sync_dir) if count > 1 and _BARRIER is not None else None
    runner = Runner([components[s] for s in steps], Path(out_dir) / "run", base_seed=model.base_seed,
                    skims=skims, engine=Engine(dict(model.seams)), save_outputs=False, declared_skims=declared,
                    output_dir=output_dir, processes=group, skip_failed_choices=model.skip_failed_choices,
                    fraction_of_failed_choices_allowed=model.fraction_of_failed_choices_allowed,
                    on_step_done=_step_done(name or f"process_{k}"))
    try:
        runner.run(steps, store, profiler, start_note=f"process {k}")
    except BaseException:
        if _BARRIER is not None:
            _BARRIER.abort()  # the others stop instead of waiting for this one
        raise
    written = write_tables(store, Path(out_dir) / "tables")  # (before the shares: they may change the tables)
    partials: dict[str, bool] = {}
    if after:  # the output steps' share of the work, over this process's rows
        part_profiler = Profiler(split_memory=True)
        done = _step_done(name or f"process_{k}")
        rules_after = slice_rules(store, *slicing)  # as the main process will put the tables together
        split = {t for t, r in rules_after.items() if r is not None}
        partials = run_partials(after, components, store, Path(out_dir) / "outputs", split, part_profiler,
                                dict(base_seed=model.base_seed, skims=skims, engine=Engine(dict(model.seams)),
                                     save_outputs=False, declared_skims=declared, processes=group,
                                     on_step_done=(lambda step, secs: done(f"{step} (share)", secs)) if done else None))
        for r in part_profiler.records:  # (named apart from the main process's own run of the step)
            r.step = f"{r.step} (share)"
        profiler.records.extend(part_profiler.records)
    return {"tables": written, "history": runner.history, "profile": profiler.records,
            "wall_s": time.perf_counter() - t0, "partials": partials}


# --- outputs in workers ----------------------------------------------------------------

# OUTPUTS_VARIABLE=0: the output steps run in the main process alone, as before
OUTPUTS_VARIABLE = "ASIM_CORE_OUTPUTS_IN_WORKERS"
# output steps that only read the tables: a later step's share can still be worked out before them
READ_ONLY_STEPS = {"write_data_dictionary", "track_skim_usage"}
DONE = "done"


def outputs_in_workers() -> bool:
    return os.environ.get(OUTPUTS_VARIABLE, "1") != "0"


class _Declined(Exception):
    """A share that changes the tables wasn't done: the shares after it can't be worked out."""


def run_partials(after, components: dict, store: Store, folder: Path, split: set[str], profiler: Profiler,
                 runner_kw: dict) -> dict[str, bool]:
    """
    In a worker process, once its group's steps are done (and its tables saved for the main process): the
    share of the work of the output steps the main process runs next (``after``) that this process can do
    over its own rows (``Component.partial``), each step's results in ``folder/<step>``. First every table
    split between the processes gets each column of the type the whole table's gets
    (``_typed_as_whole``). A step that changes the tables (adds columns) and has a share changes this
    process's tables as it does the main process's (its share returns its outputs; the main process's
    ``combine`` returns the same for the whole table); without a share, or if its share isn't done, no
    later step's share is worked out. Returns, by step, whether this process did its share.
    """
    import dataclasses

    from .runner import Runner

    results: dict[str, bool] = {}
    typed = False
    for step in after:
        comp = components.get(step)
        if comp is None:
            break
        if comp.partial is None and step in READ_ONLY_STEPS:
            continue
        available = {t: set(store[t].column_names) for t in store.tables}
        try:
            comp.needs_given(available)
            provides = comp.provides_given(available)
        except Exception:  # noqa: BLE001 - the main process runs it as usual (and reports it)
            break
        changes = bool(comp.dynamic or comp.replaces or any(v is None or len(v) for v in provides.values()))
        if comp.partial is None or (changes and comp.combine is None):
            if changes:
                break  # it changes the tables: a later step's share worked out now could be out of date
            continue
        if not typed:
            _typed_as_whole(store, split, runner_kw.get("processes"))
            typed = True
        target = folder / step

        def run(ctx, comp=comp, target=target, changes=changes):
            target.mkdir(parents=True, exist_ok=True)
            got = comp.partial(ctx, target, split)
            results[comp.name] = bool(got)
            if got:
                (target / DONE).write_text("done")
                return got if isinstance(got, dict) else {}
            if changes:
                raise _Declined(comp.name)
            return {}

        kept = {} if changes else {"provides": {}, "resolve_provides": None, "optional": {}}
        runner = Runner([dataclasses.replace(comp, run=run, **kept)], folder / "run", output_dir=folder,
                        **runner_kw)
        try:
            runner.run([step], store, profiler, start_note="output step's share")
        except _Declined:
            break
    return results


def _sample(table: Table) -> pd.DataFrame:
    """A row of each of the table's columns (its first value that isn't missing, else its first; none if the
    table has no rows), as pandas has them: what pandas needs to give the types the processes' tables get
    when put together (``coalesce``), which depend on the columns' types and on which are empty or all
    missing."""
    n = len(table)
    cols = {}
    for c in table.column_names:
        s = pd.Series(table[c], copy=False)
        if n:
            valid = s.notna().to_numpy()
            s = s.iloc[[int(np.argmax(valid)) if valid.any() else 0]]
        cols[c] = s.array
    return pd.DataFrame(cols, index=pd.Index(table.index[:1], name=table.index_name))


def _typed_as_whole(store: Store, split: set[str], processes) -> None:
    """Each table split between the processes with each column (and its row IDs) of the type the whole table's
    gets when the main process puts the processes' tables together (``coalesce``), worked out from a row of
    every process's (``_sample``), so a share works on what the main process would have."""
    names = sorted(t for t in split if t in store)
    mine = {t: _sample(store[t]) for t in names}
    everyone = processes.share("tables.samples", mine) if processes is not None else [mine]
    for t in names:
        if any(list(e[t].columns) != list(mine[t].columns) for e in everyone):
            continue
        like = pd.concat([e[t] for e in everyone], sort=False)
        table = store[t]
        for c in table.column_names:
            v = pd.Series(table[c], copy=False)
            if v.dtype != like[c].dtype:
                v = v.astype(like[c].dtype)
                table.set_column(c, v.array if isinstance(v.dtype, pd.CategoricalDtype) else v.to_numpy())
        if table.index.dtype != like.index.dtype:
            table.index = pd.Index(table.index).astype(like.index.dtype).to_numpy()


def _combined(comp, folders: list[Path]):
    """The step run in the main process from the workers' shares (``Component.combine``), or as usual."""
    import dataclasses

    def run(ctx):
        out = comp.combine(ctx, folders)
        return comp.run(ctx) if out is None else out

    return dataclasses.replace(comp, run=run)


def run_group_in_processes(group: Group, model: ModelFiles, store: Store, work_dir: Path,
                           threads_per_process: int | None = None,
                           declared: frozenset[str] | None = None,
                           output_dir: Path | None = None, after: Sequence[str] = ()) -> tuple[Store, GroupResult]:
    """
    Split the store by 1.x's rules, run the group's steps in worker processes,
    and put the tables back together. Workers keep the main process's thread
    settings for the numeric libraries, as 1.x's do (the BLAS library's last
    digits depend on its thread count, so this keeps results 1.x's);
    ``threads_per_process`` sets them instead (e.g. CPUs / processes, to
    share the CPUs), which can change the last digits of some results.
    The processes can add up values across the group (``processes.py``);
    ``output_dir``: the run's, where the first process writes what 1.x's
    first process writes for the whole run (shadow pricing's trace files).
    """
    from . import log

    n = group.num_processes
    t0 = time.perf_counter()
    rules = slice_rules(store, group.slice_tables, group.exclude)
    parts = split_store(store, rules, n)
    in_dirs = []
    for k in range(n):
        folder = work_dir / group.name / f"process_{k}" / "in"
        write_tables(Store([take_rows(store[t], parts[k][t]) for t in rules]), folder)
        in_dirs.append(folder)
    names = list(rules)
    ctx = multiprocessing.get_context("spawn")  # as Windows must; the same everywhere
    saved = {v: os.environ.get(v) for v in THREAD_VARIABLES}
    if threads_per_process:
        for v in THREAD_VARIABLES:
            os.environ[v] = str(threads_per_process)
    barrier = ctx.Barrier(n)  # one task per process: each waits there for the others
    queue = ctx.Queue()  # the processes' finished steps, for the log (1.x's lines)
    relay = threading.Thread(target=_relay, args=(queue,), name=f"{group.name}_log", daemon=True)
    relay.start()
    sync_dir = work_dir / group.name / "totals"
    try:
        with ProcessPoolExecutor(max_workers=n, mp_context=ctx, initializer=_set_barrier,
                                 initargs=(barrier, queue)) as pool:
            for k in range(n):
                log.mp_task(f"start process {group.name}_{k}")
            futures = [pool.submit(_worker, k, model, group.steps, str(in_dirs[k]),
                                   str(work_dir / group.name / f"process_{k}"), names, declared, n, str(sync_dir),
                                   str(output_dir) if output_dir else None, f"{group.name}_{k}", tuple(after),
                                   (group.slice_tables, group.exclude)) for k in range(n)]
            done, _ = wait(futures, return_when=FIRST_EXCEPTION)
            if any(f.exception() is not None for f in done):
                barrier.abort()  # a process failed (or died): the others stop waiting for it
            results = [f.result() for f in futures]
        for k in range(n):
            log.mp_task(f"process {group.name}_{k} completed")
    finally:
        queue.put(None)  # after every process's lines (the processes have ended)
        relay.join()
        for v, old in saved.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old
    stores = [read_tables(work_dir / group.name / f"process_{k}" / "tables", r["tables"]) for k, r in enumerate(results)]
    # 1.x decides how to put the tables together from process 0's tables, with the group's slice rules
    rules_after = slice_rules(stores[0], group.slice_tables, group.exclude)
    merged = coalesce(stores, rules_after, before=list(store.tables))
    del stores
    release_arrow_memory()  # the workers' tables, read and now merged
    result = GroupResult(group.name, n, time.perf_counter() - t0, [r["wall_s"] for r in results],
                         [r["profile"] for r in results])
    for step in after:  # the shares every process did (the main process combines them)
        folders = [work_dir / group.name / f"process_{k}" / "outputs" / step for k in range(n)]
        if all(r.get("partials", {}).get(step) for r in results) and all((f / DONE).exists() for f in folders):
            result.partials[step] = folders
    return merged, result


def reorder_as_split(store: Store, group: Group) -> Store:
    """
    A group run once in the main process (its values don't depend on the
    split), its split tables put in the order 1.x's split and coalescing
    leave them: process 0's rows, then process 1's, ...
    """
    n = group.num_processes
    rules = slice_rules(store, group.slice_tables, group.exclude)
    parts = split_store(store, rules, n)
    out = Store()
    for name, t in store.tables.items():
        rule = rules.get(name)
        if rule is None:
            out.add(t)
        else:
            out.add(take_rows(t, np.concatenate([parts[k][name] for k in range(n)])))
    return out


# groups sliced by these tables run in worker processes (1.x's mp_households, mp_disaggregate_accessibility);
# groups sliced by others (1.x's mp_accessibility, by zone) run once in the main process
IN_PROCESSES = ("households", "proto_households")


def whole_model_skims(groups: Sequence[Group], components: dict, store: Store, skims, out_dir: Path):
    """The skims the whole model's steps declare, as a run in one process works them out (None without
    skims): every group, and every worker process, keeps the same ones, so the files a skim access
    alternative builds from them (flipped files) are the same as in one process."""
    from .runner import Runner, declared_skims

    if skims is None:
        return None
    steps = [s for g in groups for s in g.steps]
    runner = Runner([components[s] for s in steps], out_dir / "run", skims=skims)
    return declared_skims(runner.check(runner.plan(steps), store))


def prepare_skims(skims, engine, declared) -> None:
    """What the skim access alternative builds when first needed (flipped files), built here, once,
    before worker processes start: so they don't each build the same files at the same time."""
    if skims is None or engine is None:
        return
    skims.declared = declared
    access = engine.skim_access(skims, declared or ())
    prepare = getattr(access, "prepare", None)
    if prepare is not None:
        prepare()


def group_record(name: str, store: Store) -> StepRecord:
    """The checkpoint 1.x adds after putting a group's tables back together: every table, re-saved."""
    return StepRecord(name, datetime.now(), {t: list(store[t].column_names) for t in store.tables}, group_end=True)


def run_in_groups(groups: Sequence[Group], components: dict, model: ModelFiles, store: Store, out_dir: Path,
                  skims=None, engine=None, profiler: Profiler | None = None,
                  threads_per_process: int | None = None, save_outputs: bool = True,
                  on_group=None, output_dir: Path | None = None) -> tuple[Store, list[StepRecord], list[dict]]:
    """
    Run a model's groups in order, as 1.x's multiprocess run does; returns
    the final store, the checkpoints (as 1.x names them in multiprocess runs:
    ``init`` first, the steps of a group run in the main process by step, a
    group run in processes, or split by zones, by its name) and, per group,
    where it ran, how long it took and, in processes, each process's steps.
    ``save_outputs``: the main process's steps save the columns they write
    (``Runner``); ``on_group(group, timing)``: called as each group starts
    (timing None) and ends. ``output_dir``: where the steps write their files
    (default: ``<out_dir>/run/output``).
    """
    from .runner import Runner

    from . import log

    logger = log.setup()
    profiler = profiler or Profiler(split_memory=True)
    use_system_arrow_allocator()  # this process merges the workers' tables (see the function)
    # 1.x's first multiprocess checkpoint; the first group runs in a new process
    history: list[StepRecord] = [StepRecord("init", datetime.now(), {}, group_end=True)]
    timings = []
    declared = whole_model_skims(groups, components, store, skims, out_dir)
    prepared = False
    partials: dict[str, list[Path]] = {}  # output steps the workers did their share of: their folders
    for gi, g in enumerate(groups):
        if on_group is not None:
            on_group(g, None)
        in_processes = g.sliced and g.slice_tables[0] in IN_PROCESSES and g.num_processes > 1
        logger.info("group %s: %s (%d step%s) %s", g.name,
                    g.steps[0] if len(g.steps) == 1 else f"{g.steps[0]} .. {g.steps[-1]}", len(g.steps),
                    "" if len(g.steps) == 1 else "s",
                    f"in {g.num_processes} processes" if in_processes else "in the main process")
        log.mp_task(f"run_sub_simulations step {g.name} models resume_after None")  # 1.x's line
        t0 = time.perf_counter()
        own_peaks: list = []
        # a new runner, so the households skipped start again with none, as in 1.x's new process per group
        group_components = [_combined(components[s], partials[s]) if s in partials and components[s].combine
                            else components[s] for s in g.steps]
        runner = Runner(group_components, out_dir / "run", base_seed=model.base_seed,
                        skims=skims, engine=engine, declared_skims=declared, save_outputs=save_outputs,
                        output_dir=output_dir, skip_failed_choices=model.skip_failed_choices,
                        fraction_of_failed_choices_allowed=model.fraction_of_failed_choices_allowed,
                        # 1.x runs it in a process named for the group: its line as each step finishes
                        on_step_done=lambda step, secs, name=g.name: log.mp_step_done(name, step, secs))
        process_steps: list = []
        if not g.sliced:  # in the main process, step by step
            # 1.x runs each group in a fresh process that reloads every table: the first checkpoint of
            # any group but the first saves them all again
            runner.run(g.steps, store, profiler, start_note=g.name, history=history, reloaded=bool(store.tables))
            history = runner.history + [StepRecord(g.name, datetime.now(), {}, group_end=True)]
            where, per_process = "main process", []
        elif g.slice_tables[0] in IN_PROCESSES and g.num_processes > 1:  # in worker processes
            if not prepared:
                prepare_skims(skims, engine, declared)
                prepared = True
            # the last group, run here, if its output steps' share can be worked out in the processes first
            nxt = groups[gi + 1] if gi + 1 == len(groups) - 1 else None
            after = list(nxt.steps) if nxt is not None and not nxt.sliced and outputs_in_workers() else []
            store, res = run_group_in_processes(g, model, store, out_dir / "processes", threads_per_process,
                                                declared, output_dir=runner.output_dir, after=after)
            partials = dict(res.partials)
            if after:
                logger.info("group %s: output steps' share done in the processes: %s", g.name,
                            ", ".join(res.partials) or "none")
            history = history + [group_record(g.name, store)]
            where, per_process = f"{g.num_processes} processes", res.process_wall_s
            own_peaks = [max((r.anon_peak_mb or 0.0) for r in prof) if prof else None for prof in res.profiles]
            process_steps = [[{"step": r.step, "wall_s": r.wall_s, "cpu_s": r.cpu_s, "own_peak_mb": r.anon_peak_mb,
                               "peak_mb": r.peak_mb} for r in prof] for prof in res.profiles]
        else:  # split by zones, or one process: once here, the rows put in the split's order (none for one)
            runner.run(g.steps, store, profiler, start_note=g.name, history=history)
            store = reorder_as_split(store, g)
            history = history + [group_record(g.name, store)]
            where, per_process = "main process (rows in the split's order)", []
        timings.append({"group": g.name, "steps": list(g.steps), "first_step": g.steps[0], "last_step": g.steps[-1],
                        "where": where,
                        "wall_s": time.perf_counter() - t0, "process_wall_s": per_process,
                        "process_own_peak_mb": own_peaks, "process_steps": process_steps})
        spread = (f"; processes {min(per_process):,.1f} to {max(per_process):,.1f} s" if per_process else "")
        own = [m for m in own_peaks if m]
        logger.info("group %s: done in %s s%s%s", g.name, f"{timings[-1]['wall_s']:,.1f}", spread,
                    f", own memory {sum(own):,.0f} MB together" if own else "")
        if on_group is not None:
            on_group(g, timings[-1])
    return store, history, timings
