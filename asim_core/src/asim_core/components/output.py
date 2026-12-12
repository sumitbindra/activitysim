"""
The output steps of 1.x's ``core/steps/output.py``: ``write_tables``,
``write_data_dictionary`` and ``track_skim_usage``.

Writing the tables (``write_tables``), as
settings.yaml's ``output_tables`` says: which tables (``action`` include
or skip, ``tables``), the file names' ``prefix``, CSV or Parquet
(``file_type``). Each table goes through PyArrow as 1.x writes it: its
columns in order, then its row IDs as the last column. With
``recode_pipeline_columns``, ``decode_columns`` turn zone positions back
into the input's zone IDs (``land_use.zone_id``; ``nonnegative |`` keeps
-1), or period positions into labels (``time_period``); the decoded column
moves to the end, as in 1.x.

``checkpoints`` is the run's step list as 1.x's checkpoint table: per step,
when it finished, and for every table the last step that wrote it. Its
times are this run's, so they never match another run's.

With ``sort``, each table's rows are sorted as 1.x sorts them (PyArrow's
sort, stable): by its row IDs if they are a traceable table's (households,
persons, tours, joint tour participants, trips, vehicles); otherwise by the
traceable tables' ID columns it has, in the order the run first made those
tables; otherwise by its own row IDs. ``checkpoints`` isn't sorted.

Not supported yet (reported before the run): HDF5 output (``h5_store``,
``file_type: h5``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, StepContext
from ..skims import time_periods_from_settings
from ..spec.legacy import load_top_settings, read_settings

STEP = "write_tables"
CHECKPOINTS = "checkpoints"


def write_tables(configs_dirs: Sequence[str | Path]) -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    top = load_top_settings(configs_dirs)
    from ..cpus import run_processes

    processes = run_processes(top)  # the most threads a table's CSV pieces may be made by
    out = top.get("output_tables")
    if out is None:  # 1.x writes nothing
        return Component(STEP, lambda ctx: {}, provides={}, description="no output_tables: nothing written")
    action = out.get("action")
    if action not in ("include", "skip"):
        raise ValueError(f"settings.yaml: output_tables action '{action}' must be include or skip")
    file_type = out.get("file_type", "csv")
    unsupported = []
    if out.get("h5_store") or file_type == "h5":
        unsupported.append("HDF5 output (h5_store, file_type: h5)")
    elif file_type not in ("csv", "parquet"):
        raise ValueError(f"settings.yaml: output_tables file_type '{file_type}' must be csv, parquet or h5")
    sort = bool(out.get("sort"))
    if unsupported:
        raise NotImplementedError(f"settings.yaml: not supported yet: {', '.join(unsupported)}")
    prefix = out.get("prefix", "final_")
    listed = []  # (table, {column: decode instruction})
    for t in out.get("tables") or []:
        if isinstance(t, str):
            listed.append((t, {}))
        else:
            listed.append((t["tablename"], dict(t.get("decode_columns") or {})))
    recode = bool(top.get("recode_pipeline_columns", False))
    period_labels = None
    if recode and any(v.split("|")[-1].strip() == "time_period" for _, d in listed for v in d.values()):
        period_labels = list(time_periods_from_settings(configs_dirs).unique_labels)
    resolved: dict = {}

    def resolve_needs(available: Mapping[str, set[str]]):
        names = [t for t in available if t != SKIMS]
        if action == "include":
            chosen = listed if out.get("tables") is not None else [(t, {}) for t in names]
        else:
            skip = {t for t, _ in listed}
            chosen = [(t, {}) for t in names if t not in skip]
        resolved["chosen"] = chosen
        needs = {}
        for table, decode in chosen:
            if table == CHECKPOINTS or table not in available:
                continue  # 1.x: skipped with a warning if not there
            needs[table] = set(available[table])
            if recode:
                for instruction in decode.values():
                    source = instruction.split("|")[-1].strip()
                    if "." in source:
                        src_table, col = source.split(".")
                        if src_table not in available:
                            raise ValueError(f"decode_columns: no table '{src_table}' ({instruction})")
                        needs.setdefault(src_table, set()).update(
                            c for c in (col, f"_original_{col}") if c in available[src_table])
        return {t: sorted(c) for t, c in needs.items()}

    def run(ctx: StepContext):
        traceable = traceable_indexes(ctx) if sort else None
        for table, decode in resolved["chosen"]:
            if table == CHECKPOINTS:
                frame = checkpoint_table(ctx.history)
            elif table not in ctx.table_names():
                ctx.warn(f"skipping '{table}': table not found")
                continue
            else:
                frame = None
            write_table(ctx, table, frame, decode if recode else {}, prefix, file_type, period_labels,
                        sort_by=traceable if table != CHECKPOINTS else None, processes=processes)
        return {}

    return Component(STEP, run, provides={}, resolve_needs=resolve_needs,
                     description=f"output tables as {file_type}, prefix '{prefix}'")


# 1.x's traceable tables (DEFAULT_TRACEABLE_TABLES) and their row IDs
TRACEABLE = {"households": "household_id", "persons": "person_id", "tours": "tour_id",
             "joint_tour_participants": "participant_id", "trips": "trip_id", "vehicles": "vehicle_id"}


def traceable_indexes(ctx: StepContext) -> list[str]:
    """The traceable tables' row ID names, in the order the run first made the tables (1.x's
    tracing.traceable_table_indexes when it writes the tables: compute_disaggregate_accessibility
    lets go of its own on finishing)."""
    first: dict[str, int] = {}
    for i, record in enumerate(ctx.history):
        for t in record.tables:
            first.setdefault(t, i)
    present = [t for t in TRACEABLE if t in ctx.table_names()]
    order = sorted(present, key=lambda t: (first.get(t, -1), list(TRACEABLE).index(t)))
    return [TRACEABLE[t] for t in order]


def _sorted(dt, index_name, traceable):
    """1.x's write_tables sort of one table (a PyArrow table with its row IDs as a column)."""
    if index_name in traceable:
        return dt.sort_by(index_name)
    columns = [(c, "ascending") for c in traceable if c in dt.column_names]
    if columns:
        return dt.sort_by(columns)
    return dt.sort_by(index_name)


def checkpoint_table(history) -> pd.DataFrame:
    """1.x's checkpoint inventory: per step, its time and each table's last writer ("" before it exists)."""
    tables: list[str] = []
    rows = []
    last: dict[str, str] = {}
    for record in history:
        for t in record.tables:
            if t not in tables:
                tables.append(t)
            last[t] = record.step
        rows.append({"checkpoint_name": record.step, "timestamp": record.finished,
                     **{t: last.get(t, "") for t in tables}})
    frame = pd.DataFrame(rows, columns=["checkpoint_name", "timestamp", *tables])
    frame[tables] = frame[tables].fillna("")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"]).astype("datetime64[ns]")
    frame.index = pd.Index(np.arange(len(frame), dtype=np.int64))  # 1.x's index is written as a column
    return frame


# rows of a CSV written at a time: about this many bytes of values (8 per value)
PIECE_BYTES = 64 << 20
# threads that make a CSV's pieces (csv_threads: by default as many as the run's processes, at most 8; none
# in a one-process run)
THREADS_VARIABLE = "ASIM_CORE_CSV_THREADS"


def csv_threads(pieces: int, processes: int = 1) -> int:
    """Threads making a table's CSV pieces at once (``cpus.helpers``): as many as the run's ``processes``, at
    most 8 and at most one a piece; none in a one-process run; ``THREADS_VARIABLE`` decides instead when set."""
    from ..cpus import helpers

    return helpers(THREADS_VARIABLE, pieces, processes)


def write_table(ctx: StepContext, table: str, frame: pd.DataFrame | None, decode: Mapping[str, str], prefix: str,
                file_type: str, period_labels, sort_by: list[str] | None = None, processes: int = 1) -> None:
    """``sort_by``: the traceable tables' row ID names (``traceable_indexes``), to sort as 1.x. A model
    table written as CSV goes in pieces (``_write_csv_in_pieces``), never whole; Parquet files and
    ``checkpoints`` are made whole."""
    if frame is None and file_type == "csv":
        _write_csv_in_pieces(ctx, table, decode, prefix, period_labels, sort_by, processes)
        return
    _write_whole(ctx, table, frame, decode, prefix, file_type, period_labels, sort_by)


def _write_csv_in_pieces(ctx: StepContext, table: str, decode: Mapping[str, str], prefix: str, period_labels,
                         sort_by: list[str] | None, processes: int = 1) -> None:
    """
    ``_write_whole``'s CSV, the same bytes, without the table whole in memory (not in pandas, not in
    PyArrow, not sorted): each column's PyArrow type as pa.Table.from_pandas gives it (worked out a
    column at a time), the sort order from the ID columns alone, each decoded column made whole on its
    own (as ``_decoded`` needs), then the rows written a piece at a time (``PIECE_BYTES``).
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyarrow import csv

    ids = np.asarray(ctx.ids(table))
    index_name = ctx.index_name(table)
    n = len(ids)

    def values(c):  # a column of the table as it was (the row IDs are its last column)
        return ids if c == index_name else ctx.column(table, c)

    pool = pa.system_memory_pool()  # given back when freed (Arrow's default pool keeps it)

    def arrow(c, rows=None, type_=None):  # as pa.Table.from_pandas converts the column
        v = values(c)
        return pa.array(pd.Series(v if rows is None else v[rows], copy=False), type=type_, from_pandas=True,
                        memory_pool=pool)

    names = ctx.column_names(table) + [index_name]
    types = {}
    for c in names:
        v = values(c)
        if isinstance(v, np.ndarray) and v.dtype != object:
            types[c] = arrow(c, slice(0, 0)).type  # fixed by the dtype
        else:
            types[c] = arrow(c).type  # inferred from the values (text, categories)

    order = None
    if sort_by is not None:  # _sorted's order, from the key columns only
        keys = [index_name] if index_name in sort_by else [c for c in sort_by if c in names] or [index_name]
        key_table = pa.table({c: arrow(c, type_=types[c]) for c in keys})
        order = pc.sort_indices(key_table, sort_keys=[(c, "ascending") for c in keys]).to_numpy()

    # the output's columns: ("table", name) as stored, or ("made", name, array) for a decoded one (moved to the end)
    out: list[tuple] = [("table", c) for c in names]

    def current(c):  # a column of the output now, whole, in written (sorted) order
        for entry in out:
            if entry[1] == c:
                if entry[0] == "made":
                    return entry[2]
                return arrow(c, order, types[c]) if order is not None else arrow(c, type_=types[c])
        raise KeyError(c)

    for colname, instruction in decode.items():
        decode_filter, source = (s.strip() for s in instruction.split("|")) if "|" in instruction \
            else (None, instruction.strip())
        present = any(e[1] == colname for e in out)
        if source == "time_period":
            if present:
                made = pa.array(_decoded(current(colname), period_labels, decode_filter))
                out = [e for e in out if e[1] != colname] + [("made", colname, made)]
            continue
        if "." in source:
            src_table, lookup_col = source.split(".")
            name = f"_original_{lookup_col}" if f"_original_{lookup_col}" in ctx.column_names(src_table) \
                else lookup_col
            map_col = np.asarray(ctx.ids(src_table) if name == ctx.index_name(src_table)
                                 else ctx.column(src_table, name))
        else:
            src_table, lookup_col = table, source
            name = f"_original_{lookup_col}" if any(e[1] == f"_original_{lookup_col}" for e in out) else lookup_col
            map_col = np.asarray(current(name))
        if present:
            made = pa.array(_decoded(current(colname), map_col, decode_filter))
            out = [e for e in out if e[1] != colname] + [("made", colname, made)]
        if src_table == table and any(e[1] == f"_original_{lookup_col}" for e in out):
            out = [e for e in out if e[1] != f"_original_{lookup_col}"]  # 1.x: duplicates the decoded column

    schema = pa.schema([pa.field(e[1], e[2].type if e[0] == "made" else types[e[1]]) for e in out])
    step = max(1, PIECE_BYTES // (8 * max(1, len(out))))
    starts = list(range(0, n, step))
    no_header = csv.WriteOptions(include_header=False)

    def piece(start: int) -> bytes:  # a piece's rows as CSV text (PyArrow formats it without Python's lock)
        rows = order[start:start + step] if order is not None else slice(start, start + step)
        arrays = [e[2].slice(start, min(step, n - start)) if e[0] == "made"
                  else arrow(e[1], rows, types[e[1]]) for e in out]
        sink = pa.BufferOutputStream()
        csv.write_csv(pa.Table.from_arrays(arrays, schema=schema), sink, write_options=no_header)
        return sink.getvalue().to_pybytes()

    header = pa.BufferOutputStream()  # the header line, as CSVWriter writes it
    csv.write_csv(schema.empty_table(), header)
    threads = csv_threads(len(starts), processes)
    with open(ctx.output_path(f"{prefix}{table}.csv"), "wb") as f:
        f.write(header.getvalue().to_pybytes())
        if threads <= 1:
            for start in starts:
                f.write(piece(start))
        else:  # pieces made by threads, written in order; at most threads + 1 waiting
            from collections import deque
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(threads) as executor:
                waiting: deque = deque()
                for start in starts:
                    waiting.append(executor.submit(piece, start))
                    if len(waiting) > threads:
                        f.write(waiting.popleft().result())
                while waiting:
                    f.write(waiting.popleft().result())


def _write_whole(ctx: StepContext, table: str, frame: pd.DataFrame | None, decode: Mapping[str, str], prefix: str,
                 file_type: str, period_labels, sort_by: list[str] | None = None) -> None:
    """A table made whole in pandas and PyArrow, then written (Parquet; ``checkpoints``)."""
    import pyarrow as pa
    from pyarrow import csv, parquet

    if frame is None:
        frame = ctx.table_frame(table)
    dt = pa.Table.from_pandas(frame, preserve_index=True)
    if sort_by is not None:
        dt = _sorted(dt, frame.index.name, sort_by)
    for colname, instruction in decode.items():
        decode_filter, source = (s.strip() for s in instruction.split("|")) if "|" in instruction \
            else (None, instruction.strip())
        if source == "time_period":
            map_col = period_labels
            if colname in dt.column_names:
                dt = dt.drop([colname]).append_column(colname, pa.array(_decoded(dt.column(colname), map_col,
                                                                                    decode_filter)))
            continue
        if "." in source:
            src_table, lookup_col = source.split(".")
            parent = pa.Table.from_pandas(ctx.table_frame(src_table), preserve_index=True)
        else:
            src_table, lookup_col, parent = table, source, dt
        name = f"_original_{lookup_col}" if f"_original_{lookup_col}" in parent.column_names else lookup_col
        map_col = np.asarray(parent.column(name))
        if colname in dt.column_names:
            dt = dt.drop([colname]).append_column(colname, pa.array(_decoded(dt.column(colname), map_col,
                                                                            decode_filter)))
        if src_table == table and f"_original_{lookup_col}" in dt.column_names:
            dt = dt.drop([f"_original_{lookup_col}"])  # 1.x: duplicates the decoded column
    path = ctx.output_path(f"{prefix}{table}.{file_type}")
    if file_type == "csv":
        csv.write_csv(dt, path)
    else:
        parquet.write_table(dt, path)


def _decoded(column, map_col, decode_filter):
    """1.x's _decode_output_column: positions (as int) mapped to map_col's values; nonnegative keeps -1."""
    series = pd.Series(column)
    if decode_filter is None:
        map_func = map_col.__getitem__
    elif decode_filter in ("nonnegative", "nullable_nonnegative"):
        def map_func(x):
            return x if x < 0 else map_col[x]
    else:
        raise ValueError(f"unknown decode filter {decode_filter}")
    if decode_filter == "nullable_nonnegative":
        revised = series.copy()
        notna = series.notna()
        revised.loc[notna] = series.loc[notna].astype(int).map(map_func)
        return revised
    return series.astype(int).map(map_func)


# --- the data dictionary -----------------------------------------------------------------


def write_data_dictionary(configs_dirs: Sequence[str | Path],
                          settings_file: str = "write_data_dictionary.yaml") -> Component:
    """
    1.x's write_data_dictionary: each table's columns (row IDs first), dtype
    and the step that first wrote them (from the run's steps), as a CSV
    (``csv_format``, default data_dict.csv) and a text file (``txt_format``,
    default data_dict.txt); ``tables`` limits it to those tables.
    """
    configs_dirs = [Path(d) for d in configs_dirs]
    try:
        settings = read_settings(configs_dirs, settings_file)
    except FileNotFoundError:
        settings = {}  # 1.x: the settings file is optional
    txt_format = settings.get("txt_format", "data_dict.txt")
    csv_format = settings.get("csv_format", "data_dict.csv")
    wanted = settings.get("tables")
    resolved: dict = {}

    def resolve_needs(available: Mapping[str, set[str]]):
        names = [t for t in available if t != SKIMS]
        if wanted:
            names = [t for t in wanted if t in names]
        resolved["tables"] = names
        return {t: sorted(available[t]) for t in names}

    def run(ctx: StepContext):
        if not (csv_format or txt_format):
            ctx.warn("neither txt_format nor csv_format: nothing written")
            return {}
        tables = resolved["tables"] if wanted else [t for t in ctx.table_names() if t in resolved["tables"]]
        schema, shapes = data_dictionary(ctx, tables)
        schema_df = pd.concat(schema.values())
        if csv_format:
            schema_df.to_csv(ctx.output_path(csv_format), header=True, index=False)
        if txt_format:
            col_width = {c: int(schema_df[c].str.len().fillna(0).max()) + 2 for c in schema_df}
            # as 1.x: the system's encoding and line endings, so the file matches 1.x's byte for byte on Windows too
            with open(ctx.output_path(txt_format), "w") as f:
                for table in tables:  # 1.x: the order the tables were made in, or the settings' list
                    info = schema.get(table)
                    if info is None:
                        continue
                    info = info[["column_name", "dtype", "checkpoint"]].copy()
                    for c in info:  # one width per column across every table, as 1.x
                        info[c] = info[c].str.pad(col_width[c], side="right")
                    info.columns = [c.ljust(col_width[c]) for c in info.columns]
                    print(f"###\n### {table} {shapes[table]}\n###\n", file=f)
                    print(f"{info.to_string(index=False)}\n", file=f)
        return {}

    return Component("write_data_dictionary", run, provides={}, resolve_needs=resolve_needs,
                     description="each table's columns, dtypes and the step that first wrote them")


def data_dictionary(ctx: StepContext, tables: Sequence[str]):
    """({table: frame of table_name, column_name, dtype, checkpoint}, {table: shape}), as 1.x."""
    schema, shapes = {}, {}
    for table in tables:  # each column's dtype as pandas gives it, without making the table
        columns = ctx.column_names(table)
        index_name = ctx.index_name(table)
        shapes[table] = (len(ctx.ids(table)), len(columns))
        dtypes = [(c, str(pd.Series(ctx.column(table, c)[:0]).dtype)) for c in columns]
        if index_name and index_name not in columns:
            dtypes.insert(0, (index_name, str(pd.Index(ctx.ids(table)[:0]).dtype)))
        info = pd.DataFrame(dtypes, columns=["column_name", "dtype"])
        info["checkpoint"] = ""
        info.insert(loc=0, column="table_name", value=table)
        schema[table] = info
    # each column's first step: the first step after which the table had it
    for record in ctx.history:
        for table, columns in record.tables.items():
            info = schema.get(table)
            if info is None:
                continue
            index_name = ctx.index_name(table)
            columns = ([index_name] if index_name and index_name not in columns else []) + list(columns)
            prev = info[info.checkpoint != ""].column_name.values
            new = [c for c in columns if c not in prev]
            info.checkpoint = np.where(info.column_name.isin(new), record.step, info.checkpoint)
    return schema, shapes


# --- skim usage --------------------------------------------------------------------------


def track_skim_usage(configs_dirs: Sequence[str | Path] = ()) -> Component:
    """
    1.x's track_skim_usage: skim_usage.txt lists the skims the run looked up,
    then the skim file's names it didn't. In a multiprocess run, 1.x runs
    each group in a new process, so the skims looked up are those of this
    step's group only. As 1.x's skim_dict records them: a
    lookup by each row's period gives the skim's name (SOV_TIME), one
    period's skim named in full gives ('SOV_TIME', 'MD'), whose name SOV_TIME
    is then listed as not looked up unless another lookup used it. 1.x writes
    them in Python set order, which differs from run to run; here sorted.
    """

    def run(ctx: StepContext):
        history = list(ctx.history)
        start = max((i + 1 for i, r in enumerate(history) if r.group_end), default=0)  # this process's steps
        used = {_skim_key_text(s) for record in history[start:] for s in record.skims}
        names = {n.rsplit("__", 1)[0] if "__" in n else n for n in ctx.skim_names()}  # 1.x's base keys
        with open(ctx.output_path("skim_usage.txt"), "w") as f:  # as 1.x (system encoding and line endings)
            print("\n### skim_dict usage", file=f)
            for key in sorted(used):
                print(key, file=f)
            for key in sorted(names - used):
                print(key, file=f)
        return {}

    return Component("track_skim_usage", run, provides={}, resolve_needs=lambda available: {},
                     description="the skims the run read, and those it didn't")


def _skim_key_text(name: str) -> str:
    """'SOV_TIME__AM' -> "('SOV_TIME', 'AM')" (1.x's key for a time-of-day skim); 'DIST' stays."""
    if "__" in name:
        key, period = name.rsplit("__", 1)
        return str((key, period))
    return name

