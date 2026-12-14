"""
Summaries for checking and visualising a run (1.x: ``abm/models/summarize.py``;
MTC runs it).

Reads today's summarize.yaml and its expression file (``SPECIFICATION``).
As 1.x: the tables are merged as its ``persons_merged``,
``households_merged`` and ``tours_merged`` (each joined table's columns the
left one already has are dropped) and ``trips_merged`` (trips with their
tour's columns, suffixes ``_trip``/``_tour``); the preprocessor adds columns
to ``trips_merged``, with the trip's and the tour's skims; the settings'
``AGGREGATE`` (a mapped column) and ``BIN`` (manual breaks, quantiles,
spaced or equal intervals) add more. Then each expression is evaluated, in
order, as Python code over those tables (pandas), as 1.x evaluates it:
outputs starting with ``_`` are kept for later expressions, ``_del`` drops
them, the others are written to ``OUTPUT/<name>.csv``.

The expressions are the region's own code, run as 1.x runs it (Python
``eval``), so they are trusted like the rest of its configs.

Memory (the outputs are the same): when a reading of the expressions shows
they can only read the merged tables' columns by name
(``summarize_columns``), the merged tables are built with only the columns
the expressions, the preprocessor and AGGREGATE/BIN read, AGGREGATE/BIN
labels nothing reads aren't made, and each table and ``_`` result is let go
after the last expression that reads it. MTC at full scale: trips_merged
has 188 columns, of which its expressions read about 20.

Not supported yet (reported before the run): ``EXPORT_PIPELINE_TABLES``,
disaggregate accessibility.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, MissingInputError, StepContext
from ..skims import time_periods_from_settings
from ..spec.legacy import find_config_file, load_global_constants, load_top_settings, read_settings
from ..spec.translate import INDEX
from .annotate import _update, load_preprocessor, row_by_row
from .runtime import TableLookup
from .summarize_columns import bin_columns, plan_columns, with_stems
from .tour_mode_choice import SkimLookup

STEP = "summarize"
TABLES = ["persons", "households", "land_use", "accessibility", "tours", "trips"]
# 1.x's wrap_skims: (origin role, destination role, period column) for each skim wrapper
SKIM_WRAPPERS = {
    "tour_odt_skims": ("o_tour", "d_tour", "start_tour_period"),
    "tour_dot_skims": ("d_tour", "o_tour", "end_tour_period"),
    "trip_odt_skims": ("o_trip", "d_trip", "trip_period"),
    "tour_od_skims": ("o_tour", "d_tour", None),
    "trip_od_skims": ("o_trip", "d_trip", None),
}
ZONE_COLUMNS = {"o_tour": "origin_tour", "d_tour": "destination_tour", "o_trip": "origin_trip",
                "d_trip": "destination_trip"}
PERIOD_COLUMNS = {"start_tour_period": "start", "end_tour_period": "end", "trip_period": "depart"}
# the expressions' tables: those made by merging (built with only the columns read) and those read whole
MERGED = ["persons_merged", "households_merged", "trips_merged", "tours", "tours_merged"]
WHOLE = ["persons", "households", "trips", "land_use"]
JOIN_KEYS = {"home_zone_id", "household_id", "person_id", "tour_id"}
BIN_TYPES = {"manual_breaks", "quantiles", "spaced_intervals", "equal_intervals"}


def summarize(configs_dirs: Sequence[str | Path], settings_file: str = "summarize.yaml") -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    if settings.get("EXPORT_PIPELINE_TABLES", True):
        raise NotImplementedError(f"{settings_file}: not supported yet: EXPORT_PIPELINE_TABLES (1.x's default: "
                                  f"True; set it to False)")
    output = settings.get("OUTPUT", "summarize")
    spec = pd.read_csv(find_config_file(configs_dirs, settings.get("SPECIFICATION", "summarize.csv")), comment="#")
    constants = dict(load_global_constants(configs_dirs))
    pre = settings.get("preprocessor")
    pre_spec = None
    if pre:
        # 1.x evaluates the preprocessor with every merged table in scope, trips_merged among them
        pre = dict(pre, TABLES=[])
        pre_spec, _ = load_preprocessor(configs_dirs, pre, constants, top, STEP, "preprocessor",
                                        skim_accessors=list(SKIM_WRAPPERS), df_aliases=["trips_merged"])
    periods = time_periods_from_settings(configs_dirs)
    meta = {t: settings[t] for t in ("persons", "persons_merged", "households", "households_merged", "trips",
                                     "trips_merged", "tours", "tours_merged", "land_use") if t in settings}
    for table, spec_meta in meta.items():
        for slicer in (spec_meta or {}).get("BIN") or []:
            if slicer.get("type") not in BIN_TYPES:
                raise ValueError(f"{settings_file}: {table}: unknown BIN type '{slicer.get('type')}'")
    rows = list(zip(spec["Output"], spec["Expression"], strict=True))
    resolved: dict = {}

    def resolve_needs(available: Mapping[str, set[str]]):
        missing = [t for t in TABLES if t not in available]
        if missing:
            raise MissingInputError(f"needs the tables {missing}")
        if "disaggregate_accessibility" in available:
            raise NotImplementedError(f"{STEP}: not supported yet: disaggregate accessibility")
        needs = {t: set(available[t]) for t in TABLES}  # the expressions may read any column
        bound = None
        if pre_spec is not None:
            merged = _merged_columns(available)
            bound = pre_spec.bind(merged, {})
            if bound.n_random:
                raise NotImplementedError(f"{STEP}: a preprocessor with random draws")
            uses = bound.skim_uses()
            if any(how != "get" for _, _, how in uses):
                raise NotImplementedError(f"{STEP}: only skim lookups by [key] in the preprocessor")
            skims = set()
            for accessor, key, _ in uses:
                if SKIM_WRAPPERS[accessor][2] is None:
                    skims.add(key)
                else:
                    skims |= {f"{key}__{label}" for label in periods.unique_labels}
            if skims:
                needs[SKIMS] = skims
        resolved["bound"] = bound
        resolved["plan"] = plan = plan_columns(rows, MERGED, WHOLE, MERGED + WHOLE)
        keep = None
        if plan.columns is not None:
            keep = set(plan.columns) | JOIN_KEYS | set(PERIOD_COLUMNS.values()) | with_stems(ZONE_COLUMNS.values())
            if bound is not None:
                keep |= with_stems(bound.columns_used() - {INDEX})
            resolved["bins"] = bin_columns(meta, keep, MERGED)
        resolved["keep"] = keep
        return {t: sorted(c) for t, c in needs.items()}

    def run(ctx: StepContext):
        plan, keep = resolved["plan"], resolved["keep"]
        locals_d = _tables(ctx, keep, {t for t in WHOLE if t in plan.names or t in meta})
        derive(ctx, locals_d)
        evaluate(ctx, locals_d)
        return {}

    def derive(ctx: StepContext, locals_d: dict, only=None) -> None:
        """The preprocessor's columns, AGGREGATE and BIN, added to the tables (``only``: just these tables'
        AGGREGATE and BIN)."""
        plan, keep, bound = resolved["plan"], resolved["keep"], resolved["bound"]
        trips_merged = locals_d["trips_merged"]
        if keep is None or bound is not None or set(PERIOD_COLUMNS) & keep:
            for col, source in PERIOD_COLUMNS.items():  # 1.x's wrap_skims labels the periods first
                trips_merged[col] = periods.labels_for(trips_merged[source].to_numpy())
        if bound is not None and len(trips_merged):
            _preprocess(ctx, bound, trips_merged, periods, keep)
        if keep is not None:
            trips_merged.drop(columns=[c for c in PERIOD_COLUMNS if c in trips_merged and c not in keep],
                              inplace=True)
        del trips_merged
        bin_tables(locals_d, only)

    def bin_tables(locals_d: dict, only=None) -> None:
        keep = resolved["keep"]
        for table_name, df in locals_d.items():
            spec_meta = meta.get(table_name)
            if not spec_meta or (only is not None and table_name not in only):
                continue
            if keep is not None and table_name in MERGED:  # only the labels the expressions read
                entries = resolved["bins"][table_name]
            else:
                entries = [("AGGREGATE", e) for e in spec_meta.get("AGGREGATE") or []] + \
                          [("BIN", e) for e in spec_meta.get("BIN") or []]
            for kind, entry in entries:
                if kind == "AGGREGATE":
                    df[entry["label"]] = df[entry["column"]].map(entry["map"]).fillna(df[entry["column"]])
                else:
                    df[entry["label"]] = _bin(df[entry["column"]], entry)

    def evaluate(ctx: StepContext, locals_d: dict) -> None:
        """Each expression, in order, over the tables (``locals_d``), as 1.x evaluates it."""
        plan = resolved["plan"]
        for name in plan.unused:  # tables no expression reads
            locals_d.pop(name, None)
        locals_d.update(quantiles=quantiles, spaced_intervals=spaced_intervals, equal_intervals=equal_intervals,
                        manual_breaks=manual_breaks)
        scope = {"np": np, "pd": pd}
        for i, (out_file, expr) in enumerate(rows):
            if out_file == "_del":
                for var in str(expr).split(","):
                    locals_d.pop(var.strip(), None)
                continue
            if out_file.startswith("_"):
                locals_d[out_file] = eval(expr, scope, locals_d)  # the region's expression, as 1.x
            else:
                result = eval(expr, scope, locals_d)
                result.to_csv(ctx.output_path(f"{output}/{out_file}.csv"), index=False)
                result = None
            for name in plan.free_after.get(i, ()):  # nothing after this row reads it
                locals_d.pop(name, None)

    def partial(ctx: StepContext, folder: Path, split) -> bool:
        """
        A worker process's share (multiprocess.py, outputs in workers): its rows of the merged tables the
        expressions read, built as ``run`` builds them (from its tables, their columns of the types the whole
        tables' have), with the preprocessor's columns and the merged tables' AGGREGATE and BIN. Every step
        of that works row by row, so the processes' rows, one process's after another, are the whole merged
        tables. Only when it does: the columns read known (``keep``), the preprocessor's formulas row by row
        (no totals, no one-value flags, no lookups in tables split between the processes, nothing evaluated
        as 1.x does), and only AGGREGATE and BIN by manual breaks with labels.
        """
        import pickle

        from .output import _sample_frame

        plan, keep, bound = resolved["plan"], resolved["keep"], resolved["bound"]
        wanted = [t for t in MERGED if t in plan.names]
        if keep is None or not wanted or any(t not in split for t in ("households", "persons", "tours", "trips")):
            return False
        if bound is not None and not row_by_row(bound, split):
            return False
        for t in MERGED:
            for kind, entry in resolved["bins"].get(t, ()):
                if kind == "BIN" and not (entry.get("type") == "manual_breaks"
                                          and isinstance(entry.get("bin_labels"), list)):
                    return False
        everyone = ctx.processes.share(f"{STEP}.samples", {t: _sample_frame(ctx, t) for t in TABLES if t in split})
        like = {t: pd.concat([e[t] for e in everyone], sort=False) for t in everyone[0]}
        locals_d = _tables(ctx, keep, set(), like=like)
        derive(ctx, locals_d, only=set(MERGED))
        with open(folder / "merged.pkl", "wb") as f:  # (tours and tours_merged: one table, pickled once)
            pickle.dump({t: locals_d[t] for t in wanted}, f, protocol=pickle.HIGHEST_PROTOCOL)
        return True

    def combine(ctx: StepContext, folders) -> dict | None:
        """``run`` with the merged tables put together from the worker processes' rows (``partial``)."""
        import pickle

        plan, keep = resolved["plan"], resolved["keep"]
        if keep is None:
            return None
        parts = []
        for f in folders:
            with open(Path(f) / "merged.pkl", "rb") as fh:
                parts.append(pickle.load(fh))
        locals_d: dict = {}
        made: dict = {}  # one table under two names (tours, tours_merged) stays one table
        for name in parts[0]:
            key = id(parts[0][name])
            if key not in made:
                made[key] = pd.concat([p[name] for p in parts], sort=False)
            locals_d[name] = made[key]
        del parts, made
        whole = {t for t in WHOLE if t in plan.names or t in meta}
        for t in whole:
            locals_d[t] = ctx.table_frame(t)
        bin_tables(locals_d, only=whole)
        evaluate(ctx, locals_d)
        return {}

    return Component(STEP, run, provides={}, resolve_needs=resolve_needs, partial=partial, combine=combine,
                     description=f"{sum(~spec.Output.str.startswith('_'))} summaries to {output}/")




def _tables(ctx: StepContext, keep: set[str] | None, whole: set[str], like: dict | None = None) -> dict:
    """
    The expressions' tables, merged as 1.x merges them. ``keep``: the
    columns the merged tables are built with (None: every column); tables
    in ``whole`` are read with every column. Each frame is held only by the
    dict returned, so it can be let go after its last use. ``like``: frames
    whose column and index types a table's are made (a worker process's
    rows, as the whole table has them).
    """
    if keep is not None:  # and a column with an index's name (reset_index fails on it, as in 1.x)
        keep = keep | {ctx.table_frame(t, ()).index.name for t in TABLES} - {None}
    frames = {t: ctx.table_frame(t) if keep is None or t in whole else ctx.table_frame(t, keep) for t in TABLES}
    for t, sample in (like or {}).items():
        frames[t] = _typed_as(frames[t], sample)

    def pruned(t):
        df = frames[t]
        return df if keep is None or t not in whole else df[[c for c in df.columns if c in keep]]

    households_merged = simple_table_join(simple_table_join(pruned("households"), pruned("land_use"), "home_zone_id"),
                                          pruned("accessibility"), "home_zone_id")
    persons_merged = simple_table_join(pruned("persons"), households_merged, "household_id")
    tours_merged = simple_table_join(pruned("tours"), persons_merged, "person_id")
    trips_merged = pd.merge(pruned("trips"), tours_merged.drop(columns=["person_id", "household_id"]),
                            left_on="tour_id", right_index=True, suffixes=("_trip", "_tour"), how="left")
    return {"persons": frames["persons"], "persons_merged": persons_merged, "households": frames["households"],
            "households_merged": households_merged, "trips": frames["trips"], "trips_merged": trips_merged,
            "tours": tours_merged, "tours_merged": tours_merged, "land_use": frames["land_use"]}


def _typed_as(df: pd.DataFrame, like: pd.DataFrame) -> pd.DataFrame:
    """``df`` with each column, and its index, of the type ``like``'s has (where they differ)."""
    for c in df.columns:
        if c in like.columns and df[c].dtype != like[c].dtype:
            df[c] = df[c].astype(like[c].dtype)
    if df.index.dtype != like.index.dtype:
        df.index = df.index.astype(like.index.dtype)
    return df


def simple_table_join(left: pd.DataFrame, right: pd.DataFrame, left_on: str) -> pd.DataFrame:
    """1.x's simple_table_join: an inner merge on the key, the right table's duplicate columns dropped."""
    intersection = set(left.columns).intersection(right.columns)
    intersection.discard(left_on)
    return pd.merge(left, right.drop(intersection, axis=1), left_on=left_on, right_index=True)


def _merged_columns(available: Mapping[str, set[str]]) -> set[str]:
    """The columns trips_merged has (for binding the preprocessor), worked out from the tables'."""
    persons, households = available["persons"], available["households"]
    hh = households | (available["land_use"] - households) | (available["accessibility"] - households)
    per = persons | (hh - persons)
    tours = available["tours"] | (per - available["tours"])
    trips = available["trips"]
    tour_side = tours - {"person_id", "household_id"}
    both = trips & tour_side - {"tour_id"}
    return ((trips - both) | (tour_side - both) | {f"{c}_trip" for c in both} | {f"{c}_tour" for c in both}
            | set(PERIOD_COLUMNS))


def _preprocess(ctx: StepContext, bound, trips_merged: pd.DataFrame, periods, keep: set[str] | None) -> None:
    """The preprocessor's columns, added to trips_merged (1.x keeps those not starting with '_'; those
    nothing reads, when ``keep`` says which are read, aren't)."""
    cols = {k: trips_merged[k].to_numpy() for k in bound.columns_used() - {INDEX}}
    cols[INDEX] = trips_merged.index.to_numpy()
    skims = None  # (a preprocessor without skims: no zones to look up)
    if bound.skim_uses():
        zones = {role: ctx.skim_positions(trips_merged[col].to_numpy().astype(np.int64))
                 for role, col in ZONE_COLUMNS.items() if col in trips_merged}
        labels = {col: trips_merged[col].to_numpy() for col in PERIOD_COLUMNS}
        skims = SkimLookup(ctx, periods, None, None, labels, wrappers=SKIM_WRAPPERS, zones=zones)
    with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
        v = bound.function(cols, skims, len(trips_merged), TableLookup(ctx), None, {})
    for target in bound.targets:
        if not target.startswith("_") and (keep is None or target in keep):
            values = _update(trips_merged[target].to_numpy() if target in trips_merged else None,
                             np.asarray(v[target]))
            trips_merged[target] = values if np.ndim(values) else np.full(len(trips_merged), values)


# --- 1.x's binning functions (the expressions call them too) ---------------------------

DEFAULT_BIN_LABEL_FORMAT = "{left:,.2f} - {right:,.2f}"


def _bin(data: pd.Series, slicer: Mapping) -> pd.Series:
    kind = slicer["type"]
    if kind == "manual_breaks":
        return manual_breaks(data, slicer["bin_breaks"], slicer["bin_labels"])
    if kind == "quantiles":
        return quantiles(data, slicer["bins"], slicer["label_format"])
    if kind == "spaced_intervals":
        return spaced_intervals(data, slicer["lower_bound"], slicer["interval"], slicer["label_format"])
    if kind == "equal_intervals":
        return equal_intervals(data, slicer["bins"], slicer["label_format"])
    raise ValueError(f"summarize: unknown BIN type '{kind}'")


def construct_bin_labels(bins: pd.Series, label_format: str) -> pd.Series:
    labels = _bin_labels_by_bin(bins, label_format)
    if labels is None:
        labels = _bin_labels(bins, label_format)
    try:  # 1.x: pd.to_numeric(labels, errors="ignore")
        return pd.to_numeric(labels)
    except (ValueError, TypeError):
        return labels


def _bin_labels(bins: pd.Series, label_format: str) -> pd.Series:
    """1.x's construct_bin_labels, row by row (before the labels are made numbers where they can be)."""
    left = bins.apply(lambda x: x.left)
    mid = bins.apply(lambda x: x.mid)
    right = bins.apply(lambda x: x.right)
    rank = mid.map({x: sorted(mid.unique().tolist()).index(x) + 1 if pd.notnull(x) else np.nan
                    for x in mid.unique()}, na_action="ignore")

    def construct_label(fmt, bounds):
        return fmt.format(**{x: b for x, b in bounds.items() if x in fmt})

    return pd.Series([construct_label(label_format, {"left": lt, "mid": md, "right": rt, "rank": rk})
                      for lt, md, rt, rk in zip(left, mid, right, rank)], index=bins.index)


def _bin_labels_by_bin(bins: pd.Series, label_format: str):
    """``_bin_labels`` made once for each bin the rows fall in, not once per row: ``_bin_labels`` itself over
    one row of each such bin (of the same type, so the same bins in use, the same ranks, the same text),
    each row then given its bin's label. None for rows outside every bin (row by row then, as 1.x)."""
    if not isinstance(bins.dtype, pd.CategoricalDtype):
        return None
    codes = bins.cat.codes.to_numpy()
    if not len(codes) or (codes < 0).any():
        return None
    used = np.unique(codes)
    one_each = pd.Series(pd.Categorical.from_codes(used, dtype=bins.dtype))
    table = np.empty(int(used.max()) + 1, dtype=object)
    table[used] = _bin_labels(one_each, label_format).to_numpy()
    return pd.Series(table[codes], index=bins.index)


def quantiles(data: pd.Series, bins, label_format: str = DEFAULT_BIN_LABEL_FORMAT) -> pd.Series:
    vals = data.sort_values()
    ranks = vals.rank(method="first")
    return construct_bin_labels(pd.qcut(ranks, bins, duplicates="drop"), label_format)


def spaced_intervals(data: pd.Series, lower_bound, interval, label_format: str = DEFAULT_BIN_LABEL_FORMAT):
    if lower_bound == "min":
        lower_bound = data.min()
    breaks = np.arange(lower_bound, data.max() + interval, interval)
    return construct_bin_labels(pd.cut(data, breaks, include_lowest=True), label_format)


def equal_intervals(data: pd.Series, bins, label_format: str = DEFAULT_BIN_LABEL_FORMAT) -> pd.Series:
    return construct_bin_labels(pd.cut(data, bins, include_lowest=True), label_format)


def manual_breaks(data: pd.Series, bin_breaks, labels=None, label_format: str = DEFAULT_BIN_LABEL_FORMAT):
    if isinstance(labels, list):
        return pd.cut(data, bin_breaks, labels=labels, include_lowest=True)
    return construct_bin_labels(pd.cut(data, bin_breaks, include_lowest=True), label_format)
