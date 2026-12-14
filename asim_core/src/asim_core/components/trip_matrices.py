"""
Trip matrices: the trips added up by origin and destination into OMX
files for assignment (1.x: ``abm/models/trip_matrices.py``,
``write_trip_matrices``).

Reads today's write_trip_matrices.yaml. The trips get the preprocessor's
columns first (MTC: a count per mode and period, by tour participants and
occupancy), with origin-destination skims (``od_skims``), the trip's period's
skims (``odt_skims``; the period from ``depart`` if the trips have none, as
1.x) and the tables it lists. Each trip is weighted by its household's ``HH_EXPANSION_WEIGHT_COL``
(default ``sample_rate``): a cell is the sum of the trips' values divided
by the mean sample rate of its trips, as 1.x (the same pandas calls, so the
same floating-point results). Tables with the same name in one file are
added up. Each file gets one zone mapping: the land use's original zone
IDs if it has them (``_original_zone_id``), else its zone IDs.

Two-zone models (1.x: "maz trips written to taz matrices"): the matrices are
by TAZ, the TAZs in the order they first appear in the land use (by MAZ);
a table's trips are taken from their MAZs to their TAZs unless all of its
zones already are TAZ IDs (1.x's test, kept as it is).

With parking location choice in the model list, auto trips that parked
elsewhere count from and to where the car is parked (1.x: the trip's
``parking_zone``, and the tour's previous trip's for its origin).

``SAVE_TRIPS_TABLE``: the trips keep the preprocessor's results, the trip
period, the expansion weight and (with parking) ``origin_parking_zone`` and,
two-zone, ``otaz``/``dtaz`` (the trips' TAZs), as 1.x's table has them.

Memory (the files are the same): 1.x makes every preprocessor column for
every trip before the first matrix (MTC: about 115, a count per mode and
period). Here, when the trips aren't saved, the columns only the matrices
read are made and summed ``SUM_COLUMNS`` at a time, each by the
preprocessor's rows it needs (the same formulas over the same trips, so the
same values; each column's sums are its own); what several of them read
(MTC: the tour's participants, the period flags) is worked out once;
columns nothing reads aren't made.

Not supported yet (reported before the run): three-zone systems.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import Component, MissingInputError, StepContext
from ..omx import OmxWriter, write_omx
from ..spec.legacy import load_global_constants, load_top_settings, read_settings
from ..spec.translate import INDEX, Translated, build_assignment_function, compile_function
from ..skims import time_periods_from_settings
from . import annotate
from .annotate import _update, load_preprocessor
from .runtime import TableLookup, plain
from .tour_mode_choice import SkimLookup

PERIOD = "trip_period"
# 1.x's annotate_trips: skim_dict.wrap("origin", "destination") and wrap_3d(..., dim3_key="trip_period")
SKIMS = {"od_skims": ("orig", "dest", None), "odt_skims": ("orig", "dest", PERIOD)}

STEP = "write_trip_matrices"
# a file's preprocessor columns are summed this many at a time (each column's sums are its own: the same
# whatever the others)
SUM_COLUMNS = 8
# processes that compress and write the OMX files while the main process adds up the next file's matrices
# (matrix_writers: by default as many as the run's processes, at most 8; none in a one-process run)
WRITERS_VARIABLE = "ASIM_CORE_MATRIX_WRITERS"


def write_trip_matrices(configs_dirs: Sequence[str | Path],
                        settings_file: str = "write_trip_matrices.yaml") -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    from ..cpus import run_processes

    processes = run_processes(top)  # the most worker processes the files may be written by
    los = read_settings(configs_dirs, "network_los.yaml")
    zone_system = int(los.get("zone_system", 1))
    if zone_system not in (1, 2):
        raise NotImplementedError(f"{settings_file}: not supported yet: three-zone systems")
    two_zone = zone_system == 2
    save_trips = bool(settings.get("SAVE_TRIPS_TABLE"))
    parking = None  # (the trips' parking zone column, the auto modes)
    if "parking_location" in (top.get("models") or []):
        ps = read_settings(configs_dirs, "parking_location_choice.yaml")
        if not ps.get("AUTO_MODES"):
            raise ValueError("parking_location_choice.yaml: needs AUTO_MODES")
        parking = (str(ps.get("ALT_DEST_COL_NAME", "parking_zone")), list(ps["AUTO_MODES"]))
    weight_col = settings.get("HH_EXPANSION_WEIGHT_COL", "sample_rate")
    matrices = []  # (file name, [(name, data field, origin column, destination column)])
    for m in settings.get("MATRICES") or []:
        tables = [(t["name"], t["data_field"], t.get("origin") or "origin", t.get("destination") or "destination")
                  for t in m.get("tables") or []]
        matrices.append((str(m["file_name"]), tables))
    if not matrices:
        raise ValueError(f"{settings_file}: no MATRICES (1.x writes nothing then)")
    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    pre_spec, pre_tables = load_preprocessor(configs_dirs, settings.get("preprocessor"), constants, top, STEP,
                                              "preprocessor", skim_accessors=list(SKIMS))
    periods = time_periods_from_settings(configs_dirs)
    resolved: dict = {}

    def resolve_needs(available: Mapping[str, set[str]]):
        trip_cols = set(available.get("trips", set()))
        for t in ("trips", "households", "land_use"):
            if t not in available:
                raise MissingInputError(f"needs the {t} table")
        needs: dict[str, set[str]] = {"trips": set(), "households": {weight_col}, "land_use": set()}
        made: set[str] = set()
        bound = None
        add_period = PERIOD not in trip_cols  # 1.x labels each trip's departure with its skim period
        if pre_spec is not None:
            bound = pre_spec.bind(trip_cols | {PERIOD}, {t: available.get(t, set()) for t in pre_tables})
            if bound.n_random:
                raise NotImplementedError(f"{STEP}: a preprocessor with random draws")
            made = set(bound.targets)
            needs["trips"] |= bound.columns_used() - {INDEX}
            uses = bound.skim_uses()
            if any(how != "get" for _, _, how in uses):
                raise NotImplementedError(f"{STEP}: only skim lookups by [key] in the preprocessor")
            if uses:
                needs["trips"] |= {"origin", "destination"}
                needs["skims"] = set()
                for accessor, key, _ in uses:
                    if SKIMS[accessor][2] is None:
                        needs["skims"].add(key)
                    else:
                        needs["skims"] |= {f"{key}__{label}" for label in periods.unique_labels}
                        needs["trips"].add(PERIOD)
            for t, c in bound.tables_used():
                needs.setdefault(t, set()).add(c)
        if save_trips and add_period:  # 1.x always adds it, and saves it
            needs["trips"].add(PERIOD)
        if add_period and PERIOD in needs["trips"]:
            needs["trips"].discard(PERIOD)
            needs["trips"].add("depart")
        if parking is not None:
            if parking[0] not in trip_cols:  # 1.x fails then
                raise MissingInputError(f"trips lack '{parking[0]}' (parking location choice's ALT_DEST_COL_NAME)")
            needs["trips"] |= {parking[0], "tour_id", "trip_mode", "origin", "destination"}
        if two_zone:
            if "TAZ" not in available["land_use"]:
                raise MissingInputError("land_use lacks TAZ (two-zone: each MAZ's TAZ)")
            needs["land_use"].add("TAZ")
            if "_original_TAZ" in available.get("land_use_taz", set()):
                raise NotImplementedError(f"{STEP}: land_use_taz's _original_TAZ is not supported yet")
        missing = []
        for _, tables in matrices:
            for name, field, o, d in tables:
                for c in (field, o, d):
                    if c in made:
                        continue
                    if c in trip_cols:
                        needs["trips"].add(c)
                    else:  # 1.x skips the table with a warning
                        missing.append(f"{name}: '{c}'")
        if weight_col not in available["households"]:
            raise MissingInputError(f"households lack '{weight_col}' (HH_EXPANSION_WEIGHT_COL)")
        if weight_col in trip_cols:
            needs["trips"].add(weight_col)
        elif weight_col not in made:
            needs["trips"].add("household_id")  # the household's weight, as 1.x maps it
        # 1.x adjusts the weights for households it skipped (skip_failed_choices)
        skipped = "households_skipped" in available and weight_col in available["households_skipped"]
        if skipped:
            needs["households_skipped"] = {weight_col}
        # the zone mapping: the original zone IDs if the land use has them
        needs["land_use"] |= {c for c in available["land_use"] if c.startswith("_original_")}
        resolved.update(bound=bound, missing=missing, made=made, skipped=skipped,
                        add_period=add_period and "depart" in needs["trips"])
        # the preprocessor's columns only matrices read: made a few at a time (see the module's notes)
        lazy: set[str] = set()
        if bound is not None and not save_trips and not bound.wrappers and \
                not any(target == "_" for target, _, _ in bound.items) and \
                not any(tr.fallback for tr in bound.translated):
            read_otherwise = {c for _, tables in matrices for _, _, o, d in tables for c in (o, d)}
            read_otherwise |= {weight_col, "household_id", PERIOD, "depart", "origin", "destination"}
            if parking is not None:
                read_otherwise |= {parking[0], "tour_id", "trip_mode"}
            fields = {field for _, tables in matrices for _, field, _, _ in tables}
            lazy = (fields & made) - read_otherwise
        resolved["lazy"] = lazy
        # made before the matrices: every result (as 1.x), or with some made later, those read otherwise
        resolved["upfront"] = None if not lazy else (made & read_otherwise) - lazy
        resolved["subsets"] = {}
        if lazy:
            resolved["shared"], resolved["lazy_inputs"] = _shared(bound, lazy)
        saved: list[str] = []
        if save_trips:  # 1.x's order: the period, the preprocessor's results, the weight, the parking zones
            saved = ([PERIOD] if add_period else []) + (list(bound.targets) if bound is not None else [])
            saved += [weight_col] if weight_col not in saved else []
            if parking is not None:
                saved += ["origin_parking_zone"] + (["otaz", "dtaz"] if two_zone else [])
        resolved["saved"] = saved
        resolved["trip_cols"] = trip_cols
        return {t: sorted(c) for t, c in needs.items()}

    def resolve_provides(available):
        return {"trips": list(resolved["saved"])} if resolved["saved"] else {}

    def preprocess(ctx: StepContext, ids: np.ndarray, wanted=None, base: dict | None = None,
                   given: dict | None = None, raw: bool = False) -> dict:
        """
        The preprocessor's results, each as 1.x's assign_in_place leaves it over the trips' column of that
        name. ``wanted``: only these targets, by only the rows they need (None: every row and target).
        ``base``: the trips' columns, if already read (else those needed are read here). ``given``: values of
        the preprocessor's variables already worked out, not worked out again. ``raw``: the variables' own
        values (temporaries too), not put over the trips' columns.
        """
        bound = resolved["bound"]
        n = len(ids)
        if bound is None or not n:
            return {}
        if wanted is None:
            fn, used, skimmed, targets = bound.function, bound.columns_used(), bool(bound.skim_uses()), bound.targets
        else:
            key = (frozenset(wanted), frozenset(given or ()))
            if key not in resolved["subsets"]:
                resolved["subsets"][key] = _subset(bound, *key)
            fn, used, skimmed, targets = resolved["subsets"][key]
            if raw:
                targets = list(wanted)
            if not targets:
                return {}
        cols = base
        if cols is None:
            declared = set(ctx.declared("trips"))
            need = (used - {INDEX}) | set(targets) | ({"origin", "destination", PERIOD} if skimmed else set())
            cols = {c: np.asarray(plain(ctx.column("trips", c))) for c in need & declared}
            if resolved["add_period"] and PERIOD in need:
                cols[PERIOD] = periods.labels_for(np.asarray(plain(ctx.column("trips", "depart"))))
        c = {k: cols[k] for k in used - {INDEX}}
        c[INDEX] = ids
        skims = None
        # the skim lookups 1.x's annotate_trips gives the formulas, when they read skims (the step then
        # declares them; a preprocessor reading none has none)
        if skimmed and "origin" in cols and "destination" in cols:
            skims = SkimLookup(ctx, periods, ctx.skim_positions(cols["origin"]),
                               ctx.skim_positions(cols["destination"]),
                               {PERIOD: cols[PERIOD]} if PERIOD in cols else {}, wrappers=SKIMS)
        with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
            v = fn(c, skims, n, TableLookup(ctx), None, {}, given) if given else \
                fn(c, skims, n, TableLookup(ctx), None, {})
        if raw:
            return {name: v[name] for name in targets}
        return {target: _update(cols.get(target), np.asarray(v[target])) for target in targets}

    def annotated_trips(ctx: StepContext, ids: np.ndarray) -> tuple[dict, dict]:
        """The trips' columns and the preprocessor's results (all, or those made later aside; its working
        arrays freed on return), and the trips' own columns the results made later read."""
        cols = {c: np.asarray(plain(ctx.column("trips", c))) for c in ctx.declared("trips")}
        if resolved["add_period"]:
            cols[PERIOD] = periods.labels_for(cols["depart"])
        inputs = {k: cols[k] for k in resolved.get("lazy_inputs", ()) if k in cols}
        cols.update(preprocess(ctx, ids, resolved["upfront"], cols))
        return cols, inputs

    def run(ctx: StepContext):
        ids = ctx.ids("trips")
        for warning in resolved["missing"]:
            ctx.warn(f"skipped table {warning} is not a column of the trips")
        # the trips as the matrices read them (the trip_matrix_table seam): by default only the columns some
        # matrix reads; the rest (other trip columns, the preprocessor's other results) are freed here
        keep = {c for _, tables in matrices for _, field, o, d in tables for c in (field, o, d)}
        keep |= {weight_col, "household_id"}
        cols, inputs = annotated_trips(ctx, ids)
        out: dict = {}
        if resolved["saved"]:  # as 1.x's assign_in_place leaves them (text as categories, ...)
            for c in resolved["saved"]:
                if c in cols and c not in (PERIOD, weight_col):
                    old = ctx.column("trips", c) if c in resolved["trip_cols"] else None
                    out[c] = annotate._assigned(old, np.asarray(cols[c]) if np.ndim(cols[c])
                                                else np.full(len(ids), cols[c]))
                elif c == PERIOD:
                    out[c] = np.asarray(cols[c])
        true_od = None
        if parking is not None:  # matrices from and to where the car is parked (1.x)
            true_od = (np.asarray(cols["origin"]), np.asarray(cols["destination"]))
            out_pz, cols["origin"], cols["destination"] = parked_zones(ctx, cols, *parking)
            if "origin_parking_zone" in resolved["saved"]:
                out["origin_parking_zone"] = out_pz
        trips = ctx.engine.trip_matrix_table(cols, ids, keep)
        lazy = resolved["lazy"]
        if lazy and not getattr(trips, "write_each_matrix", False):  # a table holding them all, as 1.x
            cols.update(preprocess(ctx, ids, lazy, inputs))
            trips = ctx.engine.trip_matrix_table(cols, ids, keep)
            lazy = set()
        del cols
        kept_rows = None  # the trips the matrices count (made-later columns are cut to them)

        if weight_col not in trips.columns:  # 1.x: trips_df.household_id.map(households[weight])
            weights = pd.Series(np.asarray(plain(ctx.column("households", weight_col))), index=ctx.ids("households"))
            trips.set(weight_col, trips.get("household_id").map(weights))
        rates = pd.Series(np.asarray(plain(ctx.column("households", weight_col))), index=ctx.ids("households"))
        zero = rates == 0
        if zero.all():
            ctx.warn(f"every household has {weight_col} 0: trips counted unweighted")
        elif zero.any():
            ctx.warn(f"some households have {weight_col} 0: their trips are left out")
            kept_rows = (trips.get(weight_col) != 0).to_numpy()
            trips.keep_rows(kept_rows)
            if not len(trips):
                return {}
        if resolved["skipped"] and ctx.skipped_households:  # 1.x: households skipped in this process
            skipped = pd.Series(np.asarray(plain(ctx.column("households_skipped", weight_col))))
            if len(skipped):
                if zero.all():
                    factor = len(rates) / (len(skipped) + len(rates))
                else:
                    kept_w = (1 / rates[rates != 0]).sum()
                    factor = kept_w / (kept_w + (1 / skipped[skipped != 0]).sum())
                trips.set(weight_col, trips.get(weight_col) * factor)
        if weight_col in resolved["saved"]:
            if len(trips) != len(ids):
                raise NotImplementedError(f"{STEP}: SAVE_TRIPS_TABLE with households of {weight_col} 0 "
                                          f"(1.x saves only the other trips)")
            out[weight_col] = trips.get(weight_col).to_numpy()

        zones = pd.Index(ctx.ids("land_use"))
        labels, maz_taz, mapping = labels_and_mapping(ctx)
        shared: dict = {}

        def provide(fields) -> dict:
            """Some of the preprocessor's columns, for the trips the matrices count."""
            if resolved["shared"] and not shared:  # the variables many columns read, worked out once
                shared.update(preprocess(ctx, ids, resolved["shared"], inputs, raw=True))
            out = {}
            for name, values in preprocess(ctx, ids, fields, inputs, given=shared).items():
                values = np.asarray(values) if np.ndim(values) else np.full(len(ids), values)
                out[name] = values if kept_rows is None else values[kept_rows]
            return out

        groups = ODGroups(trips, labels, weight_col, maz_taz,  # the trips grouped once, for every table
                          lazy=lazy, provide=provide if lazy else None)
        write_files(ctx, groups, mapping, getattr(trips, "write_each_matrix", False))
        if two_zone and "otaz" in resolved["saved"]:  # 1.x: the trips' TAZs, from their own zones
            taz = pd.Series(np.asarray(plain(ctx.column("land_use", "TAZ"))), index=zones)
            out["otaz"] = np.array(taz.reindex(true_od[0]).tolist())
            out["dtaz"] = np.array(taz.reindex(true_od[1]).tolist())
        return {"trips": {c: out[c] for c in resolved["saved"]}} if resolved["saved"] else {}

    def write_files(ctx: StepContext, groups, mapping, each: bool) -> None:
        """Every file's matrices from ``groups`` (``ODGroups``, or the worker processes' shares put together),
        written by processes or here."""
        writers = matrix_writers(len(matrices), processes) if each else 0
        if writers > 1:
            write_files_in_processes(groups, [(ctx.output_path(f), t) for f, t in matrices], mapping, writers)
        for file_name, tables in (matrices if writers <= 1 else ()):
            if each:  # one matrix in memory at a time
                with OmxWriter(ctx.output_path(file_name)) as w:
                    for name, data in groups.each_matrix(tables):
                        w.add_matrix(name, data)
                    for name, entries in mapping.items():
                        w.add_mapping(name, entries)
            else:  # 1.x: the file's matrices made, then written
                write_omx(ctx.output_path(file_name), groups.matrices(tables), mapping)

    def labels_and_mapping(ctx: StepContext):
        """The matrices' zones (and each MAZ's TAZ, two-zone) and the files' zone mapping."""
        zones = pd.Index(ctx.ids("land_use"))
        index_name = ctx.index_name("land_use")
        original = f"_original_{index_name}"
        maz_taz = None
        if two_zone:  # 1.x: TAZ matrices, the TAZs in the order the MAZs (by ID) give them
            maz_taz = pd.Series(np.asarray(plain(ctx.column("land_use", "TAZ"))), index=zones)
            labels = pd.Index(pd.unique(maz_taz.sort_index().to_numpy()), name="TAZ")
        elif original in ctx.declared("land_use"):
            labels = pd.Series(np.asarray(plain(ctx.column("land_use", original))), index=zones, name=original)
        else:
            labels = pd.Index(zones, name=index_name)
        return labels, maz_taz, {labels.name or "ZONE": pd.Index(labels).to_numpy()}

    def partial(ctx: StepContext, folder: Path, split) -> bool:
        """
        A worker process's share (multiprocess.py, outputs in workers): its trips' preprocessor columns made
        and grouped by matrix cell, which is most of the work; for each origin-destination pair of columns
        the matrices use, each counted trip's cell and weight, in the trips' order, and each table's column
        at the trips where it isn't 0 (``ODGroups.shares``). The main process adds them up
        (``CombinedShares``). Only when the preprocessor works row by row. With SAVE_TRIPS_TABLE, also the
        trips' saved columns, as ``run`` makes them (a text column's categories every process's, sorted, as the
        whole table's are): returned, so this process's trips have them as the main process's will.
        """
        bound = resolved["bound"]
        if "trips" not in split or (bound is not None and not annotate.row_by_row(bound, split)):
            return False
        ids = ctx.ids("trips")
        keep = {c for _, tables in matrices for _, field, o, d in tables for c in (field, o, d)}
        keep |= {weight_col, "household_id"}
        cols, inputs = annotated_trips(ctx, ids)
        out: dict = {}
        for c in resolved["saved"]:  # as run
            if c in cols and c not in (PERIOD, weight_col):
                old = ctx.column("trips", c) if c in resolved["trip_cols"] else None
                out[c] = annotate._assigned(old, np.asarray(cols[c]) if np.ndim(cols[c]) else np.full(len(ids), cols[c]))
            elif c == PERIOD:
                out[c] = np.asarray(cols[c])
        true_od = None
        if parking is not None:
            true_od = (np.asarray(cols["origin"]), np.asarray(cols["destination"]))
            out_pz, cols["origin"], cols["destination"] = parked_zones(ctx, cols, *parking)
            if "origin_parking_zone" in resolved["saved"]:
                out["origin_parking_zone"] = out_pz
        trips = ctx.engine.trip_matrix_table(cols, ids, keep)
        lazy = resolved["lazy"]
        if lazy and not getattr(trips, "write_each_matrix", False):
            cols.update(preprocess(ctx, ids, lazy, inputs))
            trips = ctx.engine.trip_matrix_table(cols, ids, keep)
            lazy = set()
        del cols
        if weight_col not in trips.columns:
            weights = pd.Series(np.asarray(plain(ctx.column("households", weight_col))), index=ctx.ids("households"))
            trips.set(weight_col, trips.get("household_id").map(weights))
        rates = np.asarray(plain(ctx.column("households", weight_col)))
        zero, households = ctx.processes.total(f"{STEP}.zero_weights", np.array([(rates == 0).sum(), len(rates)]))
        kept_rows = None
        if zero and zero != households:  # as run: the trips of households of weight 0 are left out
            if resolved["saved"]:
                return False  # (run stops: 1.x saves only the other trips)
            kept_rows = (trips.get(weight_col) != 0).to_numpy()
            trips.keep_rows(kept_rows)
        if weight_col in resolved["saved"]:
            out[weight_col] = trips.get(weight_col).to_numpy()
        if two_zone and "otaz" in resolved["saved"]:  # as run
            taz = pd.Series(np.asarray(plain(ctx.column("land_use", "TAZ"))), index=pd.Index(ctx.ids("land_use")))
            out["otaz"] = np.array(taz.reindex(true_od[0]).tolist())
            out["dtaz"] = np.array(taz.reindex(true_od[1]).tolist())
        # a text column's categories: every process's, sorted (as pandas makes them for the whole table)
        texts = {c: list(v.categories) for c, v in out.items() if isinstance(v, pd.Categorical)}
        everyone = ctx.processes.share(f"{STEP}.categories", texts)
        for c in texts:
            if any(c not in e for e in everyone):
                return False
            union = pd.Categorical(np.concatenate([np.asarray(e[c], dtype=object) for e in everyone])).categories
            out[c] = out[c].set_categories(union)
        shared: dict = {}

        def provide(fields) -> dict:
            if resolved["shared"] and not shared:
                shared.update(preprocess(ctx, ids, resolved["shared"], inputs, raw=True))
            out = {}
            for name, values in preprocess(ctx, ids, fields, inputs, given=shared).items():
                values = np.asarray(values) if np.ndim(values) else np.full(len(ids), values)
                out[name] = values if kept_rows is None else values[kept_rows]
            return out

        labels, maz_taz, _ = labels_and_mapping(ctx)
        groups = ODGroups(trips, labels, weight_col, maz_taz, lazy=lazy, provide=provide if lazy else None)
        import pickle

        with open(folder / "shares.pkl", "wb") as f:
            pickle.dump({"n": groups.n, "pairs": groups.shares(matrices),
                         "saved": {c: out[c] for c in resolved["saved"]}}, f, protocol=pickle.HIGHEST_PROTOCOL)
        return {"trips": {c: out[c] for c in resolved["saved"]}} if resolved["saved"] else True

    def combine(ctx: StepContext, folders) -> dict | None:
        """The OMX files from the worker processes' shares (``partial``), the same as ``run`` writes, and with
        SAVE_TRIPS_TABLE the trips' saved columns, every process's in turn (the whole table's order)."""
        if resolved["skipped"] and ctx.skipped_households:
            return None  # (the weights then depend on the households set aside: as run)
        import pickle

        for warning in resolved["missing"]:
            ctx.warn(f"skipped table {warning} is not a column of the trips")
        rates = pd.Series(np.asarray(plain(ctx.column("households", weight_col))))
        zero = rates == 0
        if zero.all():
            ctx.warn(f"every household has {weight_col} 0: trips counted unweighted")
        elif zero.any():
            ctx.warn(f"some households have {weight_col} 0: their trips are left out")
        shares = []
        for f in folders:
            with open(Path(f) / "shares.pkl", "rb") as fh:
                shares.append(pickle.load(fh))
        labels, _, mapping = labels_and_mapping(ctx)
        groups = CombinedShares([s["pairs"] for s in shares], shares[0]["n"])
        write_files(ctx, groups, mapping, True)
        if not resolved["saved"]:
            return {}
        out = {}
        for c in resolved["saved"]:
            whole = pd.concat([pd.Series(s["saved"][c]) for s in shares], ignore_index=True)
            out[c] = whole.array if isinstance(whole.dtype, pd.CategoricalDtype) else whole.to_numpy()
        return {"trips": out}

    return Component(STEP, run, provides={}, resolve_needs=resolve_needs, resolve_provides=resolve_provides,
                     partial=partial, combine=combine,
                     description=f"trip matrices: {len(matrices)} OMX files, "
                                 f"{sum(len(t) for _, t in matrices)} tables")


# --- outputs in workers: matrices added up from the worker processes' shares ------------------------

EXACT_STEPS = 65536.0  # values that are whole numbers of 1/65536ths add up exactly (``_exact``)


def _exact(values: np.ndarray) -> bool:
    """Whether adding these values (and any process's sums of them) gives the same sum in any order: every
    value a whole number of 1/65536ths and their absolute sum, in those units, below 2**53, so every
    running sum is exact. (pandas' sum, compensated, then gives the exact sum too.)"""
    v = np.asarray(values)
    if v.dtype.kind in "biu":
        return bool(np.abs(v.astype(np.float64)).sum() < 2.0 ** 53)
    if v.dtype.kind != "f":
        return False
    with np.errstate(all="ignore"):
        scaled = v.astype(np.float64) * EXACT_STEPS
        return bool(np.isfinite(scaled).all() and (scaled == np.round(scaled)).all()
                    and np.abs(scaled).sum() < 2.0 ** 53)


class CombinedShares:
    """
    ``ODGroups``' matrices from the worker processes' shares (``partial``): a table's matrix is its column's
    sum by cell divided by the cell's mean weight, added into its matrix. The processes' trips, one process's
    after another, are the whole table's in its order. The sums: where the order of the additions can't
    change a sum (``_exact``), added up in any order; otherwise each trip's value (0 where none was sent)
    added up as ``ODGroups`` adds them (pandas, in the trips' order). The mean weights: pandas' means of the
    trips' weights in the trips' order. So the same values as ``ODGroups`` gives the whole table, value for
    value.
    """

    def __init__(self, parts: list[dict], n: int):
        self.parts = parts
        self.n = n
        self._pairs: dict = {}

    def _pair(self, key):
        if key not in self._pairs:
            cells = np.concatenate([p[key]["cells"] for p in self.parts])
            starts = np.cumsum([0] + [len(p[key]["cells"]) for p in self.parts])
            present = np.unique(cells)  # the cells some trip counts in (1.x: a value for each)
            group = np.searchsorted(present, cells)  # each trip's cell among them (a group per cell)
            mean_w = None
            if self.parts[0][key]["w"] is not None:
                w = np.concatenate([p[key]["w"] for p in self.parts])
                means = pd.Series(w).groupby(group, sort=False).mean().replace(0, np.nan)
                mean_w = np.full(len(present), np.nan)
                mean_w[means.index.to_numpy()] = means.to_numpy()
            self._pairs[key] = {"group": group, "mean_w": mean_w, "present": present, "starts": starts}
        return self._pairs[key]

    def _table(self, key, field) -> tuple[np.ndarray, np.ndarray] | None:
        """A table's value by cell (the cells with trips), or None if it has none (1.x skips it)."""
        if any(key not in p or field not in p[key]["fields"] for p in self.parts):
            return None
        pair = self._pair(key)
        if not len(pair["present"]):
            return None
        rows = np.concatenate([p[key]["fields"][field][0] + start
                               for p, start in zip(self.parts, pair["starts"][:-1])])
        values = np.concatenate([p[key]["fields"][field][1] for p in self.parts])
        groups = len(pair["present"])
        if _exact(values):
            vals = np.bincount(pair["group"][rows], weights=values.astype(np.float64), minlength=groups) \
                if len(rows) else np.zeros(groups)
        else:  # every trip's value, in order, added up as pandas adds them
            dense = np.zeros(len(pair["group"]), dtype=values.dtype if values.dtype.kind == "f" else np.float64)
            dense[rows] = values
            grouped = pd.Series(dense).groupby(pair["group"], sort=False).sum()
            vals = np.zeros(groups)
            vals[grouped.index.to_numpy()] = grouped.to_numpy()
        if pair["mean_w"] is not None:
            with np.errstate(all="ignore"):
                vals = vals / pair["mean_w"]
            vals = np.where(np.isnan(vals), 0.0, vals)
        return pair["present"], vals

    def each_matrix(self, tables):
        for name in dict.fromkeys(name for name, *_ in tables):
            data = None
            for table_name, field, ocol, dcol in tables:
                if table_name != name:
                    continue
                got = self._table((ocol, dcol), field)
                if got is None:
                    continue
                if data is None:
                    data = np.zeros((self.n, self.n), dtype=float)
                flat = data.reshape(-1)
                flat[got[0]] += got[1]
            if data is not None:
                yield name, data

    def matrices(self, tables) -> dict[str, np.ndarray]:
        return dict(self.each_matrix(tables))


def parked_zones(ctx, cols, column: str, auto_modes):
    """
    1.x with parking location choice: (origin_parking_zone, origins, destinations) for the matrices.
    A trip whose car is parked elsewhere (its parking zone > 0) ends there; an auto trip after a trip of
    the same tour starts where that trip parked.
    """
    zone = pd.Series(np.asarray(plain(cols[column])))
    tour = pd.Series(np.asarray(cols["tour_id"]))
    auto = pd.Series(np.asarray(plain(cols["trip_mode"]), dtype=object)).isin(auto_modes)
    if not auto.any():
        ctx.warn(f"parking location choice is in the model list, but no trip has one of {auto_modes}")
    origin_parking_zone = np.where((tour == tour.shift(1)) & auto, zone.shift(1), -1)
    origin, destination = np.asarray(cols["origin"]), np.asarray(cols["destination"])
    destination = np.where(zone.to_numpy() > 0, zone.to_numpy(), destination).astype(destination.dtype)
    origin = np.where(origin_parking_zone > 0, origin_parking_zone, origin).astype(origin.dtype)
    return origin_parking_zone, origin, destination


def _to_taz(series: pd.Series, pos_index: pd.Index, maz_taz: pd.Series | None) -> pd.Series:
    """1.x's to_domain_vals: zones kept if all are among the matrices' zones; else (two-zone) MAZs taken to
    their TAZs, if any is a MAZ."""
    if maz_taz is None or series.isin(pos_index).all():
        return series
    mapped = series.map(maz_taz)
    return mapped if mapped.notna().any() else series


def _each_matrix(trips, tables, labels, weight_col: str, maz_taz=None):
    """
    The file's matrices one at a time, in 1.x's order (its tables' names in order of first
    appearance), each the sum of its tables in their order: 1.x's matrices, value for value.
    """
    names = list(dict.fromkeys(name for name, *_ in tables))
    for name in names:
        data = _matrices(trips, [t for t in tables if t[0] == name], labels, weight_col, maz_taz).get(name)
        if data is not None:  # 1.x writes a matrix only if some table added to it
            yield name, data


def _matrices(trips, tables, labels, weight_col: str, maz_taz=None) -> dict[str, np.ndarray]:
    """
    1.x's write_matrices for one file: each table summed by OD, weighted, added into its matrix.
    ``trips``: a trip_matrix_table (its ``frame`` gives a table's columns as a pandas table).
    """
    pos_index = labels.index if isinstance(labels, pd.Series) else labels
    n = len(pos_index)
    pos_index = pd.Index(pos_index, name=pos_index.name or "ZONE")
    out: dict[str, np.ndarray] = {}
    for name, field, ocol, dcol in tables:
        columns = trips.columns
        if field not in columns or ocol not in columns or dcol not in columns:
            continue  # 1.x skips it (reported before the run)
        work = trips.frame([ocol, dcol, field], weight_col if weight_col and weight_col in columns else None)
        work["_o"] = _to_taz(work[ocol], pos_index, maz_taz)  # one-zone: the trips' zones as they are
        work["_d"] = _to_taz(work[dcol], pos_index, maz_taz)
        work = work.dropna(subset=["_o", "_d"])
        if weight_col and weight_col in work.columns:
            grouped_sum = work.groupby(["_o", "_d"], sort=False)[field].sum()
            mean_w = work.groupby(["_o", "_d"], sort=False)[weight_col].mean()
            vals = (grouped_sum / mean_w.replace(0, np.nan)).fillna(0.0)
        else:
            vals = work.groupby(["_o", "_d"], sort=False)[field].sum()
        if vals.empty:
            continue
        oi = pos_index.get_indexer(vals.index.get_level_values(0))
        di = pos_index.get_indexer(vals.index.get_level_values(1))
        mask = (oi != -1) & (di != -1)
        if not mask.any():
            continue
        data = out.get(name)
        if data is None:
            data = out[name] = np.zeros((n, n), dtype=float)
        data[oi[mask], di[mask]] += vals.to_numpy()[mask]
    return out


class ODGroups:
    """
    The trips grouped by origin and destination once, for every table of every file. 1.x works the same out
    again for each table (``_matrices``): its zones taken to the matrices' zones, the trips with both, the
    groups (in order of first appearance) and each group's mean weight. A table's matrix is its column summed
    by group, divided by the group's mean weight, added into the matrix: ``_matrices``' values, value for value
    (the same pandas sums over the same rows, in the same order, divided by the same means), the tables of a
    file summed together (one grouping of the rows for all of them). SANDAG at full scale: 205 tables of
    12.9 million trips.
    """

    def __init__(self, trips, labels, weight_col: str, maz_taz=None, lazy=(), provide=None):
        self.trips = trips
        # columns the trips don't hold, made a few at a time: provide(names) -> {name: array}
        self.lazy, self.provide = set(lazy), provide
        self.weight = weight_col if weight_col and weight_col in trips.columns else None
        self.maz_taz = maz_taz
        pos_index = labels.index if isinstance(labels, pd.Series) else labels
        self.pos_index = pd.Index(pos_index, name=pos_index.name or "ZONE")
        self.n = len(self.pos_index)
        self._pairs: dict[tuple[str, str], dict] = {}

    def _pair(self, ocol: str, dcol: str) -> dict:
        """The trips grouped by these origin and destination columns: the rows kept (both zones known), each
        row's group, each group's matrix cell, and each group's mean weight."""
        key = (ocol, dcol)
        if key not in self._pairs:
            work = self.trips.frame([ocol, dcol], self.weight)
            o = _to_taz(work[ocol], self.pos_index, self.maz_taz)  # one-zone: the trips' zones as they are
            d = _to_taz(work[dcol], self.pos_index, self.maz_taz)
            keep = (o.notna() & d.notna()).to_numpy()
            grouped = pd.DataFrame({"_o": o.to_numpy()[keep], "_d": d.to_numpy()[keep]}).groupby(["_o", "_d"],
                                                                                                    sort=False)
            codes = grouped.ngroup().to_numpy()  # numbered in order of first appearance, as the groups are
            cells = grouped.size().index
            oi = self.pos_index.get_indexer(cells.get_level_values(0))
            di = self.pos_index.get_indexer(cells.get_level_values(1))
            mask = (oi != -1) & (di != -1)
            mean_w = None
            if self.weight:
                mean_w = pd.Series(work[self.weight].to_numpy()[keep]).groupby(codes, sort=False).mean()
                mean_w = mean_w.replace(0, np.nan)
            # each group's cell in the matrix (flat), in memory order: a group is one cell, so a table adds
            # each cell once and the order of its adds doesn't change a value; in memory order they are fast
            flat = oi[mask].astype(np.int64) * self.n + di[mask]
            order = np.argsort(flat, kind="stable")
            self._pairs[key] = {"keep": None if keep.all() else keep, "codes": codes, "groups": len(cells),
                                "mask": mask, "cells": flat[order], "rows": np.flatnonzero(mask)[order],
                                "mean_w": mean_w}
        return self._pairs[key]

    def _values(self, tables) -> dict[int, tuple[dict, np.ndarray]]:
        """Each table's value by group (by its position in ``tables``), with its grouping: the file's tables of
        one origin-destination pair summed in one pandas call."""
        columns = self.trips.columns | self.lazy
        by_pair: dict[tuple[str, str], list[int]] = {}
        for i, (_, field, ocol, dcol) in enumerate(tables):
            if field in columns and ocol in columns and dcol in columns:  # else 1.x skips it (reported before)
                by_pair.setdefault((ocol, dcol), []).append(i)
        out = {}
        for (ocol, dcol), rows in by_pair.items():
            pair = self._pair(ocol, dcol)
            if not pair["groups"]:
                continue
            fields = list(dict.fromkeys(tables[i][1] for i in rows))
            if not self.lazy.intersection(fields):
                frame = self.trips.frame(fields, None)
                if pair["keep"] is not None:
                    frame = frame[pair["keep"]]
                sums = frame.groupby(pair["codes"], sort=False).sum()  # (an array: grouped by position)
                del frame
            else:  # the columns made and summed a few at a time: each column's sums are its own
                parts = []
                for k in range(0, len(fields), SUM_COLUMNS):
                    chunk = fields[k:k + SUM_COLUMNS]
                    extra = self.provide([f for f in chunk if f in self.lazy])
                    frame = self.trips.frame([f for f in chunk if f not in extra], None)
                    for f in chunk:
                        if f in extra:
                            frame[f] = extra.pop(f)
                    if pair["keep"] is not None:
                        frame = frame[pair["keep"]]
                    parts.append(frame.groupby(pair["codes"], sort=False).sum())
                    del frame
                sums = pd.concat(parts, axis=1) if len(parts) > 1 else parts[0]
                del parts
            for i in rows:
                vals = sums[tables[i][1]]
                if pair["mean_w"] is not None:
                    vals = (vals / pair["mean_w"].to_numpy()).fillna(0.0)
                out[i] = (pair, vals.to_numpy())
        return out

    def shares(self, matrices) -> dict:
        """
        A worker process's share of the matrices (``CombinedShares`` adds them up): for each origin-destination
        pair of columns the tables use, its counted trips' (both zones in the matrices) cells and weights, in
        the trips' order, and each table's column at those trips where it isn't 0 (positions among them,
        values).
        """
        columns = self.trips.columns | self.lazy
        by_pair: dict[tuple[str, str], list[str]] = {}
        for _, tables in matrices:
            for _, field, ocol, dcol in tables:
                if field in columns and ocol in columns and dcol in columns:  # else 1.x skips it
                    fields = by_pair.setdefault((ocol, dcol), [])
                    if field not in fields:
                        fields.append(field)
        out = {}
        for (ocol, dcol), fields in by_pair.items():
            pair = self._pair(ocol, dcol)
            group_cell = np.full(pair["groups"], -1, dtype=np.int64)
            group_cell[pair["rows"]] = pair["cells"]
            row_cell = group_cell[pair["codes"]] if pair["groups"] else np.zeros(0, dtype=np.int64)
            counted = row_cell >= 0
            w = None
            if self.weight:
                w = self.trips.frame([ocol, dcol], self.weight)[self.weight].to_numpy()
                w = (w if pair["keep"] is None else w[pair["keep"]])[counted]
            share = {"cells": row_cell[counted], "w": w, "fields": {}}
            for k in range(0, len(fields), SUM_COLUMNS):
                chunk = fields[k:k + SUM_COLUMNS]
                extra = self.provide([f for f in chunk if f in self.lazy]) if self.lazy else {}
                plain_fields = [f for f in chunk if f not in extra]
                frame = self.trips.frame(plain_fields, None) if plain_fields else None
                for f in chunk:
                    v = extra.pop(f) if f in extra else frame[f].to_numpy()
                    v = np.asarray(v if pair["keep"] is None else v[pair["keep"]])[counted]
                    nz = np.flatnonzero(v != 0)
                    share["fields"][f] = (nz, v[nz])
                del frame
            out[(ocol, dcol)] = share
        return out

    def _add(self, data, pair, vals):
        if data is None:
            data = np.zeros((self.n, self.n), dtype=float)
        flat = data.reshape(-1)  # a view
        flat[pair["cells"]] += vals[pair["rows"]]
        return data

    def matrices(self, tables) -> dict[str, np.ndarray]:
        """``_matrices``: a file's matrices, in the order they were first added to."""
        values = self._values(tables)
        out: dict[str, np.ndarray] = {}
        for i, (name, *_) in enumerate(tables):
            if i in values and values[i][0]["mask"].any():
                out[name] = self._add(out.get(name), *values[i])
        return out

    def each_matrix(self, tables):
        """``_each_matrix``: a file's matrices one at a time, in its tables' names' order."""
        values = self._values(tables)
        for name in dict.fromkeys(name for name, *_ in tables):
            data = None
            for i, (table_name, *_) in enumerate(tables):
                if table_name == name and i in values and values[i][0]["mask"].any():
                    data = self._add(data, *values[i])
            if data is not None:  # 1.x writes a matrix only if some table added to it
                yield name, data


def _rows(items, wanted, given=frozenset()) -> list:
    """The preprocessor's rows that make ``wanted``: each one's row, and before it the rows that make what it
    reads, as far back as needed (but not those making ``given``, worked out already)."""
    live, rows = set(wanted), []
    for target, description, tr in reversed(items):
        if target in live:
            rows.append((target, description, tr))
            live.discard(target)
            if isinstance(tr, Translated):
                live |= tr.names - given
    return rows[::-1]


def _subset(bound, wanted: frozenset, given: frozenset = frozenset()):
    """
    The preprocessor cut to the rows the ``wanted`` targets need (``_rows``): (function, trip columns read,
    reads skims, the wanted targets in the preprocessor's order). With ``given``, the function takes their
    values (``g``).
    """
    rows = _rows(bound.items, wanted, given)
    name = "trip_matrices_part"
    fn = compile_function(build_assignment_function(name, rows, given=bool(given)), name, f"<{name}>")
    formulas = [tr for _, _, tr in rows if isinstance(tr, Translated)]
    used = set().union(set(), *(tr.columns for tr in formulas))
    skimmed = any(tr.skim_uses for tr in formulas)
    return fn, used, skimmed, [t for t in bound.targets if t in wanted]


def _shared(bound, lazy: set[str]) -> tuple[frozenset, set[str]]:
    """
    For the columns made a few at a time: the variables two or more of them read (assigned by one row, so
    one value), worked out once; and the trips' columns all of them read (and theirs where a result
    replaces one).
    """
    assigned: dict[str, int] = {}
    for target, _, _ in bound.items:
        assigned[target] = assigned.get(target, 0) + 1
    count: dict[str, int] = {}
    columns, skims = set(lazy), False
    for f in lazy:
        rows = _rows(bound.items, {f})
        for target, _, tr in rows:
            if target != f:
                count[target] = count.get(target, 0) + 1
            if isinstance(tr, Translated):
                columns |= tr.columns
                skims |= bool(tr.skim_uses)
    shared = frozenset(t for t, k in count.items() if k > 1 and assigned[t] == 1)
    if skims:
        columns |= {"origin", "destination", PERIOD}
    return shared, columns - {INDEX}


def matrix_writers(files: int, processes: int = 1) -> int:
    """How many processes write the OMX files (``cpus.helpers``): as many as the run's ``processes``, at most 8
    and at most one a file; none (all in the main process) in a one-process run; ``WRITERS_VARIABLE`` decides
    instead when set."""
    from ..cpus import helpers

    return helpers(WRITERS_VARIABLE, files, processes)


def write_files_in_processes(groups: "ODGroups", files, mapping, writers: int) -> None:
    """
    Each file's matrices added up here, one file after another, and written to a temporary ``.npy`` file
    each; a worker process compresses them into the file's OMX (zlib, as ``OmxWriter`` does in the main
    process: the same files). At most ``writers`` files are waiting at a time, so at most that many files'
    matrices are on disk. The OMX files are written by the same code as in the main process.
    """
    import multiprocessing
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor

    from .. import log

    work = Path(tempfile.mkdtemp(prefix="trip_matrices_", dir=Path(files[0][0]).parent)) if files else None
    pending: deque = deque()
    try:
        with ProcessPoolExecutor(writers, mp_context=multiprocessing.get_context("spawn")) as pool:
            log.logger.info("write_trip_matrices: %d files, written by %d processes", len(files), writers)
            for k, (path, tables) in enumerate(files):
                folder = work / f"file_{k}"
                folder.mkdir()
                entries = []
                for name, data in groups.each_matrix(tables):
                    npy = folder / f"{len(entries)}.npy"
                    np.save(npy, data)
                    entries.append((name, str(npy)))
                    del data
                pending.append((pool.submit(_write_file, str(path), entries, mapping), folder))
                while len(pending) >= writers:  # the oldest file written before more are made
                    future, done = pending.popleft()
                    future.result()
                    shutil.rmtree(done, ignore_errors=True)
            while pending:
                future, done = pending.popleft()
                future.result()
                shutil.rmtree(done, ignore_errors=True)
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


def _write_file(path: str, entries, mapping) -> str:
    """A worker process: one OMX file from its matrices' ``.npy`` files (memory-mapped), as the main process
    writes it."""
    with OmxWriter(path) as w:
        for name, npy in entries:
            w.add_matrix(name, np.load(npy, mmap_mode="r"))
        for name, values in mapping.items():
            w.add_mapping(name, values)
    return path
