"""
Park-and-ride lot choice: ActivitySim 1.x's ``park_and_ride_lot_choice``
(activitysim/abm/models/park_and_ride_lot_choice.py), as a step and as the
piece the mode choice logsums and tour mode choice call.

For each chooser (a tour, or a row of a logsum calculation), a lot among the
land use zones with spaces (``LANDUSE_PNR_SPACES_COLUMN`` > 0), chosen by a
multinomial logit over every lot, as 1.x's ``run_park_and_ride_lot_choice``:

* choosers whose destination can't be reached by transit from a lot get -1
  (``LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST``: a land use column saying which
  destinations can; else ``TRANSIT_SKIMS_FOR_ELIGIBILITY``: destinations a
  lot has a positive value of one of these skims to; else every chooser);
* the preprocessor adds chooser columns, then ``CHOOSER_FILTER_EXPR`` (a
  pandas query) keeps some (the others get -1); the alternatives'
  preprocessor adds lot columns;
* each lot row has ``pnr_zone_id`` (the lot) and ``pnr_lot_full`` (1 for a
  lot tour mode choice found full, else 0); formulas see the lot skims
  ``olt_skims``, ``ldt_skims``, ``dlt_skims``, ``lot_skims``, ``ol_skims``,
  ``ld_skims`` besides tour mode choice's (see ``LOT_WRAPPERS``);
* with ``ALLOW_ZERO_PROBS``, a chooser whose lots all have zero probability
  gets -1 (1.x still draws its random number). With every lot full, or with
  no lots at all and ``ALLOW_ZERO_PROBS``, every chooser gets -1 and nothing
  is drawn. With no lots and no ``ALLOW_ZERO_PROBS``, no destination is
  reached from a lot, so every chooser gets -1 too, unless the land use
  column says some are (or nothing decides eligibility): then the choice
  stops, as 1.x has no lots to choose among.

The choosers are evaluated a block at a time (about ``LOT_ROWS`` chooser and
lot pairs), so memory stays bounded however many choosers there are (a
logsum calculation's rows, a region's tours); each chooser's choice doesn't
depend on the blocks.

A region can run the same model under another step name and output column
(``park_and_ride_lot_choice(..., name=, column=)``): its random numbers are
then the step's own, as 1.x's for a step of that name that calls
``run_park_and_ride_lot_choice``.

Random draws: one per chooser that gets to the choice. Rows with the same ID
(a logsum calculation's rows of one person or tour) draw, as in 1.x, from a
channel made for the call, ``pnr_lot_choice``, whose row IDs are the
chooser's ID times a multiplier (the most rows of one ID in the call, rounded
up to tens) plus the row's number among its ID's rows; the channel is
dropped after the call, so the next call starts its streams again. IDs that
are all different draw from the choosers' own channel.

Capacity (lots filling up as tour mode choice picks park-and-ride) is in
``ParkAndRideCapacity`` below; tour mode choice runs it, choosing modes
again (up to ``MAX_ITERATIONS`` times) for tours whose lot was over capacity,
after they choose a lot again with the full lots' ``pnr_lot_full`` 1.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..choices import UTIL_MIN
from ..component import SKIMS, Component, MissingInputError, Needs, StepContext
from ..logit import FormulaValues
from ..skims import time_periods_from_settings
from ..spec.legacy import (
    load_assignment_spec,
    load_global_constants,
    load_interaction_model,
    load_top_settings,
    read_settings,
)
from ..spec.translate import INDEX
from .runtime import TableLookup, plain
from .tour_mode_choice import MODE_WRAPPERS, VIEW, SkimLookup

SETTINGS_FILE = "park_and_ride_lot_choice.yaml"
STEP = "park_and_ride_lot_choice"
LOT = "pnr_zone_id"          # the chosen lot (1.x's pnr_lot_dest_col_name)
LOT_FULL = "pnr_lot_full"    # 1 for a lot found full
TEMP_CHANNEL = "pnr_lot_choice"
LOT_ROWS = 500_000           # chooser and lot pairs evaluated at once
OUT_TIME, IN_TIME = "start", "end"

# settings 1.x's ParkAndRideLotChoiceSettings has that make no difference to the results here
_IGNORED = {"explicit_chunk", "sharrow_skip", "source_file_paths", "annotate_households",
            "annotate_persons", "annotate_tours", "annotate_trips", "annotate_vehicles"}
_KNOWN = {"SPEC", "COEFFICIENTS", "CONSTANTS", "preprocessor", "alts_preprocessor", "LOGIT_TYPE",
          "LANDUSE_PNR_SPACES_COLUMN", "TRANSIT_SKIMS_FOR_ELIGIBILITY", "LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST",
          "CHOOSER_FILTER_EXPR", "ITERATE_WITH_TOUR_MODE_CHOICE", "MAX_ITERATIONS", "ACCEPTED_TOLERANCE",
          "RESAMPLE_STRATEGY", "PARK_AND_RIDE_MODES", "TRACE_PNR_CAPACITIES_PER_ITERATION",
          "ALLOW_ZERO_PROBS", "compute_settings"} | _IGNORED
_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def lot_names(orig: str, dest: str) -> dict[str, str]:
    """The names 1.x's skims dict gives the formulas (setup_skims with include_pnr_skims)."""
    return {"orig_col_name": orig, "dest_col_name": dest, "out_time_col_name": OUT_TIME,
            "in_time_col_name": IN_TIME, "pnr_lot_dest_col_name": LOT}


def draw_ids(ids, most: int | None = None) -> tuple[np.ndarray, bool]:
    """
    The IDs lot choice draws its random numbers for, and whether they are
    the choosers' own (all different) or the ``pnr_lot_choice`` channel's.
    1.x: with repeated IDs, ID times a multiplier (``most``, the most rows of
    one ID in the call, rounded up to tens; default: worked out from
    ``ids``) plus the row's number among its ID's rows, in row order.
    """
    ids = np.asarray(ids, dtype=np.int64)
    uniq, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    most = int(counts.max()) if most is None and len(ids) else (most or 1)
    if most <= 1:
        return ids, False
    multiplier = int(math.ceil(most / 10.0) * 10)
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(counts) - counts
    number = np.empty(len(ids), dtype=np.int64)
    number[order] = np.arange(len(ids)) - np.repeat(starts, counts)
    return ids * multiplier + number, True


@dataclass
class BoundLots:
    """Lot choice for choosers with known columns, origin and destination."""

    orig: str
    dest: str
    columns: set[str]            # chooser columns read (before the preprocessor)
    land_use: set[str]           # land use columns read
    skims: set[str]              # skim names
    add_periods: bool            # 1.x's setup_skims(add_periods=True): periods from start and end
    preprocessors: list = field(default_factory=list)
    alts_preprocessors: list = field(default_factory=list)
    filter_columns: list[str] = field(default_factory=list)
    chooser_terms: dict[str, str] = field(default_factory=dict)  # interaction column -> chooser column
    alt_terms: list[str] = field(default_factory=list)            # lot columns the formulas read
    land_use_alt: list[str] = field(default_factory=list)         # land use columns lots carry
    terms: tuple = ()
    tables: set[tuple[str, str]] = field(default_factory=set)


class LotChoice:
    """1.x's park-and-ride lot choice model, from today's park_and_ride_lot_choice.yaml."""

    def __init__(self, configs_dirs: Sequence[str | Path], settings_file: str = SETTINGS_FILE, name: str = STEP):
        self.configs_dirs = [Path(d) for d in configs_dirs]
        self.name = name
        settings = read_settings(self.configs_dirs, settings_file)
        self.settings_file = settings_file
        unknown = sorted(set(settings) - _KNOWN)
        if unknown:
            raise NotImplementedError(f"{settings_file}: settings asim_core doesn't know: {unknown}")
        if settings.get("LOGIT_TYPE", "MNL") != "MNL":
            raise NotImplementedError(f"{settings_file}: lot choice is multinomial in 1.x (LOGIT_TYPE)")
        self.settings = settings
        self.spaces = str(settings["LANDUSE_PNR_SPACES_COLUMN"])
        self.eligible_col = settings.get("LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST")
        self.eligibility_skims = list(settings.get("TRANSIT_SKIMS_FOR_ELIGIBILITY") or [])
        self.filter_expr = settings.get("CHOOSER_FILTER_EXPR")
        self.allow_zero_probs = bool(settings.get("ALLOW_ZERO_PROBS", False))
        self.drop_unused = bool((settings.get("compute_settings") or {}).get("drop_unused_columns", True))
        top = load_top_settings(self.configs_dirs)
        # 1.x: no overflow protection with ALLOW_ZERO_PROBS, nor when skipping failed choices (its default)
        self.shift = not self.allow_zero_probs and not top.get("skip_failed_choices", True)
        self.periods = time_periods_from_settings(self.configs_dirs)
        constants = dict(load_global_constants(self.configs_dirs))
        constants.update(settings.get("CONSTANTS") or {})
        self.constants = constants
        self.top = top
        # capacity iteration with tour mode choice
        self.iterate = bool(settings.get("ITERATE_WITH_TOUR_MODE_CHOICE", False))
        self.max_iterations = int(settings.get("MAX_ITERATIONS", 5))
        self.tolerance = float(settings.get("ACCEPTED_TOLERANCE", 0.95))
        self.strategy = settings.get("RESAMPLE_STRATEGY", "latest")
        if self.strategy not in ("latest", "random"):
            raise ValueError(f"{settings_file}: RESAMPLE_STRATEGY must be latest or random, not {self.strategy}")
        self.pnr_modes = settings.get("PARK_AND_RIDE_MODES")
        self.trace_capacities = bool(settings.get("TRACE_PNR_CAPACITIES_PER_ITERATION", True))
        self._models: dict = {}

    # --- the files ----------------------------------------------------------------

    def _preprocessors(self, key: str, names: Mapping[str, str]):
        pres = self.settings.get(key)
        if not pres:
            return []
        out = []
        for i, pre in enumerate(pres if isinstance(pres, list) else [pres]):
            spec = str(pre["SPEC"])
            spec = spec if spec.endswith(".csv") else spec + ".csv"
            out.append((load_assignment_spec(self.configs_dirs, spec, {**self.constants, **names},
                                             name=f"{self.name}_{key}_{i}", tables=list(pre.get("TABLES") or []),
                                             settings=self.top),
                        list(pre.get("TABLES") or [])))
        return out

    def _model(self, orig: str, dest: str):
        """The spec and preprocessors for an origin and destination column (formulas may name them)."""
        key = (orig, dest)
        if key not in self._models:
            names = lot_names(orig, dest)
            definition = load_interaction_model(
                self.configs_dirs, str(self.settings["SPEC"]), self.settings.get("COEFFICIENTS"),
                {**self.constants, **names}, name=self.name, skim_accessors=list(MODE_WRAPPERS))
            self._models[key] = (definition, self._preprocessors("preprocessor", names),
                                 self._preprocessors("alts_preprocessor", names))
        return self._models[key]

    # --- binding ------------------------------------------------------------------

    def bind(self, chooser_columns: set[str], available: Mapping[str, set[str]], orig: str,
             dest: str) -> BoundLots:
        """
        What lot choice reads for choosers with ``chooser_columns`` (their
        origin and destination zones in columns ``orig`` and ``dest``).
        Raises if something is missing.
        """
        definition, pres, alt_pres = self._model(orig, dest)
        land_use = set(available.get("land_use", set()))
        if self.spaces not in land_use:
            raise MissingInputError(f"{self.settings_file}: land use has no '{self.spaces}' column "
                                    f"(LANDUSE_PNR_SPACES_COLUMN)")
        lu_needs = {self.spaces}
        if self.eligible_col is not None:
            if self.eligible_col not in land_use:
                raise MissingInputError(f"{self.settings_file}: land use has no '{self.eligible_col}' column "
                                        f"(LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST)")
            lu_needs.add(self.eligible_col)
        skims = set()
        if self.eligible_col is None:
            skims |= set(self.eligibility_skims)

        cols = set(chooser_columns)
        add_periods = "in_period" not in cols  # 1.x adds them unless the choosers have in_period
        reads: set[str] = {orig, dest}
        made: set[str] = set()  # columns lot choice makes (not read from the choosers)
        if add_periods:
            reads |= {OUT_TIME, IN_TIME}
            cols |= {"out_period", "in_period"}
            made |= {"out_period", "in_period"}
        else:
            reads |= {"out_period", "in_period"} & cols
        tables: set[tuple[str, str]] = set()
        bound_pres = []
        for spec, table_names in pres:
            present = [t for t in table_names if t in available]  # 1.x drops tables not there yet
            b = spec.bind(cols, {t: available[t] for t in present})
            if b.n_random:
                raise NotImplementedError(f"{self.settings_file}: random draws in the lot choice preprocessor")
            reads |= b.columns_used() - {INDEX} - made
            tables |= set(b.tables_used())
            cols |= set(b.targets)
            made |= set(b.targets)
            bound_pres.append(b)
        filter_columns = []
        if self.filter_expr:
            filter_columns = sorted(set(_NAME.findall(self.filter_expr)) & cols)
            reads |= set(filter_columns) - made

        # the lots: land use rows, with pnr_zone_id and pnr_lot_full, then the alternatives' preprocessor
        alt_cols = land_use | {LOT, LOT_FULL}
        bound_alts = []
        for spec, table_names in alt_pres:
            present = [t for t in table_names if t in available]
            b = spec.bind(alt_cols, {t: available[t] for t in present})
            if b.n_random:
                raise NotImplementedError(f"{self.settings_file}: random draws in the alternatives' preprocessor")
            lu_needs |= (b.columns_used() - {INDEX, LOT, LOT_FULL}) & land_use
            tables |= set(b.tables_used())
            alt_cols |= set(b.targets)
            bound_alts.append(b)
        # 1.x keeps the lot columns the spec names, and the zone columns (compute_settings'
        # drop_unused_columns, default True; else all of them): a chooser column with the name of a
        # kept lot column is <name>_chooser in the formulas
        if self.drop_unused:
            spec_text = " ".join(t.formula for t in definition.terms)
            kept_names = set(_NAME.findall(spec_text)) | {"household_id", orig, dest, LOT}
            kept_alt = sorted(alt_cols & kept_names)
        else:
            kept_alt = sorted(alt_cols)
        terms_fn, coefs, source = definition.utility_terms()
        used = definition.columns_used()
        alt_terms = sorted(used & set(kept_alt))
        chooser_terms = {}
        missing = []
        for name in sorted(used - set(kept_alt)):
            # 1.x's interaction rows: a chooser column also on the lots is <name>_chooser
            base = name[: -len("_chooser")] if name.endswith("_chooser") and name[: -len("_chooser")] in kept_alt \
                else name
            if base in kept_alt and base == name:
                continue
            if base not in cols:
                missing.append(name)
                continue
            chooser_terms[name] = base
            if base not in made:
                reads.add(base)
        if missing:
            raise MissingInputError(f"{self.settings_file}: lot choice formulas read {missing}, "
                                    f"which neither the choosers nor the lots have")
        for d in (dest, orig):
            if d not in chooser_columns:
                raise MissingInputError(f"{self.settings_file}: the choosers have no '{d}' column")
        lu_needs |= set(alt_terms) & land_use
        periods_all = self.periods.unique_labels
        for accessor, key, how in definition.skim_uses():
            period_col = MODE_WRAPPERS[accessor][2]
            if period_col is None:
                skims.add(key)
            elif how != "get":
                raise MissingInputError(f"{accessor}.{how}() is not available for time-of-day skims")
            else:
                skims.update(f"{key}__{p}" for p in periods_all)
                if not add_periods and period_col not in chooser_columns:
                    raise MissingInputError(f"lot choice: the choosers have no '{period_col}' column")
        return BoundLots(orig, dest, reads, lu_needs, skims, add_periods, bound_pres, bound_alts,
                         filter_columns, chooser_terms, alt_terms, sorted(set(alt_terms) & land_use),
                         (terms_fn, coefs, source), tables)

    # --- choosing -----------------------------------------------------------------

    def lots(self, ctx: StepContext) -> tuple[np.ndarray, np.ndarray]:
        """The lots (land use zone IDs with spaces) and their land use rows, in land use order."""
        spaces = np.asarray(plain(ctx.column("land_use", self.spaces)), dtype=np.float64)
        rows = np.flatnonzero(spaces > 0)
        return ctx.ids("land_use")[rows], rows

    def transit_reachable(self, ctx: StepContext, zones, lots=None) -> np.ndarray:
        """
        For each zone, whether transit reaches it from a lot: a positive value, from any lot, of any
        of ``TRANSIT_SKIMS_FOR_ELIGIBILITY`` (1.x's filter_chooser_to_transit_accessible_destinations;
        with no lots, no zone). The skims are read for each distinct zone once.
        """
        zones = np.asarray(zones)
        if lots is None:
            lots = self.lots(ctx)[0]
        uniq, inverse = np.unique(zones, return_inverse=True)
        reach = np.zeros(len(uniq), dtype=bool)
        if len(uniq):  # (with no lots too: 1.x looks the skims up, so skim_usage lists them)
            o = np.repeat(ctx.skim_positions(lots), len(uniq))
            d = np.tile(ctx.skim_positions(uniq), len(lots))
            for name in self.eligibility_skims:
                v = np.asarray(ctx.skim(name, o, d)).reshape(len(lots), len(uniq))
                reach |= (v > 0).any(axis=0)
        return reach[inverse.reshape(-1)]

    def eligible(self, ctx: StepContext, dest, lots) -> np.ndarray:
        """Whether each chooser's destination can be reached by transit from a lot: the land use column
        ``LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST`` if set, else the skims (``transit_reachable``), else all."""
        dest = np.asarray(dest)
        if self.eligible_col is not None:
            ok = np.asarray(plain(ctx.column("land_use", self.eligible_col))).astype(bool)
            return np.isin(dest, ctx.ids("land_use")[ok])
        if self.eligibility_skims:
            return self.transit_reachable(ctx, dest, lots)
        return np.ones(len(dest), dtype=bool)

    def columns_of_lots(self, ctx: StepContext, b: BoundLots, lots, lot_rows, full=None) -> dict[str, np.ndarray]:
        """The lots' columns, their preprocessor's too. ``full``: 1 for the lots found full (None: no lot is)."""
        full = np.zeros(len(lots), dtype=np.int64) if full is None else full
        alts = {col: np.asarray(plain(ctx.column("land_use", col)))[lot_rows] for col in b.land_use}
        alts.update({LOT: lots, LOT_FULL: full, INDEX: lots})
        for pre in b.alts_preprocessors:
            with np.errstate(all="ignore"):
                v = pre.function(alts, None, len(lots), TableLookup(ctx), None, {})
            for name in pre.targets:
                alts[name] = np.broadcast_to(np.asarray(v[name]), (len(lots),)) if np.ndim(v[name]) == 0 \
                    else np.asarray(v[name])
        return alts

    def choose(self, ctx: StepContext, b: BoundLots, c: Mapping[str, object], ids, channel: str,
               full_zones=None, most: int | None = None, trace_label: str | None = None) -> np.ndarray:
        """
        A lot (zone ID) per chooser row, -1 for none. ``c``: the choosers'
        columns; ``ids``: their IDs (repeated for a logsum calculation's rows,
        see ``draw_ids``; ``most``: the most rows of one ID in 1.x's call, if
        the rows given are only part of it); ``channel``: the IDs' random
        channel. ``full_zones``: lots tour mode choice found full (None: no
        capacity; every lot's pnr_lot_full is 0).
        """
        ids = np.asarray(ids, dtype=np.int64)
        n = len(ids)
        out = np.full(n, -1, dtype=np.int64)
        lots, lot_rows = self.lots(ctx)
        if not len(lots) and self.allow_zero_probs:
            return out
        full = np.zeros(len(lots), dtype=np.int64)
        if full_zones is not None:
            full = np.isin(lots, np.asarray(full_zones)).astype(np.int64)
            if full.all():
                return out  # 1.x: all lots full, -1 for everyone
        if n == 0:
            return out
        draw, temp = draw_ids(ids, most)

        # destinations transit reaches from a lot
        dest = np.asarray(plain(c[b.dest]))
        rows = np.flatnonzero(self.eligible(ctx, dest, lots))
        if not len(rows):
            return out
        if not len(lots):  # 1.x: choosers, but no lots to choose among
            raise ValueError(f"{ctx.step}: no park-and-ride lots ({self.spaces} > 0 nowhere), but "
                             f"{len(rows)} choosers whose destination is eligible")

        # the choosers' columns, then the preprocessor and the filter
        cc = {k: np.asarray(plain(c[k]))[rows] for k in b.columns}
        cc[INDEX] = draw[rows]
        if b.add_periods:
            cc["out_period"] = self.periods.labels_for(cc[OUT_TIME])
            cc["in_period"] = self.periods.labels_for(cc[IN_TIME])
        for pre in b.preprocessors:
            with np.errstate(all="ignore"):
                v = pre.function(cc, None, len(rows), TableLookup(ctx), None, {})
            for name in pre.targets:
                cc[name] = np.broadcast_to(np.asarray(v[name]), (len(rows),)) if np.ndim(v[name]) == 0 \
                    else np.asarray(v[name])
        if self.filter_expr:
            frame = pd.DataFrame({k: cc[k] for k in b.filter_columns})
            keep = np.asarray(frame.eval(self.filter_expr), dtype=bool)
            rows, cc = rows[keep], {k: v[keep] for k, v in cc.items()}
            if not len(rows):
                return out

        alts = self.columns_of_lots(ctx, b, lots, lot_rows, full)

        # every chooser with every lot (chooser by chooser), as 1.x's interaction_simulate, a block of
        # choosers at a time
        m, k = len(rows), len(lots)
        orig_zone = np.asarray(plain(c[b.orig]))[rows]
        orig_pos, dest_pos = ctx.skim_positions(orig_zone), ctx.skim_positions(dest[rows])
        lot_pos = ctx.skim_positions(lots)
        terms_fn, coefs, _ = b.terms
        draw_channel = TEMP_CHANNEL if temp else channel
        chosen = np.empty(m, dtype=np.int64)
        failing = np.zeros(m, dtype=bool)
        traced = None
        if trace_label is not None and ctx.tracer is not None and channel == "tours":
            traced = set(ctx.tracer.targets("tours", ids[rows]).tolist())
        trace_rows: list = []
        per_block = max(1, LOT_ROWS // k)
        for start in range(0, m, per_block):
            sl = slice(start, min(m, start + per_block))
            mb = sl.stop - sl.start
            size = mb * k
            ci = {name: np.repeat(cc[base][sl], k) for name, base in b.chooser_terms.items()}
            for name in b.alt_terms:
                ci[name] = np.tile(alts[name], mb)
            zones = {"orig": np.repeat(orig_pos[sl], k), "dest": np.repeat(dest_pos[sl], k),
                     "lot": np.tile(lot_pos, mb)}
            period_labels = {p: np.repeat(np.asarray(cc[p][sl], dtype=object), k)
                             for p in ("out_period", "in_period") if p in cc}
            s = SkimLookup(ctx, self.periods, zones["orig"], zones["dest"], period_labels, wrappers=MODE_WRAPPERS,
                           zones=zones)
            s = ctx.engine.skim_reuse(s, [getattr(terms_fn, "_asim_source", None)])
            with np.errstate(all="ignore"):
                utils = ctx.engine.interaction_utilities(FormulaValues(terms_fn, ci, size, None, s), coefs, size)
            del ci, zones, s
            u = np.asarray(utils).reshape(mb, k)
            choice = ctx.choose(u, draw_channel, draw[rows[sl]], shift=self.shift)
            block_chosen = lots[choice.positions].astype(np.int64)  # (failed choices' rows go: any lot)
            none = choice.bad & (u <= UTIL_MIN).all(axis=1)
            block_chosen[none] = -1
            failing[sl] = choice.bad & ~(none & self.allow_zero_probs)
            chosen[sl] = block_chosen
            if traced:
                for r in range(mb):
                    if ids[rows][sl.start + r] in traced:
                        trace_rows.append([ids[rows][sl.start + r]] + list(u[r]) + list(choice.probs[r])
                                          + [choice.rands[r, 0], block_chosen[r]])
            del utils, u, choice
        if temp:
            ctx.random.drop(TEMP_CHANNEL)
        if failing.any():  # 1.x: skipped with their households (skip_failed_choices), or the step stops
            message = (f"{ctx.step}: park-and-ride lot choice: choosers with no usable probabilities "
                       f"(IDs {draw[rows][failing][:5].tolist()}); ALLOW_ZERO_PROBS gives -1 to those with all zero")
            if "household_id" in c:
                ctx.failed_choices(message, household_ids=np.asarray(plain(c["household_id"]))[rows][failing])
            else:
                ctx.failed_choices(message, table=channel, ids=ids[rows][failing])
        out[rows] = chosen
        if trace_rows:
            header = ["id"] + [f"utility_{z}" for z in lots] + [f"probability_{z}" for z in lots] + \
                     ["random_draw", "lot"]
            ctx.tracer.write(ctx.step, trace_label, header, trace_rows)
        return out


class ParkAndRideCapacity:
    """
    1.x's ParkAndRideCapacity (abm/models/util/park_and_ride_capacity.py):
    lot occupancy while tour mode choice runs again for the tours at full
    lots. ``set_choices`` adds an iteration's park-and-ride tours
    (``PARK_AND_RIDE_MODES``) to the lots; ``select_new_choosers`` finds the
    lots at least ``ACCEPTED_TOLERANCE`` full and, of this iteration's tours
    at lots over capacity, the ones to choose again (``latest``: the latest
    departures, as many as the lot is over; ``random``: each with chance
    (occupancy - capacity) / occupancy, a draw from the tour's stream), and
    takes them off the lots. Capacity: ``ceil(spaces * sample rate)`` (the
    households' most common ``sample_rate``).

    In worker processes, the tours at the lots are every process's
    (``ctx.processes.gather``), so every process counts the same occupancy.
    """

    def __init__(self, lc: LotChoice, ctx: StepContext):
        self.lc = lc
        self.zones = np.asarray(ctx.ids("land_use"))
        spaces = np.asarray(plain(ctx.column("land_use", lc.spaces)), dtype=np.float64)
        rates = pd.Series(np.asarray(plain(ctx.column("households", "sample_rate"))))
        rate = float(rates.mode().iloc[0])
        cap = np.ceil(spaces * rate)
        self.capacity = np.nan_to_num(np.clip(cap, 0, None), nan=0).astype(np.int64)
        self.occupancy = np.zeros(len(self.zones), dtype=np.int64)
        self.iteration = 0
        self.capacitated = self.zones[:0]
        self._zone_index = pd.Index(self.zones)
        self._snapshot = None
        if not lc.pnr_modes:
            raise ValueError(f"{lc.settings_file}: PARK_AND_RIDE_MODES must be set")

    def _counts(self, lots) -> np.ndarray:
        pos = self._zone_index.get_indexer(np.asarray(lots, dtype=np.int64))
        return np.bincount(pos[pos >= 0], minlength=len(self.zones)).astype(np.int64)

    def set_choices(self, ctx: StepContext, tour_ids, modes, lots, starts) -> None:
        """This iteration's tours (this process's), their modes, lots and departure times."""
        keep = np.isin(np.asarray(modes, dtype=object), list(self.lc.pnr_modes))
        rows = np.column_stack([np.asarray(tour_ids, dtype=np.int64)[keep],
                                np.asarray(lots, dtype=np.int64)[keep],
                                np.asarray(starts, dtype=np.int64)[keep]]).reshape(-1, 3)
        if ctx.processes.count > 1:
            rows = ctx.processes.gather("pnr_choices", rows)
            rows = rows[rows[:, 1] > 0]  # 1.x's shared arrays: zero means an empty slot
        self.synced = rows
        self.occupancy += self._counts(rows[:, 1])

    def select_new_choosers(self, ctx: StepContext, local_ids, trace_dir: Path | None = None) -> np.ndarray:
        """Which of this process's tours (``local_ids``, this iteration's) choose again (a mask)."""
        local_ids = np.asarray(local_ids, dtype=np.int64)
        self._capacitated(trace_dir)
        synced = self.synced
        in_cap = synced[np.isin(synced[:, 1], self.capacitated)]
        if not len(in_cap):
            return np.zeros(len(local_ids), dtype=bool)
        over = self.occupancy - self.capacity
        zone_pos = self._zone_index.get_indexer(in_cap[:, 1])
        if self.lc.strategy == "latest":
            # by lot, latest departure first (then tour ID): as many as the lot is over capacity
            order = np.lexsort((in_cap[:, 0], -in_cap[:, 2], in_cap[:, 1]))
            lot_sorted = in_cap[order, 1]
            first = np.r_[0, np.flatnonzero(lot_sorted[1:] != lot_sorted[:-1]) + 1]
            number = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)])) + 1
            limit = over[zone_pos[order]]
            selected = in_cap[order][(limit > 0) & (number <= limit)]
        else:
            occ = self.occupancy.astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = np.clip((occ - self.capacity) / occ, 0, 1)
            local = in_cap[np.isin(in_cap[:, 0], local_ids)]
            r = np.nan_to_num(rate[self._zone_index.get_indexer(local[:, 1])], nan=0.0)
            if len(local):
                # 1.x: logit.make_choices on [1 - rate, rate], each tour's next random number
                probs = np.column_stack([1 - r, r])
                pick = ctx.engine.choose(probs, ctx.random.uniform("tours", local[:, 0])) == 1
                selected = local[pick]
            else:
                selected = local
            if ctx.processes.count > 1:
                selected = ctx.processes.gather("pnr_reselected", selected.reshape(-1, 3))
                selected = selected[selected[:, 1] > 0]
        self.occupancy -= self._counts(selected[:, 1])
        return np.isin(local_ids, selected[:, 0])

    def _capacitated(self, trace_dir: Path | None) -> None:
        """1.x's determine_capacitated_pnr_zones, and its capacity snapshot trace file."""
        cap, occ = self.capacity, self.occupancy
        mask = (cap > 0) & (occ >= np.ceil(cap * self.lc.tolerance))
        self.capacitated = self.zones[mask]
        df = pd.DataFrame({"pnr_capacity": cap, "pnr_occupancy": occ}, index=pd.Index(self.zones, name="zone_id"))
        with np.errstate(divide="ignore", invalid="ignore"):
            df["pct_utilized"] = np.where(df.pnr_capacity > 0, df.pnr_occupancy / df.pnr_capacity * 100,
                                          np.nan).round(2)
        df["over_by"] = (df.pnr_occupancy - df.pnr_capacity).clip(lower=0)
        df["capacitated"] = mask
        snap = df[df.pnr_capacity > 0].copy()
        snap.columns = df.columns + "_" + f"i{self.iteration}"
        snap.loc["Total"] = snap.sum(axis=0)
        self._snapshot = snap if self._snapshot is None else pd.concat([self._snapshot, snap], axis=1)
        if self.lc.trace_capacities and trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            self._snapshot.to_csv(trace_dir / f"pnr_capacity_snapshot_i{self.iteration}.csv")


def park_and_ride_lot_choice(configs_dirs: Sequence[str | Path], settings_file: str = SETTINGS_FILE,
                             name: str = STEP, column: str = LOT) -> Component:
    """
    1.x's park_and_ride_lot_choice step: a lot for every tour (tours merged
    with their person's columns), from the household's home zone to the
    tour's destination; ``pnr_zone_id`` on the tours, -1 for none.

    ``name`` and ``column``: the same model as another step, e.g. a region's
    drop-off lot choice that calls 1.x's ``run_park_and_ride_lot_choice``
    with its own settings file and writes its own column. The step's name
    decides its random numbers, as in 1.x.
    """
    lc = LotChoice(configs_dirs, settings_file, name=name)
    resolved: dict = {}

    def resolve_needs(available: Mapping[str, set[str]]) -> Needs:
        view_cols = VIEW.columns(available)
        b = lc.bind(view_cols, available, "home_zone_id", "destination")
        needs = {t: set(c) for t, c in VIEW.resolve(b.columns, available).items()}
        needs.setdefault("land_use", set()).update(b.land_use)
        for t, col in b.tables:
            needs.setdefault(t, set()).add(col)
        if b.skims:
            needs[SKIMS] = set(b.skims)
        resolved.update(bound=b, view_needs={t: sorted(c) for t, c in VIEW.resolve(b.columns, available).items()})
        resolved["needs"] = {t: sorted(c) for t, c in needs.items()}
        return resolved["needs"]

    def run(ctx: StepContext):
        ids = ctx.ids("tours")
        cols = VIEW.gather(ctx, resolved["view_needs"])
        lots = lc.choose(ctx, resolved["bound"], cols, ids, "tours", trace_label="choices")
        return {"tours": {column: lots}}

    return Component(
        name=name,
        run=run,
        provides={"tours": [column]},
        resolve_needs=resolve_needs,
        description="park-and-ride lot choice: a lot (land use zone with spaces) for every tour",
        info={"lot_choice": lc, "resolved": resolved, "chooser_table": "tours", "trace_table": "tours"},
    )
