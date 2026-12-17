"""
Parking location: where auto trips park, when they may park away from
their destination (1.x: ``abm/models/parking_location_choice.py``; SANDAG
runs it).

As 1.x:

* the trips are 1.x's ``trips_merged`` (each trip with its tour's other
  columns); their departure period for skims is ``TRIP_DEPARTURE_PERIOD``,
  or, when that column holds time bins rather than skim periods, the skim
  period of its bin (1.x: ``trip_period``); the preprocessor runs on every
  trip;
* the trips whose ``CHOOSER_FILTER_COLUMN_NAME`` is true choose, by
  ``CHOOSER_SEGMENT_COLUMN_NAME`` (each segment its spec column; terms whose
  coefficient there is 0 left out, as 1.x), among every land use zone whose
  ``ALTERNATIVE_FILTER_COLUMN_NAME`` is true, with skims from the trip's
  origin, destination and the parking zone (``od``/``do``/``op``/``pd``
  skims, and by period ``odt``/``dot``/``opt``/``pdt``); a trip with no
  zone of non-zero probability gets -1 (1.x drops it, then fills -1);
* ``trips.<ALT_DEST_COL_NAME>`` (default ``parking_zone``): the zone, -1
  for every other trip.

Random draws: one per choosing trip, on the trips' stream.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, MissingInputError, StepContext
from ..logit import FormulaValues
from ..skims import time_periods_from_settings
from ..spec.definition import InteractionModelDefinition
from ..spec.legacy import (
    find_config_file,
    load_global_constants,
    load_interaction_model,
    load_top_settings,
    read_settings,
)
from ..spec.translate import INDEX
from . import annotate
from .runtime import TableLookup, plain
from .simple_choice import ChooserView
from .tour_mode_choice import SkimLookup

STEP = "parking_location"
NO_ZONE = -1
PERIOD = "trip_period"
# 1.x's wrap_skims: roles o (trip origin), d (trip destination), p (the parking zone); (from, to, period)
WRAPPERS = {"odt_skims": ("o", "d", PERIOD), "dot_skims": ("d", "o", PERIOD), "opt_skims": ("o", "p", PERIOD),
            "pdt_skims": ("p", "d", PERIOD), "od_skims": ("o", "d", None), "do_skims": ("d", "o", None),
            "op_skims": ("o", "p", None), "pd_skims": ("p", "d", None)}
TRIPS_MERGED = ChooserView("trips", [("tours", "tour_id")])  # 1.x's trips_merged


def _without_zero_terms(d: InteractionModelDefinition) -> InteractionModelDefinition:
    """1.x's get_spec_for_segment: the rows whose coefficient cell is 0 left out before anything is evaluated."""
    def zero(cell):
        try:
            return float(cell) == 0
        except ValueError:
            return False
    data = d.model_dump()
    data["terms"] = [t for t in data["terms"] if not zero(t["coefficient"])]
    return InteractionModelDefinition.model_validate(data)


def parking_location(configs_dirs: Sequence[str | Path], settings_file: str = "parking_location_choice.yaml",
                     max_rows: int = 2_000_000) -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = dict(read_settings(configs_dirs, settings_file))
    top = load_top_settings(configs_dirs)
    if "PREPROCESSOR" in settings and "preprocessor" not in settings:  # 1.x's deprecated name
        settings["preprocessor"] = settings["PREPROCESSOR"]
    unsupported = [k for k in ("alts_preprocessor", "annotate_trips", "annotate_tours") if settings.get(k)]
    if top.get("want_dest_choice_sample_tables") and settings.get("DEST_CHOICE_SAMPLE_TABLE_NAME"):
        unsupported.append("saving the sample table")
    if unsupported:
        raise NotImplementedError(f"{settings_file}: not supported yet: {', '.join(unsupported)}")
    for key in ("CHOOSER_FILTER_COLUMN_NAME", "CHOOSER_SEGMENT_COLUMN_NAME", "ALTERNATIVE_FILTER_COLUMN_NAME",
                "SPECIFICATION"):
        if not settings.get(key):
            raise ValueError(f"{settings_file}: {key} is required")
    filter_col, segment_col = settings["CHOOSER_FILTER_COLUMN_NAME"], settings["CHOOSER_SEGMENT_COLUMN_NAME"]
    alt_filter, alt_col = settings["ALTERNATIVE_FILTER_COLUMN_NAME"], settings.get("ALT_DEST_COL_NAME", "parking_zone")
    depart_col = settings.get("TRIP_DEPARTURE_PERIOD", "stop_period")
    orig_col, dest_col = settings.get("TRIP_ORIGIN", "origin"), settings.get("TRIP_DESTINATION", "destination")
    periods = time_periods_from_settings(configs_dirs)
    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    constants.update(timeframe="trip", PARKING=alt_col)  # 1.x's locals
    spec_file = str(settings["SPECIFICATION"])
    segments = [c for c in pd.read_csv(find_config_file(configs_dirs, spec_file), comment="#").columns
                if c not in ("Label", "Description", "Expression")]
    models = {}
    for seg in segments:
        d = _without_zero_terms(load_interaction_model(configs_dirs, spec_file, settings.get("COEFFICIENTS"),
                                                       constants, name=f"{STEP}_{seg}", value_column=seg,
                                                       skim_accessors=list(WRAPPERS)))
        models[seg] = (d, *d.utility_terms())
    pre_spec, pre_tables = annotate.load_preprocessor(configs_dirs, settings.get("preprocessor"), constants, top, STEP,
                                                      "preprocessor")
    resolved: dict = {}

    def resolve_needs(available):
        view_cols = TRIPS_MERGED.columns(available)
        for c in (orig_col, dest_col, depart_col, "tour_id"):
            if c not in view_cols:
                raise MissingInputError(f"trips_merged lacks '{c}'")
        if alt_filter not in available.get("land_use", set()):
            raise MissingInputError(f"land_use lacks '{alt_filter}' (ALTERNATIVE_FILTER_COLUMN_NAME)")
        land_cols = set(available["land_use"])
        wanted = {orig_col, dest_col, depart_col}
        needs: dict[str, set[str]] = {"land_use": {alt_filter}}
        targets: set[str] = set()
        bound = None
        if pre_spec is not None:
            bound = pre_spec.bind(view_cols | {PERIOD}, {t: available.get(t, set()) for t in pre_tables})
            if bound.n_random or bound.skim_uses():
                raise NotImplementedError(f"{STEP}: preprocessor with random draws or skims")
            targets = set(bound.targets)
            wanted |= bound.columns_used() - {INDEX, PERIOD}
            for t, c in bound.tables_used():
                needs.setdefault(t, set()).add(c)
        resolved["pre"] = bound
        for c in (filter_col, segment_col):
            if c not in targets and c not in view_cols:
                raise MissingInputError(f"trips lack '{c}' (and the preprocessor doesn't make it)")
            if c not in targets:
                wanted.add(c)
        skims: set[str] = set()
        alt_used: set[str] = set()
        for d, _, _, _ in models.values():
            for c in d.columns_used() - {INDEX, alt_col}:
                if c in land_cols:  # 1.x: the alternative's column (land use) wins over the trip's
                    alt_used.add(c)
                elif c.endswith("_chooser") and c[:-len("_chooser")] in land_cols:
                    wanted.add(c[:-len("_chooser")])
                elif c not in targets and c != PERIOD:
                    if c not in view_cols:
                        raise MissingInputError(f"{STEP}: the spec reads '{c}', which neither the trips "
                                                f"(trips_merged) nor the land use have")
                    wanted.add(c)
            for accessor, key, how in d.skim_uses():
                if how != "get":
                    raise NotImplementedError(f"{STEP}: {accessor}.{how}() is not supported")
                skims |= {key} if WRAPPERS[accessor][2] is None else {f"{key}__{p}" for p in periods.unique_labels}
        needs["land_use"] |= alt_used
        resolved["alt_used"] = sorted(alt_used)
        resolved["view_needs"] = TRIPS_MERGED.resolve(wanted, available)
        for t, c in resolved["view_needs"].items():
            needs[t] = needs.get(t, set()) | set(c)
        if skims:
            needs[SKIMS] = skims
        return {t: sorted(c) for t, c in needs.items()}

    def run(ctx: StepContext):
        ids = ctx.ids("trips")
        n = len(ids)
        cols = dict(TRIPS_MERGED.gather(ctx, resolved["view_needs"]))
        depart = np.asarray(plain(cols[depart_col]))
        # 1.x: time bins, not skim periods: each bin's skim period instead
        cols[PERIOD] = periods.labels_for(depart) if n and depart.max() > len(periods.unique_labels) else depart
        bound = resolved["pre"]
        if bound is not None and n:
            c = {k: np.asarray(plain(cols[k])) for k in bound.columns_used() - {INDEX}}
            c[INDEX] = ids
            with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
                v = bound.function(c, None, n, TableLookup(ctx), None, {})
            for target in bound.targets:
                cols[target] = annotate._update(cols.get(target), np.asarray(v[target]))
        zones = np.asarray(ctx.ids("land_use"))
        is_alt = np.asarray(plain(ctx.column("land_use", alt_filter))).astype(bool)
        alt_zones = zones[is_alt]
        alt_values = {c: np.asarray(plain(ctx.column("land_use", c)))[is_alt] for c in resolved["alt_used"]}
        alt_pos = ctx.skim_positions(alt_zones)
        n_alts = len(alt_zones)
        out = np.full(n, NO_ZONE, dtype=np.int64)
        choosing = np.flatnonzero(np.asarray(plain(cols[filter_col]), dtype=object) == True)  # noqa: E712
        choosing = choosing[np.argsort(ids[choosing], kind="stable")]  # 1.x sorts the choosers by trip ID
        seg_values = np.asarray(plain(cols[segment_col]), dtype=object)
        for seg in sorted(set(seg_values[choosing])):  # 1.x: groupby on the segment column
            if seg not in models:
                raise ValueError(f"{STEP}: no spec column for parking segment '{seg}'")
            d, terms_fn, coefs, _ = models[seg]
            used = d.columns_used()
            rows_seg = choosing[seg_values[choosing] == seg]
            per_batch = max(1, max_rows // max(1, n_alts))
            for b in range(0, len(rows_seg), per_batch):
                rows = rows_seg[b:b + per_batch]
                m = len(rows) * n_alts
                rep = np.repeat(rows, n_alts)
                c = {alt_col: np.tile(alt_zones, len(rows))}
                for name, values in alt_values.items():
                    c[name] = np.tile(values, len(rows))
                for name, values in cols.items():
                    key = f"{name}_chooser" if name in alt_values or name == alt_col else name
                    if key in used or name in used:
                        c[key] = np.asarray(values)[rep] if np.ndim(values) else values
                s = SkimLookup(ctx, periods, ctx.skim_positions(np.asarray(cols[orig_col])[rep]),
                               ctx.skim_positions(np.asarray(cols[dest_col])[rep]),
                               {PERIOD: np.asarray(cols[PERIOD], dtype=object)[rep]} if any(
                                   WRAPPERS[a][2] for a, _, _ in d.skim_uses()) else {},
                               wrappers=WRAPPERS,
                               zones={"o": ctx.skim_positions(np.asarray(cols[orig_col])[rep]),
                                      "d": ctx.skim_positions(np.asarray(cols[dest_col])[rep]),
                                      "p": np.tile(alt_pos, len(rows))})
                with np.errstate(divide="ignore", invalid="ignore"):
                    utils = ctx.engine.interaction_utilities(FormulaValues(terms_fn, c, m, None, s), coefs, m)
                utils = np.asarray(utils, dtype=np.float64).reshape(len(rows), n_alts)
                probs, bad = ctx.engine.probabilities(utils, shift=False)  # 1.x: zero probabilities allowed
                rands = ctx.random.uniform("trips", ids[rows])  # 1.x draws for every chooser
                positions = ctx.engine.choose(np.where(bad[:, None], 0.0, probs), rands)
                # a trip without a choice has position -99: its zone isn't looked up (out of range if fewer
                # than 99 parking zones)
                out[rows] = np.where(bad, NO_ZONE, alt_zones[np.where(bad, 0, positions)])
        return {"trips": {alt_col: out}}

    return Component(
        STEP, run, provides={"trips": [alt_col]}, resolve_needs=resolve_needs,
        description=f"parking location: {len(segments)} segments, every parking zone",
        info={"generated_source": "\n\n".join(m[3] for m in models.values()), "trace_table": "trips"},
    )
