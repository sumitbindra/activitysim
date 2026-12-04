"""
Trip purpose: the purpose of each trip's destination (1.x:
``abm/models/trip_purpose.py``).

As 1.x:

* the last outbound trip of a tour goes to the tour's primary purpose; the
  last inbound trip goes home (``work`` for at-work subtours, back to work);
* every other trip (an intermediate stop) draws its purpose from
  ``trip_purpose_probs.csv``: the row matching the trip on
  ``probs_join_cols`` (by default the tour's primary purpose, the direction
  and the person type) and, with ``use_depart_time``, whose departure range
  holds the tour's start (MTC's preprocessor gives the trips the tour's
  ``start`` and the person's ``person_type``). Each row's probabilities are
  divided by their sum; one draw per trip;
* ``trips.purpose`` is a category with the primary purposes' categories,
  'home' added if it isn't one.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..component import Component, MissingInputError, StepContext
from ..spec.legacy import find_config_file, load_global_constants, load_top_settings, read_settings
from ..spec.translate import INDEX
from . import annotate
from .runtime import TableLookup, plain

STEP = "trip_purpose"
CHANNEL = "trips"
JOIN_COLUMNS = ["primary_purpose", "outbound", "person_type"]  # 1.x's default probs_join_cols
TRIP_COLUMNS = ["primary_purpose", "trip_num", "trip_count", "outbound"]


def trip_purpose(configs_dirs: Sequence[str | Path], settings_file: str = "trip_purpose.yaml") -> Component:
    return trip_purpose_model(configs_dirs, settings_file).component


def trip_purpose_model(configs_dirs: Sequence[str | Path], settings_file: str = "trip_purpose.yaml") -> SimpleNamespace:
    """
    The trip purpose step (``component``) and the purposes of given trips
    (``purposes``, 1.x's ``run_trip_purpose``), which trip_purpose_and_destination
    runs again for failed trips. ``purposes`` uses what the component's
    ``resolve_needs`` worked out: call that first.
    """
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    join_cols = list(settings.get("probs_join_cols") or JOIN_COLUMNS)
    use_depart_time = settings.get("use_depart_time", True)
    probs_spec = pd.read_csv(find_config_file(configs_dirs, settings.get("PROBS_SPEC", "trip_purpose_probs.csv")),
                             comment="#")
    non_purpose = join_cols + (["depart_range_start", "depart_range_end"] if use_depart_time else [])
    missing = [c for c in non_purpose if c not in probs_spec.columns]
    if missing:
        raise ValueError(f"{settings_file}: the probabilities table lacks {missing}")
    purpose_cols = [c for c in probs_spec.columns if c not in non_purpose]
    # 1.x divides each row by its sum first
    probs_spec[purpose_cols] = probs_spec[purpose_cols].div(probs_spec[purpose_cols].sum(axis=1), axis=0)

    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    pre_spec, pre_tables = annotate.load_preprocessor(configs_dirs, settings.get("preprocessor"), constants, top,
                                                      STEP, "preprocessor")
    annotations = annotate.legacy_annotations(configs_dirs, settings, top, STEP)
    resolved: dict = {}

    def resolve_needs(available):
        trip_cols = set(available.get("trips", set()))
        if not trip_cols:
            raise MissingInputError("needs the trips table")
        needs: dict[str, set[str]] = {"trips": set(TRIP_COLUMNS)}
        targets: set[str] = set()
        bound = None
        if pre_spec is not None:
            bound = pre_spec.bind(trip_cols, {t: available.get(t, set()) for t in pre_tables})
            if bound.n_random or bound.skim_uses():
                raise NotImplementedError(f"{STEP}: preprocessor with random draws or skims")
            targets = set(bound.targets)
            needs["trips"] |= bound.columns_used() - {INDEX}
            for t, c in bound.tables_used():
                needs.setdefault(t, set()).add(c)
        wanted = (set(join_cols) | ({"start"} if use_depart_time else set())) - targets
        missing = sorted(wanted - trip_cols)
        if missing:
            raise MissingInputError(f"trips lack {missing} (made by neither the trips table nor the preprocessor)")
        needs["trips"] |= wanted
        # school escorting: the escort model's trips keep its purposes (1.x: split_out_school_escorting_trips)
        resolved["escort"] = "school_escort_trips" in available
        if resolved["escort"]:
            if "purpose" not in available["school_escort_trips"]:
                raise MissingInputError("school escorting: school_escort_trips lacks purpose")
            needs["school_escort_trips"] = {"purpose"}
        bound_ann, ann_needs, _ = annotate.bind(annotations, available, {"trips": {"purpose"}})
        for t, c in ann_needs.items():
            needs[t] = needs.get(t, set()) | set(c)
        resolved.update(bound=bound, annotations=bound_ann)
        return {t: sorted(c) for t, c in needs.items()}

    def run(ctx: StepContext):
        ids = ctx.ids("trips")
        primary = ctx.column("trips", "primary_purpose")
        primary = primary if isinstance(primary, pd.Categorical) else pd.Categorical(np.asarray(primary, dtype=object))
        given_primary = primary
        escort = (np.isin(ids, ctx.ids("school_escort_trips")) if resolved["escort"]
                  else np.zeros(len(ids), dtype=bool))
        if "home" not in primary.categories:
            primary = primary.add_categories(["home"])
        trip_num = np.asarray(ctx.column("trips", "trip_num"))
        trip_count = np.asarray(ctx.column("trips", "trip_count"))
        outbound = np.asarray(ctx.column("trips", "outbound")).astype(bool)
        last = (trip_num == trip_count) & ~escort
        purpose = np.asarray(primary.astype(object), dtype=object).copy()
        back = last & ~outbound
        purpose[back] = np.where(purpose[back] == "atwork", "work", "home")

        rows = np.flatnonzero(~last & ~escort)  # intermediate trips: drawn
        if len(rows):
            cols = {c: np.asarray(plain(ctx.column("trips", c)))[rows] for c in resolved_columns(ctx)}
            cols["primary_purpose"] = np.asarray(primary.astype(object), dtype=object)[rows]
            purpose[rows] = draw(ctx, ids[rows], cols)

        categories = list(primary.categories) + [p for p in purpose_cols if p not in primary.categories]
        # 1.x adds 'home' to the trips' primary purpose categories (in place), if it isn't one
        made = {"trips": {"purpose": pd.Categorical(purpose, categories=categories), "primary_purpose": primary}}
        if resolved["escort"]:
            made["trips"] = _with_escort_trips(ctx, ids, escort, made["trips"], given_primary)
        annotate.run(ctx, resolved["annotations"], made)
        return made

    def draw(ctx, ids, cols) -> np.ndarray:
        """1.x's choose_intermediate_trip_purpose: one draw per trip (``cols``: these trips' columns, the
        preprocessor's added; primary_purpose as text). Returns the purposes drawn."""
        bound = resolved["bound"]
        if bound is not None:
            c = {k: cols[k] for k in bound.columns_used() - {INDEX}}
            c[INDEX] = ids
            with np.errstate(all="ignore"):
                v = bound.function(c, None, len(ids), TableLookup(ctx), None, {})
            for target in bound.targets:
                cols[target] = annotate._update(cols.get(target), np.asarray(v[target]))
        probs = chooser_probs(ids, cols, probs_spec, join_cols, purpose_cols, use_depart_time)
        rands = ctx.random.uniform(CHANNEL, ids)
        return np.asarray(purpose_cols, dtype=object)[ctx.engine.choose(probs, rands)]

    def purposes(ctx, trips: pd.DataFrame) -> pd.Series:
        """
        1.x's run_trip_purpose on these trips (every one of them; school
        escort trips are not set apart): the last outbound trips get their
        primary purpose, the last inbound ones home (work from at-work
        subtours), the others a draw. Returned as 1.x does: the three parts,
        in that order, one after the other (pd.concat), so the type is 1.x's
        (a category of the primary purposes with 'home', or text when the
        draws add purposes).
        """
        primary = trips["primary_purpose"]
        if not isinstance(primary.dtype, pd.CategoricalDtype):
            primary = primary.astype("category")
        if "home" not in primary.cat.categories:
            primary = primary.cat.add_categories(["home"])
        last = (trips["trip_num"] == trips["trip_count"]).to_numpy()
        outbound = trips["outbound"].to_numpy().astype(bool)
        back = primary[last & ~outbound]
        parts = [primary[last & outbound],
                 pd.Series(np.where(back == "atwork", "work", "home"), index=back.index).astype(primary.dtype)]
        rows = np.flatnonzero(~last)
        if len(rows):
            cols = {c: np.asarray(plain(trips[c].to_numpy()))[rows] for c in trips.columns if c != "primary_purpose"}
            cols["primary_purpose"] = np.asarray(primary.astype(object), dtype=object)[rows]
            drawn = draw(ctx, trips.index.to_numpy()[rows], cols)
            known = list(primary.cat.categories)
            dtype = pd.CategoricalDtype(known + [p for p in purpose_cols if p not in known], ordered=primary.cat.ordered)
            parts.append(pd.Series(drawn, index=trips.index[rows]).astype(dtype))
        return pd.concat(parts)

    def resolved_columns(ctx):
        return [c for c in ctx.declared("trips") if c != "primary_purpose"]

    component = Component(
        STEP, run, provides={"trips": ["purpose", "primary_purpose"]}, resolve_needs=resolve_needs,
        description=f"trip purposes: last trips by rule, intermediate stops drawn from {len(probs_spec)} "
                    f"probability rows ({len(purpose_cols)} purposes)",
        info={"trace_table": "trips", "probs_spec": probs_spec, "purpose_columns": purpose_cols},
    )
    return SimpleNamespace(component=component, purposes=purposes)


def _with_escort_trips(ctx: StepContext, ids, escort, modelled: dict, given_primary) -> dict:
    """
    1.x with school escorting: the trips not from the escort model get the purposes worked out (their
    primary purpose with 'home' added), the escort model's trips its purposes (and their primary
    purpose as it was); the two parts are put together again as 1.x does (pd.concat, then the trips'
    order), so the columns' types are 1.x's too (categories that differ make plain text).
    """
    escort_purpose = pd.Series(ctx.column("school_escort_trips", "purpose"), index=ctx.ids("school_escort_trips"))
    a = pd.DataFrame({"purpose": modelled["purpose"][~escort], "primary_purpose": modelled["primary_purpose"][~escort]},
                     index=pd.Index(ids[~escort]))
    b = pd.DataFrame({"purpose": escort_purpose.reindex(ids[escort]).array,
                      "primary_purpose": given_primary[escort]}, index=pd.Index(ids[escort]))
    both = pd.concat([a, b]).reindex(ids)
    if both.purpose.isna().any():
        raise ValueError(f"{STEP}: trips without a purpose, e.g. {ids[both.purpose.isna().to_numpy()][:5].tolist()}")
    return {c: (both[c].array if isinstance(both[c].dtype, pd.CategoricalDtype) else both[c].to_numpy())
            for c in ("purpose", "primary_purpose")}


def chooser_probs(trip_ids, cols, probs_spec, join_cols, purpose_cols, use_depart_time) -> np.ndarray:
    """
    Each trip's probabilities: its row of the table, joined as 1.x joins them
    (a left merge on the join columns, then the row whose departure range
    holds the tour's start). Every trip must match exactly one row.
    """
    trips = pd.DataFrame({c: cols[c] for c in join_cols}, index=pd.Index(trip_ids, name="trip_id"))
    if use_depart_time:
        trips["start"] = cols["start"]
    choosers = pd.merge(trips.reset_index(), probs_spec, on=join_cols, how="left").set_index("trip_id")
    if use_depart_time:
        match = (choosers.start >= choosers["depart_range_start"]) & (choosers.start <= choosers["depart_range_end"])
        choosers = choosers[match]
    if not choosers.index.equals(trips.index):
        unmatched = trips.index[~trips.index.isin(choosers.index)]
        raise ValueError(f"{STEP}: {len(unmatched)} trips match no row (or several) of the probabilities on "
                         f"{join_cols}{' and the departure range' if use_depart_time else ''}, "
                         f"e.g. {unmatched[:5].tolist()}")
    return choosers[purpose_cols].to_numpy(dtype=np.float64)
