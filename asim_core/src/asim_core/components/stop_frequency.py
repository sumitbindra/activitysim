"""
Stop frequency: how many stops each tour makes on its way out and on its
way back, and the trips that follow (1.x: ``abm/models/stop_frequency.py``
and ``util/trip.py``'s ``initialize_from_tours``).

As 1.x:

1. **Choosers**: every tour with its person (1.x's ``tours_merged``: the
   tours joined with ``persons_merged``, the tour's own column winning),
   annotated by the preprocessor. MTC's works out ``primary_purpose`` (the
   tour type; ``univ`` for a university student's school tour; ``atwork``
   for at-work subtours), the tour's distance (``od_skims``, origin to
   destination), household counts by person type, and the tour's and
   household's counts by purpose.
2. **One model per segment** (``SPEC_SEGMENTS``, by ``SEGMENT_COL``), each
   with its own spec and coefficients, and its own alternatives (the spec's
   columns; when segments differ, ``stop_frequency`` is typed as 1.x leaves
   it: a category of the choices made); one draw per tour.
3. ``tours.stop_frequency`` (``'1out_2in'``, ...) and ``tours.primary_purpose``.
4. **The trips table**: for each tour, ``out + 1`` outbound trips and
   ``in + 1`` inbound ones (``stop_frequency_alternatives.csv``), numbered
   within each direction; outbound trips go from the tour's origin to its
   destination, inbound ones back. 1.x's trip ID: ``tour_id × 2 × (most
   trips per leg) + trip number`` (inbound trips numbered after the
   outbound ones).
5. **School escorting** (when the ``school_escort_trips`` table exists, as
   1.x's ``merge_school_escort_trips_into_pipeline``): the half-tours with
   school escorting lose their stops, and the school escort model's trips
   take their place; the trips are numbered again, get new trip IDs, and
   ``tours.stop_frequency`` is worked out again from them. The escort trips
   table gets the new trip IDs.

With day_state.yaml's ``FEASIBLE_ONLY`` and ``MINUTES_PER_STOP``, a tour is
offered only the numbers of stops its time allows (``stop_counts``), the tours
choosing in the order of each person's day; otherwise as 1.x.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, MissingInputError, StepContext
from ..day_state import IN_ROUND, load as load_day_state
from ..logit import FormulaValues
from ..skims import time_periods_from_settings
from ..spec.legacy import find_config_file, load_choice_model, load_global_constants, load_top_settings, read_settings
from ..spec.translate import INDEX
from ..store import Table
from . import annotate
from .runtime import TableLookup, WrappedSkims, plain
from .simple_choice import ChooserView

logger = logging.getLogger("asim_core.stop_frequency")
STEP = "stop_frequency"
CHANNEL = "tours"
VIEW = ChooserView("tours", [  # 1.x's tours_merged: tours joined with persons_merged
    ("persons", "person_id"),
    ("households", "household_id"),
    ("land_use", "home_zone_id"),
    ("accessibility", "home_zone_id"),
])
TOUR_COLUMNS = ["person_id", "household_id", "origin", "destination"]
TRIP_COLUMNS = ["person_id", "household_id", "primary_purpose", "trip_num", "outbound", "trip_count",
                "destination", "origin", "failed", "tour_id"]
DEFAULT_MAX_TRIPS_PER_LEG = 4  # 1.x's default
ESCORT_TRIP_COLUMNS = ["escort_participants", "school_escort_direction"]  # added to trips by school escorting
ESCORT_TOUR_COLUMNS = ["school_esc_outbound", "school_esc_inbound"]
ESCORTING = ["pure_escort", "ride_share"]  # their half-tours' stops are the escort trips'
FIT_TOUR_COLUMNS = ["person_id", "tour_category", "origin", "destination", "start", "end"]


def stop_frequency(configs_dirs: Sequence[str | Path], settings_file: str = "stop_frequency.yaml") -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    if settings.get("LOGIT_TYPE", "MNL") != "MNL":
        raise NotImplementedError(f"{settings_file}: only multinomial stop frequency models are supported")
    segment_col = settings.get("SEGMENT_COL", "primary_purpose")
    if not settings.get("SPEC_SEGMENTS"):
        raise NotImplementedError(f"{settings_file}: needs SPEC_SEGMENTS (as 1.x does)")
    handled = ["preprocessor", "annotate_tours", "annotate_persons", "annotate_households", "annotate_trips"]
    segments = []
    for seg in settings["SPEC_SEGMENTS"]:
        if segment_col not in seg:
            raise ValueError(f"{settings_file}: a SPEC_SEGMENTS entry lacks {segment_col}")
        d = load_choice_model(configs_dirs, settings_file, name=f"{STEP}_{seg[segment_col]}", handled=handled,
                              overrides={"SPEC": seg["SPEC"], "COEFFICIENTS": seg["COEFFICIENTS"]})
        coef = d.coefficient_matrix()
        keep = ~(coef == 0).all(axis=1)  # 1.x skips terms whose coefficients are all zero
        terms_fn, source = d.utility_function(keep)
        segments.append((seg[segment_col], d, coef[keep], terms_fn, source, d.columns_used(keep)))
    # each segment chooses among its own spec's alternatives (1.x names its choices by its spec's columns)
    alternatives = list(dict.fromkeys(a for _, d, *_ in segments for a in d.alternatives))
    shift = not top.get("skip_failed_choices", True)

    alts = pd.read_csv(find_config_file(configs_dirs, "stop_frequency_alternatives.csv"), comment="#")
    alts = alts.set_index("alt")
    if "out" not in alts.columns or "in" not in alts.columns:
        raise ValueError("stop_frequency_alternatives.csv needs 'out' and 'in' columns")
    missing = [a for a in alternatives if a not in alts.index]
    if missing:
        raise ValueError(f"stop_frequency_alternatives.csv lacks the spec's alternatives {missing}")
    max_trips = max_trips_per_leg(settings, alts)

    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    constants["network_los"] = time_periods_from_settings(configs_dirs)  # skim_time_period_label
    pre_spec, pre_tables = annotate.load_preprocessor(configs_dirs, settings.get("preprocessor"), constants, top,
                                                      STEP, "preprocessor", skim_accessors=["od_skims"])
    annotations = annotate.legacy_annotations(configs_dirs, settings, top, STEP)
    day = load_day_state(configs_dirs)  # day_state.yaml: only the numbers of stops the tour has time for
    fit_day = day is not None and day.feasible_only and day.minutes_per_stop is not None
    resolved: dict = {}

    def resolve_needs(available):
        tour_cols = set(available.get("tours", set()))
        missing = [c for c in TOUR_COLUMNS + ["tour_type"] if c not in tour_cols]
        if missing:
            raise MissingInputError(f"tours lack {missing}")
        df_cols = VIEW.columns(available)
        wanted = set(TOUR_COLUMNS)
        extra: dict[str, set[str]] = {}
        skims: set[str] = set()
        targets: set[str] = set()
        bound = None
        if pre_spec is not None:
            bound = pre_spec.bind(df_cols, {t: available.get(t, set()) for t in pre_tables})
            if bound.n_random:
                raise NotImplementedError(f"{STEP}: preprocessor with random draws")
            targets = set(bound.targets)
            wanted |= bound.columns_used() - {INDEX}
            for t, c in bound.tables_used():
                extra.setdefault(t, set()).add(c)
            for accessor, name, _ in bound.skim_uses():
                if accessor not in ("od_skims", "skim_dict"):
                    raise NotImplementedError(f"{STEP}: preprocessor skims '{accessor}'")
                skims.add(name)
        if segment_col not in targets:
            wanted.add(segment_col)
        for *_, columns in segments:
            wanted |= set(columns) - targets
        view_needs = VIEW.resolve(wanted, available)
        needs = {t: set(c) for t, c in view_needs.items()}
        for t, c in extra.items():
            needs[t] = needs.get(t, set()) | c
        needs["tours"] |= set(available["tours"])  # tours are copied whole into the new tours table
        resolved["escort"] = "school_escort_trips" in available
        trip_cols = set(TRIP_COLUMNS)
        if resolved["escort"]:
            lacking = [c for c in ESCORT_TOUR_COLUMNS if c not in tour_cols]
            if lacking:
                raise MissingInputError(f"school escorting: tours lack {lacking}")
            needs["school_escort_trips"] = set(available["school_escort_trips"])  # copied whole
            trip_cols |= set(ESCORT_TRIP_COLUMNS)
        made = {"tours": {"stop_frequency", "primary_purpose"} | tour_cols, "trips": trip_cols}
        bound_ann, ann_needs, _ = annotate.bind(annotations, available, made)
        for t, c in ann_needs.items():
            if t != "trips":
                needs[t] = needs.get(t, set()) | set(c)
        if fit_day:  # day_state.yaml MINUTES_PER_STOP
            lacking = [c for c in FIT_TOUR_COLUMNS if c not in tour_cols]
            if lacking:
                raise MissingInputError(f"MINUTES_PER_STOP: tours lack {lacking}")
            skims |= day.travel.skim_names()
            if "joint_tour_participants" in available:
                needs.setdefault("joint_tour_participants", set()).update({"tour_id", "person_id"})
        if skims:
            needs[SKIMS] = skims
        resolved.update(view_needs=view_needs, bound=bound, annotations=bound_ann)
        return {t: sorted(c) for t, c in needs.items()}

    def resolve_provides(available):
        tours = list(available.get("tours", []))
        provides = {"tours": tours + [c for c in ("stop_frequency", "primary_purpose") if c not in tours],
                    "trips": list(TRIP_COLUMNS)}
        if "school_escort_trips" in available:
            provides["trips"] += ESCORT_TRIP_COLUMNS
            escort = list(available["school_escort_trips"])
            provides["school_escort_trips"] = escort + [c for c in ("failed",) if c not in escort]
        for a in annotations:
            for target in a.spec.targets:
                if target not in provides.setdefault(a.table, []):
                    provides[a.table].append(target)
        return provides

    def stops_in_time(ctx: StepContext, tours: pd.DataFrame, first, segments_):
        """The tours' choices among the numbers of stops they have time for (``stop_counts``), in the order of each
        person's day, with 1.x's probabilities and draws. ``first``: what they chose among all of them."""
        from ..stop_counts import StopCountFit

        members = (pd.DataFrame({c: ctx.column("joint_tour_participants", c) for c in ("tour_id", "person_id")})
                   if ctx.has("joint_tour_participants") else None)
        escorted = None
        if resolved["escort"] and len(ctx.ids("school_escort_trips")):  # their ways have the escort trips' stops
            se = pd.DataFrame({c: np.asarray(plain(ctx.column("school_escort_trips", c)))
                               for c in ("tour_id", "outbound")})
            stops = se.groupby([se["tour_id"], se["outbound"].astype(bool)]).size() - 1
            escorted = pd.DataFrame(index=tours.index)
            for col, way, by in (("out", True, "school_esc_outbound"), ("in", False, "school_esc_inbound")):
                on_way = pd.Series([stops.get((t, way), 0) for t in tours.index], index=tours.index, dtype=np.float64)
                escorted[col] = on_way.where(tours[by].isin(ESCORTING).to_numpy())
        names = np.asarray(alternatives, dtype=object)
        fit = StopCountFit(ctx, day, tours, members, alts.loc[alternatives, "out"], alts.loc[alternatives, "in"],
                           escorted)
        seg_of, row_of = np.full(len(tours), -1), np.zeros(len(tours), dtype=np.int64)
        for k, (rows, *_) in enumerate(segments_):
            seg_of[rows], row_of[rows] = k, np.arange(len(rows))
        now = pd.Index(names).get_indexer(first)
        fewer = unusable = 0

        def pick(rows, offered):
            nonlocal fewer, unusable
            out = now[rows]
            for k in np.unique(seg_of[rows]):
                _, seg_alts, probs, bad, rands = segments_[k]
                at = np.flatnonzero(seg_of[rows] == k)
                r, cols = row_of[rows[at]], pd.Index(names).get_indexer(seg_alts)
                ok = offered[at][:, cols]
                p = np.where(ok, probs[r], 0.0)
                total = p.sum(axis=1)
                narrowed = ~ok.all(axis=1) & ~bad[r]
                unusable += int((narrowed & (total <= 0)).sum())  # none it has time for: 1.x's
                again = np.flatnonzero(narrowed & (total > 0))
                if len(again):
                    out[at[again]] = cols[ctx.engine.choose(p[again] / total[again, None], rands[r[again]])]
                    fewer += len(again)
            return out

        chosen = fit.choose(pick)
        logger.info("%s: MINUTES_PER_STOP: of %d tours, %d offered only the numbers of stops they have time for; %d "
                    "changed theirs, %d stops in all where 1.x's choice is %d; %d have time for none they can choose",
                    STEP, len(tours), fewer, int((chosen != now).sum()),
                    int(alts.loc[names[chosen], ["out", "in"]].to_numpy().sum()),
                    int(alts.loc[names[now], ["out", "in"]].to_numpy().sum()), unusable)
        return names[chosen]

    def run(ctx: StepContext):
        ids = ctx.ids("tours")
        n = len(ids)
        cols = dict(VIEW.gather(ctx, resolved["view_needs"]))
        bound = resolved["bound"]
        if bound is not None and n:
            c = {k: cols[k] for k in bound.columns_used() - {INDEX}}
            c[INDEX] = ids
            skims = WrappedSkims(ctx, {"od_skims": (np.asarray(plain(cols["origin"])),
                                                    np.asarray(plain(cols["destination"])))})
            with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
                v = bound.function(c, skims, n, TableLookup(ctx), None, {})
            for target in bound.targets:
                cols[target] = annotate._update(cols.get(target), np.asarray(v[target]))
        mine = np.arange(n)
        if IN_ROUND in ctx.column_names("tours"):  # TOUR_BY_TOUR: every tour is counted, the round's choose
            mine = np.flatnonzero(ctx.column("tours", IN_ROUND))
            cols = {k: v[mine] if np.ndim(v) else v for k, v in cols.items()}
            ids, n = ids[mine], len(mine)
        purpose = np.asarray(plain(cols[segment_col]), dtype=object)

        chosen = np.full(n, None, dtype=object)
        waiting = []  # MINUTES_PER_STOP: each segment's rows, alternatives, probabilities and draws
        chosen_from = []  # the alternatives of the segments that chose (1.x: each a categorical of its own)
        for value, d, coef, terms_fn, _, columns in segments:
            rows = np.flatnonzero(purpose == value)
            if not len(rows):
                continue  # 1.x skips empty segments
            chosen_from.append(list(d.alternatives))
            c = {k: (np.asarray(plain(cols[k]))[rows] if np.ndim(cols[k]) else cols[k]) for k in columns}
            with np.errstate(divide="ignore", invalid="ignore"):
                utils = ctx.engine.utilities(FormulaValues(terms_fn, c), coef, len(rows))
            probs, bad = ctx.engine.probabilities(utils, shift=shift)
            if bad.any():  # 1.x: skipped with their households, or the step stops
                ctx.failed_choices(f"{STEP}: {int(bad.sum())} '{value}' tours have no usable probabilities, "
                                   f"e.g. {ids[rows][bad][:5].tolist()}", table="tours", ids=ids[rows][bad])
            rands = ctx.random.uniform(CHANNEL, ids[rows])
            chosen[rows] = np.asarray(d.alternatives, dtype=object)[np.where(bad, 0, ctx.engine.choose(probs, rands))]
            waiting.append((rows, list(d.alternatives), probs, bad, rands))

        tours = ctx.table_frame("tours").iloc[mine]
        if fit_day and n and not pd.isna(chosen).any():
            chosen = stops_in_time(ctx, tours, chosen, waiting)
        if all(a == chosen_from[0] for a in chosen_from):  # 1.x's concat keeps the shared categories
            tours["stop_frequency"] = pd.Categorical(chosen, categories=chosen_from[0] if chosen_from else alternatives)
        else:  # segments with other alternatives: 1.x's concat gives text, assign_in_place its categories
            tours["stop_frequency"] = pd.Series(chosen, index=tours.index, dtype=object).astype("category")
        tour_type = tours["tour_type"].dtype
        # 1.x: the tour type's categories (where() keeps them), so 'univ' and 'atwork' must be among them
        if isinstance(tour_type, pd.CategoricalDtype):
            unknown = sorted(set(purpose[pd.notna(purpose)]) - set(tour_type.categories))
            if unknown:
                raise ValueError(f"{STEP}: primary purposes {unknown} are not tour type categories")
            tours["primary_purpose"] = pd.Categorical(purpose, categories=tour_type.categories)
        else:
            tours["primary_purpose"] = purpose
        if tours["stop_frequency"].isna().any():
            unset = sorted(set(purpose[tours["stop_frequency"].isna().to_numpy()].tolist()), key=str)
            raise ValueError(f"{STEP}: tours whose {segment_col} has no spec segment: {unset}")
        trips = initialize_from_tours(tours, alts, max_trips)
        escort_trips = None
        if resolved["escort"]:
            tours, trips, escort_trips = merge_school_escort_trips(
                tours, trips, ctx.table_frame("school_escort_trips"), max_trips)
        tours_table = Table.from_pandas("tours", tours)
        trips_table = Table.from_pandas("trips", trips)
        ctx.create_table(tours_table)
        ctx.create_table(trips_table)
        made: dict = {}
        annotate.run(ctx, resolved["annotations"], made)
        out = {t: dict(v) for t, v in made.items() if t not in ("tours", "trips") and v}
        out["tours"] = tours_table
        out["trips"] = trips_table
        if escort_trips is not None:
            out["school_escort_trips"] = Table.from_pandas("school_escort_trips", escort_trips)
        return out

    return Component(
        STEP, run, provides={"tours": ["stop_frequency", "primary_purpose"], "trips": list(TRIP_COLUMNS)},
        resolve_needs=resolve_needs, resolve_provides=resolve_provides,
        description=f"stops on the way out and back ({len(alternatives)} alternatives, {len(segments)} segments), "
                    f"and the trips",
        info={"generated_source": "\n\n".join(s[4] for s in segments), "trace_table": "tours",
              "segments": {s[0]: s[1] for s in segments}, "max_trips_per_leg": max_trips},
    )


def max_trips_per_leg(settings, alts: pd.DataFrame) -> int:
    """1.x's determine_max_trips_per_leg: MAX_TRIPS_PER_LEG, or the alternatives' most stops + 1."""
    given = settings.get("MAX_TRIPS_PER_LEG")
    numeric = [int(alts[c].max()) for c in alts.columns if alts[c].astype(str).str.isnumeric().all()]
    found = max(numeric) + 1 if numeric else None
    if given is not None:
        return int(given)
    if found is not None and found > 1:
        return found
    return DEFAULT_MAX_TRIPS_PER_LEG


def initialize_from_tours(tours: pd.DataFrame, alts: pd.DataFrame, max_trips: int) -> pd.DataFrame:
    """1.x's trip.initialize_from_tours: the trips of each tour, with 1.x's trip IDs."""
    trips = alts.loc[tours.stop_frequency]
    unique_tours = tours.copy().reset_index()
    trips.index = unique_tours.index
    trips = trips[["out", "in"]].stack().reset_index()  # per tour: out, then in
    trips.columns = ["tour_temp_index", "direction", "trip_count"]
    trips.trip_count += 1
    trips["outbound"] = trips.direction == "out"
    trips = trips.take(np.repeat(trips.index.values, trips.trip_count.values))
    trips = trips.reset_index(drop=True)
    grouped = trips.groupby(["tour_temp_index", "outbound"])
    trips["trip_num"] = grouped.cumcount() + 1
    for c in ("person_id", "household_id", "primary_purpose"):
        trips[c] = unique_tours[c].reindex(trips.tour_temp_index).to_numpy()
    if isinstance(unique_tours["primary_purpose"].dtype, pd.CategoricalDtype):
        trips["primary_purpose"] = pd.Categorical(trips["primary_purpose"],
                                                  categories=unique_tours["primary_purpose"].cat.categories)
    trips = trips[["person_id", "household_id", "tour_temp_index", "primary_purpose", "trip_num", "outbound",
                   "trip_count"]]
    tour_destination = unique_tours.destination.reindex(trips.tour_temp_index).to_numpy().astype(np.int64)
    tour_origin = unique_tours.origin.reindex(trips.tour_temp_index).to_numpy().astype(np.int64)
    trips["destination"] = np.where(trips.outbound, tour_destination, tour_origin)
    trips["origin"] = np.where(trips.outbound, tour_origin, tour_destination)
    trips["failed"] = False
    trips["tour_id"] = unique_tours[tours.index.name or "tour_id"].reindex(trips.tour_temp_index).to_numpy()
    if trips.groupby(["tour_id", "outbound", "trip_num"])["person_id"].count().max() > 1:
        raise ValueError("tours with the same tour ID: trips would get the same trip IDs")
    canonical_trip_num = (~trips.outbound * max_trips) + trips.trip_num
    trips["trip_id"] = trips["tour_id"] * (2 * max_trips) + canonical_trip_num
    trips = trips.set_index("trip_id", verify_integrity=True)
    del trips["tour_temp_index"]
    return trips


def merge_school_escort_trips(tours: pd.DataFrame, trips: pd.DataFrame, school_escort_trips: pd.DataFrame,
                              max_trips: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    1.x's merge_school_escort_trips_into_pipeline (util/school_escort_tours_trips.py), step by step
    with the same pandas calls: the school escort model's trips in place of the stops of the
    half-tours with escorting, the trips numbered again with new trip IDs, the escort trips with
    those IDs, and the tours' stop_frequency worked out again. Returns (tours, trips, escort trips).
    """
    school_escort_trips = school_escort_trips.copy()
    if len(school_escort_trips) == 0:  # 1.x: the escort columns, missing, and nothing else
        trips = trips.copy()
        trips[ESCORT_TRIP_COLUMNS + ["school_escort_trip_id"]] = pd.NA
        return tours, trips, school_escort_trips

    # the stops of half-tours with school escorting go: the escort trips replace them
    out_se_tours = tours[tours["school_esc_outbound"].isin(["pure_escort", "ride_share"])]
    inb_se_tours = tours[tours["school_esc_inbound"].isin(["pure_escort", "ride_share"])]
    trips = trips[~(trips.tour_id.isin(out_se_tours.index) & (trips["outbound"] == True))]  # noqa: E712
    trips = trips[~(trips.tour_id.isin(inb_se_tours.index) & (trips["outbound"] == False))]  # noqa: E712

    # a chauffeur's pure escort tour: the half-tour without escorting isn't counted twice
    inb_chauf_pe_tours = tours[(tours["school_esc_inbound"] == "pure_escort") & (tours.primary_purpose == "escort")]
    out_chauf_pe_tours = tours[(tours["school_esc_outbound"] == "pure_escort") & (tours.primary_purpose == "escort")]
    school_escort_trips = school_escort_trips[~(school_escort_trips.tour_id.isin(inb_chauf_pe_tours.index)
                                                & (school_escort_trips["outbound"] == True))]  # noqa: E712
    school_escort_trips = school_escort_trips[~(school_escort_trips.tour_id.isin(out_chauf_pe_tours.index)
                                                & (school_escort_trips["outbound"] == False))]  # noqa: E712
    school_escort_trips["failed"] = False

    trips = trips.copy()
    for c in trips.columns.intersection(school_escort_trips.columns):  # categoricals: both sets, sorted
        if isinstance(trips[c].dtype, pd.CategoricalDtype) and isinstance(school_escort_trips[c].dtype,
                                                                          pd.CategoricalDtype):
            from pandas.api.types import union_categoricals

            uc = union_categoricals([trips[c], school_escort_trips[c]], sort_categories=True)
            trips[c] = pd.Categorical(trips[c], categories=uc.categories)
            school_escort_trips[c] = pd.Categorical(school_escort_trips[c], categories=uc.categories)

    trips = pd.concat([trips, school_escort_trips[list(trips.columns) + ESCORT_TRIP_COLUMNS
                                                  + ["school_escort_trip_id"]]])
    # in the escort model's order within each half-tour
    trips.sort_values(by=["household_id", "tour_id", "outbound", "trip_num"],
                      ascending=[True, True, False, True], inplace=True)
    grouped = trips.groupby(["tour_id", "outbound"])
    trips["trip_num"] = trips.groupby(["tour_id", "outbound"]).cumcount() + 1
    trips["trip_count"] = trips["trip_num"] + grouped.cumcount(ascending=False)
    trips["outbound"] = trips["outbound"].astype(bool)
    trips["origin"] = trips["origin"].astype(int)
    trips["destination"] = trips["destination"].astype(int)
    trips["school_escort_direction"] = trips["school_escort_direction"].astype(
        pd.api.types.CategoricalDtype(["outbound", "inbound"], ordered=False))

    # new trip IDs for all the trips (1.x's set_trip_index), and the escort trips' with them
    canonical_trip_num = (~trips.outbound * max_trips) + trips.trip_num
    trips["trip_id"] = trips["tour_id"] * (2 * max_trips) + canonical_trip_num
    trips.set_index("trip_id", inplace=True, verify_integrity=True)
    id_map = {v: k for k, v in trips.loc[~trips["school_escort_trip_id"].isna(), "school_escort_trip_id"]
              .to_dict().items()}
    school_escort_trips["trip_id"] = np.where(
        school_escort_trips["school_escort_trip_id"].isin(id_map.keys()),
        school_escort_trips["school_escort_trip_id"].map(id_map),
        school_escort_trips["school_escort_trip_id"])
    school_escort_trips.set_index("trip_id", inplace=True)
    trips.drop(columns="school_escort_trip_id", inplace=True)

    # the tours' stops, as the trips now have them
    num_outbound_stops = trips[trips.outbound == True].groupby("tour_id")["trip_num"].count() - 1  # noqa: E712
    num_inbound_stops = trips[trips.outbound == False].groupby("tour_id")["trip_num"].count() - 1  # noqa: E712
    stop_freq = num_outbound_stops.astype(str) + "out_" + num_inbound_stops.astype(str) + "in"
    tours = tours.copy()
    tours.loc[stop_freq.index, "stop_frequency"] = stop_freq
    return tours, trips, school_escort_trips
