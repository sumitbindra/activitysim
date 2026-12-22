"""
Trip mode choice: a mode for every trip, and the trip's mode choice logsum
(1.x: ``abm/models/trip_mode_choice.py``).

The model is the tour mode choice model (``TourModeChoiceModel``) read from
``trip_mode_choice.yaml``, with the trips' skim lookups: ``odt_skims`` /
``dot_skims`` at the trip's period (``trip_period``, from its departure
time), ``od_skims`` without one; and the names 1.x gives the trip formulas
(``ORIGIN``, ``DESTINATION``: the columns with the trip's zones;
``MIN_PER_PERIOD``, ``PERIODS_PER_HOUR``). Trip destination uses the same
model for its logsums, with other origin and destination columns.

As 1.x: choosers are the trips with the columns of their tour (and the
tour's person, household, home zone) listed in
``TOURS_MERGED_CHOOSER_COLUMNS``; per primary purpose (in the category's
order) the preprocessor runs (random waiting times included), then the
nested logit chooses; ``trips.trip_mode`` is a category of '' and the
modes, in the spec's order.

Run before trip scheduling (the trips have no departure yet; 1.x can't), each
trip's skims are its tour's start period (outbound) or end period (inbound),
as trip destination's, so trip scheduling can fit departures to the modes
chosen (docs/day_state.md).

With day_state.yaml's ``FEASIBLE_ONLY``, run after trip scheduling, a trip is
offered only the modes whose travel reaches the person's next trip in time
(``day_state.TripFit``); a trip with no usable mode among them keeps 1.x's
options. The same holds for the trips a region's step sends back to choose
(``choose_again``). Without it, as 1.x.

With its ``VEHICLES: TRIP_MODES_TOGETHER``, the trips of a tour with a car
choose their modes as one set, 1.x's odds given that the car is where each trip
that drives it starts, gets used, and comes home (``car_chains``); a tour whose
trips work as 1.x chose them keeps its choices. A tour has a car if
household_vehicle_tracking gave it one, or if its mode drives one (from outside
the household, where the settings allow it); its at-work subtours use its car.
The trips of the other tours aren't offered the modes that drive one. With
``SCHOOL_DROP_OFFS_BY_CAR`` too, a drive-to-transit tour's trips with a child
aboard are shared rides, chosen as a shared-ride tour's trips are; and so are
the tour's other trips where it can't go on by drive to transit from the school.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, MissingInputError, Needs, StepContext
from ..spec.legacy import read_settings
from ..spec.translate import INDEX
from .runtime import plain
from .simple_choice import ChooserView
from .tour_mode_choice import TourModeChoiceModel

logger = logging.getLogger(__name__)
STEP = "trip_mode_choice"
CHANNEL = "trips"
CAR_TOUR_COLUMNS = ["tour_category", "origin", "start", "tour_mode", "vehicle_id"]  # for TRIP_MODES_TOGETHER
ORIG, DEST = "origin", "destination"
PERIOD = "trip_period"
# 1.x's trip skim wrappers: (from, to, period column)
TRIP_SKIM_WRAPPERS = {
    "odt_skims": ("orig", "dest", PERIOD),
    "dot_skims": ("dest", "orig", PERIOD),
    "od_skims": ("orig", "dest", None),
}
TOURS_VIEW = ChooserView("tours", [  # 1.x's tours_merged
    ("persons", "person_id"),
    ("households", "household_id"),
    ("land_use", "home_zone_id"),
    ("accessibility", "home_zone_id"),
])


def trip_names(dest: str, orig: str) -> dict:
    """The names 1.x gives trip mode choice formulas for the origin and destination columns."""
    return {"ORIGIN": orig, "DESTINATION": dest}


def trip_mode_choice_model(configs_dirs: Sequence[str | Path],
                           settings_file: str = "trip_mode_choice.yaml") -> TourModeChoiceModel:
    return TourModeChoiceModel(configs_dirs, settings_file, skim_wrappers=TRIP_SKIM_WRAPPERS, names=trip_names,
                               orig=ORIG, dest=DEST, name="trip_mode_choice", choice_column="trip_mode")


def period_values(configs_dirs) -> dict:
    """MIN_PER_PERIOD and PERIODS_PER_HOUR, as 1.x's trip mode choice gives them."""
    los = read_settings([Path(d) for d in configs_dirs], "network_los.yaml")
    minutes = los.get("skim_time_periods", {}).get("period_minutes", 60)
    return {"MIN_PER_PERIOD": minutes, "PERIODS_PER_HOUR": 60 / minutes}


def tours_merged_columns(settings: Mapping, trip_columns: set[str]) -> list[str]:
    """The tours_merged columns trip models merge onto the trips (those the trips don't have)."""
    cols = list(settings.get("TOURS_MERGED_CHOOSER_COLUMNS") or [])
    return [c for c in cols if c not in trip_columns]


def trip_mode_choice(configs_dirs: Sequence[str | Path], settings_file: str = "trip_mode_choice.yaml",
                     with_annotations: bool = True) -> Component:
    """
    ``with_annotations``: False for a component used only through its
    ``choose_again`` (``info["choose_again"]``), by a region's step that sends
    some trips back to choose their mode: 1.x's annotate_trips isn't bound.
    """
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    keep_cols = list(settings.get("CHOOSER_COLS_TO_KEEP") or [])  # chooser columns written to the trips
    force_escortee_mode = bool(settings.get("FORCE_ESCORTEE_CHAUFFEUR_MODE_MATCH", True))
    model = trip_mode_choice_model(configs_dirs, settings_file)
    from . import annotate
    from ..spec.legacy import load_top_settings

    annotations = annotate.legacy_annotations(configs_dirs, settings, load_top_settings(configs_dirs), STEP,
                                              skim_accessors=list(TRIP_SKIM_WRAPPERS),
                                              model_constants=True) if with_annotations else []
    alternatives = model.alternatives
    logsum_column = settings.get("MODE_CHOICE_LOGSUM_COLUMN_NAME", "mode_choice_logsum")
    names = {"ORIGIN": ORIG, "DESTINATION": DEST, **period_values(configs_dirs)}
    resolved: dict = {}
    from ..day_state import DropOffs, TripFit, load as load_day_state, only_fitting

    day = load_day_state(configs_dirs)  # day_state.yaml FEASIBLE_ONLY: only the modes that reach the next trip in time
    fit_day = day is not None and day.feasible_only
    cars = (day.vehicles or {}) if day is not None else {}
    together = bool(cars.get("TRIP_MODES_TOGETHER"))  # day_state.yaml VEHICLES: a tour's trip modes as one set
    drop_offs = DropOffs.of(cars)  # SCHOOL_DROP_OFFS_BY_CAR
    if together:
        from ..car_chains import ALONE, TRANSIT, mode_classes

        drives = {k: list(cars.get(k) or []) for k in ("TRIP_MODES_DRIVING_THE_CAR", "SHARED_RIDE_MODES",
                                                       "TRIP_MODES_DRIVING_TO_TRANSIT")}
        what = mode_classes(alternatives, *drives.values())
        trace_hh = load_top_settings(configs_dirs).get("trace_hh_id")

    def resolve_needs(available: Mapping[str, set[str]]) -> Needs:
        trip_cols = set(available.get("trips", set()))
        # before trip scheduling: each trip's period from its tour's start or end (trip_hours)
        before = resolved["before_scheduling"] = "depart" not in trip_cols
        when = ("outbound",) if before else ("depart",)
        missing = [c for c in ("tour_id", "primary_purpose", *when, ORIG, DEST) if c not in trip_cols]
        if missing:
            raise MissingInputError(f"trips lack {missing}")
        tour_cols = tours_merged_columns(settings, trip_cols)
        offered = TOURS_VIEW.columns(available)
        absent = [c for c in tour_cols if c not in offered]
        if absent:
            raise MissingInputError(f"TOURS_MERGED_CHOOSER_COLUMNS {absent} are not columns of tours_merged")
        if PERIOD in trip_cols:
            raise ValueError(f"trips already have {PERIOD} (1.x expects to add it)")
        df_cols = trip_cols | set(tour_cols) | {PERIOD}
        bound = model.bind(df_cols, available, dest=DEST, orig=ORIG, names=names)
        columns = bound.columns - {PERIOD, INDEX}  # (df.index: the trips' IDs, given by the model)
        needs: dict[str, set[str]] = {"trips": ({c for c in columns if c in trip_cols}
                                                | {"tour_id", "primary_purpose", *when, ORIG, DEST})}
        if before:
            needs.setdefault("tours", set()).update({"start", "end"})
        from_tours = sorted(c for c in columns if c not in trip_cols)
        tours_view = TOURS_VIEW.resolve(set(from_tours), available) if from_tours else {}
        for t, c in tours_view.items():
            needs.setdefault(t, set()).update(c)
        if from_tours:
            needs.setdefault("tours", set())
        for t, c in bound.tables:
            needs.setdefault(t, set()).add(c)
        needs[SKIMS] = set(bound.skims)
        made_cols = {model.choice_column} | ({logsum_column} if logsum_column else set())
        if keep_cols:  # 1.x: CHOOSER_COLS_TO_KEEP, from the choosers (the preprocessor's results among them)
            offered = df_cols | (set(bound.preprocessor.targets) if bound.preprocessor is not None else set())
            absent = [c for c in keep_cols if c not in offered]
            if absent:
                raise MissingInputError(f"CHOOSER_COLS_TO_KEEP {absent} are not columns of the choosers")
            for c in keep_cols:  # the trips' own, read for the choosers anyway; updated if the trips have them
                if c in trip_cols:
                    needs["trips"].add(c)
            made_cols |= set(keep_cols)
        resolved["escort"] = force_escortee_mode and "school_escort_tours" in available
        if resolved["escort"]:
            escort_cols = {"origin", "destination", "escort_participants", "tour_id"} | set(when)
            if not escort_cols <= trip_cols or "chauf_tour_id" not in available.get("school_escort_trips", ()):
                raise MissingInputError("school escorting: trips (origin, destination, depart, escort_participants) "
                                        "and school_escort_trips.chauf_tour_id are needed")
            needs["trips"] |= escort_cols
            needs.setdefault("school_escort_trips", set()).update({"chauf_tour_id"} | ({"depart"} if before else set()))
        if annotations:
            bound_ann, ann_needs, _ = annotate.bind(annotations, available, {"trips": made_cols})
            resolved["annotations"] = bound_ann
            for t, c in ann_needs.items():
                if t != SKIMS:
                    needs.setdefault(t, set()).update(c)
            for b in bound_ann:  # the skims by name, a time-of-day lookup's for each period
                for accessor, key, how in b.bound.skim_uses():
                    period_col = TRIP_SKIM_WRAPPERS.get(accessor, (None, None, None))[2]
                    if period_col is None:
                        needs[SKIMS].add(key)
                    elif how != "get":
                        raise MissingInputError(f"{accessor}.{how}() is not available for time-of-day skims")
                    else:
                        needs[SKIMS].update(f"{key}__{p}" for p in model.periods.unique_labels)
            needs["trips"] |= {*when, ORIG, DEST}
        resolved["fit"] = fit_day and not before  # before trip scheduling, trip scheduling fits the times
        if resolved["fit"]:  # day_state.TripFit: the trips in each person's day, and the modes' travel times
            needs["trips"] |= set(TripFit.TRIP_COLUMNS) & trip_cols
            needs.setdefault("tours", set()).update(set(TripFit.TOUR_COLUMNS) & set(available.get("tours", ())))
            if {"tour_id", "person_id"} <= set(available.get("joint_tour_participants", ())):
                needs.setdefault("joint_tour_participants", set()).update({"tour_id", "person_id"})
            needs[SKIMS] |= day.travel.skim_names(set(alternatives))
        if together:
            tours_have = set(available.get("tours", ()))
            if "vehicle_id" not in tours_have:
                raise MissingInputError("TRIP_MODES_TOGETHER: tours.vehicle_id is needed: household_vehicle_tracking "
                                        "must run before trip mode choice")
            if drop_offs is not None and resolved["escort"] and "tour_mode" not in from_tours:
                raise MissingInputError("SCHOOL_DROP_OFFS_BY_CAR: tour_mode is needed among trip mode choice's "
                                        "choosers (TOURS_MERGED_CHOOSER_COLUMNS)")
            needs["trips"] |= {"trip_num", "outbound", *({"household_id"} if trace_hh else ())}
            needs.setdefault("tours", set()).update({*CAR_TOUR_COLUMNS, *({"parent_tour_id"} & tours_have)})
        resolved.update(bound=bound, tours_view=tours_view, from_tours=from_tours,
                        needs={t: sorted(c) for t, c in needs.items()})
        return resolved["needs"]

    def trip_fit(ctx: StepContext):
        """day_state.TripFit for the trips as they are (None without FEASIBLE_ONLY, or before scheduling)."""
        if not resolved.get("fit"):
            return None
        cached = resolved.get("trip_fit")
        if cached is not None and cached[0] is ctx:
            return cached[1]
        have = [c for c in TripFit.TRIP_COLUMNS if c in resolved["needs"]["trips"]]
        trips = pd.DataFrame({c: np.asarray(plain(ctx.column("trips", c))) for c in have},
                             index=pd.Index(ctx.ids("trips"), name="trip_id"))
        tours = ctx.table_frame("tours", TripFit.TOUR_COLUMNS)
        members = (ctx.table_frame("joint_tour_participants", ["tour_id", "person_id"])
                   if "joint_tour_participants" in resolved["needs"] else None)
        fit = TripFit(ctx, day, trips, tours, members)
        resolved["trip_fit"] = (ctx, fit)
        return fit

    def car_chains(ctx: StepContext, ids):
        """The trips of tours with a car, in order (``car_chains.CarChains``)."""
        from ..car_chains import CarChains
        from .household_vehicle_trips import escorted_tours, tour_sequences

        trips = pd.DataFrame({c: np.asarray(plain(ctx.column("trips", c)))
                              for c in ("tour_id", "trip_num", "outbound", ORIG, DEST)}, index=pd.Index(ids))
        tours = ctx.table_frame("tours", [*CAR_TOUR_COLUMNS, "parent_tour_id"])
        own = tours["tour_mode"].astype(object).isin(cars.get("MODES_NEEDING_A_HOUSEHOLD_CAR") or [])
        tours["vehicle_id"] = np.where((tours["vehicle_id"].to_numpy() >= 0) | own.to_numpy(), 0, -1)
        skip = escorted_tours(ctx, trips["tour_id"])[1] if resolved["escort"] else ()
        return CarChains.from_sequences(tour_sequences(trips.assign(trip_mode=""), tours, skip), ids)

    def drive_on(chains, aboard, children, tour_id, probs) -> pd.Series:
        """
        SCHOOL_DROP_OFFS_BY_CAR: the tours that can't go on by park and ride once the child is dropped off (no
        drive to transit from the school, or only a trip to the school and back) are driven all the way. Their
        other trips' rows, each with the shared-ride tour mode to choose as.
        """
        with_child = np.zeros(len(probs), dtype=bool)
        with_child[aboard] = True
        rows = chains.stuck_with(with_child, probs, what)
        most = pd.Series(children[aboard]).groupby(tour_id[aboard]).max()  # the children each tour takes
        rows = rows[~with_child[rows] & np.isin(tour_id[rows], most.index)]
        logger.info("%s: SCHOOL_DROP_OFFS_BY_CAR: %d tours can't go on by drive to transit from the school: driven "
                    "all the way (%d trips)", STEP, len(np.unique(tour_id[rows])), len(rows))
        return pd.Series(drop_offs.mode(most.reindex(tour_id[rows]).to_numpy()), index=rows, dtype=object)

    def choose_sets(ctx: StepContext, ids, chains, choices, probs, fit):
        """``choices`` with the tours whose trips don't work for their car choosing again, each as one set."""
        from ..car_chains import choose_together

        names_ = np.asarray(alternatives, dtype=object)
        choices = np.array(choices, copy=True)

        def in_order(todo):  # the order of each person's day, or without its clock, of each tour's trips
            if fit is None:
                for k in range(int(chains.pos.max()) + 1):
                    trips = chains.trip[chains.pos == k]
                    if todo[trips].any():
                        yield trips[todo[trips]], None
                return
            minutes = fit.minutes_by(names_[choices])
            for trips, room in fit.in_day_order(todo, minutes):
                yield trips, room
                minutes[trips] = fit.minutes_by(names_[choices[trips]], trips)

        first = choices.copy()
        n = choose_together(chains, choices, probs, what, ctx.engine.choose,
                            lambda rows: ctx.random.uniform(CHANNEL, ids[rows]), in_order,
                            None if fit is None else lambda trips, room: fit.fits(trips, room, alternatives))
        logger.info("%s: TRIP_MODES_TOGETHER: of %d tours with a car, %d work as their trips first chose; %d chose "
                    "again as a set (%d trips changed mode; %d tours can't use their car); %d have no set that works",
                    STEP, n["tours"], n["worked"], n["again"], n["changed"], n["unused"], n["none"])
        if trace_hh:  # the traced household's trips that chose again
            here = n["redone"][np.asarray(plain(ctx.column("trips", "household_id")))[n["redone"]] == trace_hh]
            tour = np.asarray(plain(ctx.column("trips", "tour_id")))
            ctx.tracer.write(ctx.step, "together", ["trip_id", "tour_id", "first_choice", "trip_mode"],
                             [[ids[i], tour[i], names_[first[i]], names_[choices[i]]] for i in here])
        return choices

    def run(ctx: StepContext):
        bound = resolved["bound"]
        ids = ctx.ids("trips")
        cols = {c: np.asarray(plain(ctx.column("trips", c))) for c in resolved["needs"]["trips"]}
        cols.update(merged_tour_columns(ctx, resolved["tours_view"], resolved["from_tours"], cols["tour_id"]))
        cols[PERIOD] = model.periods.labels_for(trip_hours(ctx, resolved["before_scheduling"]))
        primary = ctx.column("trips", "primary_purpose")
        order = (list(primary.categories) if isinstance(primary, pd.Categorical)
                 else sorted(set(np.asarray(primary, dtype=object))))
        purposes = np.asarray(plain(primary), dtype=object)

        choices = np.full(len(ids), -1, dtype=np.int64)
        logsums = np.full(len(ids), np.nan)
        kept = []  # per segment: the CHOOSER_COLS_TO_KEEP (1.x: trips_segment[cols_to_keep])
        fit = trip_fit(ctx)
        if together:  # the tours with a car; the other tours' trips can't drive one
            chains = car_chains(ctx, ids)
            offered = np.ones((len(ids), len(alternatives)), dtype=bool)
            offered[np.ix_(~np.isin(np.arange(len(ids)), chains.trip), np.isin(what, (ALONE, TRANSIT)))] = False
        aboard = np.zeros(0, dtype=np.int64)  # the drive-to-transit tours' trips with a child aboard
        if drop_offs is not None and resolved["escort"]:
            children = drop_offs.children(cols["escort_participants"])
            aboard = np.flatnonzero((children > 0) & np.isin(cols["tour_mode"].astype(object), drop_offs.transit))
            tour_mode = cols["tour_mode"].astype(object)
            tour_mode[aboard] = drop_offs.mode(children[aboard])  # as if the trip's tour were a shared ride
            cols["tour_mode"] = tour_mode
            offered[np.ix_(aboard, ~np.isin(alternatives, drop_offs.shared))] = False
            logger.info("%s: SCHOOL_DROP_OFFS_BY_CAR: %d trips of drive-to-transit tours with a child aboard are "
                        "shared rides", STEP, len(aboard))
        all_rands = None
        if fit is not None or together:  # every trip's utilities and draw, then the choices
            k = len(alternatives)
            all_utils, all_probs = np.zeros((len(ids), k)), np.zeros((len(ids), k))
            all_bad = np.zeros(len(ids), dtype=bool)

        def evaluate(these):  # the trips' (a mask) utilities, odds and logsums, by purpose; and choices
            for purpose in order:  # 1.x: groupby on the category (observed values, category order)
                evaluate_purpose(purpose, np.flatnonzero(these & (purposes == purpose)))

        def evaluate_purpose(purpose, rows):
            nonlocal all_rands
            if not len(rows):
                return
            seg_ids = ids[rows]
            c = {k: v[rows] for k, v in cols.items()}
            utils, probs, bad, seg_logsums, _ = model.evaluate(ctx, bound, c, len(rows), purpose, seg_ids,
                                                                channel=CHANNEL)
            if bad.any():  # 1.x: skipped with their households, or the step stops
                ctx.failed_choices(f"{STEP}: {int(bad.sum())} '{purpose}' trips have no usable probabilities, "
                                   f"e.g. {seg_ids[bad][:5].tolist()}", table="trips", ids=seg_ids[bad])
            if together:
                probs, _, seg_logsums, gone = only_fitting(ctx.engine, utils, probs, bad, seg_logsums, offered[rows],
                                                           alternatives, model.segments[purpose]["nests"])
                utils = np.where(gone[:, None] & ~offered[rows], -999.0, utils)
            rands = ctx.random.uniform(CHANNEL, seg_ids)
            if fit is not None or together:
                if all_rands is None:  # the draws as the model takes them (one row per trip)
                    all_rands = np.zeros((len(ids),) + np.shape(rands)[1:])
                all_utils[rows], all_probs[rows], all_bad[rows], all_rands[rows] = utils, probs, bad, rands
            else:
                choices[rows] = np.where(bad, 0, ctx.engine.choose(probs, rands))
            logsums[rows] = seg_logsums
            if keep_cols:
                kept.append(pd.DataFrame({k: (c[k] if np.ndim(c[k]) else np.full(len(rows), c[k]))
                                          for k in keep_cols}, index=pd.Index(seg_ids)))

        evaluate(np.ones(len(ids), dtype=bool))
        if len(aboard):
            on = drive_on(chains, aboard, children, cols["tour_id"], all_probs)
            if len(on):  # chosen as a shared-ride tour's trips are: 1.x lets those drive alone
                again = np.zeros(len(ids), dtype=bool)
                again[on.index] = True
                cols["tour_mode"][on.index] = on.to_numpy()
                evaluate(again)
        if fit is not None:
            choices, logsums, narrowed = fit.choose(ctx.engine, all_utils, all_probs, all_bad, logsums, all_rands,
                                                    purposes, lambda p_: model.segments[p_]["nests"], alternatives)
            logger.info("%s: FEASIBLE_ONLY: %d trips offered only the modes that reach the next trip in time",
                        STEP, narrowed)
        elif together:
            choices = np.where(all_bad, 0, ctx.engine.choose(all_probs, all_rands)) if len(ids) else choices
        if together and len(chains):
            choices = choose_sets(ctx, ids, chains, choices, all_probs, fit)
        if (choices < 0).any():
            raise ValueError(f"{STEP}: trips without a mode (primary purposes with no coefficients?)")
        chosen = np.asarray(alternatives, dtype=object)[choices]
        if resolved.get("escort"):  # 1.x: escorted children's trips take their chauffeur's trip mode
            chosen = escortee_trip_modes(ctx, ids, chosen, resolved["before_scheduling"], as_meant=together)
        modes = pd.Categorical(chosen, categories=[""] + list(alternatives))
        out = {model.choice_column: modes}
        if logsum_column:
            out[logsum_column] = logsums
        if keep_cols:  # 1.x: the segments' columns put together, then assign_in_place on the trips
            from .annotate import _assigned

            frame = pd.concat(kept)
            frame = frame[~frame.index.duplicated(keep="last")].reindex(ids)  # (trips evaluated twice: the last)
            for k in keep_cols:
                values = frame[k].array if isinstance(frame[k].dtype, pd.CategoricalDtype) else frame[k].to_numpy()
                old = ctx.column("trips", k) if k in resolved["needs"]["trips"] else None
                out[k] = _assigned(old, values) if not isinstance(values, pd.Categorical) else values
        made = {"trips": out}
        if resolved.get("annotations"):  # 1.x's annotate_trips, with the trips' skims (by trip period)
            from .tour_mode_choice import SkimLookup

            orig = np.asarray(plain(ctx.column("trips", ORIG)))
            dest = np.asarray(plain(ctx.column("trips", DEST)))
            period = model.periods.labels_for(trip_hours(ctx, resolved["before_scheduling"]))
            skims = SkimLookup(ctx, model.periods, ctx.skim_positions(orig), ctx.skim_positions(dest),
                               {PERIOD: period}, wrappers=TRIP_SKIM_WRAPPERS)
            annotate.run(ctx, resolved["annotations"], made, skims=skims)
        return made

    def choose_again(ctx: StepContext, trip_ids, unavailable=(), penalties=None,
                     label: str = "choose_again", trace=(), modes_now=None) -> tuple[np.ndarray, np.ndarray]:
        """
        The model again, for some trips only, with some modes changed: those
        ``unavailable`` taken away (a utility of -999, as 1.x's specs make a
        mode unavailable), and ``penalties`` ({mode: value}) added to the
        utility of others. Either can be the same for every trip (a list of
        modes; a dict) or one per trip, in ``trip_ids``' order (a list of
        lists of modes; a list of dicts). For a region's step that sends trips
        back to choose (as vehicle tracking does). The calling step declares
        this component's needs among its own (``resolve_needs``), the draws
        come from the calling step's random streams, and traced trips'
        preprocessor values, utilities (after the changes), probabilities,
        draws and choices are written to the calling step's trace files,
        labelled ``label`` (the trips the run traces, and those in ``trace``).
        Returns the modes (None for a trip with no usable mode left) and the
        logsums, in ``trip_ids``' order. With day_state.yaml's ``FEASIBLE_ONLY``,
        only the modes that reach the next trip in time (``day_state.TripFit``),
        the trips before travelling by their modes now (the table's, or
        ``modes_now``: {trip ID: mode} for those the caller has changed).
        """
        bound = resolved["bound"]
        trip_ids = np.asarray(trip_ids)
        all_ids = ctx.ids("trips")
        rows = pd.Index(all_ids).get_indexer(trip_ids)
        if (rows < 0).any():
            raise ValueError(f"{STEP}: choose_again for trips not in the trips table, e.g. "
                             f"{trip_ids[rows < 0][:5].tolist()}")
        n, k = len(rows), len(alternatives)
        col_of = {a: j for j, a in enumerate(alternatives)}

        def per_trip(value, kind):  # the same for every trip, or one per trip
            if kind == "unavailable":
                same = all(isinstance(m, str) for m in value)
            else:
                same = value is None or isinstance(value, Mapping)
            if same:
                return [value or ({} if kind == "penalties" else ())] * n
            value = list(value)
            if len(value) != n:
                raise ValueError(f"{STEP}: choose_again: {kind} for {len(value)} trips, not {n}")
            return value

        gone = np.zeros((n, k), dtype=bool)
        added = np.zeros((n, k), dtype=np.float64)
        for i, (u, p) in enumerate(zip(per_trip(unavailable, "unavailable"), per_trip(penalties, "penalties"))):
            unknown = sorted((set(u) | set(p or {})) - set(col_of))
            if unknown:
                raise ValueError(f"{STEP}: choose_again: modes not in the model: {unknown}")
            gone[i, [col_of[m] for m in u]] = True
            for m, v in (p or {}).items():
                added[i, col_of[m]] += float(v)

        cols = {c: np.asarray(plain(ctx.column("trips", c)))[rows] for c in resolved["needs"]["trips"]}
        cols.update(merged_tour_columns(ctx, resolved["tours_view"], resolved["from_tours"], cols["tour_id"]))
        cols[PERIOD] = model.periods.labels_for(trip_hours(ctx, resolved["before_scheduling"])[rows])
        primary = ctx.column("trips", "primary_purpose")
        order = (list(primary.categories) if isinstance(primary, pd.Categorical)
                 else sorted(set(np.asarray(primary, dtype=object))))
        purposes = np.asarray(cols["primary_purpose"], dtype=object)
        names_ = np.asarray(alternatives, dtype=object)
        modes = np.full(n, None, dtype=object)
        logsums = np.full(n, np.nan)
        traced = np.union1d(ctx.tracer.targets("trips", trip_ids), np.flatnonzero(np.isin(trip_ids, np.asarray(trace))))
        from .tour_mode_choice import _trace

        fit = trip_fit(ctx)
        room = None
        if fit is not None:
            now = np.asarray(plain(ctx.column("trips", model.choice_column)), dtype=object).copy()
            if modes_now:
                changed = pd.Index(all_ids).get_indexer(list(modes_now))
                now[changed[changed >= 0]] = np.asarray(list(modes_now.values()), dtype=object)[changed >= 0]
            room = fit.rooms(fit.minutes_by(now))

        for purpose in order:
            r = np.flatnonzero(purposes == purpose)
            if not len(r):
                continue
            c = {key: v[r] for key, v in cols.items()}
            utils, probs, bad, seg_logsums, pre_values = model.evaluate(ctx, bound, c, len(r), purpose, trip_ids[r],
                                                                        channel=CHANNEL)
            if gone[r].any() or added[r].any():
                utils = np.array(utils, dtype=np.float64, copy=True) + added[r]
                utils[gone[r]] = -999.0
                probs, bad, seg_logsums = ctx.engine.nested_probabilities(utils, alternatives,
                                                                          model.segments[purpose]["nests"])
            if fit is not None:  # day_state FEASIBLE_ONLY, after the caller's changes: the room left by the trips'
                # modes as they are now
                fits = fit.fits(rows[r], room[rows[r]], alternatives)
                probs, bad, seg_logsums, _ = only_fitting(ctx.engine, utils, probs, bad, seg_logsums, fits,
                                                          alternatives, model.segments[purpose]["nests"])
            rands = ctx.random.uniform(CHANNEL, trip_ids[r])
            chosen = np.where(bad, 0, ctx.engine.choose(probs, rands))
            modes[r] = np.where(bad, None, names_[chosen])
            logsums[r] = np.where(bad, np.nan, seg_logsums)
            local = np.flatnonzero(np.isin(r, traced))
            if len(local):
                _trace(ctx, f"{label}.{purpose}", trip_ids[r], local, pre_values, bound.preprocessor, utils, probs,
                       seg_logsums, rands, chosen, alternatives, id_name="trip_id")
        return modes, logsums

    provides = {"trips": [model.choice_column] + ([logsum_column] if logsum_column else [])
                + [c for c in keep_cols if c not in (model.choice_column, logsum_column)]}
    for a in annotations:
        for target in a.spec.targets:
            if target not in provides.setdefault(a.table, []):
                provides[a.table].append(target)
    return Component(
        name=STEP, run=run,
        provides=provides,
        resolve_needs=resolve_needs,
        description=f"trip mode choice: nested logit over {len(alternatives)} modes, "
                    f"{len(model.segments)} purpose segments",
        info={"model": model, "definition": model.definition, "preprocessor": model.preprocessor,
              "generated_source": model.generated_source, "trace_table": "trips", "resolved": resolved,
              "choose_again": choose_again, "logsum_column": logsum_column},
    )


def trip_hours(ctx: StepContext, before_scheduling: bool) -> np.ndarray:
    """Each trip's departure hour; before trip scheduling, its tour's start (outbound) or end (inbound)."""
    if not before_scheduling:
        return np.asarray(ctx.column("trips", "depart"))
    tours = pd.Index(ctx.ids("tours"))
    rows = tours.get_indexer(np.asarray(ctx.column("trips", "tour_id")))
    return np.where(np.asarray(ctx.column("trips", "outbound"), dtype=bool),
                    np.asarray(ctx.column("tours", "start"), dtype=np.float64)[rows],
                    np.asarray(ctx.column("tours", "end"), dtype=np.float64)[rows])


def escortee_trip_modes(ctx: StepContext, ids, modes, before_scheduling: bool = False,
                        as_meant: bool = False) -> np.ndarray:
    """The trips' modes with escorted children's set to their chauffeur's (``match_chauffeur_modes``: as 1.x,
    which gives the chauffeur's trip the child's mode; ``as_meant``: ``chauffeur_trip_modes``, the other way).
    Before trip scheduling, school escorting's trips' departures are its own (school_escort_trips)."""
    cols = ("origin", "destination", "escort_participants", "tour_id") + (() if before_scheduling else ("depart",))
    trips = pd.DataFrame({c: plain(ctx.column("trips", c)) for c in cols}, index=pd.Index(ids, name="trip_id"))
    if before_scheduling:
        trips["depart"] = pd.Series(ctx.column("school_escort_trips", "depart"),
                                    index=ctx.ids("school_escort_trips")).reindex(trips.index).to_numpy()
    trips["trip_mode"] = np.asarray(modes, dtype=object)
    chauf = pd.Series(ctx.column("school_escort_trips", "chauf_tour_id"), index=pd.Index(ctx.ids("school_escort_trips")))
    if as_meant:
        from .household_vehicle_trips import chauffeur_trip_modes

        return chauffeur_trip_modes(trips, chauf, modes, ids)
    return match_chauffeur_modes(trips, chauf)


def match_chauffeur_modes(trips: pd.DataFrame, chauf_tour_id: pd.Series) -> np.ndarray:
    """
    1.x's force_escortee_trip_modes_to_match_chauffeur, step by step: of
    school escorting's trips (``chauf_tour_id``'s index), an escorted child's
    trip takes the trip mode of the chauffeur's trip with the same origin,
    destination, departure and escort participants. ``trips``: origin,
    destination, depart, escort_participants, tour_id and trip_mode, by trip ID.
    """
    trips = trips.copy()
    se_trips = trips[trips.index.isin(chauf_tour_id.index)].copy()
    chauf = chauf_tour_id.reindex(se_trips.index)
    chauf.index = se_trips.index
    se_trips["chauf_tour_id"] = chauf
    keys = ["origin", "destination", "depart", "escort_participants"]
    se_trips = (se_trips.reset_index()
                .merge(se_trips[keys + ["chauf_tour_id", "trip_mode"]], how="left",
                       left_on=keys + ["tour_id"], right_on=keys + ["chauf_tour_id"], suffixes=("", "_chauf"))
                .set_index("trip_id"))
    mode_mapping = se_trips[~se_trips["trip_mode_chauf"].isna()]["trip_mode_chauf"]
    trips.loc[mode_mapping.index, "trip_mode"] = mode_mapping
    return trips["trip_mode"].to_numpy()


def merged_tour_columns(ctx: StepContext, tours_view, columns, tour_ids) -> dict[str, np.ndarray]:
    """tours_merged's columns for each trip's tour (1.x: merged on tour_id; missing if the tour isn't there)."""
    if not columns:
        return {}
    gathered = TOURS_VIEW.gather(ctx, tours_view)
    pos = pd.Index(ctx.ids("tours")).get_indexer(np.asarray(tour_ids))
    if (pos < 0).any():
        raise ValueError(f"trips of tours that aren't in the tours table: {np.asarray(tour_ids)[pos < 0][:5].tolist()}")
    return {c: np.asarray(plain(gathered[c]))[pos] for c in columns}
