"""
Household vehicle tracking for ActivitySim 1.x, as an extension: ActivitySim's
code and the region's spec files stay as they are.

- ``household_vehicle_tracking``, right after ``tour_mode_choice_simulate``: each
  tour that uses a car gets a household car that is free, or chooses its mode
  again without the car modes.
- ``household_vehicle_tracking_trips``, right after ``trip_mode_choice``: each
  car followed trip by trip; a trip that drives it from where it isn't, or would
  leave it at a stop, chooses its mode again.

The rules are asim_core's own functions (tables in, tables out), and so are the
settings (``day_state.yaml``, VEHICLES). This file is 1.x's side: the pipeline's
tables, and 1.x's own mode choice for the tours or trips that choose again.
What it doesn't support stops the run (``_settings``); see README.md.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from asim_core import day_state
from asim_core.components.household_vehicle_tracking import (
    CHOSE_AGAIN, NO_CAR, WITH_CHAUFFEUR, _categorical, chauffeur_tours, ride_with_chauffeur, track_vehicles,
    vehicle_for_mode)
from asim_core.components.household_vehicle_trips import (
    LEFT_BEHIND, OTHER_CAR, _treatment, chauffeur_trip_modes, follow_cars, tour_sequences)

from activitysim.abm.models.trip_mode_choice import TripModeChoiceSettings
from activitysim.abm.models.util import logsums
from activitysim.abm.models.util.school_escort_tours_trips import force_escortee_tour_modes_to_match_chauffeur
from activitysim.core import assign, chunk, config, expressions, logit, los, simulate, tracing, util, workflow
from activitysim.core.configuration.logit import TourModeComponentSettings

logger = logging.getLogger("activitysim.household_vehicles")
UNAVAILABLE = -999.0  # a mode's utility once it is taken away, as 1.x's specs make a mode unavailable


def _settings(state) -> tuple:
    """day_state.yaml's settings; an error for the ones this extension doesn't support."""
    day, v = day_state.vehicle_settings(state.filesystem.get_configs_dir())
    problems = []
    if day.feasible_only:
        problems.append("FEASIBLE_ONLY: True (the people's timeline needs changes inside ActivitySim's own steps)")
    if v.get("USE_VEHICLE_MODELS", False):
        problems.append("USE_VEHICLE_MODELS: True (cars come from auto ownership here)")
    if str(v.get("TIMES", "minutes")).lower() == "hours":
        problems.append("TIMES: hours")
    if not v.get("CHOOSE_MODE_AGAIN", True):
        problems.append("CHOOSE_MODE_AGAIN: False")
    if state.settings.use_explicit_error_terms:
        problems.append("use_explicit_error_terms: True (settings.yaml)")
    if problems:
        raise ValueError("household vehicle tracking for ActivitySim 1.x doesn't support " + "; ".join(problems))
    return day, v


def _rule(v: dict, key: str):
    """How a rule treats the modes it is about: None (taken away, the default) or a number added to their utility."""
    return _treatment(v.get(key, "unavailable"), key)


class _Skims:
    """The day state's skim lookups, on 1.x's skims (by zone ID)."""

    def __init__(self, network_los: los.Network_LOS):
        self.skims = network_los.get_default_skim_dict()

    def skim_positions(self, zone_ids):
        return np.asarray(zone_ids, dtype=np.int64)

    def skim(self, name, orig, dest, by_period=None):
        key = tuple(name.split("__")) if by_period is not None else name
        return np.asarray(self.skims.lookup(orig, dest, key), dtype=np.float64)


def _made_by_mode_choice(state, settings, table: str, mode_column: str) -> list:
    """The columns the mode choice step itself writes to ``table`` (its choice, logsum and annotations). They are
    hidden when a tour or trip chooses again, so that the model sees it as it did the first time."""
    made = {mode_column, settings.MODE_CHOICE_LOGSUM_COLUMN_NAME}
    annotate = getattr(settings, f"annotate_{table}", None)
    if annotate is not None:
        name = str(annotate["SPEC"] if isinstance(annotate, dict) else annotate.SPEC)
        path = state.filesystem.get_config_file_path(name if name.endswith(".csv") else name + ".csv")
        made |= {t for t in assign.read_assignment_spec(path).target if not t.startswith("_")}
    return list(made)


def _choose_again(state, choosers, changes, settings, purpose, constants, skims, trace_label, *, trips=False):
    """
    Mode choice's own model for ``choosers`` (of one purpose), with ``changes`` made to the utilities it computes:
    one {mode: change} per chooser, None (the mode is taken away) or a number added to its utility. As 1.x's
    simple_simulate, but for that change and for the choosers left with no mode, which stop simple_simulate.
    Returns ``mode`` (None: no mode left) and ``logsum``.
    """
    coefficients = state.filesystem.get_segment_coefficients(settings, purpose)
    spec = simulate.eval_coefficients(
        state, state.filesystem.read_model_spec(file_name=settings.SPEC), coefficients, None)
    nests = config.get_logit_model_settings(settings)
    if nests is not None:
        nests = simulate.eval_nest_coefficients(nests, coefficients, trace_label)
    locals_d = {**constants, **coefficients}
    expressions.annotate_preprocessors(
        state, choosers, locals_d if trips else {**locals_d, **skims}, skims, settings, trace_label)
    locals_d.update(skims)
    if trips:
        locals_d["timeframe"] = "trip"
    traced = state.tracing.has_trace_targets(choosers)
    if settings.compute_settings.drop_unused_columns:
        keep = settings.compute_settings.protect_columns + (util.traceable_id_columns(choosers) if traced else [])
        choosers = util.drop_unused_columns(choosers, spec, locals_d, None, sharrow_enabled=state.settings.sharrow,
                                            additional_columns=keep)
    simulate.set_skim_wrapper_targets(choosers, skims)
    modes = spec.columns.to_numpy(dtype=object)
    gone = np.array([[m in c and c[m] is None for m in modes] for c in changes], dtype=bool)
    added = np.array([[c.get(m) or 0.0 for m in modes] for c in changes], dtype=np.float64)
    with chunk.chunk_log(state, trace_label) as chunk_sizer:
        utilities = simulate.eval_utilities(
            state, spec, choosers, locals_d, trace_label=trace_label, have_trace_targets=traced, spec_sh=spec,
            chunk_sizer=chunk_sizer, compute_settings=settings.compute_settings)
        utilities = (utilities + added).mask(gone, UNAVAILABLE)
        if nests is None:
            exp_utilities = np.exp(utilities)
            total = exp_utilities.sum(axis=1)
            probs = logit.utils_to_probs(state, exp_utilities, trace_label=trace_label, exponentiated=True,
                                         allow_zero_probs=True, overflow_protection=False)
        else:
            nested = simulate.compute_nested_exp_utilities(utilities, nests)
            total = nested["root"]
            probs = simulate.compute_base_probabilities(
                simulate.compute_nested_probabilities(state, nested, nests, trace_label=trace_label), nests, spec)
        # every chooser draws, with or without a mode left (allow_bad_probs: those get a negative choice)
        choice, draws = logit.make_choices(state, probs, trace_label=trace_label, allow_bad_probs=True)
        with np.errstate(divide="ignore"):
            logsum = np.log(total)
    choice = choice.to_numpy()
    out = pd.DataFrame({"mode": np.where(choice < 0, None, modes[np.maximum(choice, 0)]),
                        "logsum": np.where(choice < 0, np.nan, logsum)}, index=choosers.index)
    if traced:
        for name, table in (("utilities_after_the_change", utilities), ("probabilities", probs),
                            ("choices", out.assign(draw=draws))):
            state.tracing.trace_df(table, tracing.extend_trace_label(trace_label, name))
    return out


@workflow.step
def household_vehicle_tracking(
    state: workflow.State,
    tours: pd.DataFrame,
    households: pd.DataFrame,
    persons: pd.DataFrame,
    persons_merged: pd.DataFrame,
    network_los: los.Network_LOS,
) -> None:
    """Right after tour_mode_choice_simulate: each tour that uses a car gets a household car that is free for the
    whole tour, or chooses its mode again."""
    step = "household_vehicle_tracking"
    day, v = _settings(state)
    car_modes = list(v.get("MODES_NEEDING_A_HOUSEHOLD_CAR") or [])
    shared_modes = list(v.get("SHARED_RIDE_MODES") or [])
    non_household = v.get("NON_HOUSEHOLD_VEHICLE", "non_hh_veh")
    change = dict.fromkeys(car_modes, _rule(v, "CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR"))

    members, escorted = None, {}
    if state.is_table("joint_tour_participants"):
        members = state.get_dataframe("joint_tour_participants")[["tour_id", "person_id"]]
    if state.is_table("escort_bundles"):  # school escorting: an escorted child rides in the chauffeur's car
        bundles = state.get_dataframe("escort_bundles")
        escorted = chauffeur_tours(bundles.school_tour_ids, bundles.chauf_tour_id)
    cars, selected = day_state.fallback_cars(households.auto_ownership, tours.tour_mode, v)
    t = tours.assign(selected_vehicle=selected)
    result = track_vehicles(
        t, cars, shared_ride_modes=shared_modes, non_household=non_household, escorted=escorted,
        carpool_together=bool(v.get("SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR", True)),
        minutes=day_state.tour_times(_Skims(network_los), day, t, members),
        passengers=(day_state.passenger_tours(t, persons.age, v, members)
                    if day_state.minimum_driving_age(v) else None))
    status = result.vehicle_tracking.to_numpy(dtype=object).copy()
    vehicle = result.selected_vehicle.to_numpy(dtype=object).copy()
    out = tours.copy()
    out["vehicle_id"] = result.vehicle_id.to_numpy(dtype=np.int64)
    out["tour_mode_before_tracking"] = tours.tour_mode

    again = tours.index[(status == NO_CAR) & tours.tour_mode.isin(car_modes).to_numpy()]
    if len(again):
        settings = TourModeComponentSettings.read_settings_file(state.filesystem, "tour_mode_choice.yaml")
        first = tours.drop(columns=_made_by_mode_choice(state, settings, "tours", "tour_mode"), errors="ignore")
        # the tours table the preprocessor may read, until this step writes its own below
        state.add_table("tours", first.assign(tour_mode=tours.tour_mode))
        choosers = pd.merge(first.loc[again], persons_merged, left_on="person_id", right_index=True, how="left",
                            suffixes=("", "_r"))
        skims = logsums.setup_skims(network_los, choosers, add_periods=False, include_pnr_skims=False,
                                    trace_label=step)
        # as tour_mode_choice_simulate and run_tour_mode_choice_simulate prepare them
        university = choosers.tour_type.eq("school") & (
            choosers.is_university.astype(bool) if "is_university" in choosers else False)
        choosers["tour_purpose"] = choosers.tour_type.astype(object).where(~university, "univ")
        for period, time in (("in_period", "in_time_col_name"), ("out_period", "out_time_col_name")):
            choosers[period] = network_los.skim_time_period_label(choosers[skims[time]], as_cat=True)
        new = pd.concat([
            _choose_again(state, c.copy(), [change] * len(c), settings, purpose, dict(settings.CONSTANTS), skims,
                          tracing.extend_trace_label(step, purpose))
            for purpose, c in choosers.groupby("tour_purpose", observed=True)])
        none_left = int(new["mode"].isna().sum())
        if none_left:
            logger.warning("%s: %d tours have no mode left without a household car; they keep theirs", step, none_left)
            new = new[new["mode"].notna()]
        out.loc[new.index, "tour_mode"] = new["mode"]
        if settings.MODE_CHOICE_LOGSUM_COLUMN_NAME in out:
            out.loc[new.index, settings.MODE_CHOICE_LOGSUM_COLUMN_NAME] = new.logsum
        status[out.index.isin(new.index)] = CHOSE_AGAIN
        if escorted and settings.FORCE_ESCORTEE_CHAUFFEUR_MODE_MATCH:  # a child's tour takes the chauffeur's mode
            before = out.tour_mode.copy()
            out = force_escortee_tour_modes_to_match_chauffeur(state, out)
            status[(out.tour_mode != before).to_numpy()] = WITH_CHAUFFEUR

    changed = (out.tour_mode != tours.tour_mode).to_numpy()
    out.loc[changed, "vehicle_id"] = -1
    vehicle[changed] = vehicle_for_mode(out.tour_mode.astype(object).to_numpy()[changed], car_modes=car_modes,
                                        shared_ride_modes=shared_modes, non_household=non_household)
    in_a_car = (out.tour_mode.isin(car_modes + shared_modes) & (tours.tour_category != "atwork")).to_numpy()
    ride_with_chauffeur(out.index, escorted, in_a_car, status, vehicle, non_household)
    if "selected_vehicle" in tours:  # 1.x's vehicle allocation: changed for the tours that lost their car
        lost = (status == NO_CAR) | changed
        values = tours.selected_vehicle.astype(object).to_numpy().copy()
        values[lost] = vehicle[lost]
        out["selected_vehicle"] = _categorical(list(values) + [non_household], tours.selected_vehicle)[:-1]
    out["vehicle_tracking"] = status.astype(str)
    logger.info("%s: %s", step, pd.Series(status[status != ""]).value_counts().to_dict())
    state.add_table("tours", out)


@workflow.step
def household_vehicle_tracking_trips(
    state: workflow.State,
    trips: pd.DataFrame,
    tours: pd.DataFrame,
    network_los: los.Network_LOS,
) -> None:
    """Right after trip_mode_choice: each tour's car followed trip by trip; a trip that breaks its path chooses its
    mode again."""
    step = "household_vehicle_tracking_trips"
    _, v = _settings(state)
    settings = TripModeChoiceSettings.read_settings_file(state.filesystem, "trip_mode_choice.yaml")
    logsum_column = settings.MODE_CHOICE_LOGSUM_COLUMN_NAME
    first = trips.drop(columns=_made_by_mode_choice(state, settings, "trips", "trip_mode"), errors="ignore")
    columns = [c for c in settings.TOURS_MERGED_CHOOSER_COLUMNS if c not in first]
    tours_merged = state.get_dataframe("tours_merged", columns=columns) if columns else None

    # skims, constants and time periods, as trip_mode_choice sets them up
    skim_dict = network_los.get_default_skim_dict()
    skims = {"odt_skims": skim_dict.wrap_3d(orig_key="origin", dest_key="destination", dim3_key="trip_period"),
             "dot_skims": skim_dict.wrap_3d(orig_key="destination", dest_key="origin", dim3_key="trip_period"),
             "od_skims": skim_dict.wrap("origin", "destination")}
    minutes = network_los.skim_time_periods.period_minutes
    constants = {**config.get_model_constants(settings), "ORIGIN": "origin", "DESTINATION": "destination",
                 "MIN_PER_PERIOD": minutes, "PERIODS_PER_HOUR": 60 / minutes}
    period = pd.Series(network_los.skim_time_period_label(trips.depart, as_cat=True), index=trips.index)
    if hasattr(skim_dict, "map_time_periods_from_series"):
        positions = skim_dict.map_time_periods_from_series(period)
        period = period if positions is None else pd.Series(positions, index=trips.index)

    new_logsums: dict = {}
    calls = [0]

    def rechoose(ids, unavailable, penalties):
        """follow_cars' re-choices: some trips' modes (None: no mode left), each with its own changes."""
        calls[0] += 1
        changes = {i: {**dict.fromkeys(gone), **added}
                   for i, gone, added in zip(ids.tolist(), unavailable, penalties, strict=True)}
        got = []
        for purpose, c in first.loc[ids].groupby("primary_purpose", observed=True):
            c = c.copy() if tours_merged is None else pd.merge(c, tours_merged, left_on="tour_id", right_index=True,
                                                               how="left")
            c["trip_period"] = period.loc[c.index]
            got.append(_choose_again(state, c, [changes[i] for i in c.index], settings, purpose, constants, skims,
                                     tracing.extend_trace_label(f"{step}.round{calls[0]}", purpose), trips=True))
        got = pd.concat(got)
        new_logsums.update(got.logsum.dropna().to_dict())
        return got["mode"].reindex(ids).to_numpy(dtype=object)

    chauffeurs, skip = None, set()
    if state.is_table("school_escort_trips"):  # an escorted child's trips follow the chauffeur's
        chauffeurs = state.get_dataframe("school_escort_trips").chauf_tour_id
        escort_tours = trips.tour_id.reindex(chauffeurs.index)
        child = escort_tours.notna().to_numpy() & (escort_tours.to_numpy() != chauffeurs.to_numpy())
        skip = set(escort_tours[child].astype(np.int64))
    seq = tour_sequences(trips, tours, skip_tours=skip)
    result, home = follow_cars(
        seq, rechoose, drive_modes=list(v.get("TRIP_MODES_DRIVING_THE_CAR") or []),
        shared_modes=list(v.get("SHARED_RIDE_MODES") or []),
        transit_drive_modes=list(v.get("TRIP_MODES_DRIVING_TO_TRANSIT") or []),
        all_modes=state.filesystem.read_model_spec(file_name=settings.SPEC).columns.tolist(),
        car_not_there=_rule(v, "TRIP_CAR_NOT_THERE"),
        car_left_behind=_rule(v, "TRIP_CAR_LEFT_BEHIND"))

    out = trips.copy()
    modes = pd.Series(trips.trip_mode.astype(object).to_numpy(), index=trips.index, dtype=object)
    status = pd.Series("", index=trips.index, dtype=object)
    vehicle = pd.Series(-1, index=trips.index, dtype=np.int64)
    if len(result):
        modes.loc[result.index] = result["mode"]
        status.loc[result.index] = result["status"]
        car = tours.vehicle_id.reindex(seq.set_index("trip_id").loc[result.index, "chain"].to_numpy()).to_numpy()
        vehicle.loc[result.index] = np.where(result.drives.to_numpy(), car, -1).astype(np.int64)
    if chauffeurs is not None:
        matched = chauffeur_trip_modes(trips, chauffeurs, modes.to_numpy(), seq.trip_id.to_numpy())
        follow = matched != modes.to_numpy()
        status[follow], vehicle[follow] = WITH_CHAUFFEUR, -1
        modes[:] = matched
    out["trip_mode_before_tracking"] = trips.trip_mode
    out["trip_mode"] = pd.Categorical(modes, categories=trips.trip_mode.cat.categories)
    if logsum_column in out:
        new = pd.Series(new_logsums, dtype=np.float64)
        new = new[new.index.isin(status.index[status.isin([CHOSE_AGAIN, OTHER_CAR, LEFT_BEHIND])])]
        out.loc[new.index, logsum_column] = new
    out["vehicle_id"], out["vehicle_tracking"] = vehicle, status.astype(str)
    logger.info("%s: %s; %d of %d tours' cars back home at the end", step,
                status[status != ""].value_counts().to_dict(), int(home.sum()), len(home))
    state.add_table("trips", out)
    back = home.reindex(tours.index).map({True: 1, False: 0}).fillna(-1).astype(np.int8)
    state.add_table("tours", tours.assign(vehicle_back_home=back))
