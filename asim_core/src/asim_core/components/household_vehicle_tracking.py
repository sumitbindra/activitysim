"""
Household vehicle tracking: each household car followed through the day, and
tours that find no household car free choosing their mode again.

In ActivitySim 1.x, ``vehicle_allocation`` picks a car for each tour on its own,
by vehicle type, and nothing checks that the car is free: two members of a
household can take its only car at the same time. This step follows each
household car through the day and gives each tour that uses one a specific car
that is free for the whole tour. A tour whose mode needs a household car (drive
alone, drive to transit) and finds none free chooses its mode again without
those modes.

It runs right after ``tour_mode_choice_simulate``, so everything after it (at-work
subtours, stops, trips) sees the tours' new modes and cars.

The rules, applied household by household:

- A car is away from home from the minute its tour leaves to the minute it is
  back, on the day state's timeline (day_state.tour_times: each tour's
  earliest leave and return, by its mode, after the person's earlier tours):
  a tour can take a car that is back by the latest minute the tour can leave,
  and then leaves when the car is back. With ``TIMES: hours`` (in VEHICLES),
  1.x's hours instead: a car is away from the hour its tour leaves to the hour
  it comes back, and a tour can take a car that comes back in the hour it
  leaves.
- Tours are taken in the order they leave; at the same period, mandatory tours
  first, then joint, then the rest, then by tour ID. The tour that leaves first
  keeps its car.
- A tour gets a car of the type 1.x chose for it if one is free (``kept``);
  otherwise another household car that is free (``other_car``); otherwise none
  is free (``no_car``).
- Shared-ride tours of the same household that leave in the same period may be
  one car trip (one person drives the other): with
  ``SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR``, a shared-ride tour can take the
  car another such tour took in that period (``carpool``), which then stays away
  until the later of the two comes back.
- A tour with no car free whose mode is in ``MODES_NEEDING_A_HOUSEHOLD_CAR``
  chooses its mode again with tour mode choice's own model, those modes taken
  away, or with a utility penalty added to them
  (``CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR``: ``unavailable`` or a number)
  (``chose_again``; ``CHOOSE_MODE_AGAIN``). A tour that still chooses one of
  them uses a car from outside the household. Traced tours' choices are in the
  trace files ``household_vehicle_tracking.choose_again.<purpose>.*``. Other tours with no car free
  (shared rides) keep their mode, with a car from outside the household (1.x's
  own ``non_hh_veh`` alternative).
- A shared-ride tour no one on it can drive (everyone is under
  ``MINIMUM_DRIVING_AGE``, 16 unless set) is a passenger's (``passenger``):
  someone else drives, so it holds no household car while the passenger is
  away. The drop-off and the pick-up aren't given a car either: 1.x doesn't
  say who drives them. Its mode and ``selected_vehicle`` stay as 1.x chose
  them. An adult's shared ride still takes a car, as the adult may drive.
- A school-escorted child's tour (school escorting's ``escort_bundles``) takes
  no car from home: the child rides in the chauffeur's (``with_chauffeur``; its
  ``selected_vehicle`` is the chauffeur tour's), and takes the chauffeur's new
  mode if the chauffeur chose again, as tour mode choice makes it. A school
  tour escorted both ways by different chauffeurs rides with the later
  bundle's, as 1.x's tour mode choice does. With ``SCHOOL_DROP_OFFS_BY_CAR``, a
  chauffeur's drive to transit is a shared ride for the child.
- At-work subtours (if the step runs after they are made) use the car their
  parent tour has (``parent_car``).

Columns written:

- ``tours.vehicle_id``: the household car the tour takes from home (-1: none;
  for an escorted child, the chauffeur's tour has it);
- ``tours.vehicle_tracking``: what happened to the tour, as above (empty for
  tours that use no household car);
- ``tours.selected_vehicle``: the type of that car, ``non_hh_veh``, or none;
- ``tours.selected_vehicle_allocated``: 1.x's allocation, before tracking;
- ``tours.vehicle_occup_*`` (1.x's vehicle allocation, a car for each
  occupancy): the tour's car, for the tours tracked here, so that 1.x's
  annotations after this step (at-work subtour mode choice sets
  ``selected_vehicle`` again for the whole tours table) keep it;
- ``tours.tour_mode`` and its logsum: new for the tours that chose again;
  ``tours.tour_mode_before_tracking``: tour mode choice's choice;
- ``vehicles.vehicle_uses``: how many times the car leaves home.

The tracking draws no random numbers; the tours that choose again draw theirs
from this step's own streams, as a 1.x step would. A household is never split
between worker processes, so the step gives the same results in one process or
several.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..component import SKIMS, Component
from ..day_state import (FREE_FROM, HOME_BY, DropOffs, fallback_cars, passenger_tours, tour_times,
                         vehicle_settings)
from ..spec.legacy import read_settings
from .tour_mode_choice import escortee_tour_modes, tour_mode_choice_component

logger = logging.getLogger("asim_core.household_vehicle_tracking")

STEP = "household_vehicle_tracking"
TIMELINE_COLUMNS = ["person_id", "origin", "destination"]  # the tours' minutes on their people's day (day_state)
CAR_COLUMNS = ["vehicle_id", "leave", "back"]  # TOUR_BY_TOUR's cars_in_use: the settled tours' cars, and when

TOUR_COLUMNS = ["household_id", "tour_category", "start", "end", "tour_mode", "selected_vehicle"]
VEHICLE_COLUMNS = ["household_id", "vehicle_type", "vehicle_num"]
CATEGORY_ORDER = {"mandatory": 0, "joint": 1}  # the rest after these

KEPT, CARPOOL, OTHER_CAR, NO_CAR, PARENT_CAR = "kept", "carpool", "other_car", "no_car", "parent_car"
CHOSE_AGAIN, WITH_CHAUFFEUR, PASSENGER = "chose_again", "with_chauffeur", "passenger"
STATUSES = ["", KEPT, CARPOOL, OTHER_CAR, NO_CAR, CHOSE_AGAIN, WITH_CHAUFFEUR, PARENT_CAR, PASSENGER]


def chauffeur_tours(school_tour_ids, chauf_tour_id) -> dict:
    """School escorting's bundles as {escorted child's school tour: chauffeur's tour}; a school
    tour in two bundles (outbound and inbound) gets the later one's, as 1.x's tour mode choice."""
    out = {}
    for ids, chauf in zip(np.asarray(school_tour_ids, dtype=object), np.asarray(chauf_tour_id)):
        for t in str(ids).split("_"):
            if t and t != "nan":
                out[int(t)] = int(chauf)
    return out


def ride_with_chauffeur(tour_ids, escorted: dict, applies, status, selected, non_household: str) -> None:
    """In place: each escorted child's tour that uses a car (``applies``) rides in its chauffeur's
    (``with_chauffeur``), with that tour's ``selected_vehicle`` (a car from outside the household
    if the chauffeur's tour has none)."""
    if not escorted:
        return
    index = pd.Index(tour_ids)
    pos = index.get_indexer(list(escorted))
    cpos = index.get_indexer(list(escorted.values()))
    for p, q in zip(pos, cpos):
        if p < 0 or not applies[p]:
            continue
        status[p] = WITH_CHAUFFEUR
        v = selected[q] if q >= 0 else None
        selected[p] = v if isinstance(v, str) else non_household


def track_vehicles(tours: pd.DataFrame, vehicles: pd.DataFrame, *, shared_ride_modes, non_household: str,
                   carpool_together: bool = True, escorted: dict | None = None,
                   minutes: pd.DataFrame | None = None, passengers=None,
                   in_use: pd.DataFrame | None = None, first: str = "leave") -> pd.DataFrame:
    """
    The tracking rules, on whole tables: ``tours`` indexed by tour ID with TOUR_COLUMNS
    (and ``parent_tour_id`` if there are at-work subtours), ``vehicles`` indexed by vehicle
    ID with VEHICLE_COLUMNS; ``escorted``: {escorted child's school tour: chauffeur's tour}
    (``chauffeur_tours``), tours that take no car from home. ``minutes``: each tour's ``leave``, ``latest``
    and ``back`` minutes (day_state.tour_times), the times compared instead of hours. ``passengers``: for each
    tour, whether no one on it can drive (day_state.passenger_tours): it takes no car. ``in_use``: when cars are
    already out (``CAR_COLUMNS``, with ``minutes``; TOUR_BY_TOUR): a tour takes them before or after. ``first``:
    with ``minutes``, who takes a car first: who can ``leave`` first, or who must (``latest``). Returns, in the
    tours' order, ``vehicle_id``, ``vehicle_tracking`` and ``selected_vehicle`` (as plain values).
    """
    escorted = escorted or {}
    selected = tours["selected_vehicle"].astype(object)
    uses_car = selected.notna() & (selected != non_household)
    atwork = tours["tour_category"].astype(object).eq("atwork").to_numpy()
    out_vehicle = np.full(len(tours), -1, dtype=np.int64)
    out_status = np.full(len(tours), "", dtype=object)
    out_selected = selected.to_numpy(dtype=object).copy()

    # the household's cars: vehicle IDs, types, in vehicle_num order
    cars = vehicles.sort_values(["household_id", "vehicle_num"])
    cars_by_hh: dict = {}
    for vid, hh, vtype in zip(cars.index.to_numpy(), cars["household_id"].to_numpy(),
                              cars["vehicle_type"].astype(object).to_numpy()):
        cars_by_hh.setdefault(hh, []).append((vid, vtype))

    # the tours that take a household car from home, in the order they leave (an escorted child or another
    # passenger doesn't)
    riders = np.zeros(len(tours), dtype=bool) if passengers is None else np.asarray(passengers, dtype=bool)
    riders = riders & uses_car.to_numpy() & ~atwork
    out_status[riders] = PASSENGER
    pos = np.flatnonzero(uses_car.to_numpy() & ~atwork & ~riders & ~tours.index.isin(list(escorted)))
    timed = minutes is not None
    if timed:  # the minutes each tour can leave (earliest, latest) and be back, by position
        m = minutes.reindex(tours.index)
        leave_at, latest_at, back_at = (m[c].to_numpy(dtype=np.float64) for c in ("leave", "latest", "back"))
    order = pd.DataFrame({
        "pos": pos,
        "hh": tours["household_id"].to_numpy()[pos],
        "start": ((latest_at if first == "latest" else leave_at) if timed else tours["start"].to_numpy())[pos],
        "rank": tours["tour_category"].astype(object).map(CATEGORY_ORDER).fillna(2).to_numpy()[pos],
        "id": tours.index.to_numpy()[pos],
    }).sort_values(["hh", "start", "rank", "id"], kind="stable")
    shared = tours["tour_mode"].astype(object).isin(list(shared_ride_modes)).to_numpy()
    ends = tours["end"].to_numpy()
    starts = tours["start"].to_numpy()

    taken: dict = {}  # vehicle ID -> when it is already out
    if in_use is not None:
        for vid, *out in in_use.sort_values("leave")[CAR_COLUMNS].itertuples(index=False):
            taken.setdefault(vid, []).append(out)

    uses = {}  # vehicle ID -> times it leaves home
    hh_now = None
    for p, hh in zip(order["pos"].to_numpy(), order["hh"].to_numpy()):
        if hh != hh_now:  # a new household: every car at home
            hh_now = hh
            fleet = cars_by_hh.get(hh, [])
            back = {vid: -np.inf for vid, _ in fleet}  # the period (or minute) each car is back home
            out_at = {}  # car -> (period it left, whether it left on a shared ride)
        start, end, want = starts[p], ends[p], out_selected[p]
        # on the day state's timeline: free if back by the latest minute the tour can leave; away until it's back
        leave, by, home = (leave_at[p], latest_at[p], back_at[p]) if timed else (start, start, end)
        # riding together: a shared-ride tour leaving with another one, in its car
        if carpool_together and shared[p]:
            together = [vid for vid, (left, sr) in out_at.items() if sr and left == start and back[vid] > leave]
            if together:
                vid = together[0]
                back[vid] = max(back[vid], home)
                out_vehicle[p], out_status[p] = vid, CARPOOL
                out_selected[p] = dict(fleet)[vid]
                continue
        free = [(vid, vtype) for vid, vtype in fleet if back[vid] <= by]
        if taken:
            waits = {vid: _wait(taken.get(vid, ()), max(leave, back[vid]), by, home + max(0.0, back[vid] - leave))
                     for vid, _ in free}
            free = [(vid, vtype) for vid, vtype in free if waits[vid] is not None]
        same_type = [vid for vid, vtype in free if vtype == want]
        if same_type:
            vid, status = same_type[0], KEPT
        elif free:
            vid, status = free[0][0], OTHER_CAR
        else:
            out_status[p], out_selected[p] = NO_CAR, non_household
            continue
        back[vid] = home + max(0.0, back[vid] - leave) if timed else end  # it waits for the car if need be
        if taken:
            back[vid] += waits[vid]
        out_at[vid] = (start, bool(shared[p]))
        uses[vid] = uses.get(vid, 0) + 1
        out_vehicle[p], out_status[p] = vid, status
        out_selected[p] = dict(fleet)[vid]

    # at-work subtours: the car their parent tour has (a household car or not)
    sub = np.flatnonzero(uses_car.to_numpy() & atwork)
    if len(sub):
        parent_ids = pd.to_numeric(pd.Series(tours["parent_tour_id"].to_numpy()[sub])).to_numpy()
        parent_pos = pd.Index(tours.index).get_indexer(np.nan_to_num(parent_ids, nan=-1).astype(np.int64))
        has_parent = parent_pos >= 0
        pv = np.where(has_parent, out_vehicle[np.maximum(parent_pos, 0)], -1)
        out_vehicle[sub] = pv
        out_status[sub] = PARENT_CAR
        out_selected[sub] = np.where(has_parent, out_selected[np.maximum(parent_pos, 0)], non_household)

    ride_with_chauffeur(tours.index, escorted, uses_car.to_numpy() & ~atwork, out_status, out_selected,
                        non_household)
    result = pd.DataFrame({"vehicle_id": out_vehicle, "vehicle_tracking": out_status,
                           "selected_vehicle": out_selected}, index=tours.index)
    result.attrs["vehicle_uses"] = uses
    return result


def _wait(taken, leave, by, home) -> float | None:
    """The minutes a tour that can leave at ``leave`` waits for a car already out at times (``taken``: from, to,
    in order) to be home again before the car's next use; None: it would have to leave after ``by``."""
    wait = 0.0
    for out, back in taken:
        if home + wait <= out:
            break
        wait = max(wait, back - leave)
    return wait if leave + wait <= by else None


def vehicle_for_mode(modes, *, car_modes, shared_ride_modes, non_household: str) -> np.ndarray:
    """The vehicle of a tour with no household car, by its mode: a car from outside the household
    for the modes that use a car, none for the others."""
    modes = np.asarray(modes, dtype=object)
    uses_a_car = np.isin(modes, list(car_modes) + list(shared_ride_modes))
    return np.where(uses_a_car, non_household, None).astype(object)


OCCUPANCY_PREFIX = "vehicle_occup_"


def _occupancy_columns(available) -> list[str]:
    """1.x's vehicle allocation columns (vehicle_occup_1, ...) the tours have."""
    return sorted(c for c in available.get("tours", ()) if c.startswith(OCCUPANCY_PREFIX))


def _categorical(values, current) -> pd.Categorical:
    """``values`` with ``current``'s categories (and any new ones)."""
    cats = list(current.cat.categories) if isinstance(current.dtype, pd.CategoricalDtype) else []
    cats += sorted({v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))} - set(cats))
    return pd.Categorical(values, categories=cats)


def household_vehicle_tracking(configs_dirs) -> Component:
    day, s = vehicle_settings(configs_dirs)
    timed = s.TIMES == "minutes"  # on the day state's timeline (minutes)
    # the household's cars: by default as many interchangeable cars as auto ownership says, a car for each tour
    # whose mode drives one (day_state.fallback_cars); USE_VEHICLE_MODELS: the region's own vehicle models
    # (vehicle type choice's vehicles table, vehicle allocation's selected_vehicle)
    use_models = s.USE_VEHICLE_MODELS
    shared_ride_modes = s.SHARED_RIDE_MODES
    carpool_together = s.SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR
    non_household = s.NON_HOUSEHOLD_VEHICLE
    least_age = s.MINIMUM_DRIVING_AGE  # shared rides of younger people only hold no car (0: off)
    car_modes = s.MODES_NEEDING_A_HOUSEHOLD_CAR
    drop_offs = DropOffs.of(s)  # SCHOOL_DROP_OFFS_BY_CAR
    # tour mode choice's own model, for the tours that choose again
    mode_choice = (tour_mode_choice_component(configs_dirs, with_annotations=False)
                   if s.CHOOSE_MODE_AGAIN else None)
    logsum_column = mode_choice.info["model"].logsum_column if mode_choice is not None else None
    # the columns tour mode choice itself makes (its choice, logsum and annotations): hidden from the
    # model when it chooses again, so it sees the tours as it did the first time
    made_by_mode_choice = set(tour_mode_choice_component(configs_dirs).provides.get("tours", ())) \
        if mode_choice is not None else set()
    # how the car modes are treated when a tour chooses again: taken away, or a utility penalty
    penalty = s.CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR
    if penalty == "unavailable":
        change = {"unavailable": car_modes}
        rule_text = f"without {', '.join(car_modes)}"
    else:
        change = {"penalties": {m: penalty for m in car_modes}}
        rule_text = f"with {penalty:g} added to the utility of {', '.join(car_modes)}"
    # the run's traced household (1.x's trace_hh_id): its tracking, and its tours' re-choices, in the trace files
    trace_hh = (read_settings(configs_dirs, "settings.yaml", mandatory=False) or {}).get("trace_hh_id")
    rule = (f"tours with no household car free that need one ({', '.join(car_modes)}) choose their tour mode "
            f"again with tour mode choice's own model and spec, {rule_text}" if mode_choice is not None
            else "tours with no household car free keep their mode, with a car from outside the household")
    if least_age:
        rule += f"; shared rides of people under {least_age:g} only hold no household car"

    def resolve_needs(available):
        tours_have = set(available.get("tours", ()))
        tour_cols = set(TOUR_COLUMNS) | ({"parent_tour_id"} & tours_have)
        if use_models:
            if "vehicles" not in available or "selected_vehicle" not in tours_have:
                from ..component import MissingInputError

                raise MissingInputError("USE_VEHICLE_MODELS: needs the vehicles table and tours.selected_vehicle "
                                        "(vehicle type choice and vehicle allocation)")
            needs = {"tours": tour_cols | set(_occupancy_columns(available)), "vehicles": set(VEHICLE_COLUMNS)}
        else:  # the cars from auto ownership; 1.x's selected_vehicle (if any) updated for tours that lose theirs
            needs = {"tours": (tour_cols - {"selected_vehicle"}) | ({"selected_vehicle"} & tours_have),
                     "households": {"auto_ownership"}}
        if least_age:
            if "age" not in available.get("persons", ()):
                from ..component import MissingInputError

                raise MissingInputError("MINIMUM_DRIVING_AGE: needs persons.age (0 turns the rule off)")
            needs["persons"] = {"age"}
            needs["tours"].add("person_id")
            if "joint_tour_participants" in available:
                needs["joint_tour_participants"] = {"tour_id", "person_id"}
        if "escort_bundles" in available:  # school escorting: escorted children ride in their chauffeur's car
            needs["escort_bundles"] = {"school_tour_ids", "chauf_tour_id"}
        if timed:  # each tour's minutes on its people's day: the travel by its mode, every person's tours
            needs["tours"] |= set(TIMELINE_COLUMNS) | ({FREE_FROM, HOME_BY} & tours_have)
            if "cars_in_use" in available:
                needs["cars_in_use"] = set(CAR_COLUMNS)
            if "joint_tour_participants" in available:
                needs["joint_tour_participants"] = {"tour_id", "person_id"}
            needs[SKIMS] = day.travel.skim_names()
        if mode_choice is not None:
            as_first_time = dict(available)
            as_first_time["tours"] = set(available.get("tours", ())) - made_by_mode_choice
            for t, cols in mode_choice.resolve_needs(as_first_time).items():
                needs.setdefault(t, set()).update(cols)
            if logsum_column in available.get("tours", ()):
                needs["tours"].add(logsum_column)
        return {t: sorted(c) for t, c in needs.items()}

    def run(ctx):
        logger.info("%s: %s", STEP, rule)
        tours = ctx.table_frame("tours")
        region_selected = None
        if not use_models:  # each household's cars from auto ownership, interchangeable
            hh = ctx.table_frame("households", ["auto_ownership"])
            vehicles, selected = fallback_cars(hh.auto_ownership, tours.tour_mode, s)
            if "selected_vehicle" in tours.columns:
                region_selected = tours["selected_vehicle"]
            tours = tours.assign(selected_vehicle=selected)
        else:
            vehicles = ctx.table_frame("vehicles", VEHICLE_COLUMNS)
        escorted = {}
        if ctx.has("escort_bundles") and "chauf_tour_id" in ctx.declared("escort_bundles"):
            escorted = chauffeur_tours(ctx.column("escort_bundles", "school_tour_ids"),
                                       ctx.column("escort_bundles", "chauf_tour_id"))
        members = (pd.DataFrame({c: ctx.column("joint_tour_participants", c) for c in ("tour_id", "person_id")})
                   if (timed or least_age) and ctx.has("joint_tour_participants") else None)
        minutes = tour_times(ctx, day, tours, members) if timed else None
        riders = (passenger_tours(tours, ctx.table_frame("persons", ["age"]).age, s, members) if least_age
                  else None)
        result = track_vehicles(tours, vehicles, shared_ride_modes=shared_ride_modes,
                                non_household=non_household, carpool_together=carpool_together,
                                escorted=escorted, minutes=minutes, passengers=riders,
                                in_use=ctx.table_frame("cars_in_use", CAR_COLUMNS) if ctx.has("cars_in_use") else None)
        status = result["vehicle_tracking"].to_numpy(dtype=object).copy()
        vehicle = result["selected_vehicle"].to_numpy(dtype=object).copy()
        modes_before = tours["tour_mode"].astype(object).to_numpy()
        modes = modes_before.copy()
        out = {}
        logsums = None
        if mode_choice is not None and logsum_column in tours.columns:  # declared: written in every process
            logsums = tours[logsum_column].to_numpy(dtype=np.float64).copy()
            out[logsum_column] = logsums
        if mode_choice is not None:
            ids = tours.index.to_numpy()
            atwork = tours["tour_category"].astype(object).eq("atwork").to_numpy()
            again = np.flatnonzero((status == NO_CAR) & np.isin(modes_before, car_modes) & ~atwork)
            if len(again):
                traced = ids[tours["household_id"].to_numpy() == trace_hh] if trace_hh else ()
                new_modes, new_logsums = mode_choice.info["choose_again"](ctx, ids[again], trace=traced, **change)
                ok = np.array([m is not None for m in new_modes], dtype=bool)
                if (~ok).any():
                    logger.warning("%s: %d tours have no mode left without a household car; they keep theirs",
                                   STEP, int((~ok).sum()))
                modes[again[ok]] = new_modes[ok]
                status[again[ok]] = CHOSE_AGAIN
                if logsums is not None:
                    logsums[again[ok]] = new_logsums[ok]
            # a school-escorted child's tour takes its chauffeur's mode (as tour mode choice makes it)
            if mode_choice.info["resolved"].get("escort"):
                forced = np.asarray(escortee_tour_modes(
                    modes, ids, ctx.column("escort_bundles", "school_tour_ids"),
                    ctx.column("escort_bundles", "chauf_tour_id")), dtype=object)
                if drop_offs is not None:
                    driven = drop_offs.child_tours(forced, ids, ctx.column("escort_bundles", "school_tour_ids"))
                    logger.info("%s: SCHOOL_DROP_OFFS_BY_CAR: %d children taken to or from school on a drive-to-transit "
                                "tour have a shared-ride tour", STEP, int((driven != forced).sum()))
                    forced = driven
                follow = forced != modes
                modes = forced
                status[follow] = WITH_CHAUFFEUR
            changed = modes != modes_before
            vehicle[changed] = vehicle_for_mode(modes[changed], car_modes=car_modes,
                                                shared_ride_modes=shared_ride_modes, non_household=non_household)
            result.loc[changed, "vehicle_id"] = -1
            # escorted children: in their chauffeur's car as it is now
            uses = np.isin(modes, car_modes + shared_ride_modes) & ~atwork
            ride_with_chauffeur(ids, escorted, uses, status, vehicle, non_household)
            out["tour_mode"] = _categorical(modes, tours["tour_mode"])
            out["tour_mode_before_tracking"] = _categorical(modes_before, tours["tour_mode"])
        if trace_hh:
            here = np.flatnonzero(tours["household_id"].to_numpy() == trace_hh)
            ctx.tracer.write(ctx.step, "tracking",
                             ["tour_id", "tour_category", "start", "end", "tour_mode_before_tracking", "tour_mode",
                              "selected_vehicle_allocated", "vehicle_id", "selected_vehicle", "vehicle_tracking"],
                             [[tours.index[i], tours["tour_category"].iloc[i], tours["start"].iloc[i],
                               tours["end"].iloc[i], modes_before[i], modes[i], tours["selected_vehicle"].iloc[i],
                               result["vehicle_id"].iloc[i], vehicle[i], status[i]] for i in here])
        counts = pd.Series(status).value_counts()
        logger.info("%s: %s", STEP, ", ".join(f"{k} {v}" for k, v in counts.items() if k))
        uses = result.attrs["vehicle_uses"]
        if not use_models:  # the tracking's columns; 1.x's selected_vehicle, if any, only for tours that lost theirs
            out.update({"vehicle_id": result["vehicle_id"].to_numpy(dtype=np.int64),
                        "vehicle_tracking": pd.Categorical(status, categories=STATUSES)})
            if region_selected is not None:
                lost = (status == NO_CAR) | (modes != modes_before)
                values = region_selected.astype(object).to_numpy().copy()
                values[lost] = vehicle[lost]
                out["selected_vehicle"] = _categorical(list(values) + [non_household], region_selected)[:-1]
            return {"tours": out}
        before = tours["selected_vehicle"]
        # 1.x's vehicle allocation columns: the tour's car at every occupancy, for the tours tracked here
        # (1.x's annotations after this step, at at-work subtour mode choice, set selected_vehicle again
        # from them, for the whole tours table)
        tracked = (status != "") & (status != PASSENGER)  # (a passenger's ride: as 1.x allocated it)
        for col in [c for c in tours.columns if c.startswith(OCCUPANCY_PREFIX)]:
            values = tours[col].astype(object).to_numpy().copy()
            values[tracked] = np.where(pd.isna(vehicle[tracked]), non_household, vehicle[tracked])
            out[col] = _categorical(list(values) + [non_household], tours[col])[:-1]
        out.update({
            "vehicle_id": result["vehicle_id"].to_numpy(dtype=np.int64),
            "vehicle_tracking": pd.Categorical(status, categories=STATUSES),
            "selected_vehicle": _categorical(list(vehicle) + [non_household], before)[:-1],
            "selected_vehicle_allocated": _categorical(list(before.astype(object)) + [non_household], before)[:-1],
        })
        return {
            "tours": out,
            "vehicles": {
                "vehicle_uses": np.array([uses.get(v, 0) for v in vehicles.index.to_numpy()], dtype=np.int64),
            },
        }

    tour_out = ["vehicle_id", "vehicle_tracking", "selected_vehicle", "selected_vehicle_allocated"]
    if mode_choice is not None:
        tour_out += ["tour_mode", "tour_mode_before_tracking"] + ([logsum_column] if logsum_column else [])

    def resolve_provides(available):
        if not use_models:
            keep = {"selected_vehicle"} & set(available.get("tours", ()))
            return {"tours": [c for c in tour_out if c != "selected_vehicle_allocated"
                              and (c != "selected_vehicle" or keep)]}
        return {"tours": tour_out + _occupancy_columns(available), "vehicles": ["vehicle_uses"]}

    return Component(
        name=STEP, run=run, resolve_needs=resolve_needs, resolve_provides=resolve_provides,
        provides={"tours": tour_out, "vehicles": ["vehicle_uses"]},
        description=f"household cars followed through the day, one tour at a time per car; {rule}",
    )
