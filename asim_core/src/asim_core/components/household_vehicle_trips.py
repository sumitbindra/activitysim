"""
Household vehicle tracking, trip by trip: each household car followed through
its tour's trips, so that a car is driven only from where it is, and comes back.

The tour step (``household_vehicle_tracking``) gives each tour that uses a
household car a specific car that is free for the whole tour. Trip mode choice
then chooses each trip's mode on its own, and in 1.x's models a drive-alone
tour's trips can walk, take a TNC or a taxi part of the way: the car is left at
a stop, or appears where it never went. This step runs right after
``trip_mode_choice`` and follows the car trip by trip.

For each tour with a household car (its at-work subtours inside it, where the
car is wherever the tour left it), trips in order, the car starting at home:

- A trip in ``TRIP_MODES_DRIVING_THE_CAR`` (drive alone) takes the car from
  where the trip starts to where it goes; a drive-to-transit trip
  (``TRIP_MODES_DRIVING_TO_TRANSIT``), outbound, leaves it at a park-and-ride
  lot, and inbound brings it back from there; a shared-ride trip
  (``SHARED_RIDE_MODES``) takes it if it is where the trip starts (a household
  member drives it), and otherwise rides in someone else's car. Other modes
  leave the car where it is.
- **Rule 1, the car isn't there:** a trip whose mode needs the car where it
  isn't chooses its mode again (``chose_again``), those modes taken away or
  penalised (``TRIP_CAR_NOT_THERE``: ``unavailable`` or a number added to
  their utility). A trip that still chooses one drives a car from outside the
  household (``other_car``).
- **Rule 2, the car would be left behind:** a trip that leaves the car where it
  is, when no later trip of the tour starts there (or, for a car at a
  park-and-ride lot, the tour's last trip), chooses its mode again with the
  modes that leave it taken away or penalised (``TRIP_CAR_LEFT_BEHIND``). A
  trip that still leaves it leaves the car there (``left_behind``). A car at
  home isn't left behind (it isn't used); a car driven back to the home zone
  partway through the tour is, if a later trip would drive it from somewhere
  else (an at-work subtour home whose trip back to work walks, before the
  drive home from work).
- Otherwise the trip keeps its mode: ``drove`` (it moves the car), ``rode`` (a
  shared ride in someone else's car), or nothing.

Trips choose again with trip mode choice's own model, settings and
coefficients (``choose_again``), with this step's random numbers, as a 1.x step
would draw them; traced households' re-choices are in the trace files
``household_vehicle_tracking_trips.choose_again.round<n>.<purpose>.*`` (one round per trip
position in the tours, in order).

A school-escorted child's tour isn't followed: the child rides in the
chauffeur's car. An escorted child's trip takes the mode of the chauffeur's trip
it rides on (same origin, destination, departure and escort participants), for
the chauffeur trips followed here (``with_chauffeur``). 1.x's trip mode choice
means to do the same (``force_escortee_trip_modes_to_match_chauffeur``) but
matches the other way round, giving the chauffeur's trip the child's mode; this
step matches as intended, so a chauffeur's trip keeps the car's mode.

Columns written:

- ``trips.trip_mode`` and its logsum: new for the trips that chose again;
  ``trips.trip_mode_before_tracking``: trip mode choice's choice;
- ``trips.vehicle_id``: the household car the trip drives (-1: none);
- ``trips.vehicle_tracking``: what happened, as above;
- ``trips.driver_trip_id``, ``trips.driver_person_id``: whose trip a trip in a
  household car goes with, and who drives it (``who_drives``; -1: not known);
- ``tours.vehicle_back_home``: 1 if the tour's car is home at the end of the
  tour, 0 if not, -1 for tours this step doesn't follow.

A household is never split between worker processes, so the step gives the same
results in one process or several.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..component import Component
from ..day_state import vehicle_settings
from ..spec.legacy import read_settings
from .runtime import plain
from .trip_mode_choice import trip_mode_choice

logger = logging.getLogger("asim_core.household_vehicle_trips")

STEP = "household_vehicle_tracking_trips"

TRIP_COLUMNS = ["household_id", "tour_id", "trip_num", "outbound", "origin", "destination", "depart", "trip_mode"]
TOUR_COLUMNS = ["household_id", "tour_category", "origin", "start", "vehicle_id"]
DRIVER_COLUMNS = ["driver_trip_id", "driver_person_id"]
LOT = -2  # the car is at a park-and-ride lot

DROVE, RODE, CHOSE_AGAIN, OTHER_CAR, LEFT_BEHIND, WITH_CHAUFFEUR = (
    "drove", "rode", "chose_again", "other_car", "left_behind", "with_chauffeur")
STATUSES = ["", DROVE, RODE, CHOSE_AGAIN, OTHER_CAR, LEFT_BEHIND, WITH_CHAUFFEUR]


def tour_sequences(trips: pd.DataFrame, tours: pd.DataFrame, skip_tours=()) -> pd.DataFrame:
    """
    The trips of each tour with a household car (``tours.vehicle_id`` >= 0), in
    the order the car meets them: the tour's outbound trips, its at-work
    subtours' trips (in the order they leave), its inbound trips. ``trips``
    indexed by trip ID with TRIP_COLUMNS; ``tours`` indexed by tour ID with
    TOUR_COLUMNS (and ``parent_tour_id``). Tours in ``skip_tours`` aren't
    followed. Returns one row per trip: chain (the tour from home), pos (its
    place in the chain), trip_id, origin, destination, outbound, mode, home
    (the chain's starting zone) and last (the chain's last trip).
    """
    cat = tours["tour_category"].astype(object)
    atwork = cat.eq("atwork").to_numpy()
    followed = (tours["vehicle_id"].to_numpy() >= 0) & ~atwork & ~tours.index.isin(list(skip_tours))
    chain_of = pd.Series(tours.index[followed], index=tours.index[followed])
    if atwork.any() and "parent_tour_id" in tours:
        sub = tours[atwork]
        parent = pd.to_numeric(sub["parent_tour_id"], errors="coerce")
        inside = parent.isin(chain_of.index)
        chain_of = pd.concat([chain_of, pd.Series(parent[inside].astype(np.int64).to_numpy(),
                                                  index=sub.index[inside])])
    t = trips[trips["tour_id"].isin(chain_of.index)]
    if t.empty:
        return pd.DataFrame(columns=["chain", "pos", "trip_id", "origin", "destination", "outbound", "mode",
                                     "home", "last"])
    tour_id = t["tour_id"].to_numpy()
    chain = chain_of.reindex(tour_id).to_numpy()
    is_sub = tour_id != chain
    outbound = t["outbound"].astype(bool).to_numpy()
    # order within a chain: the tour's outbound trips (0), its subtours (1, by their start), its inbound trips (2)
    phase = np.where(is_sub, 1, np.where(outbound, 0, 2))
    sub_start = np.where(is_sub, tours["start"].reindex(tour_id).to_numpy(), 0)
    seq = pd.DataFrame({
        "chain": chain, "phase": phase, "sub_start": sub_start, "sub_id": np.where(is_sub, tour_id, 0),
        "sub_leg": np.where(outbound, 0, 1), "trip_num": t["trip_num"].to_numpy(),
        "trip_id": t.index.to_numpy(), "origin": t["origin"].to_numpy(), "destination": t["destination"].to_numpy(),
        "outbound": outbound, "mode": t["trip_mode"].astype(object).to_numpy(),
    }).sort_values(["chain", "phase", "sub_start", "sub_id", "sub_leg", "trip_num"], kind="stable")
    seq["pos"] = seq.groupby("chain").cumcount()
    seq["home"] = tours["origin"].reindex(seq["chain"].to_numpy()).to_numpy()
    seq["last"] = seq.groupby("chain")["pos"].transform("max").eq(seq["pos"])
    return seq[["chain", "pos", "trip_id", "origin", "destination", "outbound", "mode", "home", "last"]] \
        .reset_index(drop=True)


def escorted_tours(ctx, tour_of: pd.Series) -> tuple[pd.Series, set]:
    """School escorting's trips' chauffeur tours (by trip ID), and the escorted children's tours, whose trips
    follow their chauffeur's. ``tour_of``: every trip's tour, by trip ID."""
    se_ids = ctx.ids("school_escort_trips")
    chauf = pd.Series(ctx.column("school_escort_trips", "chauf_tour_id"), index=pd.Index(se_ids))
    tour = tour_of.reindex(se_ids)
    escortee = tour.index[(tour.to_numpy() != chauf.to_numpy()) & tour.notna().to_numpy()]
    return chauf, set(tour_of.loc[tour_of.index.intersection(escortee)].tolist())


ESCORT_KEYS = ["origin", "destination", "depart", "escort_participants"]


def chauffeur_trip_modes(trips: pd.DataFrame, chauf_tour_id: pd.Series, modes, chauffeur_trips) -> np.ndarray:
    """
    ``modes`` (one per row of ``trips``) with each escorted child's trip given the
    mode of its chauffeur's trip: the trip of the chauffeur's tour with the same
    origin, destination, departure and escort participants. Only chauffeur trips in
    ``chauffeur_trips`` (trip IDs) are matched. ``trips``: by trip ID, ESCORT_KEYS
    and tour_id; ``chauf_tour_id``: school escorting's trips' chauffeur tours, by
    trip ID. (1.x's force_escortee_trip_modes_to_match_chauffeur merges on the
    trip's own tour ID, so it gives a chauffeur's trip the child's mode instead.)
    """
    modes = np.asarray(modes, dtype=object).copy()
    se_ids = trips.index.intersection(chauf_tour_id.index)
    if len(se_ids) == 0:
        return modes
    se = trips.loc[se_ids, ESCORT_KEYS + ["tour_id"]].copy()
    se["chauf_tour_id"] = chauf_tour_id.reindex(se_ids).to_numpy()
    se["mode"] = modes[trips.index.get_indexer(se_ids)]
    is_chauffeur = se["tour_id"].to_numpy() == se["chauf_tour_id"].to_numpy()
    drivers = se[is_chauffeur & se.index.isin(np.asarray(chauffeur_trips))]
    drivers = drivers[ESCORT_KEYS + ["tour_id", "mode"]].rename(columns={"tour_id": "chauf_tour_id",
                                                                        "mode": "chauf_mode"})
    riders = se[~is_chauffeur].reset_index()
    matched = riders.merge(drivers, on=ESCORT_KEYS + ["chauf_tour_id"], how="inner")
    matched = matched.drop_duplicates(subset=riders.columns[0], keep="first")
    pos = trips.index.get_indexer(matched[riders.columns[0]].to_numpy())
    modes[pos] = matched["chauf_mode"].to_numpy(dtype=object)
    return modes


def who_drives(trips: pd.DataFrame, rides_on, members: pd.DataFrame | None, ages: pd.Series | None,
               least_age: float) -> pd.DataFrame:
    """
    By trip ID, ``driver_trip_id``, the trip of the person who drives, and ``driver_person_id``, that person: both -1
    for a trip in no household car. ``trips``: by trip ID, person_id, tour_id and vehicle_id (the household car the
    trip drives); ``rides_on``: the trip each goes with, an escorted child's the chauffeur's and any other itself.
    A joint tour's trip is one row for everyone on it (``members``: tour_id, person_id), and the model doesn't say
    which of them drives: the row's person, or the oldest if that person is under ``least_age`` (``ages``: by person).
    """
    person = trips["person_id"].to_numpy(dtype=np.int64)
    if members is not None and least_age:
        age = ages.reindex(members["person_id"].to_numpy()).to_numpy(dtype=np.float64)
        by_age = members.assign(age=-age).sort_values(["tour_id", "age", "person_id"]).drop_duplicates("tour_id")
        oldest = by_age.set_index("tour_id")["person_id"].reindex(trips["tour_id"].to_numpy())
        young = ages.reindex(person).to_numpy(dtype=np.float64) < least_age
        person = np.where(young & oldest.notna().to_numpy(), oldest.fillna(-1).to_numpy(), person).astype(np.int64)
    rides_on = np.asarray(rides_on, dtype=np.int64)
    row = trips.index.get_indexer(rides_on)
    in_car = trips["vehicle_id"].to_numpy()[row] >= 0
    return pd.DataFrame({"driver_trip_id": np.where(in_car, rides_on, -1),
                         "driver_person_id": np.where(in_car, person[row], -1)}, index=trips.index)


def follow_cars(seq: pd.DataFrame, rechoose, *, drive_modes, shared_modes, transit_drive_modes, all_modes,
                car_not_there=None, car_left_behind=None) -> tuple[pd.DataFrame, pd.Series]:
    """
    The rules, on the trips ``tour_sequences`` gives. ``rechoose(trip_ids,
    unavailable=[...], penalties=[...])`` chooses some trips' modes again, with,
    for each trip, a list of modes taken away and a {mode: penalty} added to
    their utility, and returns the modes (None: no usable mode).
    ``car_not_there`` / ``car_left_behind``: None (the modes are taken away) or
    a utility penalty. A trip both rules apply to (a drive-to-transit trip home
    whose car is at its origin, not at the lot) chooses again once, with both
    rules' modes changed; if no mode is left, with rule 1's alone (it leaves the
    car where it is).

    Returns, by trip ID, mode, status and drives (whether the trip drives the
    tour's household car), and, by chain, whether the car is home at the end.
    """
    if seq.empty:
        return (pd.DataFrame(columns=["mode", "status", "drives"]), pd.Series(dtype=bool))
    DA, SR, DT = set(drive_modes), set(shared_modes), set(transit_drive_modes)
    chains, cidx = np.unique(seq["chain"].to_numpy(), return_inverse=True)
    home = seq.groupby("chain")["home"].first().reindex(chains).to_numpy().astype(np.int64)
    car_at = home.copy()
    pos = seq["pos"].to_numpy()
    orig = seq["origin"].to_numpy().astype(np.int64)
    dest = seq["destination"].to_numpy().astype(np.int64)
    outb = seq["outbound"].to_numpy().astype(bool)
    last = seq["last"].to_numpy().astype(bool)
    ids = seq["trip_id"].to_numpy()
    modes = seq["mode"].to_numpy(dtype=object).copy()
    status = np.full(len(seq), "", dtype=object)
    drives = np.zeros(len(seq), dtype=bool)
    # the last place in its chain where a trip starts at each zone (a car left there can be picked up again)
    last_start = pd.Series(pos).groupby([cidx, orig]).max().to_dict()
    # each chain's trips, in order, and whether its car has been driven yet (a car driven back to the home zone
    # partway through is home only if no later trip would drive it from somewhere else)
    moved = np.zeros(len(chains), dtype=bool)
    in_order = np.lexsort((pos, cidx))
    chain_rows = dict(zip(*np.unique(cidx[in_order], return_index=True)))
    chain_end = np.append(np.flatnonzero(np.diff(cidx[in_order])) + 1, len(in_order))
    chain_end = dict(zip(np.unique(cidx[in_order]), chain_end))
    car_using = DA | SR
    every = list(all_modes)

    def moves(m, a, o, ob):
        """Whether each trip takes the car, and where the car is after it."""
        da, sr, dt = np.isin(m, list(DA)), np.isin(m, list(SR)), np.isin(m, list(DT))
        at = a == o
        takes = ((da | sr) & at) | (dt & ob & at) | (dt & ~ob & (a == LOT))
        where = np.where(dt & ob, LOT, 0)
        return takes, where

    def needs_it_elsewhere(m, a, o, ob):
        """Rule 1: each trip's mode needs the car where it isn't."""
        da, dt = np.isin(m, list(DA)), np.isin(m, list(DT))
        return (da & (a != o)) | (dt & ob & (a != o)) | (dt & ~ob & (a != LOT))

    for k in np.unique(pos):
        r = np.flatnonzero(pos == k)
        c, o, ob = cidx[r], orig[r], outb[r]
        a = car_at[c]
        m = modes[r]
        not_there = needs_it_elsewhere(m, a, o, ob)
        takes, _ = moves(m, a, o, ob)
        later = np.array([last_start.get((ci, ai), -1) > k for ci, ai in zip(c, a)], dtype=bool)
        # the car is left behind unless this trip takes it (a car at home isn't left behind: it isn't used; but a
        # car driven back to the home zone, by a subtour from work say, is if a later trip would drive it from
        # somewhere else)
        away = a != home[c]
        for i in np.flatnonzero((a == o) & ~away & ~later & moved[c]):
            rows_after = in_order[chain_rows[c[i]]:chain_end[c[i]]]
            rows_after = rows_after[pos[rows_after] > k]
            m_after = modes[rows_after]
            drive_after = np.isin(m_after, list(DA)) | (np.isin(m_after, list(DT)) & outb[rows_after])
            away[i] = bool((drive_after & (orig[rows_after] != a[i])).any())
        must_take = ((a == o) & away & ~later) | ((a == LOT) & last[r])
        left = ~not_there & ~takes & must_take
        again = np.flatnonzero(not_there | left)
        if len(again):
            def changes(js, rule_2=True):
                unavailable, penalties = [], []
                for j in js:
                    gone = {}  # mode -> None (taken away) or a penalty
                    if not_there[j]:  # rule 1: the modes that need the car where it isn't
                        for x_ in (DA if a[j] != o[j] else set()) | (
                                DT if (a[j] != o[j] if ob[j] else a[j] != LOT) else set()):
                            gone[x_] = car_not_there
                    if rule_2 and must_take[j]:  # rule 2: the modes that leave it
                        keep = (car_using | (DT if ob[j] else set())) if a[j] != LOT else DT
                        for x_ in set(every) - keep:
                            v = car_left_behind
                            gone[x_] = None if (v is None or gone.get(x_, 0.0) is None) else gone.get(x_, 0.0) + v
                    unavailable.append([x_ for x_ in every if x_ in gone and gone[x_] is None])
                    penalties.append({x_: gone[x_] for x_ in every if x_ in gone and gone[x_] is not None})
                return {"unavailable": unavailable, "penalties": penalties}

            new = np.asarray(rechoose(ids[r[again]], **changes(again)), dtype=object)
            # both rules and no mode left (trip mode choice offers no mode that takes the car from here): rule 1
            # alone, so that the trip doesn't drive a car that isn't there; the car is left where it is
            both = np.array([x_ is None for x_ in new], dtype=bool) & not_there[again] & must_take[again]
            if both.any():
                new[both] = np.asarray(rechoose(ids[r[again[both]]], **changes(again[both], rule_2=False)),
                                       dtype=object)
            ok = np.array([x_ is not None for x_ in new], dtype=bool)
            modes[r[again[ok]]] = new[ok]
            m = modes[r]
        takes, lot = moves(m, a, o, ob)
        still_not_there = needs_it_elsewhere(m, a, o, ob)
        new_at = np.where(takes, np.where(lot == LOT, LOT, dest[r]), a)
        car_at[c] = new_at
        moved[c[takes]] = True
        drives[r] = takes
        s = np.where(takes, DROVE, np.where(np.isin(m, list(SR)), RODE, "")).astype(object)
        chosen = not_there | left  # the trips that chose again: driving a car from outside the household,
        s[chosen] = np.where(still_not_there[chosen], OTHER_CAR,  # leaving the car behind, or as the rules ask
                             np.where(must_take[chosen] & ~takes[chosen], LEFT_BEHIND, CHOSE_AGAIN))
        status[r] = s
    trips = pd.DataFrame({"mode": modes, "status": status, "drives": drives}, index=pd.Index(ids, name="trip_id"))
    return trips, pd.Series(car_at == home, index=chains)


def household_vehicle_tracking_trips(configs_dirs) -> Component:
    _, s = vehicle_settings(configs_dirs)
    shared = s.SHARED_RIDE_MODES
    least_age = s.MINIMUM_DRIVING_AGE
    drive = s.TRIP_MODES_DRIVING_THE_CAR
    transit_drive = s.TRIP_MODES_DRIVING_TO_TRANSIT
    # the modes that need the car elsewhere, or leave it: taken away (None), or a utility penalty
    not_there, left_behind = (None if v == "unavailable" else v for v in (s.TRIP_CAR_NOT_THERE, s.TRIP_CAR_LEFT_BEHIND))
    mode_choice = trip_mode_choice(configs_dirs, with_annotations=False)
    alternatives = list(mode_choice.info["model"].alternatives)
    logsum_column = mode_choice.info["logsum_column"]
    # the columns trip mode choice makes: hidden from the model when it chooses again, so it sees the trips as
    # it did the first time
    made_by_mode_choice = set(trip_mode_choice(configs_dirs).provides.get("trips", ()))
    trace_hh = (read_settings(configs_dirs, "settings.yaml", mandatory=False) or {}).get("trace_hh_id")

    def how(value):
        return "taken away" if value is None else f"with {value:g} added to their utility"

    rule = (f"trips of tours with a household car follow the car: a trip whose mode needs the car where it "
            f"isn't ({', '.join(drive + transit_drive)}) chooses its mode again with trip mode choice's own "
            f"model and spec, those modes {how(not_there)}; a trip that would leave the car where no later trip "
            f"of the tour starts chooses again, the modes that leave it {how(left_behind)}")

    def resolve_needs(available):
        trips_have, tours_have = set(available.get("trips", ())), set(available.get("tours", ()))
        if "vehicle_id" not in tours_have:
            from asim_core.component import MissingInputError

            raise MissingInputError("tours.vehicle_id: household_vehicle_tracking must run before this step")
        needs = {"trips": set(TRIP_COLUMNS) | {"person_id"} | ({logsum_column} & trips_have),
                 "tours": set(TOUR_COLUMNS) | ({"parent_tour_id"} & tours_have)}
        if least_age and "joint_tour_participants" in available:
            needs |= {"persons": {"age"}, "joint_tour_participants": {"tour_id", "person_id"}}
        as_first_time = dict(available)
        as_first_time["trips"] = trips_have - made_by_mode_choice
        for t, cols in mode_choice.resolve_needs(as_first_time).items():
            needs.setdefault(t, set()).update(cols)
        return {t: sorted(c) for t, c in needs.items()}

    def run(ctx):
        logger.info("%s: %s", STEP, rule)
        trip_cols = [*TRIP_COLUMNS, "person_id"]
        if logsum_column in ctx.column_names("trips"):
            trip_cols.append(logsum_column)
        trips = ctx.table_frame("trips", trip_cols)
        tours = ctx.table_frame("tours", TOUR_COLUMNS + ["parent_tour_id"])
        escort = bool(mode_choice.info["resolved"].get("escort"))
        skip = set()
        chauf = pd.Series(dtype=np.int64)
        if escort:  # a school-escorted child's trips follow their chauffeur's: their tours aren't followed here
            chauf, skip = escorted_tours(ctx, trips["tour_id"])
        seq = tour_sequences(trips, tours, skip_tours=skip)
        traced = trips.index[trips["household_id"].to_numpy() == trace_hh].to_numpy() if trace_hh else ()
        new_logsums = {}
        calls = [0]

        modes_now = {}  # the trips' modes as earlier rounds left them (day_state FEASIBLE_ONLY's room)

        def rechoose(ids, unavailable=None, penalties=None):
            calls[0] += 1  # each round's re-choices in their own trace files
            m, ls = mode_choice.info["choose_again"](ctx, ids, unavailable=unavailable or (), penalties=penalties,
                                                     label=f"choose_again.round{calls[0]}", trace=traced,
                                                     modes_now=modes_now)
            new_logsums.update(zip(ids.tolist(), ls.tolist()))
            modes_now.update((i, x) for i, x in zip(ids.tolist(), m) if x is not None)
            return m

        result, home_again = follow_cars(seq, rechoose, drive_modes=drive, shared_modes=shared,
                                         transit_drive_modes=transit_drive, all_modes=alternatives,
                                         car_not_there=not_there, car_left_behind=left_behind)
        ids = trips.index.to_numpy()
        before = trips["trip_mode"].astype(object).to_numpy()
        modes = before.copy()
        status = np.full(len(ids), "", dtype=object)
        vehicle = np.full(len(ids), -1, dtype=np.int64)
        if len(result):
            p = pd.Index(ids).get_indexer(result.index.to_numpy())
            modes[p] = result["mode"].to_numpy(dtype=object)
            status[p] = result["status"].to_numpy(dtype=object)
            car = tours["vehicle_id"].reindex(seq.set_index("trip_id").loc[result.index, "chain"].to_numpy()).to_numpy()
            vehicle[p] = np.where(result["drives"].to_numpy(), car, -1)
        rides_on = ids
        if escort:  # escorted children's trips take the mode of the chauffeur's trip they ride on
            keys = pd.DataFrame({c: plain(ctx.column("trips", c)) for c in ESCORT_KEYS + ["tour_id"]},
                                index=pd.Index(ids, name="trip_id"))
            matched = chauffeur_trip_modes(keys, chauf, modes, seq["trip_id"].to_numpy())
            follow = matched != modes
            status[follow] = WITH_CHAUFFEUR
            vehicle[follow] = -1
            modes = matched
            rides_on = chauffeur_trip_modes(keys, chauf, ids, seq["trip_id"].to_numpy())
        members = ages = None
        if least_age and ctx.has("joint_tour_participants"):
            members = pd.DataFrame({c: ctx.column("joint_tour_participants", c) for c in ("tour_id", "person_id")})
            ages = ctx.table_frame("persons", ["age"]).age
        drivers = who_drives(trips[["person_id", "tour_id"]].assign(vehicle_id=vehicle), rides_on, members, ages,
                             least_age)
        out = {"trip_mode": pd.Categorical(modes, categories=trips["trip_mode"].cat.categories)
               if isinstance(trips["trip_mode"].dtype, pd.CategoricalDtype) else modes,
               "trip_mode_before_tracking": pd.Categorical(before, categories=trips["trip_mode"].cat.categories)
               if isinstance(trips["trip_mode"].dtype, pd.CategoricalDtype) else before,
               "vehicle_id": vehicle,
               "vehicle_tracking": pd.Categorical(status, categories=STATUSES),
               **{c: drivers[c].to_numpy() for c in DRIVER_COLUMNS}}
        if logsum_column in trips.columns:  # declared: written in every process; new for the trips that chose again
            ls = trips[logsum_column].to_numpy(dtype=np.float64).copy()
            again = np.isin(status, [CHOSE_AGAIN, OTHER_CAR, LEFT_BEHIND])
            for i in np.flatnonzero(again):
                v = new_logsums.get(ids[i].item(), np.nan)
                if not np.isnan(v):
                    ls[i] = v
            out[logsum_column] = ls
        back = np.full(len(tours), -1, dtype=np.int8)
        if len(home_again):
            q = pd.Index(tours.index).get_indexer(home_again.index.to_numpy())
            back[q] = home_again.to_numpy().astype(np.int8)
        counts = pd.Series(status[status != ""]).value_counts()
        logger.info("%s: %s; %d of %d tours' cars back home at the end", STEP,
                    ", ".join(f"{k} {v}" for k, v in counts.items()), int((back == 1).sum()), int((back >= 0).sum()))
        if trace_hh:
            here = np.flatnonzero(trips["household_id"].to_numpy() == trace_hh)
            ctx.tracer.write(ctx.step, "trips",
                             ["trip_id", "tour_id", "trip_num", "outbound", "origin", "destination", "depart",
                              "trip_mode_before_tracking", "trip_mode", "vehicle_id", "vehicle_tracking"],
                             [[ids[i], trips["tour_id"].iloc[i], trips["trip_num"].iloc[i], trips["outbound"].iloc[i],
                               trips["origin"].iloc[i], trips["destination"].iloc[i], trips["depart"].iloc[i],
                               before[i], modes[i], vehicle[i], status[i]] for i in here])
        return {"trips": out, "tours": {"vehicle_back_home": back}}

    trip_out = ["trip_mode", "trip_mode_before_tracking", "vehicle_id", "vehicle_tracking", *DRIVER_COLUMNS]

    def resolve_provides(available):
        return {"trips": trip_out + ([logsum_column] if logsum_column in available.get("trips", ()) else []),
                "tours": ["vehicle_back_home"]}

    return Component(
        name=STEP, run=run, resolve_needs=resolve_needs, resolve_provides=resolve_provides,
        provides={"trips": trip_out, "tours": ["vehicle_back_home"]},
        description=f"household cars followed trip by trip; {rule}",
    )
