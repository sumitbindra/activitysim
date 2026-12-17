"""
Time-space feasibility: a person can't leave on a trip before they have arrived
from the one before it.

1.x schedules tours by the hour (tour scheduling) and then gives each trip a
departure hour (trip scheduling), neither looking at how long the trips take.
A tour can start and end in the same hour with an hour of travel in it, or
pack nine trips into one hour. Two steps here look at each person's day as a
sequence of trips:

- ``time_space_check`` (read only; anywhere after trip scheduling) works out,
  trip by trip, the earliest a person can leave: not before the trip's
  scheduled hour, and not before they arrive from their previous trip (plus
  ``DWELL_MINUTES`` at a stop). A trip whose earliest departure falls after
  its hour is late; ``trips.time_space_late`` says by how many minutes. After
  trip mode choice it uses each trip's own mode; before it, its tour's mode.
- ``time_space_feasibility`` (after ``trip_scheduling``) moves each trip
  that can't leave in its hour to the first hour it can, keeping every
  departure that already fits. A move carries on through the rest of the
  person's day: a later trip, or the next tour, that can no longer leave in
  its hour moves too; for a joint tour, through every participant's day.
  Tours start and end with their trips: a tour's start and end only ever move
  later, into the person's free time. A trip that can't leave even in the
  last hour of the day (``LAST_HOUR``) stays in it (``no_time``).

A person's day is their tours in order of start, at-work subtours inside
their work tour (its outbound trips, the subtours, its inbound trips), joint
tours in every participant's day. School-escort trips are left where they are
(chauffeur and children leave together; ``KEEP_SCHOOL_ESCORT_TRIPS``), and
the trips around them fit to them.

Travel time (minutes) comes from the skims, by mode, as ``TRAVEL_TIME`` in
``time_space.yaml`` says: each trip's own mode when the step runs after trip
mode choice; before it, its tour's mode, or walking where that is faster
(``WALK_WHEN_FASTER``). Where the repair runs is a choice: right after
``trip_scheduling``, trip mode choice sees the new hours but the travel times
are estimates; right after ``trip_mode_choice``, they are each trip's own, and
a moved trip's mode was chosen for its old hour.

No random numbers are drawn, and a household is never split between worker
processes, so the steps give the same results in one process or several.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from asim_core.component import SKIMS, Component
from asim_core.extension import ExtensionModel, step
from asim_core.skims import time_periods_from_settings

# under asim_core's logger, so the lines reach the log files of every process (a module's own logger, e.g.
# logging.getLogger(__name__), isn't written by worker processes)
logger = logging.getLogger("asim_core.time_space")

SETTINGS_FILE = "time_space.yaml"
REPAIR_STEP = "time_space_feasibility"
CHECK_STEP = "time_space_check"

MOVED, NO_TIME, KEPT_LATE = "moved", "no_time", "kept_late"
TRIP_STATUSES = ["", MOVED, NO_TIME, KEPT_LATE]
TOUR_STATUSES = ["", MOVED, NO_TIME]

TRIP_COLUMNS = ["household_id", "person_id", "tour_id", "outbound", "trip_num", "origin", "destination", "depart"]
TOUR_COLUMNS = ["household_id", "person_id", "tour_category", "start", "end", "tour_mode"]


# --------------------------------------------------------------------- the day, trip by trip

def day_sequence(trips: pd.DataFrame, tours: pd.DataFrame, participants: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Each household's trips in the order its people make them. ``trips`` by trip
    ID with TRIP_COLUMNS; ``tours`` by tour ID with TOUR_COLUMNS (and
    ``parent_tour_id`` for at-work subtours); ``participants``: joint tours'
    (tour_id, person_id). A chain is a tour from home with its at-work subtours
    inside it: its outbound trips, its subtours' trips (by start), its inbound
    trips. Chains are ordered by start, then end, then tour ID: as scheduled
    (``start_before_time_space`` and ``end_before_time_space`` once the repair
    has run), so a repaired day keeps its tours' order.

    Returns the trips in that order (columns household_id, chain, trip_id,
    tour_id, depart, pos) and {chain: [person IDs on it]}.
    """
    cat = tours["tour_category"].astype(object).to_numpy()
    atwork = cat == "atwork"
    parent = pd.to_numeric(tours["parent_tour_id"], errors="coerce") if "parent_tour_id" in tours else pd.Series(
        np.nan, index=tours.index)
    chain_of = pd.Series(np.where(atwork, parent.fillna(-1).to_numpy(), tours.index.to_numpy()).astype(np.int64),
                         index=tours.index)
    tour_id = trips["tour_id"].to_numpy()
    chain = chain_of.reindex(tour_id).to_numpy()
    is_sub = tour_id != chain
    outbound = trips["outbound"].astype(bool).to_numpy()
    start_col = "start_before_time_space" if "start_before_time_space" in tours else "start"
    end_col = "end_before_time_space" if "end_before_time_space" in tours else "end"
    seq = pd.DataFrame({
        "household_id": trips["household_id"].to_numpy(),
        "chain": chain,
        "chain_start": tours[start_col].reindex(chain).to_numpy(),
        "chain_end": tours[end_col].reindex(chain).to_numpy(),
        "phase": np.where(is_sub, 1, np.where(outbound, 0, 2)),
        "sub_start": np.where(is_sub, tours[start_col].reindex(tour_id).to_numpy(), 0),
        "sub_id": np.where(is_sub, tour_id, 0),
        "leg": np.where(outbound, 0, 1),
        "trip_num": trips["trip_num"].to_numpy(),
        "trip_id": trips.index.to_numpy(),
        "tour_id": tour_id,
        "depart": trips["depart"].to_numpy().astype(np.int64),
    }).sort_values(["household_id", "chain_start", "chain_end", "chain", "phase", "sub_start", "sub_id", "leg",
                    "trip_num"], kind="stable").reset_index(drop=True)
    seq["pos"] = np.arange(len(seq))
    persons = {c: [p] for c, p in zip(tours.index[~atwork], tours["person_id"].to_numpy()[~atwork])}
    if participants is not None and len(participants):
        for c, g in participants.groupby("tour_id")["person_id"]:
            if c in persons:
                persons[c] = sorted(set(g.tolist()))
    return seq[["household_id", "chain", "trip_id", "tour_id", "depart", "pos"]], persons


def propagate(seq: pd.DataFrame, persons: dict, travel: np.ndarray, hour_label: dict, *, move: bool,
              fixed=None, dwell: float = 0.0, last_hour: int = 23):
    """
    Earliest departures, household by household, through each person's day.
    ``travel``: minutes, one column per time period, in ``seq``'s order;
    ``hour_label``: {hour: that column}. A trip leaves at the earliest of its
    hour (``depart`` * 60 minutes) and its people's arrival from their previous
    trip (+ ``dwell`` within a chain). With ``move``, a trip that can't leave in
    its hour takes the hour it can (``fixed`` trips keep theirs, and no trip
    of the same people before one moves past its hour).

    Returns new departure hours, minutes late (how far the earliest departure
    is past the end of the trip's hour; after moving, past the latest hour it
    could take), and statuses (``moved``, ``no_time``, ``kept_late``, or '').
    """
    n = len(seq)
    hh = seq["household_id"].to_numpy()
    chain = seq["chain"].to_numpy()
    dep = seq["depart"].to_numpy().astype(np.int64)
    fixed = np.zeros(n, dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
    new = dep.copy()
    late = np.zeros(n)
    status = np.full(n, "", dtype=object)
    # the latest hour each trip can move to: the hour of its people's next fixed trip, or the last hour
    cap = np.full(n, last_hour, dtype=np.int64)
    if fixed.any():
        nxt: dict = {}
        for i in range(n - 1, -1, -1):
            if i == n - 1 or hh[i] != hh[i + 1]:
                nxt = {}
            who_i = persons.get(chain[i], [])
            c = min((nxt.get(q, last_hour) for q in who_i), default=last_hour)
            cap[i] = min(last_hour, c)
            if fixed[i]:
                for q in who_i:
                    nxt[q] = int(dep[i])
    earliest: dict = {}
    cur_hh = cur_chain = None
    who: list = []
    arrive = -math.inf
    first = True
    for i in range(n):
        if hh[i] != cur_hh:
            if cur_chain is not None:
                for p in who:
                    earliest[p] = arrive
            earliest = {}
            cur_hh, cur_chain = hh[i], None
        if chain[i] != cur_chain:
            if cur_chain is not None:
                for p in who:
                    earliest[p] = arrive
            cur_chain = chain[i]
            who = persons.get(cur_chain, [])
            arrive = max((earliest.get(p, -math.inf) for p in who), default=-math.inf)
            first = True
        ready = arrive if first else arrive + dwell
        h = dep[i]
        tau = max(h * 60.0, ready)
        hour = h
        if move and not fixed[i]:
            hour = int(tau // 60)
            limit = max(int(cap[i]), int(h))
            if hour > limit:
                hour = limit
                status[i] = NO_TIME
                late[i] = tau - (limit + 1) * 60.0 + 1e-9
            elif hour > h:
                status[i] = MOVED
        else:
            if tau >= (h + 1) * 60.0:
                late[i] = tau - (h + 1) * 60.0 + 1e-9
                if move:
                    status[i] = KEPT_LATE
        new[i] = hour
        col = hour_label.get(int(hour))
        arrive = tau + (travel[i, col] if col is not None else 0.0)
        first = False
    return new, late, status


def updated_tours(tours: pd.DataFrame, seq: pd.DataFrame, new_depart: np.ndarray, status: np.ndarray) -> pd.DataFrame:
    """Start and end of each tour with a moved trip: no earlier than before, and its first and last trips' new
    departure hours. Returns start, end and status (as TOUR_STATUSES) in ``tours``' order."""
    s = seq.assign(new=new_depart, status=status)
    moved = s.groupby("tour_id")["status"].agg(lambda x: (x == MOVED).any() or (x == NO_TIME).any())
    no_time = s.groupby("tour_id")["status"].agg(lambda x: (x == NO_TIME).any())
    first = s.groupby("tour_id")["new"].first()
    last = s.groupby("tour_id")["new"].last()
    start = tours["start"].to_numpy().astype(np.int64).copy()
    end = tours["end"].to_numpy().astype(np.int64).copy()
    out = np.full(len(tours), "", dtype=object)
    m = moved.reindex(tours.index).fillna(False).to_numpy().astype(bool)
    start[m] = np.maximum(start[m], first.reindex(tours.index[m]).to_numpy())
    end[m] = np.maximum(end[m], last.reindex(tours.index[m]).to_numpy())
    end = np.maximum(end, start)
    out[m] = MOVED
    out[no_time.reindex(tours.index).fillna(False).to_numpy().astype(bool)] = NO_TIME
    return pd.DataFrame({"start": start, "end": end, "status": out}, index=tours.index)


# --------------------------------------------------------------------- travel times

class TravelTimes:
    """Minutes by mode from the skims, as ``TRAVEL_TIME`` says: scale * (sum of skims) + plus; a mode may name
    ``outbound`` and ``inbound`` skims instead of ``skims`` (drive to transit)."""

    def __init__(self, settings: dict, periods):
        self.spec = settings.get("TRAVEL_TIME") or {}
        self.no_period = set(settings.get("SKIMS_WITHOUT_PERIODS") or [])
        self.default = settings.get("DEFAULT_MODE")
        self.periods = periods
        self.labels = periods.unique_labels

    def skim_names(self) -> set:
        names = set()
        for cfg in self.spec.values():
            for key in ("skims", "outbound", "inbound"):
                for s in cfg.get(key, []) or []:
                    names.update([s] if s in self.no_period else [f"{s}__{p}" for p in self.labels])
        return names

    def _sum(self, ctx, skims, o, d, label):
        total = np.zeros(len(o))
        for s in skims:
            name = s if s in self.no_period else f"{s}__{label}"
            total = total + np.asarray(ctx.skim(name, o, d, by_period=None if s in self.no_period else s),
                                       dtype=np.float64)
        return total

    def minutes(self, ctx, modes, outbound, orig, dest, walk_when_faster=False) -> np.ndarray:
        """Minutes for each trip in every time period: (trips, periods)."""
        modes = np.asarray(modes, dtype=object)
        outbound = np.asarray(outbound, dtype=bool)
        o, d = ctx.skim_positions(orig), ctx.skim_positions(dest)
        out = np.zeros((len(modes), len(self.labels)))
        missing = sorted({m for m in set(modes) if m not in self.spec and m is not None} - {self.default})
        if missing:
            logger.warning("%s: no TRAVEL_TIME for modes %s; %s", SETTINGS_FILE, missing,
                           f"using {self.default}'s" if self.default else "their trips take no time")
        for mode in pd.unique(modes):
            cfg = self.spec.get(mode) or self.spec.get(self.default)
            if not cfg:
                continue
            rows = np.flatnonzero(modes == mode)
            scale, plus = float(cfg.get("scale", 1.0)), float(cfg.get("plus", 0.0))
            for j, label in enumerate(self.labels):
                if "skims" in cfg:
                    out[rows, j] = scale * self._sum(ctx, cfg["skims"], o[rows], d[rows], label) + plus
                else:
                    for flag, key in ((True, "outbound"), (False, "inbound")):
                        r = rows[outbound[rows] == flag]
                        if len(r):
                            out[r, j] = scale * self._sum(ctx, cfg[key], o[r], d[r], label) + plus
        if walk_when_faster and "WALK" in self.spec:
            walk = self.spec["WALK"]
            for j, label in enumerate(self.labels):
                w = float(walk.get("scale", 1.0)) * self._sum(ctx, walk["skims"], o, d, label) + float(walk.get("plus", 0.0))
                out[:, j] = np.minimum(out[:, j], w)
        return out

    def hour_label(self, last_hour: int, first_hour: int = 1) -> dict:
        hours = np.arange(first_hour, last_hour + 1)
        idx = self.periods.label_index(hours)
        return {int(h): int(i) for h, i in zip(hours, idx)}


# --------------------------------------------------------------------- the steps

def _common(model: ExtensionModel):
    s = model.settings(SETTINGS_FILE)
    periods = time_periods_from_settings(model.configs)
    tt = TravelTimes(s, periods)
    trace_hh = (model.settings("settings.yaml", mandatory=False) or {}).get("trace_hh_id")
    return s, tt, trace_hh


def _read(ctx, with_trip_mode: bool):
    trip_cols = TRIP_COLUMNS + (["trip_mode"] if with_trip_mode else []) + \
        (["school_escort_direction"] if "school_escort_direction" in ctx.declared("trips") else [])
    trips = ctx.table_frame("trips", trip_cols)
    tour_cols = TOUR_COLUMNS + [c for c in ("parent_tour_id", "duration", "tdd", "start_before_time_space",
                                             "end_before_time_space") if c in ctx.declared("tours")]
    tours = ctx.table_frame("tours", tour_cols)
    participants = None
    if ctx.has("joint_tour_participants"):
        participants = pd.DataFrame({c: ctx.column("joint_tour_participants", c) for c in ("tour_id", "person_id")})
    return trips, tours, participants


def _needs(tt: TravelTimes, available, extra_trip_cols=()):
    trips_have, tours_have = set(available.get("trips", ())), set(available.get("tours", ()))
    needs = {"trips": set(TRIP_COLUMNS) | (set(extra_trip_cols) & trips_have) | ({"school_escort_direction"} & trips_have),
             "tours": set(TOUR_COLUMNS) | ({"parent_tour_id", "duration", "tdd", "start_before_time_space",
                                            "end_before_time_space"} & tours_have),
             SKIMS: tt.skim_names()}
    if "joint_tour_participants" in available:
        needs["joint_tour_participants"] = {"tour_id", "person_id"}
    return {t: sorted(c) for t, c in needs.items()}


def _trace(ctx, step_name, trips, seq, travel_now, new, late, status, trace_hh):
    if not trace_hh:
        return
    here = np.flatnonzero(seq["household_id"].to_numpy() == trace_hh)
    if not len(here):
        return
    t = trips.reindex(seq["trip_id"].to_numpy()[here])
    ctx.tracer.write(ctx.step, "trips",
                     ["trip_id", "tour_id", "person_id", "outbound", "trip_num", "origin", "destination",
                      "depart_scheduled", "depart", "travel_minutes", "late_minutes", "time_space"],
                     [[seq["trip_id"].iat[i], seq["tour_id"].iat[i], t["person_id"].iat[k], t["outbound"].iat[k],
                       t["trip_num"].iat[k], t["origin"].iat[k], t["destination"].iat[k], seq["depart"].iat[i],
                       int(new[i]), round(float(travel_now[i]), 1), round(float(late[i]), 1), status[i]]
                      for k, i in enumerate(here)])


def _summary(late: np.ndarray) -> str:
    l = late[late > 0]
    if not len(l):
        return "none"
    return f"{len(l):,} (late by {np.median(l):.0f} min at the median, {np.quantile(l, 0.9):.0f} at p90, {l.max():.0f} at most)"


@step(CHECK_STEP)
def time_space_check(model: ExtensionModel) -> Component:
    s, tt, trace_hh = _common(model)
    dwell = float(s.get("DWELL_MINUTES", 0) or 0)
    last_hour = int(s.get("LAST_HOUR", 23))
    rule = (f"checks that each trip can leave in its hour, after arriving from the person's previous trip"
            f"{f' and {dwell:g} min at a stop' if dwell else ''}, by its trip mode (its tour's before trip mode "
            f"choice)")

    def resolve_needs(available):
        return _needs(tt, available, extra_trip_cols=("trip_mode",))

    def run(ctx):
        with_mode = "trip_mode" in ctx.declared("trips")
        trips, tours, participants = _read(ctx, with_mode)
        seq, persons = day_sequence(trips, tours, participants)
        t = trips.reindex(seq["trip_id"].to_numpy())
        modes = (t["trip_mode"] if with_mode else tours["tour_mode"].reindex(t["tour_id"].to_numpy())).astype(object)
        travel = tt.minutes(ctx, modes.to_numpy(), t["outbound"].to_numpy(), t["origin"].to_numpy(),
                            t["destination"].to_numpy(), walk_when_faster=not with_mode and s.get("WALK_WHEN_FASTER", True))
        hl = tt.hour_label(last_hour)
        new, late, status = propagate(seq, persons, travel, hl, move=False, dwell=dwell, last_hour=last_hour)
        out = np.zeros(len(trips), dtype=np.float32)
        out[trips.index.get_indexer(seq["trip_id"].to_numpy())] = late
        late_people = trips["person_id"].reindex(seq["trip_id"].to_numpy()[late > 0]).nunique()
        logger.info("%s: %s", CHECK_STEP, rule)
        logger.info("%s: trips that can't leave in their hour: %s of %s; persons: %s", CHECK_STEP, _summary(late),
                    f"{len(trips):,}", f"{late_people:,}")
        cols = np.array([hl.get(int(h), 0) for h in new])
        _trace(ctx, CHECK_STEP, trips, seq, travel[np.arange(len(seq)), cols], new, late,
               np.where(late > 0, "late", ""), trace_hh)
        return {"trips": {"time_space_late": out}}

    return Component(name=CHECK_STEP, run=run, resolve_needs=resolve_needs,
                     provides={"trips": ["time_space_late"]}, description=f"time-space check: {rule}")


@step(REPAIR_STEP)
def time_space_feasibility(model: ExtensionModel) -> Component:
    s, tt, trace_hh = _common(model)
    dwell = float(s.get("DWELL_MINUTES", 0) or 0)
    last_hour = int(s.get("LAST_HOUR", 23))
    keep_escort = bool(s.get("KEEP_SCHOOL_ESCORT_TRIPS", True))
    walk_when_faster = bool(s.get("WALK_WHEN_FASTER", True))
    tdd_alts = None
    try:
        tdd_alts = pd.read_csv(model.find("tour_departure_and_duration_alternatives.csv"))
    except Exception:  # noqa: BLE001 - no tdd table: tours.tdd isn't updated
        pass
    rule = (f"moves each trip that can't leave in its hour, after arriving from the person's previous trip"
            f"{f' and {dwell:g} min at a stop' if dwell else ''}, to the first hour it can (travel time by its "
            f"trip mode, or before trip mode choice its tour's{', or walking where faster' if walk_when_faster else ''}); "
            f"tours start and end with their trips, later only; nothing after hour {last_hour}")
    tour_out = ["start", "end", "time_space", "start_before_time_space", "end_before_time_space"]

    def resolve_needs(available):
        return _needs(tt, available, extra_trip_cols=("trip_mode",))

    def resolve_provides(available):
        have = set(available.get("tours", ()))
        return {"trips": ["depart", "depart_before_time_space", "time_space"],
                "tours": tour_out + [c for c in ("duration", "tdd") if c in have]}

    def run(ctx):
        logger.info("%s: %s", REPAIR_STEP, rule)
        with_mode = "trip_mode" in ctx.declared("trips")  # after trip mode choice: each trip's own mode
        trips, tours, participants = _read(ctx, with_trip_mode=with_mode)
        seq, persons = day_sequence(trips, tours, participants)
        t = trips.reindex(seq["trip_id"].to_numpy())
        modes = (t["trip_mode"] if with_mode else tours["tour_mode"].reindex(t["tour_id"].to_numpy())).astype(object)
        travel = tt.minutes(ctx, modes.to_numpy(), t["outbound"].to_numpy(), t["origin"].to_numpy(),
                            t["destination"].to_numpy(), walk_when_faster=walk_when_faster and not with_mode)
        logger.info("%s: travel times by %s", REPAIR_STEP, "each trip's mode" if with_mode else "each trip's tour's mode")
        hl = tt.hour_label(last_hour)
        fixed = None
        if keep_escort and "school_escort_direction" in t:
            fixed = t["school_escort_direction"].notna().to_numpy()
        _, before_late, _ = propagate(seq, persons, travel, hl, move=False, dwell=dwell, last_hour=last_hour)
        new, late, status = propagate(seq, persons, travel, hl, move=True, fixed=fixed, dwell=dwell, last_hour=last_hour)
        # trips, in the trips table's order
        pos = trips.index.get_indexer(seq["trip_id"].to_numpy())
        depart = trips["depart"].to_numpy().copy()
        depart[pos] = new.astype(depart.dtype)
        st = np.full(len(trips), "", dtype=object)
        st[pos] = status
        upd = updated_tours(tours, seq, new, status)
        out_tours = {
            "start": upd["start"].to_numpy().astype(tours["start"].dtype),
            "end": upd["end"].to_numpy().astype(tours["end"].dtype),
            "time_space": pd.Categorical(upd["status"].to_numpy(), categories=TOUR_STATUSES),
            "start_before_time_space": tours["start"].to_numpy(),
            "end_before_time_space": tours["end"].to_numpy(),
        }
        if "duration" in tours:
            out_tours["duration"] = (upd["end"] - upd["start"]).to_numpy().astype(tours["duration"].dtype)
        if "tdd" in tours:
            tdd = tours["tdd"].to_numpy().copy()
            if tdd_alts is not None:
                key = pd.Series(np.arange(len(tdd_alts)), index=pd.MultiIndex.from_frame(tdd_alts[["start", "end"]]))
                ch = upd["status"].to_numpy() != ""
                found = key.reindex(pd.MultiIndex.from_arrays([upd["start"].to_numpy()[ch], upd["end"].to_numpy()[ch]]))
                vals = tdd[ch].astype(np.float64)
                ok = found.notna().to_numpy()
                vals[ok] = found.to_numpy()[ok]
                tdd[ch] = vals.astype(tdd.dtype)
            out_tours["tdd"] = tdd
        counts = pd.Series(status[status != ""]).value_counts()
        n_tours = int((upd["status"] != "").sum())
        logger.info("%s: before: trips that can't leave in their hour: %s", REPAIR_STEP, _summary(before_late))
        logger.info("%s: trips %s; tours moved %s of %s; trips still late (no_time, kept_late): %s", REPAIR_STEP,
                    ", ".join(f"{k} {v:,}" for k, v in counts.items()) or "none moved", f"{n_tours:,}", f"{len(tours):,}",
                    _summary(late))
        cols = np.array([hl.get(int(h), 0) for h in new])
        _trace(ctx, REPAIR_STEP, trips, seq, travel[np.arange(len(seq)), cols], new, late, status, trace_hh)
        return {"trips": {"depart": depart, "depart_before_time_space": trips["depart"].to_numpy(),
                          "time_space": pd.Categorical(st, categories=TRIP_STATUSES)},
                "tours": out_tours}

    return Component(name=REPAIR_STEP, run=run, resolve_needs=resolve_needs, resolve_provides=resolve_provides,
                     provides={"trips": ["depart", "depart_before_time_space", "time_space"], "tours": tour_out},
                     description=f"time-space feasibility: {rule}")
