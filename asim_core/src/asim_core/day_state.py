"""
Each person's day as the steps choose it (a prototype; off unless the
configs folders have ``day_state.yaml``).

1.x chooses a day in pieces: tour times by the hour before any trip or
mode is known, stops without asking whether the tour has time for them,
trip departure hours from a table of shares. Nothing checks that a person
can get from one place to the next in the time their schedule gives them:
in the MTC example's full region (50,000 households), 3% of trips can't
leave in their hour. ``day_state.yaml`` turns on (docs/day_state.md):

* ``FEASIBLE_ONLY``: tour scheduling, trip destination and trip scheduling
  offer only the options the person's day has time for, so results differ
  from 1.x's:

  - tour scheduling: start and end hours whose round trip fits between the
    person's other tours, with the travel each of those needs (by the
    fastest of ``FASTEST_MODES``: the tour's mode isn't chosen yet);
  - trip destination: stops whose detour fits in the tour's hours, with
    the stops already chosen (by the tour's mode);
  - trip scheduling: departure hours the trip can leave in, after the trips
    before it, leaving time for the trips after it (by the tour's mode).

  - stop frequency, with ``MINUTES_PER_STOP`` (off without it): numbers of
    stops the tour's hours have time for (``stop_counts``).

  Where no option fits, the step offers 1.x's options, as without the
  setting, and logs how often.
* ``GIVE_WAY`` (with FEASIBLE_ONLY): a fixed tour (a joint tour, or a type
  in ``FIXED``) that doesn't fit after the person's earlier flexible tour (a
  type in ``FLEXIBLE``) is offered anyway if that tour can end up to
  ``MAX_HOURS_EARLIER`` hours earlier (keeping ``MIN_HOURS``), at
  ``UTILITY_PER_HOUR`` per hour in the fixed tour's utility; chosen, the
  earlier tour ends earlier (leaving work early to make a child's lesson).
* ``CHECKS``: after each step that changes tours or trips, every person's
  day is checked and the counts logged and written to ``day_checks.csv``:
  tours that overlap, subtours outside their work tour, trips outside
  their tour's hours, trips that leave before the trip before them, and
  trips that can't leave in their hour after the travel before them (by
  the trip's mode once chosen, else the tour's). With ``VEHICLES``, every
  household's cars too: households with more cars out at once than they
  own (a car tour finding none free, as household_vehicle_tracking lays them
  out), trips that drive a car from where it isn't, cars left away from home.
* ``VEHICLES``: the household's cars, on the same day: the steps
  ``household_vehicle_tracking`` (after tour mode choice) and
  ``household_vehicle_tracking_trips`` (after trip mode choice) give each
  car tour a car that is free, on this timeline (a car is free for a tour
  if it is back home by the latest minute the tour can leave), and send the
  tours and trips that find no car where they need it back to mode choice.

Times are minutes from midnight. Hours are 1.x's: a tour's start and end
are the hours its first and last trips leave in. A trip "fits" when the
person can be at its origin before its hour ends. Travel times are lower
bounds where a mode isn't known, and the time at a stop is at least
``DWELL_MINUTES``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .timetable import I_END

SETTINGS_FILE = "day_state.yaml"
BIG = 1e9  # minutes: no bound
# The region's time periods (network_los.yaml: skim_time_periods' period_minutes and time_window): tours'
# start and end and trips' departures are in these units (MTC: hours; MWCOG, ARC: half hours). Set by load().
PERIOD = 60  # minutes in a period
HOURS = 25  # periods in the day, and one past it (MTC: 0..24)
logger = logging.getLogger("asim_core.day_state")


# --------------------------------------------------------------------------- settings and travel

class TravelTimes:
    """Minutes by mode from the skims, as ``TRAVEL_TIME`` says: scale * (the sum of its skims) + plus, the
    skims read for each row's time period (``SKIMS_WITHOUT_PERIODS`` have none); a mode may name
    ``outbound`` and ``inbound`` skims instead (drive to transit)."""

    def __init__(self, settings: dict, periods):
        self.spec = settings.get("TRAVEL_TIME") or {}
        self.no_period = set(settings.get("SKIMS_WITHOUT_PERIODS") or [])
        self.default = settings.get("DEFAULT_MODE")
        self.fastest_modes = list(settings.get("FASTEST_MODES") or ([self.default] if self.default else []))
        missing = [m for m in self.fastest_modes + ([self.default] if self.default else []) if m not in self.spec]
        if missing:
            raise ValueError(f"{SETTINGS_FILE}: no TRAVEL_TIME for {missing}")
        self.labels = periods.unique_labels
        lo, hi = float(periods.periods[0]), float(periods.periods[-1])
        # each hour's time period (label position); hours outside the periods take the nearest
        self.hour_label = periods.label_index(np.clip(np.arange(HOURS, dtype=np.float64), lo + 0.5, hi))

    def skim_names(self, modes=None) -> set:
        names = set()
        for mode, cfg in self.spec.items():
            if modes is not None and mode not in modes:
                continue
            for key in ("skims", "outbound", "inbound"):
                for s in cfg.get(key, []) or []:
                    names.update([s] if s in self.no_period else [f"{s}__{p}" for p in self.labels])
        return names

    def minutes(self, ctx, modes, orig, dest, label, outbound=None) -> np.ndarray:
        """Minutes for each row by its mode (None or an unknown mode: ``DEFAULT_MODE``), from ``orig`` to
        ``dest`` (skim positions), in its time period (``label``: positions in the periods' labels)."""
        modes = np.asarray(modes, dtype=object)
        out = np.zeros(len(modes))
        for mode in pd.unique(modes):
            rows = np.flatnonzero(modes == mode)
            cfg = self.spec.get(mode) or self.spec.get(self.default) or {}
            out[rows] = self._mode(ctx, cfg, orig[rows], dest[rows], label[rows],
                                   None if outbound is None else outbound[rows])
        return out

    def fastest(self, ctx, orig, dest, label, outbound=None) -> np.ndarray:
        """The least minutes of ``FASTEST_MODES`` for each row (a lower bound where the mode isn't known)."""
        best = np.full(len(orig), BIG)
        for mode in self.fastest_modes:
            best = np.minimum(best, self._mode(ctx, self.spec[mode], orig, dest, label, outbound))
        return best

    def _mode(self, ctx, cfg, o, d, label, outbound):
        if not cfg:
            return np.zeros(len(o))
        scale, plus = float(cfg.get("scale", 1.0)), float(cfg.get("plus", 0.0))
        if "skims" in cfg:
            return scale * self._sum(ctx, cfg["skims"], o, d, label) + plus
        out = np.zeros(len(o))
        way = np.ones(len(o), dtype=bool) if outbound is None else np.asarray(outbound, dtype=bool)
        for flag, key in ((True, "outbound"), (False, "inbound")):
            r = np.flatnonzero(way == flag)
            if len(r):
                out[r] = scale * self._sum(ctx, cfg[key], o[r], d[r], label[r]) + plus
        return out

    def _sum(self, ctx, skims, o, d, label):
        total = np.zeros(len(o))
        for s in skims:
            if s in self.no_period:
                total += np.asarray(ctx.skim(s, o, d), dtype=np.float64)
                continue
            for j in np.unique(label):
                r = np.flatnonzero(label == j)
                total[r] += np.asarray(ctx.skim(f"{s}__{self.labels[j]}", o[r], d[r], by_period=s),
                                       dtype=np.float64)
        return total


@dataclass
class DayState:
    feasible_only: bool
    checks: bool
    dwell: float
    travel: TravelTimes
    give_way: dict | None = None  # GIVE_WAY: FIXED, FLEXIBLE, MIN_HOURS, MAX_HOURS_EARLIER, UTILITY_PER_HOUR
    vehicles: dict | None = None  # VEHICLES: the household cars' settings (household_vehicle_tracking*)
    minutes_per_stop: float | dict | None = None  # MINUTES_PER_STOP: stop frequency offers what fits (stop_counts)
    counts: dict = field(default_factory=dict)  # step -> what happened (options offered, fallbacks)

    def note(self, step: str, **counts):
        c = self.counts.setdefault(step, {})
        for k, v in counts.items():
            c[k] = c.get(k, 0) + int(v)

    def log(self, step: str):
        """Log what FEASIBLE_ONLY did in ``step`` (the counts ``note`` kept)."""
        c = self.counts.pop(step, None)
        if c:
            logger.info("%s: only what fits the day: %s", step, ", ".join(f"{k} {v:,}" for k, v in c.items()))


def load(configs_dirs) -> DayState | None:
    """The day state's settings, or None (no ``day_state.yaml``, or FEASIBLE_ONLY, CHECKS and VEHICLES all off)."""
    from .skims import time_periods_from_settings
    from .spec.legacy import read_settings

    global PERIOD, HOURS
    s = read_settings([Path(d) for d in configs_dirs], SETTINGS_FILE, mandatory=False)
    if not s or not (s.get("FEASIBLE_ONLY") or s.get("CHECKS") or s.get("VEHICLES")):
        return None
    tp = read_settings([Path(d) for d in configs_dirs], "network_los.yaml").get("skim_time_periods") or {}
    PERIOD = int(tp.get("period_minutes", 60))
    HOURS = int(tp.get("time_window", 1440)) // PERIOD + 1
    gw = s.get("GIVE_WAY")
    give_way = None if not gw else {
        "FIXED": set(gw.get("FIXED") or []), "FLEXIBLE": set(gw.get("FLEXIBLE") or []),
        "MIN_HOURS": dict(gw.get("MIN_HOURS") or {}), "MAX_HOURS_EARLIER": int(gw.get("MAX_HOURS_EARLIER", 1)),
        "UTILITY_PER_HOUR": float(gw.get("UTILITY_PER_HOUR", 0.0))}
    return DayState(feasible_only=bool(s.get("FEASIBLE_ONLY")), checks=bool(s.get("CHECKS")),
                    dwell=float(s.get("DWELL_MINUTES", 0)),
                    travel=TravelTimes(s, time_periods_from_settings(configs_dirs)), give_way=give_way,
                    vehicles=dict(s["VEHICLES"]) if s.get("VEHICLES") else None,
                    minutes_per_stop=s.get("MINUTES_PER_STOP"))


def vehicle_settings(configs_dirs) -> tuple[DayState, dict]:
    """The day state and its ``VEHICLES`` settings, for the household vehicle steps (an error without them)."""
    day = load(configs_dirs)
    if day is None or not day.vehicles:
        raise ValueError(f"{SETTINGS_FILE}: the household vehicle steps need its VEHICLES settings")
    return day, day.vehicles


# --------------------------------------------------------------------------- tour scheduling

def free_time(n_rows, rows, start, end, out, inn, dwell, floor=None, ceiling=None, leaves=False):
    """
    The time a person (row) has between tours already scheduled: ``free_from[r, h]``, the earliest
    minute r is back from the tours ending in hour h or before; ``leave_by[r, h]``, the latest minute r
    can leave home for the tours starting in hour h or later and still fit them. ``rows``, ``start``,
    ``end`` (hours), ``out``, ``inn`` (minutes there and back): the tours. ``floor``, ``ceiling``: each
    row's own bounds (a work tour's subtours: arriving at work, the last minute to leave it).
    ``leaves``: also, for each tour (in the tours' order), the earliest minute it can leave home
    (``leave``), the earliest it can be back (``back``) and the latest it can leave (``latest``).
    """
    free_from = np.full((n_rows, HOURS), -BIG) if floor is None else np.repeat(floor[:, None], HOURS, axis=1)
    leave_by = np.full((n_rows, HOURS), BIG) if ceiling is None else np.repeat(ceiling[:, None], HOURS, axis=1)
    if not len(rows):
        empty = {"leave": np.empty(0), "back": np.empty(0), "latest": np.empty(0)}
        return (free_from, leave_by, empty) if leaves else (free_from, leave_by)
    order = np.lexsort((end, start, rows))
    r, s, e, o, i = rows[order], start[order] * float(PERIOD), end[order] * float(PERIOD), out[order], inn[order]
    first = np.r_[True, r[1:] != r[:-1]]
    pos = np.arange(len(r)) - np.maximum.accumulate(np.where(first, np.arange(len(r)), 0))
    arrive, latest, gone_at = np.empty(len(r)), np.empty(len(r)), np.empty(len(r))
    back = free_from[:, 0].copy()
    for k in range(int(pos.max()) + 1):  # forward: the earliest each tour can be done
        m = pos == k
        leave = gone_at[m] = np.maximum(s[m], back[r[m]] + dwell)
        arrive[m] = np.maximum(e[m], leave + o[m] + dwell) + i[m]
        back[r[m]] = arrive[m]
    gone = leave_by[:, 0].copy()
    for k in range(int(pos.max()), -1, -1):  # backward: the latest each tour can leave
        m = pos == k
        last_return = np.minimum(e[m] + PERIOD - 1, gone[r[m]] - dwell - i[m])
        latest[m] = np.minimum(s[m] + PERIOD - 1, last_return - dwell - o[m])
        gone[r[m]] = latest[m]
    np.maximum.at(free_from, (r, end[order]), arrive)
    free_from = np.maximum.accumulate(free_from, axis=1)
    np.minimum.at(leave_by, (r, start[order]), latest)
    leave_by = np.minimum.accumulate(leave_by[:, ::-1], axis=1)[:, ::-1]
    if leaves:
        each = {k: np.empty(len(r)) for k in ("leave", "back", "latest")}
        each["leave"][order], each["back"][order], each["latest"][order] = gone_at, arrive, latest
        return free_from, leave_by, each
    return free_from, leave_by


def tour_fits(free_from, leave_by, rows, start, end, out, inn, dwell) -> np.ndarray:
    """Whether a tour from hour ``start`` to ``end`` (``out``, ``inn``: minutes there and back) fits row's day."""
    leave = np.maximum(start * float(PERIOD), free_from[rows, start] + dwell)
    last = np.maximum(end * float(PERIOD), leave + out + dwell)
    return ((leave <= (start + 1) * PERIOD - 1) & (last <= (end + 1) * PERIOD - 1)
            & (last + inn + dwell <= leave_by[rows, end]))


def end_earlier(prev_start, prev_end, prev_leave, prev_out, prev_in_by_hour, min_hours, max_hours,
                start, end, out, inn, leave_by_end, dwell):
    """
    GIVE_WAY: for tours from hour ``start`` to ``end`` (``out``, ``inn``: minutes there and back) that don't
    fit after the person's tour before (``prev_*``: its hours, the minute it leaves home, the minutes out
    and, by hour, back; ``min_hours``: the least it may last), the fewest hours (1 to ``max_hours``) that
    tour would have to end earlier for them to fit, and its new end hour; 0 hours where none is enough.
    ``leave_by_end``: the latest minute the person can be back for what follows.
    """
    n = len(start)
    hours, new_end = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    for k in range(1, max_hours + 1):
        e2 = np.asarray(prev_end, dtype=np.int64) - k
        valid = e2 >= prev_start + min_hours
        done = np.maximum(e2 * float(PERIOD), prev_leave + prev_out + dwell)  # it leaves for home in its new last period
        valid &= done <= (e2 + 1) * PERIOD - 1
        home = done + prev_in_by_hour[np.arange(n), np.clip(e2, 0, HOURS - 1)]
        leave = np.maximum(start * float(PERIOD), home + dwell)
        last = np.maximum(end * float(PERIOD), leave + out + dwell)
        fits = (valid & (leave <= (start + 1) * PERIOD - 1) & (last <= (end + 1) * PERIOD - 1)
                & (last + inn + dwell <= leave_by_end))
        new = fits & (hours == 0)
        hours[new], new_end[new] = k, e2[new]
    return hours, new_end


class TourFit:
    """
    Tour scheduling with FEASIBLE_ONLY: of the options that fit the person's timetable (1.x's), those
    whose round trip, by the fastest mode, fits between the person's other tours. ``begin_round`` before
    each round of tours, ``allowed`` on each batch's options.
    """

    TOUR_COLUMNS = ["person_id", "tour_category", "tour_type", "origin", "destination", "start", "end",
                    "parent_tour_id"]

    def __init__(self, ctx, day: DayState, category: str, tour_ids, alts):
        self.ctx, self.day, self.category, self.alts = ctx, day, category, alts
        self.atwork = category == "atwork"
        have = set(ctx.declared("tours"))
        tours = ctx.table_frame("tours", [c for c in self.TOUR_COLUMNS if c in have])
        self.tours = tours
        self.ids = tours.index.to_numpy()
        self.mine = pd.Index(self.ids).get_indexer(tour_ids)  # the step's tours (tour ID order) in the table
        tt = day.travel
        n, labels = len(tours), len(tt.labels)
        known = np.flatnonzero(tours.origin.notna().to_numpy() & tours.destination.notna().to_numpy())
        o = ctx.skim_positions(tours.origin.to_numpy()[known].astype(np.int64))
        d = ctx.skim_positions(tours.destination.to_numpy()[known].astype(np.int64))
        self.out = np.zeros((n, labels))
        self.inn = np.zeros((n, labels))
        for j in range(labels):  # every tour, every time period, both ways: (tours, labels)
            lab = np.full(len(known), j)
            self.out[known, j] = tt.fastest(ctx, o, d, lab, np.ones(len(known), dtype=bool))
            self.inn[known, j] = tt.fastest(ctx, d, o, lab, np.zeros(len(known), dtype=bool))
        self.start = tours.start.to_numpy(dtype=np.float64).copy() if "start" in tours else np.full(n, np.nan)
        self.end = tours.end.to_numpy(dtype=np.float64).copy() if "end" in tours else np.full(n, np.nan)
        self.persons = pd.Index(pd.unique(tours.person_id.to_numpy()))
        self.members = None
        if ctx.has("joint_tour_participants"):
            p = pd.DataFrame({c: ctx.column("joint_tour_participants", c) for c in ("tour_id", "person_id")})
            p = p[p.tour_id.isin(self.ids)]
            self.persons = self.persons.union(pd.Index(pd.unique(p.person_id.to_numpy())))
            self.members = p
        self.cat = tours.tour_category.astype(str).to_numpy()
        # GIVE_WAY: which tours are fixed (others give way to them) and which flexible (may end earlier)
        gw = self.give_way = day.give_way if not self.atwork else None
        kind = tours.tour_type.astype(str).to_numpy() if "tour_type" in tours else np.full(n, "")
        self.fixed = np.zeros(n, dtype=bool)
        self.flexible = np.zeros(n, dtype=bool)
        self.min_hours = np.zeros(n)
        if gw:
            self.fixed = np.isin(kind, list(gw["FIXED"])) | np.isin(self.cat, list(gw["FIXED"])) | (self.cat == "joint")
            self.flexible = np.isin(kind, list(gw["FLEXIBLE"])) & ~np.isin(self.cat, ["joint", "atwork"]) & ~self.fixed
            self.min_hours = np.array([gw["MIN_HOURS"].get(k, 0) for k in kind], dtype=np.float64)
        self.gave_way: dict[int, int] = {}  # table row -> its new end hour
        self._freed: list = []  # (person, start, old end, new end) of tours that gave way, to free in the timetable
        self._tdd = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(alts["start"], alts["end"]))}
        self._gw = None

    def tdd_of(self, start, end) -> np.ndarray:
        """The departure-return option for each (start, end)."""
        return np.array([self._tdd[(int(a), int(b))] for a, b in zip(start, end)], dtype=np.int64)

    def chosen(self, tour_ids, tdd):
        """Book choices made: the tours' start and end, and the earlier tours that give way to them."""
        rows = pd.Index(self.ids).get_indexer(tour_ids)
        self.start[rows] = self.alts["start"][tdd]
        self.end[rows] = self.alts["end"][tdd]
        if self._gw is not None:
            tour_ix, alt_ix = self._last
            pair, prev, new_end = self._gw
            took = alt_ix[pair] == np.asarray(tdd)[tour_ix[pair]]
            for r, e in zip(prev[took], new_end[took]):
                r, e = int(r), int(e)
                if e >= self.end[r]:
                    continue
                self._freed.append((self.tours.person_id.to_numpy()[r], int(self.start[r]), int(self.end[r]), e))
                self.gave_way[r] = self.end[r] = e
            self.note(gave_way=int(took.sum()),
                      hours_earlier=int((self.end_before[prev[took]] - new_end[took]).sum()) if took.any() else 0)
        self._gw = None

    def rebook(self, timetable):
        """Free, in the timetable, the hours of the tours that gave way: hours after the new end are free again,
        the old end hour keeps only what other tours booked there, the new end hour is the tour's end."""
        for person, start, old, new in self._freed:
            row = timetable.rows(np.array([person]))[0]
            col = dict(zip(timetable.periods, range(len(timetable.periods))))
            w = timetable.windows[row]
            for hour in range(new + 1, old):
                w[col[hour]] = 0
            w[col[old]] &= ~I_END
            w[col[new]] = (w[col[new]] | I_END) if new == start else I_END
        self._freed = []

    def begin_round(self):
        tt = self.day.travel
        done = ~np.isnan(self.start)
        h = tt.hour_label
        if self.atwork:  # each work tour with subtours: its own day, from arriving at work to the last minute to leave
            parent_ids = self.tours.parent_tour_id.to_numpy()[self.mine].astype(np.int64)
            self.rows_of = pd.Index(pd.unique(parent_ids))
            prow = pd.Index(self.ids).get_indexer(self.rows_of)
            s, e = self.start[prow], self.end[prow]
            floor = s * PERIOD + self.out[prow, h[s.astype(int)]]
            ceiling = (e + 1) * PERIOD - 1.0
            parents = np.nan_to_num(self.tours.parent_tour_id.to_numpy(dtype=np.float64), nan=-1).astype(np.int64)
            sub = done & (self.cat == "atwork") & np.isin(parents, self.rows_of)
            rows = self.rows_of.get_indexer(parents[sub])
            self.prow_of_tour = np.full(len(self.ids), -1)
            self.prow_of_tour[self.mine] = self.rows_of.get_indexer(parent_ids)
        else:
            floor = ceiling = None
            sub = done & (self.cat != "atwork")
            rows = self.persons.get_indexer(self.tours.person_id.to_numpy()[sub])
        idx = np.flatnonzero(sub)
        s, e = self.start[idx].astype(int), self.end[idx].astype(int)
        out, inn = self.out[idx, h[s]], self.inn[idx, h[e]]
        el_idx = idx  # each row's tour (a joint tour's once per participant)
        if not self.atwork and self.members is not None:  # joint tours: in every participant's day
            joint = self.cat[idx] == "joint"
            if joint.any():
                jt = pd.DataFrame({"tour_id": self.ids[idx[joint]], "k": np.flatnonzero(joint)})
                m = self.members.merge(jt, on="tour_id")
                keep = ~joint
                rows = np.r_[rows[keep], self.persons.get_indexer(m.person_id.to_numpy())]
                pick = np.r_[np.flatnonzero(keep), m.k.to_numpy()]
                s, e, out, inn, el_idx = s[pick], e[pick], out[pick], inn[pick], idx[pick]
        n_rows = len(self.rows_of) if self.atwork else len(self.persons)
        self.free_from, self.leave_by, leave = free_time(n_rows, rows, s, e, out, inn, self.day.dwell, floor,
                                                         ceiling, leaves=True)
        if self.give_way and not self.atwork:  # each person's tour before each hour (GIVE_WAY)
            self.el = dict(idx=el_idx, start=s, end=e, out=out, leave=leave["leave"])
            key = (e * 100 + s).astype(np.int64) * len(rows) + np.arange(len(rows))
            grid = np.full((n_rows, HOURS), -1, dtype=np.int64)
            np.maximum.at(grid, (rows, e), key)
            grid = np.maximum.accumulate(grid, axis=1)
            self.prev_el = np.where(grid >= 0, grid % max(len(rows), 1), -1)
            if not hasattr(self, "end_before"):
                self.end_before = self.end.copy()

    def allowed(self, batch, tour_ix, alt_ix):
        """For each (tour, option) pair of 1.x's (``tour_ix``: positions in ``batch``): whether it fits the
        day, and what it costs in utility (GIVE_WAY: the person's earlier flexible tour ending earlier)."""
        tables = self.mine[batch[tour_ix]]
        s, e = self.alts["start"][alt_ix].astype(int), self.alts["end"][alt_ix].astype(int)
        h = self.day.travel.hour_label
        out, inn = self.out[tables, h[s]], self.inn[tables, h[e]]
        cost = np.zeros(len(tour_ix))
        self._gw, self._last = None, (tour_ix, alt_ix)
        if self.atwork:
            ok = tour_fits(self.free_from, self.leave_by, self.prow_of_tour[tables], s, e, out, inn,
                           self.day.dwell)
            self.note(tours=len(batch), options=len(tour_ix), options_fitting=int(ok.sum()))
            return ok, cost
        if self.category == "joint":  # one row per (option, participant)
            m = self.members.assign(r=self.persons.get_indexer(self.members.person_id.to_numpy()))
            rows = pd.DataFrame({"tour_id": self.ids[tables], "pair": np.arange(len(tour_ix))}).merge(m, on="tour_id")
            pair, r = rows.pair.to_numpy(), rows.r.to_numpy()
        else:
            pair = np.arange(len(tour_ix))
            r = self.persons.get_indexer(self.tours.person_id.to_numpy()[tables])
        fits = tour_fits(self.free_from, self.leave_by, r, s[pair], e[pair], out[pair], inn[pair], self.day.dwell)
        row_cost = np.zeros(len(pair))
        if self.give_way:  # a fixed tour that doesn't fit: does it if the tour before ends earlier?
            can = np.flatnonzero(~fits & self.fixed[tables[pair]])
            k, new_end, prev = self._give_way(r[can], s[pair[can]], e[pair[can]], out[pair[can]], inn[pair[can]])
            gw = can[k > 0]
            fits[gw] = True
            row_cost[gw] = k[k > 0] * self.give_way["UTILITY_PER_HOUR"]
            self._gw = (pair[gw], prev[k > 0], new_end[k > 0])
            self.note(options_if_an_earlier_tour_gives_way=int(len(np.unique(pair[gw]))))
        ok = np.ones(len(tour_ix), dtype=bool)
        np.logical_and.at(ok, pair, fits)
        np.add.at(cost, pair, row_cost)
        cost[~ok] = 0.0
        self.note(tours=len(batch), options=len(tour_ix), options_fitting=int(ok.sum()))
        return ok, cost

    def _give_way(self, r, s, e, out, inn):
        """For rows (person r, a fixed tour s..e that doesn't fit): the fewest hours k the person's tour before
        it would have to end earlier for it to fit (0: can't), that tour's new end and its table row."""
        gw, el = self.give_way, self.el
        k_out, new_end, prev = np.zeros(len(r), dtype=np.int64), np.zeros(len(r)), np.full(len(r), -1)
        pe = self.prev_el[r, s] if len(r) else np.empty(0, dtype=np.int64)
        c = np.flatnonzero(pe >= 0)
        c = c[self.flexible[el["idx"][pe[c]]]]
        if not len(c):
            return k_out, new_end, prev
        x = pe[c]
        ti = el["idx"][x]
        k, e2 = end_earlier(el["start"][x], el["end"][x], el["leave"][x], el["out"][x],
                            self.inn[ti][:, self.day.travel.hour_label], self.min_hours[ti], gw["MAX_HOURS_EARLIER"],
                            s[c], e[c], out[c], inn[c], self.leave_by[r[c], e[c]], self.day.dwell)
        k_out[c], new_end[c], prev[c] = k, e2, ti
        return k_out, new_end, prev

    def note(self, **counts):
        self.day.note(self.ctx.step, **counts)


# --------------------------------------------------------------------------- trip legs

def leg_minutes(ctx, day: DayState, trips: pd.DataFrame, tours: pd.DataFrame) -> np.ndarray:
    """Each trip's travel minutes by its own mode if chosen (trip mode choice run first), else by its
    tour's, in its tour's start period (outbound) or end period (inbound), as 1.x's trip destination
    reads skims."""
    tt = day.travel
    tour_rows = tours.index.get_indexer(trips.tour_id.to_numpy())
    if "trip_mode" in trips:
        mode = trips.trip_mode.astype(object).to_numpy()
    else:
        mode = tours.tour_mode.to_numpy()[tour_rows] if "tour_mode" in tours else np.full(len(trips), None)
    outbound = trips.outbound.to_numpy(dtype=bool)
    hour = np.where(outbound, tours.start.to_numpy()[tour_rows], tours.end.to_numpy()[tour_rows]).astype(int)
    o = ctx.skim_positions(trips.origin.to_numpy().astype(np.int64))
    d = ctx.skim_positions(trips.destination.to_numpy().astype(np.int64))
    return tt.minutes(ctx, mode, o, d, tt.hour_label[hour], outbound)


class TripFit:
    """
    FEASIBLE_ONLY for the mode choices made after trip scheduling (trip mode choice, and the car steps'
    re-choices through its ``choose_again``): a trip is offered the modes whose travel gets the person to
    their next trip's departure period in time (its end, the dwell taken off), leaving when the trip
    before it arrives (or at the start of its own departure period, if later). Trip mode choice chooses
    in the order of each person's day (``choose``), so each trip's room counts the modes chosen before
    it; a joint tour's trip has the least room among its participants. A day's last trip has no limit.
    Modes without a ``TRAVEL_TIME`` are never taken away (a trip of one moves on with ``DEFAULT_MODE``'s
    minutes).
    """

    TRIP_COLUMNS = ["person_id", "tour_id", "outbound", "trip_num", "depart", "origin", "destination"]
    TOUR_COLUMNS = ["person_id", "tour_category", "start", "end", "parent_tour_id"]

    def __init__(self, ctx, day: DayState, trips: pd.DataFrame, tours: pd.DataFrame, members=None):
        """``trips``: the trips table's trips, in its order (indexed by trip ID)."""
        self.day, self.ctx = day, ctx
        t = trips[[c for c in self.TRIP_COLUMNS if c in trips]]
        t.index = pd.Index(trips.index, name="trip_id")
        seq = day_sequence(t, tours[[c for c in self.TOUR_COLUMNS if c in tours]], members)
        self.trip_of = pd.Index(trips.index).get_indexer(seq["trip_id"].to_numpy())  # each day row's trip
        person = seq.person_id.to_numpy()
        self.first = np.r_[True, person[1:] != person[:-1]]
        self.pos = np.arange(len(person)) - np.maximum.accumulate(np.where(self.first, np.arange(len(person)), 0))
        self.depart = seq.depart.to_numpy(dtype=np.float64)
        has_next = np.r_[person[1:] == person[:-1], False]
        self.next_end = np.where(has_next, (np.r_[self.depart[1:], 0.0] + 1) * PERIOD - 1 - day.dwell, BIG)
        tt = day.travel
        self._o = ctx.skim_positions(trips["origin"].to_numpy())
        self._d = ctx.skim_positions(trips["destination"].to_numpy())
        self._label = tt.hour_label[trips["depart"].to_numpy().astype(np.int64)]
        self._out = trips["outbound"].to_numpy(dtype=bool)
        self._minutes: dict = {}

    def minutes(self, mode) -> np.ndarray | None:
        """Every trip's minutes by ``mode`` (None: the mode has no TRAVEL_TIME)."""
        tt = self.day.travel
        if mode not in tt.spec:
            return None
        if mode not in self._minutes:
            self._minutes[mode] = tt._mode(self.ctx, tt.spec[mode], self._o, self._d, self._label, self._out)
        return self._minutes[mode]

    def minutes_by(self, modes, rows=None) -> np.ndarray:
        """Trips' minutes by their own modes (``modes``: one per trip, or per trip at ``rows``; DEFAULT_MODE's
        minutes for a mode without a time)."""
        modes = np.asarray(modes, dtype=object)
        rows = np.arange(len(modes)) if rows is None else np.asarray(rows)
        out = np.zeros(len(modes))
        default = self.minutes(self.day.travel.default) if self.day.travel.default else None
        for mode in pd.unique(modes):
            r = modes == mode
            m = self.minutes(mode)
            m = default if m is None else m
            if m is not None:
                out[r] = m[rows[r]]
        return out

    def fits(self, rows, room, alternatives) -> np.ndarray:
        """A (trips, modes) mask for the trips at ``rows``: True where the mode's minutes fit their ``room``."""
        ok = np.ones((len(rows), len(alternatives)), dtype=bool)
        for j, mode in enumerate(alternatives):
            m = self.minutes(mode)
            if m is not None:
                ok[:, j] = m[rows] <= room
        return ok

    def rooms(self, trip_minutes) -> np.ndarray:
        """Every trip's room (minutes), with the trips before it travelling ``trip_minutes`` (one per trip)."""
        leave = self._leave(trip_minutes)
        room = np.full(len(trip_minutes), BIG)
        np.minimum.at(room, self.trip_of, self.next_end - leave)
        return room

    def _leave(self, trip_minutes):
        leave = np.empty(len(self.trip_of))
        ready = np.full(len(self.trip_of), -BIG)
        for k in range(int(self.pos.max()) + 1 if len(self.pos) else 0):
            r = np.flatnonzero(self.pos == k)
            leave[r] = np.maximum(self.depart[r] * PERIOD, ready[r])
            nxt = r + 1
            ok = (nxt < len(self.trip_of))
            ok[ok] = ~self.first[nxt[ok]]
            ready[nxt[ok]] = leave[r[ok]] + trip_minutes[self.trip_of[r[ok]]] + self.day.dwell
        return leave

    def in_day_order(self, todo, trip_minutes):
        """The trips in ``todo`` (a mask, used up), as (trips, their room), at each place in the persons' days
        in turn. The caller sets ``trip_minutes`` for those trips before going on: the trips after them leave
        when they arrive."""
        ready = np.full(len(self.trip_of), -BIG)
        for k in range(int(self.pos.max()) + 1 if len(self.pos) else 0):
            r = np.flatnonzero(self.pos == k)
            leave = np.maximum(self.depart[r] * PERIOD, ready[r])
            trips = self.trip_of[r]
            now = todo[trips]
            if now.any():  # a joint trip: chosen at its first place in a participant's day, the least room
                room = pd.Series(self.next_end[r][now] - leave[now]).groupby(trips[now]).min()
                yield room.index.to_numpy(), room.to_numpy()
                todo[room.index.to_numpy()] = False
            nxt = r + 1
            ok = nxt < len(self.trip_of)
            ok[ok] = ~self.first[nxt[ok]]
            ready[nxt[ok]] = leave[ok] + trip_minutes[trips[ok]] + self.day.dwell

    def choose(self, engine, utils, probs, bad, logsums, rands, purposes, nests_of, alternatives):
        """Trip mode choice's choices, made in the order of each person's day: the trips at each place in
        their days, the modes too slow for their room taken away (``only_fitting``), with each trip's own
        utilities and random draw. Returns the choices (positions in ``alternatives``), logsums and the
        number of trips offered fewer modes."""
        n = len(rands)
        choices = np.full(n, -1, dtype=np.int64)
        logsums = np.array(logsums, copy=True)
        trip_minutes = np.zeros(n)
        names = np.asarray(alternatives, dtype=object)
        narrowed = 0

        def pick(rows, room):
            nonlocal narrowed
            for purpose in pd.unique(purposes[rows]):
                same = purposes[rows] == purpose
                r = rows[same]
                fits = self.fits(r, room[same], alternatives)
                p, _, ls, n_ = only_fitting(engine, utils[r], probs[r], bad[r], logsums[r], fits, alternatives,
                                            nests_of(purpose))
                choices[r] = np.where(bad[r], 0, engine.choose(p, rands[r]))
                logsums[r] = ls
                narrowed += int(n_.sum())
            trip_minutes[rows] = self.minutes_by(names[choices[rows]], rows)

        for trips, room in self.in_day_order(np.ones(n, dtype=bool), trip_minutes):
            pick(trips, room)
        rest = np.flatnonzero(choices < 0)  # trips in no one's day (none expected): as 1.x
        if len(rest):
            choices[rest] = np.where(bad[rest], 0, engine.choose(probs[rest], rands[rest]))
        return choices, logsums, narrowed


def only_fitting(engine, utils, probs, bad, logsums, fits, alternatives, nests):
    """FEASIBLE_ONLY on a mode choice: the modes that don't fit (``fits`` False) taken away (a utility of
    -999, as 1.x's specs make a mode unavailable), for the rows where a usable mode is left; the other
    rows keep 1.x's options. Returns probabilities, unusable rows, logsums and the rows narrowed."""
    narrow = ~fits.all(axis=1) & ~bad
    if not narrow.any():
        return probs, bad, logsums, narrow
    u = np.array(utils[narrow], dtype=np.float64, copy=True)
    u[~fits[narrow]] = -999.0
    p, b, ls = engine.nested_probabilities(u, alternatives, nests)
    rows = np.flatnonzero(narrow)[~b]
    probs, logsums = np.array(probs, copy=True), np.array(logsums, copy=True)
    probs[rows], logsums[rows] = p[~b], ls[~b]
    narrowed = np.zeros(len(narrow), dtype=bool)
    narrowed[rows] = True
    return probs, bad, logsums, narrowed


class StopFit:
    """
    Trip destination with FEASIBLE_ONLY: of the zones 1.x would sample a stop from, those whose detour
    fits in the tour's hours, by the tour's mode: the tour's trips so far, this one, on to the tour's
    destination (outbound), and from there home (lower bounds where the stops aren't chosen yet), all
    before the tour's last trip has to leave. ``room`` before each round of trips, ``allowed`` on each
    batch of (trip, zone) rows.
    """

    def __init__(self, ctx, day: DayState, trips: pd.DataFrame):
        self.ctx, self.day = ctx, day
        have = set(ctx.declared("tours"))
        tours = ctx.table_frame("tours", [c for c in ("start", "end", "tour_mode", "destination") if c in have])
        self.tour = tours.index.get_indexer(trips.tour_id.to_numpy())
        self.n_tours = len(tours)
        self.outbound = trips.outbound.to_numpy(dtype=bool)
        self.num, self.count = trips.trip_num.to_numpy(), trips.trip_count.to_numpy()
        start = tours.start.to_numpy(dtype=np.float64)[self.tour]
        end = tours.end.to_numpy(dtype=np.float64)[self.tour]
        self.budget = (end + 1) * PERIOD - 1 - start * PERIOD  # from the tour's start to its last trip's period's end
        self.mode = (tours.tour_mode.to_numpy()[self.tour] if "tour_mode" in tours
                     else np.full(len(trips), None, dtype=object))
        self.label = day.travel.hour_label[np.where(self.outbound, start, end).astype(int)]
        self.tour_dest = tours.destination.to_numpy()[self.tour]

    def _minutes(self, rows, orig, dest):
        ctx, tt = self.ctx, self.day.travel
        o, d = ctx.skim_positions(np.asarray(orig, dtype=np.int64)), ctx.skim_positions(np.asarray(dest, dtype=np.int64))
        return tt.minutes(ctx, self.mode[rows], o, d, self.label[rows], self.outbound[rows]) + self.day.dwell

    def room(self, tnum, origin, destination) -> np.ndarray:
        """Before round ``tnum``: for each trip, the minutes its stop's detour may take."""
        known = np.flatnonzero((self.num < tnum) & ~(~self.outbound & (self.num == self.count)) & (destination >= 0))
        still = np.flatnonzero(self.outbound & (self.num == tnum))  # outbound, not at the destination yet: direct
        t_known = self._minutes(known, origin[known], destination[known])
        t_still = self._minutes(still, origin[still], self.tour_dest[still])
        used = (np.bincount(self.tour[known], t_known, self.n_tours)
                + np.bincount(self.tour[still], t_still, self.n_tours))
        room = self.budget - used[self.tour]
        room[still] += t_still  # an outbound stop replaces the direct way on
        return room

    def allowed(self, rows, room, orig, zone, leg_dest, utils) -> np.ndarray:
        """(trips, zones): whether each zone fits each trip (``rows``: the trips; ``orig``, ``zone``,
        ``leg_dest``: skim positions, one per (trip, zone)); a trip with no zone fitting keeps 1.x's."""
        ctx, tt = self.ctx, self.day.travel
        n = len(rows)
        z = len(zone) // n
        mode, lab, out = (np.repeat(a[rows], z) for a in (self.mode, self.label, self.outbound))
        need = tt.minutes(ctx, mode, orig, zone, lab, out) + self.day.dwell
        ob = np.flatnonzero(out)
        need[ob] += tt.minutes(ctx, mode[ob], zone[ob], leg_dest[ob], lab[ob], out[ob]) + self.day.dwell
        ok = (need <= np.repeat(room, z)).reshape(n, z)
        none = ~(ok & (utils.reshape(n, z) > -500)).any(axis=1)  # nothing fits that 1.x would sample
        ok[none] = True
        self.day.note(ctx.step, trip_samples=n, zones=n * z, zones_offered=int(ok.sum()),
                      trips_with_none_fitting=int(none.sum()))
        return ok


# --------------------------------------------------------------------------- cars

def tour_times(ctx, day: DayState, tours: pd.DataFrame, members: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Each tour's minutes on its people's day, by its own mode: the earliest it can leave home (``leave``),
    the latest it can leave and still fit the person's day (``latest``) and the earliest it can be back
    (``back``); a joint tour's are its participants' (the latest leave, the earliest latest, the latest
    back). ``tours``: indexed by tour ID, with person_id, tour_category, origin, destination, start, end
    and tour_mode. At-work subtours and tours not scheduled yet get NaN.
    """
    tt = day.travel
    out = pd.DataFrame(np.nan, index=tours.index, columns=["leave", "latest", "back"])
    cat = tours.tour_category.astype(str).to_numpy()
    idx = np.flatnonzero((cat != "atwork") & tours.start.notna().to_numpy() & tours.end.notna().to_numpy())
    if not len(idx):
        return out
    t = tours.iloc[idx]
    s, e = t.start.to_numpy().astype(int), t.end.to_numpy().astype(int)
    mode = t.tour_mode.astype(object).to_numpy() if "tour_mode" in t else np.full(len(t), None, dtype=object)
    o = ctx.skim_positions(t.origin.to_numpy().astype(np.int64))
    d = ctx.skim_positions(t.destination.to_numpy().astype(np.int64))
    there = tt.minutes(ctx, mode, o, d, tt.hour_label[s], np.ones(len(t), dtype=bool))
    back = tt.minutes(ctx, mode, d, o, tt.hour_label[e], np.zeros(len(t), dtype=bool))
    who = t.person_id.to_numpy()
    el = np.arange(len(t))
    if members is not None and (cat[idx] == "joint").any():  # a joint tour in every participant's day
        joint = cat[idx] == "joint"
        m = members.merge(pd.DataFrame({"tour_id": t.index[joint], "k": el[joint]}), on="tour_id")
        el = np.r_[el[~joint], m.k.to_numpy()]
        who = np.r_[who[~joint], m.person_id.to_numpy()]
    people = pd.Index(pd.unique(who))
    _, _, each = free_time(len(people), people.get_indexer(who), s[el], e[el], there[el], back[el], day.dwell,
                           leaves=True)
    per = pd.DataFrame({"k": el, "leave": each["leave"], "latest": each["latest"], "back": each["back"]})
    g = per.groupby("k").agg(leave=("leave", "max"), latest=("latest", "min"), back=("back", "max"))
    out.iloc[idx[g.index.to_numpy()]] = g[["leave", "latest", "back"]].to_numpy()
    return out


def fallback_cars(auto_ownership: pd.Series, tour_modes: pd.Series, vehicles: dict) -> tuple[pd.DataFrame, pd.Series]:
    """
    For a region without 1.x's vehicle models (no ``vehicles`` table, no ``selected_vehicle``): each
    household's cars from auto ownership (``auto_ownership``, by household ID), interchangeable (type
    ``car``), and the car each tour would use: one for a tour whose mode is in MODES_NEEDING_A_HOUSEHOLD_CAR
    or SHARED_RIDE_MODES, none otherwise. Returns the cars (by vehicle ID: household ID * 100 + number) and
    each tour's ``selected_vehicle``.
    """
    n = auto_ownership.fillna(0).astype(np.int64).clip(lower=0)
    hh = np.repeat(n.index.to_numpy(), n.to_numpy())
    num = np.arange(len(hh)) - np.repeat(np.cumsum(n.to_numpy()) - n.to_numpy(), n.to_numpy()) + 1
    cars = pd.DataFrame({"household_id": hh, "vehicle_type": "car", "vehicle_num": num},
                        index=pd.Index(hh * 100 + num, name="vehicle_id"))
    car_modes = set(vehicles.get("MODES_NEEDING_A_HOUSEHOLD_CAR") or []) | set(vehicles.get("SHARED_RIDE_MODES") or [])
    selected = pd.Series(np.where(tour_modes.astype(object).isin(car_modes), "car", None), index=tour_modes.index,
                         dtype=object)
    return cars, selected


MINIMUM_DRIVING_AGE = 16  # VEHICLES' default


class DropOffs:
    """
    VEHICLES: SCHOOL_DROP_OFFS_BY_CAR. On a drive-to-transit tour that takes a child to or from school, the
    trips with the child aboard are shared rides in the car the tour takes, and the child's own tour is a
    shared ride too (1.x gives it the adult's drive to transit). The setting is the shared-ride tour mode to
    go by, by the people in the car: ``{2: SHARED2FREE, 3: SHARED3FREE}`` (3: three or more).
    """

    def __init__(self, vehicles: dict):
        self.modes = {int(k): str(m) for k, m in vehicles["SCHOOL_DROP_OFFS_BY_CAR"].items()}
        self.transit = list(vehicles.get("TRIP_MODES_DRIVING_TO_TRANSIT") or [])
        self.shared = list(vehicles.get("SHARED_RIDE_MODES") or [])
        wrong = sorted(set(self.modes.values()) - set(self.shared))
        if wrong or not self.modes:
            raise ValueError(f"{SETTINGS_FILE}: SCHOOL_DROP_OFFS_BY_CAR takes SHARED_RIDE_MODES by the people in the "
                             f"car, not {wrong or vehicles['SCHOOL_DROP_OFFS_BY_CAR']}")
        for needed in ("TRIP_MODES_TOGETHER", "CHOOSE_MODE_AGAIN"):
            if not vehicles.get(needed, needed == "CHOOSE_MODE_AGAIN"):
                raise ValueError(f"{SETTINGS_FILE}: SCHOOL_DROP_OFFS_BY_CAR needs {needed}: True")

    @classmethod
    def of(cls, vehicles: dict | None) -> DropOffs | None:
        return cls(vehicles) if vehicles and vehicles.get("SCHOOL_DROP_OFFS_BY_CAR") else None

    @staticmethod
    def children(ids) -> np.ndarray:
        """How many children are in each of school escorting's lists (``'12_15'``; none: 0)."""
        return np.array([0 if v is None or v != v or v == "" else len(str(v).split("_"))
                         for v in np.asarray(ids, dtype=object)], dtype=np.int64)

    def mode(self, children) -> np.ndarray:
        """The shared ride for an adult and so many children."""
        sizes = sorted(self.modes)
        at = np.clip(np.searchsorted(sizes, np.asarray(children) + 1, side="right") - 1, 0, None)
        return np.array([self.modes[k] for k in sizes], dtype=object)[at]

    def child_tours(self, modes, tour_ids, school_tour_ids) -> np.ndarray:
        """``modes`` with the escorted children's drive-to-transit tours (``school_tour_ids``: each escort
        bundle's) shared rides."""
        modes = np.array(modes, dtype=object)
        bundles = np.asarray(school_tour_ids, dtype=object)
        ride = {int(t): m for ids, m in zip(bundles, self.mode(self.children(bundles)), strict=True)
                for t in str(ids).split("_") if t and t != "nan"}  # (a later bundle's, as 1.x's modes)
        at = pd.Index(tour_ids).get_indexer(list(ride))
        for i, m in zip(at, ride.values(), strict=True):
            if i >= 0 and modes[i] in self.transit:
                modes[i] = m
        return modes


def minimum_driving_age(vehicles: dict) -> float:
    """VEHICLES' MINIMUM_DRIVING_AGE (16 unless set; 0: the rule is off)."""
    value = vehicles.get("MINIMUM_DRIVING_AGE", MINIMUM_DRIVING_AGE)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"{SETTINGS_FILE} (VEHICLES): MINIMUM_DRIVING_AGE is an age in years (0: off), not {value!r}")
    return float(value)


def passenger_tours(tours: pd.DataFrame, ages: pd.Series, vehicles: dict, members=None) -> np.ndarray:
    """
    Which shared-ride tours no one on them can drive: everyone travelling is under MINIMUM_DRIVING_AGE, so
    someone else drives them and the household car isn't theirs to keep until they come back (a child's ride to
    school). A mode choice doesn't say who drives a shared ride; age is all that rules a driver out. A joint
    tour has its participants (``members``: tour_id, person_id); any other tour its person. ``tours``: indexed
    by tour ID, with person_id, tour_category and tour_mode; ``ages``: by person ID (an unknown age can drive).
    """
    least = minimum_driving_age(vehicles)
    young = ages.reindex(tours.person_id.to_numpy()).to_numpy(dtype=np.float64) < least
    joint = tours.tour_category.astype(str).eq("joint").to_numpy()
    if joint.any() and members is not None:
        can = ~(ages.reindex(members.person_id.to_numpy()).to_numpy(dtype=np.float64) < least)
        with_driver = pd.Index(members.tour_id.to_numpy()[can])
        known = tours.index.isin(members.tour_id.to_numpy())
        young = np.where(joint & known, ~tours.index.isin(with_driver), young)
    return young & tours.tour_mode.astype(object).isin(list(vehicles.get("SHARED_RIDE_MODES") or [])).to_numpy()


def car_checks(ctx, day: DayState, tours: pd.DataFrame, vehicles: pd.DataFrame, members=None,
               trips: pd.DataFrame | None = None, escorted: dict | None = None,
               households: pd.DataFrame | None = None, ages: pd.Series | None = None) -> dict:
    """
    The household cars' day (VEHICLES' rules, read only): the households where a tour that uses a household
    car (``selected_vehicle``: 1.x's vehicle allocation, or the tracking's) finds none free when the car
    tours are laid on the day state's timeline as household_vehicle_tracking does; and, with trips, the
    trips that drive a household car from where it isn't and the tours that leave it away from home.
    Passengers' tours (``passenger_tours``, with ``ages``) use no car of the household's.
    """
    from .components.household_vehicle_tracking import NO_CAR, track_vehicles

    v = day.vehicles
    counts: dict = {}
    non_hh = v.get("NON_HOUSEHOLD_VEHICLE", "non_hh_veh")
    shared = set(v.get("SHARED_RIDE_MODES") or [])
    if v.get("USE_VEHICLE_MODELS"):  # the region's vehicle models: its cars, and 1.x's (or the tracking's) car per tour
        if "selected_vehicle" not in tours or vehicles is None or not {"vehicle_type", "vehicle_num"} <= set(vehicles.columns):
            return counts
    else:  # by default: cars from auto ownership; a tour has one if tracking gave it one, else if its mode drives one
        if households is None:
            return counts
        vehicles, selected = fallback_cars(households.auto_ownership, tours.tour_mode, v)
        if "vehicle_id" in tours:
            selected = pd.Series(np.where(tours.vehicle_id.to_numpy() >= 0, "car", None), index=tours.index, dtype=object)
        tours = tours.assign(selected_vehicle=selected)
    cat = tours.tour_category.astype(str).to_numpy()
    sel = tours.selected_vehicle.astype(object)
    riders = passenger_tours(tours, ages, v, members) if ages is not None else np.zeros(len(tours), dtype=bool)
    uses = (sel.notna() & (sel != non_hh)).to_numpy() & (cat != "atwork") & tours.start.notna().to_numpy() & ~riders
    minutes = tour_times(ctx, day, tours, members) if str(v.get("TIMES", "minutes")).lower() != "hours" else None
    laid = track_vehicles(tours, vehicles, shared_ride_modes=list(shared), non_household=non_hh,
                          carpool_together=bool(v.get("SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR", True)),
                          escorted=escorted, minutes=minutes, passengers=riders)
    short = laid.vehicle_tracking.to_numpy() == NO_CAR
    counts["households_short_of_cars"] = int(tours.household_id[short].nunique())
    if trips is not None and "trip_mode" in trips:
        from .components.household_vehicle_trips import follow_cars, tour_sequences

        t = tours.copy()
        if "vehicle_id" not in t:  # before tracking: the tours 1.x's allocation gives a household car
            t["vehicle_id"] = np.where(uses, 0, -1)
        need = ["tour_id", "trip_num", "outbound", "origin", "destination", "trip_mode"]
        seq = tour_sequences(trips[need], t)
        drive = list(v.get("TRIP_MODES_DRIVING_THE_CAR") or ["DRIVEALONEFREE", "DRIVEALONEPAY"])
        followed, home = follow_cars(seq, lambda ids, **_: [None] * len(ids), drive_modes=drive,
                                     shared_modes=list(shared),
                                     transit_drive_modes=list(v.get("TRIP_MODES_DRIVING_TO_TRANSIT") or []),
                                     all_modes=[])
        st = followed.status.astype(str)
        counts["trips_driving_a_car_that_is_elsewhere"] = int((st == "other_car").sum())
        counts["cars_left_away_from_home"] = int((~home).sum())
    return counts


# --------------------------------------------------------------------------- checks

CHECKS = ["tours_overlapping", "subtours_outside_work_tour", "trips_outside_tour", "trips_out_of_order",
          "trips_late"]


def check_day(ctx, day: DayState, store) -> dict:
    """Every person's day: the counts of each check (only those the tables have the columns for)."""
    counts: dict = {}
    if "tours" not in store or "start" not in store["tours"].column_names:
        return counts
    tcols = [c for c in ("person_id", "tour_category", "start", "end", "parent_tour_id", "tour_mode")
             if c in store["tours"].column_names]
    tours = store["tours"].to_pandas(tcols)
    tours = tours[tours.start.notna()]
    members = None
    if "joint_tour_participants" in store:
        members = store["joint_tour_participants"].to_pandas(["tour_id", "person_id"])
    cat = tours.tour_category.astype(str).to_numpy()
    if day.vehicles and "tour_mode" in tours and ("vehicles" in store or "households" in store):  # the cars
        car_tours = store["tours"].to_pandas([c for c in ("household_id", "person_id", "tour_category", "origin",
                                                          "destination", "start", "end", "tour_mode",
                                                          "selected_vehicle", "vehicle_id", "vehicle_tracking",
                                                          "parent_tour_id") if c in store["tours"].column_names])
        car_trips = None
        if "trips" in store and "trip_mode" in store["trips"].column_names:
            car_trips = store["trips"].to_pandas(["tour_id", "trip_num", "outbound", "origin", "destination",
                                                  "trip_mode"])
        cars = (store["vehicles"].to_pandas([c for c in ("household_id", "vehicle_type", "vehicle_num")
                                             if c in store["vehicles"].column_names]) if "vehicles" in store else None)
        households = (store["households"].to_pandas(["auto_ownership"])
                      if "households" in store and "auto_ownership" in store["households"].column_names else None)
        escorted = None
        if "escort_bundles" in store and "chauf_tour_id" in store["escort_bundles"].column_names:
            from .components.household_vehicle_tracking import chauffeur_tours

            b = store["escort_bundles"].to_pandas(["school_tour_ids", "chauf_tour_id"])
            escorted = chauffeur_tours(b.school_tour_ids.to_numpy(), b.chauf_tour_id.to_numpy())
        ages = (store["persons"].to_pandas(["age"]).age
                if "persons" in store and "age" in store["persons"].column_names else None)
        counts.update(car_checks(ctx, day, car_tours, cars, members, car_trips, escorted, households, ages))
    # tours overlapping: a person's tours (joint ones in every participant's day) in order
    main = tours[cat != "atwork"][["person_id", "start", "end"]]
    if members is not None:
        joint = tours.index[cat == "joint"]
        jm = members[members.tour_id.isin(joint)]
        main = pd.concat([main[~main.index.isin(joint)],
                          tours.loc[jm.tour_id, ["start", "end"]].assign(person_id=jm.person_id.to_numpy())])
    main = main.sort_values(["person_id", "start", "end"], kind="stable")
    same = main.person_id.to_numpy()[1:] == main.person_id.to_numpy()[:-1]
    prev_end = main.groupby("person_id", sort=False)["end"].cummax().to_numpy()[:-1]
    counts["tours_overlapping"] = int((same & (main.start.to_numpy()[1:] < prev_end)).sum())
    if "parent_tour_id" in tours and (cat == "atwork").any():
        sub = tours[cat == "atwork"]
        par = tours.reindex(sub.parent_tour_id.to_numpy())
        counts["subtours_outside_work_tour"] = int(((sub.start.to_numpy() < par.start.to_numpy())
                                                    | (sub.end.to_numpy() > par.end.to_numpy())).sum())
    if "trips" not in store or "depart" not in store["trips"].column_names:
        return counts
    have = store["trips"].column_names
    trips = store["trips"].to_pandas([c for c in ("person_id", "tour_id", "outbound", "trip_num", "depart",
                                                  "origin", "destination", "trip_mode") if c in have])
    t = tours.reindex(trips.tour_id.to_numpy())
    depart = trips.depart.to_numpy(dtype=np.float64)
    counts["trips_outside_tour"] = int(((depart < t.start.to_numpy()) | (depart > t.end.to_numpy())).sum())
    seq = day_sequence(trips, tours, members)
    d = seq.depart.to_numpy(dtype=np.float64)
    same = seq.person_id.to_numpy()[1:] == seq.person_id.to_numpy()[:-1]
    counts["trips_out_of_order"] = int((same & (d[1:] < d[:-1])).sum())
    if "trip_mode" in seq:
        mode = seq.trip_mode.to_numpy()
    elif "tour_mode" in tours:
        mode = tours.tour_mode.reindex(seq.tour_id.to_numpy()).to_numpy()
    else:
        mode = np.full(len(seq), None)
    tt = day.travel
    o = ctx.skim_positions(seq.origin.to_numpy().astype(np.int64))
    dz = ctx.skim_positions(seq.destination.to_numpy().astype(np.int64))
    minutes = tt.minutes(ctx, mode, o, dz, tt.hour_label[d.astype(int)], seq.outbound.to_numpy(dtype=bool))
    counts["trips_late"] = int(late_trips(seq.person_id.to_numpy(), d, minutes, day.dwell).sum())
    return counts


def day_sequence(trips: pd.DataFrame, tours: pd.DataFrame, members=None) -> pd.DataFrame:
    """Each person's trips in the order of their day: tours by start, end and ID; a work tour's outbound
    trips, then its subtours by start, then its inbound trips. A joint tour's trips are in every
    participant's day."""
    trips = trips.reset_index()
    if members is not None:
        cat = tours.tour_category.astype(str).reindex(trips.tour_id.to_numpy()).to_numpy()
        joint = cat == "joint"
        if joint.any():
            m = members[members.tour_id.isin(trips.tour_id[joint])]
            jt = trips[joint].drop(columns="person_id").merge(m, on="tour_id")
            trips = pd.concat([trips[~joint], jt], ignore_index=True)
    t = tours.reindex(trips.tour_id.to_numpy())
    sub = t.tour_category.astype(str).to_numpy() == "atwork"
    chain = np.where(sub, t.parent_tour_id.to_numpy() if "parent_tour_id" in t else 0, trips.tour_id.to_numpy())
    c = tours.reindex(chain)
    out = trips.outbound.to_numpy(dtype=bool)
    key = pd.DataFrame({
        "p": trips.person_id.to_numpy(), "cs": c.start.to_numpy(), "ce": c.end.to_numpy(), "c": chain,
        "part": np.where(sub, 1, np.where(out, 0, 2)), "ss": np.where(sub, t.start.to_numpy(), 0),
        "sid": np.where(sub, trips.tour_id.to_numpy(), 0), "dir": np.where(out, 0, 1),
        "n": trips.trip_num.to_numpy()})
    order = np.lexsort([key[k].to_numpy() for k in reversed(key.columns)])
    return trips.iloc[order].reset_index(drop=True)


def late_trips(person, depart, minutes, dwell) -> np.ndarray:
    """For trips in day order: whether each can't leave in its hour, after the trips before it."""
    first = np.r_[True, person[1:] != person[:-1]]
    pos = np.arange(len(person)) - np.maximum.accumulate(np.where(first, np.arange(len(person)), 0))
    ready = np.full(len(person), -BIG)
    leave = np.empty(len(person))
    for k in range(int(pos.max()) + 1 if len(pos) else 0):
        m = np.flatnonzero(pos == k)
        leave[m] = np.maximum(depart[m] * PERIOD, ready[m])
        nxt = m + 1
        ok = nxt < len(person)
        ready[nxt[ok]] = np.where(first[nxt[ok]], -BIG, leave[m[ok]] + minutes[m[ok]] + dwell)
    return leave > (depart + 1) * PERIOD - 1
