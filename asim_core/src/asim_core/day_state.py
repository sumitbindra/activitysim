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
* ``CHECKS``: after each step that changes tours or trips, every person's
  day is checked and the counts logged and written to ``day_checks.csv``:
  tours that overlap, subtours outside their work tour, trips outside
  their tour's hours, trips that leave before the trip before them, and
  trips that can't leave in their hour after the travel before them (by
  the trip's mode once chosen, else the tour's). With ``VEHICLES``, every
  household's cars too: households with more cars out at once than they
  own (a car tour finding none free, as household_vehicle_tracking lays them
  out), trips that drive a car from where it isn't, cars left away from home.
* ``LATE_TRIPS_LEAVE_LATER``: after the last trip step, a trip that can't
  leave in its hour leaves in the first one it can (``leave_later``).
* ``TRIP_TIMES`` (on with ``FEASIBLE_ONLY`` unless set): after the last
  trip step, the second each trip leaves and arrives (``trip_times``).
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

from . import day_state_settings
from .choices import UTIL_MIN
from .day_state_settings import DaySettings, Vehicles
from .logit import walk_nests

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

    def __init__(self, settings: DaySettings, periods):
        self.spec = settings.TRAVEL_TIME
        self.no_period = set(settings.SKIMS_WITHOUT_PERIODS)
        self.default = settings.DEFAULT_MODE
        self.fastest_modes = settings.FASTEST_MODES or [self.default]
        self.labels = periods.unique_labels
        lo, hi = float(periods.periods[0]), float(periods.periods[-1])
        # each hour's time period (label position); hours outside the periods take the nearest
        self.hour_label = periods.label_index(np.clip(np.arange(HOURS, dtype=np.float64), lo + 0.5, hi))

    def skim_names(self, modes=None) -> set:
        names = set()
        for mode, cfg in self.spec.items():
            if modes is not None and mode not in modes:
                continue
            for s in (cfg.skims or []) + (cfg.outbound or []) + (cfg.inbound or []):
                names.update([s] if s in self.no_period else [f"{s}__{p}" for p in self.labels])
        return names

    def minutes(self, ctx, modes, orig, dest, label, outbound=None) -> np.ndarray:
        """Minutes for each row by its mode (None or an unknown mode: ``DEFAULT_MODE``), from ``orig`` to
        ``dest`` (skim positions), in its time period (``label``: positions in the periods' labels)."""
        code, names = pd.factorize(np.asarray(modes, dtype=object), use_na_sentinel=False)
        out = np.zeros(len(code))
        for j, mode in enumerate(names):
            rows = np.flatnonzero(code == j)
            out[rows] = self.by_mode(ctx, mode, orig[rows], dest[rows], label[rows],
                                     None if outbound is None else outbound[rows])
        return out

    def by_mode(self, ctx, mode, orig, dest, label, outbound=None) -> np.ndarray:
        """``minutes`` for rows that all travel by ``mode``."""
        return self._mode(ctx, self.spec.get(mode) or self.spec[self.default], orig, dest, label, outbound)

    def fastest(self, ctx, orig, dest, label, outbound=None) -> np.ndarray:
        """The least minutes of ``FASTEST_MODES`` for each row (a lower bound where the mode isn't known)."""
        best = np.full(len(orig), BIG)
        for mode in self.fastest_modes:
            best = np.minimum(best, self._mode(ctx, self.spec[mode], orig, dest, label, outbound))
        return best

    def _mode(self, ctx, cfg, o, d, label, outbound):
        if cfg.skims:
            return cfg.scale * self._sum(ctx, cfg.skims, o, d, label) + cfg.plus
        out = np.zeros(len(o))
        way = np.ones(len(o), dtype=bool) if outbound is None else np.asarray(outbound, dtype=bool)
        for flag, skims in ((True, cfg.outbound), (False, cfg.inbound)):
            r = np.flatnonzero(way == flag)
            if len(r):
                out[r] = cfg.scale * self._sum(ctx, skims, o[r], d[r], label[r]) + cfg.plus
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
    vehicles: Vehicles | None = None  # VEHICLES: the household cars' settings (household_vehicle_tracking*)
    minutes_per_stop: float | dict | None = None  # MINUTES_PER_STOP: stop frequency offers what fits (stop_counts)
    schedules: pd.DataFrame | None = None  # LATE_TRIPS_LEAVE_LATER: 1.x's scheduling options (leave_later)
    trip_times: bool = False  # TRIP_TIMES: a time of day for every trip (trip_times)
    first_minute: int = 60  # PERIOD_1_STARTS: period 1's first minute, from midnight
    last_trip_step: str | None = None  # late trips move, and trips get their times, after it (leave_later.last_step)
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
    """The day state, or None (no ``day_state.yaml``, or everything in it off)."""
    from .leave_later import last_step
    from .skims import time_periods_from_settings
    from .spec.legacy import find_config_file, load_top_settings, read_settings

    global PERIOD, HOURS
    s = day_state_settings.read(configs_dirs)
    if s is None or not s.on:
        return None
    tp = read_settings([Path(d) for d in configs_dirs], "network_los.yaml").get("skim_time_periods") or {}
    PERIOD = day_state_settings.period_minutes(tp)
    HOURS = int(tp.get("time_window", 1440)) // PERIOD + 1
    return DayState(feasible_only=s.FEASIBLE_ONLY, checks=s.CHECKS, dwell=s.DWELL_MINUTES,
                    travel=TravelTimes(s, time_periods_from_settings(configs_dirs)), vehicles=s.VEHICLES,
                    minutes_per_stop=s.MINUTES_PER_STOP,
                    schedules=pd.read_csv(find_config_file([Path(d) for d in configs_dirs],
                                                           "tour_departure_and_duration_alternatives.csv"))
                    if s.LATE_TRIPS_LEAVE_LATER else None,
                    trip_times=s.trip_times, first_minute=s.first_minute(PERIOD),
                    # from the whole models list: a run in stretches, or a multiprocess group, has a part of it
                    last_trip_step=last_step(load_top_settings(configs_dirs).get("models") or []))


def vehicle_settings(configs_dirs) -> tuple[DayState, Vehicles]:
    """The day state and its ``VEHICLES`` settings, for the household vehicle steps (an error without them)."""
    day = load(configs_dirs)
    if day is None or day.vehicles is None:
        none = day_state_settings.missing(configs_dirs)
        raise day_state_settings.SettingsError(f"{day_state_settings.SETTINGS_FILE}:" + (f"\n  {none}" if none else (
            " the household vehicle steps (household_vehicle_tracking) need its VEHICLES settings")))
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
    (``leave``), the earliest it can be back (``back``), the latest it can leave (``latest``) and the
    latest its person can be back for the tours after it (``by``).
    """
    free_from = np.full((n_rows, HOURS), -BIG) if floor is None else np.repeat(floor[:, None], HOURS, axis=1)
    leave_by = np.full((n_rows, HOURS), BIG) if ceiling is None else np.repeat(ceiling[:, None], HOURS, axis=1)
    if not len(rows):
        empty = {k: np.empty(0) for k in ("leave", "back", "latest", "by")}
        return (free_from, leave_by, empty) if leaves else (free_from, leave_by)
    order = np.lexsort((end, start, rows))
    r, s, e, o, i = rows[order], start[order] * float(PERIOD), end[order] * float(PERIOD), out[order], inn[order]
    first = np.r_[True, r[1:] != r[:-1]]
    pos = np.arange(len(r)) - np.maximum.accumulate(np.where(first, np.arange(len(r)), 0))
    arrive, latest, gone_at, by = (np.empty(len(r)) for _ in range(4))
    back = free_from[:, 0].copy()
    for k in range(int(pos.max()) + 1):  # forward: the earliest each tour can be done
        m = pos == k
        leave = gone_at[m] = np.maximum(s[m], back[r[m]] + dwell)
        arrive[m] = np.maximum(e[m], leave + o[m] + dwell) + i[m]
        back[r[m]] = arrive[m]
    gone = leave_by[:, 0].copy()
    for k in range(int(pos.max()), -1, -1):  # backward: the latest each tour can leave
        m = pos == k
        by[m] = gone[r[m]] - dwell
        last_return = np.minimum(e[m] + PERIOD - 1, by[m] - i[m])
        latest[m] = np.minimum(s[m] + PERIOD - 1, last_return - dwell - o[m])
        gone[r[m]] = latest[m]
    np.maximum.at(free_from, (r, end[order]), arrive)
    free_from = np.maximum.accumulate(free_from, axis=1)
    np.minimum.at(leave_by, (r, start[order]), latest)
    leave_by = np.minimum.accumulate(leave_by[:, ::-1], axis=1)[:, ::-1]
    if leaves:
        each = {k: np.empty(len(r)) for k in ("leave", "back", "latest", "by")}
        each["leave"][order], each["back"][order], each["latest"][order], each["by"][order] = gone_at, arrive, latest, by
        return free_from, leave_by, each
    return free_from, leave_by


def tour_fits(free_from, leave_by, rows, start, end, out, inn, dwell) -> np.ndarray:
    """Whether a tour from hour ``start`` to ``end`` (``out``, ``inn``: minutes there and back) fits row's day."""
    return _fits(free_from[rows, start], leave_by[rows, end], start, end, out, inn, dwell)


def _fits(free, by, start, end, out, inn, dwell) -> np.ndarray:
    """``tour_fits``, given when the person is back before the tour (``free``) and has to leave after it (``by``)."""
    leave = np.maximum(start * float(PERIOD), free + dwell)
    last = np.maximum(end * float(PERIOD), leave + out + dwell)
    return (leave <= (start + 1) * PERIOD - 1) & (last <= (end + 1) * PERIOD - 1) & (last + inn + dwell <= by)


class TourFit:
    """
    Tour scheduling with FEASIBLE_ONLY: of the options that fit the person's timetable (1.x's), those
    whose round trip, by the fastest mode, fits between the person's other tours. ``begin_round`` before
    each round of tours, ``allowed`` on each batch's options.
    """

    TOUR_COLUMNS = ["person_id", "tour_category", "origin", "destination", "start", "end", "parent_tour_id"]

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

    def chosen(self, tour_ids, tdd):
        """Book choices made: the tours' start and end."""
        rows = pd.Index(self.ids).get_indexer(tour_ids)
        self.start[rows] = self.alts["start"][tdd]
        self.end[rows] = self.alts["end"][tdd]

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
        if not self.atwork and self.members is not None:  # joint tours: in every participant's day
            joint = self.cat[idx] == "joint"
            if joint.any():
                jt = pd.DataFrame({"tour_id": self.ids[idx[joint]], "k": np.flatnonzero(joint)})
                m = self.members.merge(jt, on="tour_id")
                keep = ~joint
                rows = np.r_[rows[keep], self.persons.get_indexer(m.person_id.to_numpy())]
                pick = np.r_[np.flatnonzero(keep), m.k.to_numpy()]
                s, e, out, inn = s[pick], e[pick], out[pick], inn[pick]
        n_rows = len(self.rows_of) if self.atwork else len(self.persons)
        self.free_from, self.leave_by = free_time(n_rows, rows, s, e, out, inn, self.day.dwell, floor, ceiling)

    def allowed(self, batch, tour_ix, alt_ix) -> np.ndarray:
        """For each (tour, option) pair of 1.x's (``tour_ix``: positions in ``batch``), whether it fits the day."""
        tables = self.mine[batch]
        s, e = self.alts["start"].astype(int), self.alts["end"].astype(int)
        h = self.day.travel.hour_label
        if self.category == "joint":
            tables, s, e = tables[tour_ix], s[alt_ix], e[alt_ix]
            out, inn = self.out[tables, h[s]], self.inn[tables, h[e]]
            m = self.members.assign(r=self.persons.get_indexer(self.members.person_id.to_numpy()))
            ok = np.ones(len(tour_ix), dtype=bool)
            pairs = pd.DataFrame({"tour_id": self.ids[tables], "pair": np.arange(len(tour_ix))}).merge(m, on="tour_id")
            each = tour_fits(self.free_from, self.leave_by, pairs.r.to_numpy(), s[pairs.pair], e[pairs.pair],
                             out[pairs.pair], inn[pairs.pair], self.day.dwell)
            np.logical_and.at(ok, pairs.pair.to_numpy(), each)
        else:  # every option of each tour, then the pairs asked for
            rows = (self.prow_of_tour[tables] if self.atwork
                    else self.persons.get_indexer(self.tours.person_id.to_numpy()[tables]))
            ok = _fits(self.free_from[rows][:, s], self.leave_by[rows][:, e], s, e, self.out[tables][:, h[s]],
                       self.inn[tables][:, h[e]], self.day.dwell)[tour_ix, alt_ix]
        self.note(tours=len(batch), options=len(tour_ix), options_fitting=int(ok.sum()))
        return ok

    def note(self, **counts):
        self.day.note(self.ctx.step, **counts)


class TourModeFit:
    """
    Tour mode choice with FEASIBLE_ONLY: a tour is offered the modes that do its round trip in its hours,
    leaving when the person is back from their tours before it and back in time for those after it (those
    by the fastest mode, as tour scheduling planned them; a joint tour: every participant). At-work
    subtours: from the work tour's arrival at work, by its mode, to its last minute there. Modes without
    a ``TRAVEL_TIME`` are never taken away.
    """

    COLUMNS = ["person_id", "tour_category", "origin", "destination", "start", "end", "parent_tour_id"]

    def __init__(self, ctx, day: DayState, atwork: bool):
        self.ctx, self.day = ctx, day
        have = set(ctx.declared("tours"))
        tours = ctx.table_frame("tours", [c for c in [*self.COLUMNS, "tour_mode"] if c in have])
        tt = day.travel
        sub = (tours.tour_category.astype(str) == "atwork").to_numpy()
        self.start, self.end = (tours[c].fillna(0).to_numpy().astype(int) for c in ("start", "end"))
        self._o = ctx.skim_positions(tours.origin.fillna(-1).to_numpy().astype(np.int64))
        self._d = ctx.skim_positions(tours.destination.fillna(-1).to_numpy().astype(np.int64))
        idx = np.flatnonzero(sub if atwork else ~sub)
        s, e = self.start[idx], self.end[idx]
        out = tt.fastest(ctx, self._o[idx], self._d[idx], tt.hour_label[s], np.ones(len(idx), dtype=bool))
        inn = tt.fastest(ctx, self._d[idx], self._o[idx], tt.hour_label[e], np.zeros(len(idx), dtype=bool))
        k = np.arange(len(idx))
        floor = ceiling = None
        if atwork:
            who = tours.parent_tour_id.to_numpy()[idx].astype(np.int64)
            people = pd.Index(pd.unique(who))
            work = tours.index.get_indexer(people)
            mode = (tours.tour_mode.astype(object).to_numpy()[work] if "tour_mode" in tours
                    else np.full(len(work), None, dtype=object))
            floor = self.start[work] * float(PERIOD) + tt.minutes(
                ctx, mode, self._o[work], self._d[work], tt.hour_label[self.start[work]], np.ones(len(work), dtype=bool))
            ceiling = (self.end[work] + 1) * float(PERIOD) - 1
        else:
            who = tours.person_id.to_numpy()[idx]
            if ctx.has("joint_tour_participants"):  # a joint tour in every participant's day
                joint = (tours.tour_category.astype(str) == "joint").to_numpy()[idx]
                members = pd.DataFrame({c: ctx.column("joint_tour_participants", c) for c in ("tour_id", "person_id")})
                m = members.merge(pd.DataFrame({"tour_id": tours.index[idx[joint]], "k": k[joint]}), on="tour_id")
                k = np.r_[k[~joint], m.k.to_numpy()]
                who = np.r_[who[~joint], m.person_id.to_numpy()]
            people = pd.Index(pd.unique(who))
        _, _, each = free_time(len(people), people.get_indexer(who), s[k], e[k], out[k], inn[k], day.dwell, floor,
                               ceiling, leaves=True)
        self.leave, self.by = np.full(len(tours), -BIG), np.full(len(tours), BIG)
        np.maximum.at(self.leave, idx[k], each["leave"])
        np.minimum.at(self.by, idx[k], each["by"])

    def fits(self, rows, alternatives) -> np.ndarray:
        """Whether each mode does the tours at ``rows`` (of the tours table) in time."""
        tt = self.day.travel
        out = np.ones((len(rows), len(alternatives)), dtype=bool)
        o, d, s, e = self._o[rows], self._d[rows], self.start[rows], self.end[rows]
        for j, mode in enumerate(alternatives):
            if mode in tt.spec:
                there = tt.by_mode(self.ctx, mode, o, d, tt.hour_label[s], np.ones(len(rows), dtype=bool))
                back = tt.by_mode(self.ctx, mode, d, o, tt.hour_label[e], np.zeros(len(rows), dtype=bool))
                last = np.maximum(e * float(PERIOD), self.leave[rows] + there + self.day.dwell)
                out[:, j] = (last <= (e + 1) * PERIOD - 1) & (last + back + self.day.dwell <= self.by[rows])
        return out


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

    def choose_in_time(self, choices, logsums, utils, purposes, alternatives, nests_of, choose_again) -> int:
        """Trip mode choice's ``choices`` (positions in ``alternatives``) and ``logsums`` with the trips that
        were offered a mode too slow for their room choosing again without those (``only_fitting``), in place,
        in the order of each person's day. ``utils``: every trip's; ``choose_again(purpose, trips, utils)``:
        their ``Choice``, with the random numbers of their first. Returns the number of trips."""
        names = np.asarray(alternatives, dtype=object)
        trip_minutes = np.zeros(len(choices))
        narrowed = 0
        for trips, room in self.in_day_order(np.ones(len(choices), dtype=bool), trip_minutes):
            for purpose in pd.unique(purposes[trips]):
                same = purposes[trips] == purpose
                rows = trips[same]
                offered, fewer = only_fitting(utils[rows], self.fits(rows, room[same], alternatives), alternatives,
                                              nests_of(purpose))
                if fewer.any():
                    choice = choose_again(purpose, rows[fewer], offered[fewer])
                    choices[rows[fewer]], logsums[rows[fewer]] = choice.positions, choice.logsums
                    narrowed += int(fewer.sum())
            trip_minutes[trips] = self.minutes_by(names[choices[trips]], trips)
        return narrowed


def only_fitting(utils, fits, alternatives, nests) -> tuple[np.ndarray, np.ndarray]:
    """FEASIBLE_ONLY on a mode choice: the utilities with the modes that don't fit (``fits`` False) taken away
    (-999, as 1.x's specs make a mode unavailable), for the rows where a usable mode is left; the other rows
    keep 1.x's options. Returns the utilities and the rows narrowed."""
    product = {node.name: node.product for node in walk_nests(nests) if node.is_leaf}
    usable = utils > UTIL_MIN * np.array([product[a] for a in alternatives])  # (a nest divides them by its product)
    narrowed = ~fits.all(axis=1) & (usable & fits).any(axis=1) & ~np.isnan(utils).any(axis=1)
    return np.where(narrowed[:, None] & ~fits, -999.0, utils), narrowed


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
        n = len(rows)
        z = len(zone) // n
        orig, zone, leg_dest = (a.reshape(n, z) for a in (orig, zone, leg_dest))
        need = np.zeros((n, z))
        # the trips that share a mode, a time period and a direction together, all their zones at once
        code, modes = pd.factorize(np.asarray(self.mode[rows], dtype=object), use_na_sentinel=False)
        for j, label, out in sorted(set(zip(code, self.label[rows], self.outbound[rows]))):
            k = np.flatnonzero((code == j) & (self.label[rows] == label) & (self.outbound[rows] == out))
            for a, b in [(orig, zone)] + ([(zone, leg_dest)] if out else []):  # inbound: the way there only
                a, b = a[k].ravel(), b[k].ravel()
                need[k] += self.day.travel.by_mode(self.ctx, modes[j], a, b, np.full(len(a), label),
                                                   np.full(len(a), out)).reshape(len(k), z) + self.day.dwell
        ok = need <= room[:, None]
        none = ~(ok & (utils.reshape(n, z) > -500)).any(axis=1)  # nothing fits that 1.x would sample
        ok[none] = True
        self.day.note(self.ctx.step, trip_samples=n, zones=n * z, zones_offered=int(ok.sum()),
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


def fallback_cars(auto_ownership: pd.Series, tour_modes: pd.Series,
                  settings: Vehicles) -> tuple[pd.DataFrame, pd.Series]:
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
    car_modes = {*settings.MODES_NEEDING_A_HOUSEHOLD_CAR, *settings.SHARED_RIDE_MODES}
    selected = pd.Series(np.where(tour_modes.astype(object).isin(car_modes), "car", None), index=tour_modes.index,
                         dtype=object)
    return cars, selected


class DropOffs:
    """
    VEHICLES: SCHOOL_DROP_OFFS_BY_CAR. On a drive-to-transit tour that takes a child to or from school, the
    trips with the child aboard are shared rides in the car the tour takes, and the child's own tour is a
    shared ride too (1.x gives it the adult's drive to transit). The setting is the shared-ride tour mode to
    go by, by the people in the car: ``{2: SHARED2FREE, 3: SHARED3FREE}`` (3: three or more).
    """

    def __init__(self, vehicles: Vehicles):
        self.modes = vehicles.SCHOOL_DROP_OFFS_BY_CAR
        self.transit = vehicles.TRIP_MODES_DRIVING_TO_TRANSIT
        self.shared = vehicles.SHARED_RIDE_MODES

    @classmethod
    def of(cls, vehicles: Vehicles | None) -> DropOffs | None:
        return cls(vehicles) if vehicles is not None and vehicles.SCHOOL_DROP_OFFS_BY_CAR else None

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


def passenger_tours(tours: pd.DataFrame, ages: pd.Series, settings: Vehicles, members=None) -> np.ndarray:
    """
    Which shared-ride tours no one on them can drive: everyone travelling is under MINIMUM_DRIVING_AGE, so
    someone else drives them and the household car isn't theirs to keep until they come back (a child's ride to
    school). A mode choice doesn't say who drives a shared ride; age is all that rules a driver out. A joint
    tour has its participants (``members``: tour_id, person_id); any other tour its person. ``tours``: indexed
    by tour ID, with person_id, tour_category and tour_mode; ``ages``: by person ID (an unknown age can drive).
    """
    least = settings.MINIMUM_DRIVING_AGE
    young = ages.reindex(tours.person_id.to_numpy()).to_numpy(dtype=np.float64) < least
    joint = tours.tour_category.astype(str).eq("joint").to_numpy()
    if joint.any() and members is not None:
        can = ~(ages.reindex(members.person_id.to_numpy()).to_numpy(dtype=np.float64) < least)
        with_driver = pd.Index(members.tour_id.to_numpy()[can])
        known = tours.index.isin(members.tour_id.to_numpy())
        young = np.where(joint & known, ~tours.index.isin(with_driver), young)
    return young & tours.tour_mode.astype(object).isin(settings.SHARED_RIDE_MODES).to_numpy()


def shared_car_pairs(ctx, day: DayState, tours: pd.DataFrame) -> set | None:
    """SHARED_CAR_DETOUR_MINUTES: the pairs of a household's shared-ride tours leaving in the same period (their
    IDs, both ways round) that one car can take: going by way of one's destination makes the drive to the
    other's at most that much longer. None without the setting: any two can."""
    most = day.vehicles.SHARED_CAR_DETOUR_MINUTES
    if most is None:
        return None
    shared = tours.tour_mode.astype(object).isin(day.vehicles.SHARED_RIDE_MODES).to_numpy()
    t = tours[shared & (tours.tour_category.astype(str) != "atwork").to_numpy() & tours.start.notna().to_numpy()]
    t = pd.DataFrame({"hh": t.household_id.to_numpy(), "start": t.start.to_numpy().astype(int), "id": t.index.to_numpy(),
                      "mode": t.tour_mode.astype(object).to_numpy(), "home": t.origin.to_numpy(),
                      "to": t.destination.to_numpy()})
    p = t.merge(t, on=["hh", "start"], suffixes=("", "_2"))
    p = p[p.id != p.id_2]
    if not len(p):
        return set()
    label = day.travel.hour_label[p.start.to_numpy()]

    def drive(a, b):
        return day.travel.minutes(ctx, p["mode"].to_numpy(), ctx.skim_positions(a.to_numpy().astype(np.int64)),
                                  ctx.skim_positions(b.to_numpy().astype(np.int64)), label, np.ones(len(p), dtype=bool))

    by_way = (drive(p.home, p.to) + drive(p.to, p.to_2) - drive(p.home, p.to_2) <= most) | (p.to == p.to_2).to_numpy()
    one_way = set(zip(p.id[by_way], p.id_2[by_way]))
    return one_way | {(b, a) for a, b in one_way}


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
    non_hh = v.NON_HOUSEHOLD_VEHICLE
    if v.USE_VEHICLE_MODELS:  # the region's vehicle models: its cars, and 1.x's (or the tracking's) car per tour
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
    minutes = tour_times(ctx, day, tours, members) if v.TIMES == "minutes" else None
    laid = track_vehicles(tours, vehicles, shared_ride_modes=v.SHARED_RIDE_MODES, non_household=non_hh,
                          carpool_together=v.SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR,
                          escorted=escorted, minutes=minutes, passengers=riders,
                          pairs=shared_car_pairs(ctx, day, tours))
    short = laid.vehicle_tracking.to_numpy() == NO_CAR
    counts["households_short_of_cars"] = int(tours.household_id[short].nunique())
    if trips is not None and "trip_mode" in trips:
        from .components.household_vehicle_trips import follow_cars, tour_sequences

        t = tours.copy()
        if "vehicle_id" not in t:  # before tracking: the tours 1.x's allocation gives a household car
            t["vehicle_id"] = np.where(uses, 0, -1)
        need = ["tour_id", "trip_num", "outbound", "origin", "destination", "trip_mode"]
        seq = tour_sequences(trips[need], t)
        followed, home = follow_cars(seq, lambda ids, **_: [None] * len(ids),
                                     drive_modes=v.TRIP_MODES_DRIVING_THE_CAR, shared_modes=v.SHARED_RIDE_MODES,
                                     transit_drive_modes=v.TRIP_MODES_DRIVING_TO_TRANSIT, all_modes=[])
        st = followed.status.astype(str)
        counts["trips_driving_a_car_that_is_elsewhere"] = int((st == "other_car").sum())
        counts["cars_left_away_from_home"] = int((~home).sum())
    return counts


# --------------------------------------------------------------------------- checks

CHECKS = ["tours_overlapping", "subtours_outside_work_tour", "trips_outside_tour", "trips_out_of_order",
          "trips_late"]


def write_checks(day_checks: list[dict], folder: Path) -> None:
    """``day_checks.csv``: each check's count after each step."""
    pd.DataFrame(day_checks).to_csv(folder / "day_checks.csv", index=False)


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
    if day.vehicles is not None and "tour_mode" in tours and ("vehicles" in store or "households" in store):  # the cars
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
