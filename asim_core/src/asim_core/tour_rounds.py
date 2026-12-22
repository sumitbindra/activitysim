"""
Each person's day built tour by tour (day_state.yaml, TOUR_BY_TOUR).

1.x takes every tour through one step before any tour goes on to the next: all the
tours' hours, then all their modes, then all their stops. So the hours of a person's
later tours are fixed before anyone knows how long the earlier ones really take, and
a tour whose stops and travel run over leaves the next one late.

Here the steps up to tour scheduling run as before, so every tour has its planned
hours. The steps after it (tour mode choice to trip mode choice) then run in rounds,
in the order 1.x schedules tours: the mandatory tours, the joint ones, then the
others, a person's tours of each kind one at a time. In each round:

1. **Place.** A tour keeps its planned hours if they still fit between the tours its
   people have already done; if not, it moves to the nearest hours that do.
2. **Work it out.** The region's own steps, with their own settings and random draws,
   run for the round's tours (and their at-work subtours).
3. **Settle.** A trip that can't leave in its hour leaves in the first one it can, and
   the tour ends when it really does: nothing is placed after it yet. If that would
   make its people late for a tour already settled (or keep a car that one needs), its
   trips leave earlier instead, as much as needed; if that isn't enough, the whole tour
   moves to the nearest hours it fits in. Then the tour is settled: later rounds plan
   around the minutes it takes, for its people and for the household car it uses.

A tour that doesn't fit whatever its hours keeps those it had, and is counted.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime

import numpy as np
import pandas as pd

from . import day_state
from .component import SKIMS, Component, StepContext, StepRecord
from .day_state import BIG, FREE_FROM, HOME_BY, IN_ROUND, day_sequence
from .store import Store, Table

logger = logging.getLogger("asim_core.tour_rounds")

CATEGORIES = ("mandatory", "joint", "non_mandatory")  # the order 1.x schedules them in
SCHEDULING = {"mandatory_tour_scheduling", "joint_tour_scheduling", "non_mandatory_tour_scheduling"}
# the steps after tour scheduling that work out a tour
STEPS = {"vehicle_allocation", "tour_mode_choice_simulate", "household_vehicle_tracking", "atwork_subtour_frequency",
         "atwork_subtour_destination", "atwork_subtour_scheduling", "atwork_subtour_mode_choice", "stop_frequency",
         "trip_purpose", "trip_destination", "trip_purpose_and_destination", "trip_scheduling", "trip_mode_choice",
         "household_vehicle_tracking_trips"}
# steps whose formulas count a person's tours: they are given every tour, and choose for the round's (IN_ROUND)
SEE_ALL_TOURS = {"atwork_subtour_frequency", "stop_frequency"}
CARS_IN_USE = "cars_in_use"  # the household cars of the tours settled: vehicle_id, leave, back


def block(plan) -> tuple[int, int] | None:
    """The first and last position in the plan of the steps to run in rounds (None: it has none of them)."""
    at = [i for i, (step, _) in enumerate(plan) if step in STEPS]
    if not at:
        return None
    first, last = at[0], at[-1]
    names = [step for step, _ in plan]
    between = [s for s in names[first:last + 1] if s not in STEPS]
    late = [s for s in names[first:] if s in SCHEDULING]
    lacks = [s for s in ("tour_mode_choice_simulate", "trip_scheduling", "trip_mode_choice") if s not in names]
    if between or late or lacks:
        raise NotImplementedError(
            "TOUR_BY_TOUR: needs the steps from tour mode choice to trip mode choice (and the household vehicle "
            "steps) one after another, after tour scheduling"
            + "".join(f"; {what}: {', '.join(which)}" for what, which in (
                ("it can't run", between), ("after them", late), ("missing", lacks)) if which))
    return first, last


def run(runner, steps, store: Store, computed_cols, warnings, profiler) -> list[StepRecord]:
    """Run ``steps`` for the store's tours in rounds; its tours and trips are then complete. Returns the
    steps' records."""
    return Rounds(runner, steps, store, computed_cols, warnings, profiler).run()


class Rounds:
    def __init__(self, runner, steps, store, computed_cols, warnings, profiler):
        if "escort_bundles" in store or "school_escort_trips" in store:
            raise NotImplementedError("TOUR_BY_TOUR: school escorting isn't supported yet")
        self.runner, self.steps, self.store = runner, steps, store
        self.computed_cols, self.warnings, self.profiler = computed_cols, warnings, profiler
        self.day = runner.day
        self.period, self.dwell = float(day_state.PERIOD), self.day.dwell
        self.base = store["tours"].to_pandas()
        self.members = (store["joint_tour_participants"].to_pandas(["tour_id", "person_id"])
                        if "joint_tour_participants" in store else None)
        travel = Component("tour_rounds", lambda c: None)
        names = self.day.travel.skim_names()
        self.ctx = StepContext(travel, store, {SKIMS: names}, runner.engine, runner.tracer, runner.base_seed,
                               skims=runner.engine.skim_access(runner.skims, names), processes=runner.processes)
        self.options = pd.Series(dtype=np.int64)  # (start, end) -> tdd, from the tours' own
        self.done_tours: list[pd.DataFrame] = []
        self.done_trips: list[pd.DataFrame] = []
        self.made: dict[str, dict] = {}  # a subtour step's columns, for the rounds without work tours
        self.records: dict[str, StepRecord] = {}
        self.report: list[dict] = []
        self.near = self.cars = None  # what is settled around the round's tours: their people's tours, their cars'

    # --- the rounds --------------------------------------------------------------------

    def rounds(self):
        """(name, tour IDs) of each round: a person's (for joint tours, a household's) tours of a kind, one at a
        time in the order 1.x numbers them."""
        kind = self.base.tour_category.astype(str)
        for category in CATEGORIES:
            of_kind = self.base[(kind == category).to_numpy()]
            for n in sorted(of_kind.tour_num.unique()):
                yield f"{category} {int(n)}", of_kind.index[(of_kind.tour_num == n).to_numpy()]

    def run(self) -> list[StepRecord]:
        for name, ids in self.rounds():
            t0 = time.perf_counter()
            self.cars = None
            tours, count = self.place(self.base.loc[ids])
            tours, trips = self.work_out(tours)
            tours, trips, more = self.settle(tours, trips)
            self.done_tours.append(tours)
            self.done_trips.append(trips)
            count = {"round": name, "tours": len(ids), **count, **more}
            self.report.append(count)
            logger.info("tour by tour: %s (%.1f s)", ", ".join(f"{k} {v:,}" if k != "round" else v
                                                               for k, v in count.items()), time.perf_counter() - t0)
        self.finish()
        return [self.records[s] for s in self.steps]

    def finish(self):
        """The complete tours and trips, in 1.x's order, into the store."""
        helpers = [FREE_FROM, HOME_BY, IN_ROUND]
        tours = stack(self.done_tours).drop(columns=helpers, errors="ignore")
        subtours = tours.index.difference(self.base.index, sort=False)
        tours = tours.loc[[*self.base.index, *subtours]]
        tours.index.name = self.base.index.name
        for c in self.base.columns:  # whole numbers again, where a step's missing values made them decimals
            if c in tours and tours[c].dtype != self.base[c].dtype and not tours[c].isna().any() \
                    and self.base[c].dtype.kind in "iub":
                tours[c] = tours[c].astype(self.base[c].dtype)
        trips = stack(self.done_trips).drop(columns="minutes").sort_index()
        self.store.add(Table.from_pandas("tours", tours))
        self.store.add(Table.from_pandas("trips", trips))
        pd.DataFrame(self.report).to_csv(self.runner.out_dir / "tour_rounds.csv", index=False)

    # --- the region's steps, for a round's tours ----------------------------------------------

    def work_out(self, tours: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        runner = self.runner
        sub = Store([t for name, t in self.store.tables.items() if name not in ("tours", "trips")])
        if len(self.done_tours):
            sub.add(Table.from_pandas(CARS_IN_USE, self.cars_in_use()))
        work = tours.tour_category.astype(str).eq("mandatory").any()
        for step in self.steps:
            if step.startswith("atwork_subtour") and not work:  # no work tours: the columns, missing
                for c, like in self.made.get(step, {}).items():
                    if c not in tours:
                        tours[c] = missing(like, len(tours))
                continue
            before = set(tours.columns)
            shown = self.with_the_others(tours) if step in SEE_ALL_TOURS else tours
            sub.add(Table.from_pandas("tours", shown))
            available = {**{t: set(c) for t, c in sub.columns().items()}, SKIMS: set(runner.skims.names)}
            comp = runner.components[step]
            needs = comp.needs_given(available)
            comp.provides = comp.provides_given(available)
            other = sorted(set(comp.provides) - {"tours", "trips"})
            if other:
                raise NotImplementedError(f"TOUR_BY_TOUR: {step} also writes {', '.join(other)}")
            with self.profiler.step(step, "computed"):
                written = runner._run_component(step, sub, needs, self.computed_cols, self.warnings, save=False)
            self.drop_skipped(sub)
            tours = sub["tours"].to_pandas()
            if step in SEE_ALL_TOURS:
                mine = tours[IN_ROUND].fillna(False).astype(bool).to_numpy()
                if "parent_tour_id" in tours:
                    mine |= tours.parent_tour_id.isin(tours.index[mine]).to_numpy()
                tours = tours[mine].drop(columns=IN_ROUND)
            if step.startswith("atwork_subtour"):
                self.made.setdefault(step, {c: tours[c].iloc[:0] for c in tours if c not in before})
            if step == "household_vehicle_tracking":
                tours = self.around_the_car(tours)
            self.record(step, written, sub)
        return tours, sub["trips"].to_pandas()

    def with_the_others(self, tours: pd.DataFrame) -> pd.DataFrame:
        """The round's tours among every tour (``IN_ROUND``): the settled ones, and the later ones as planned."""
        done = [t[t.columns.intersection(tours.columns)] for t in self.done_tours]
        seen = np.concatenate([tours.index, *(t.index for t in done)])
        later = self.base[~self.base.index.isin(seen)]
        every = stack([tours, *done, later], keep_types=True)
        every[IN_ROUND] = np.arange(len(every)) < len(tours)
        order = self.base.index.append(every.index.difference(self.base.index, sort=False))
        every = every.loc[order[order.isin(every.index)]]
        every.index.name = self.base.index.name
        return every

    def drop_skipped(self, sub: Store):
        """1.x's skip_failed_choices: a household whose choice failed goes, here and from the whole tables."""
        skipped = self.runner.skipped
        if not skipped.pending:
            return
        from .skipped import drop_skipped

        gone = np.array(list(skipped.ids))
        drop_skipped(sub, skipped)
        for name, table in sub.tables.items():
            if name not in ("tours", "trips", CARS_IN_USE):
                self.store.add(table)
        self.base = self.base[~self.base.household_id.isin(gone)]
        self.done_tours = [t[~t.household_id.isin(gone)] for t in self.done_tours]
        self.done_trips = [t[~t.household_id.isin(gone)] for t in self.done_trips]

    def record(self, step, written, sub):
        old = self.records.get(step)
        skims = set(self.runner._skims_read) | set(old.skims if old else ())
        tables = {t: [c for c in sub[t].column_names if c not in (FREE_FROM, HOME_BY, IN_ROUND)] for t in written}
        self.records[step] = StepRecord(step, datetime.now(), old.tables if old else tables, tuple(sorted(skims)))

    # --- the people's days so far ---------------------------------------------------------

    def settled(self) -> pd.DataFrame:
        """Each tour settled, in each of its people's days: its hours, the earliest it can leave home (``leave``)
        and be back (``back``), and the latest it can leave with every trip after it on time (``latest``)."""
        if not self.done_tours:
            return pd.DataFrame(columns=["person_id", "tour_id", "start", "end", "leave", "back", "latest"], dtype=float)
        tours, trips = stack(self.done_tours), stack(self.done_trips)
        trips.index.name = "trip_id"
        seq = day_sequence(trips[["person_id", "tour_id", "outbound", "trip_num", "depart", "minutes"]], tours,
                           self.members)
        person, depart = seq.person_id.to_numpy(), seq.depart.to_numpy(dtype=np.float64)
        leave, latest = both_ways(person, depart, seq.minutes.to_numpy(), self.period, self.dwell)
        tour = tours.reindex(seq.tour_id.to_numpy())
        parent = tour.parent_tour_id.to_numpy(dtype=np.float64) if "parent_tour_id" in tour else np.full(len(seq), np.nan)
        chain = np.where(np.isnan(parent), seq.tour_id.to_numpy(), np.nan_to_num(parent, nan=0)).astype(np.int64)
        new = np.r_[True, (person[1:] != person[:-1]) | (chain[1:] != chain[:-1])]
        first, last = np.flatnonzero(new), np.r_[np.flatnonzero(new)[1:], len(seq)] - 1
        return pd.DataFrame({
            "person_id": person[first], "tour_id": chain[first], "start": depart[first], "end": depart[last],
            "leave": leave[first], "back": leave[last] + seq.minutes.to_numpy()[last], "latest": latest[first]})

    def cars_in_use(self) -> pd.DataFrame:
        """The household cars the settled tours have, and when."""
        tours = stack(self.done_tours)
        if "vehicle_id" not in tours:
            return pd.DataFrame({"vehicle_id": np.zeros(0, np.int64), "leave": np.zeros(0), "back": np.zeros(0)})
        s = self.settled().groupby("tour_id").agg(leave=("leave", "max"), back=("back", "max"))
        s["vehicle_id"] = tours.vehicle_id.reindex(s.index).fillna(-1).astype(np.int64)
        return s[s.vehicle_id >= 0][["vehicle_id", "leave", "back"]]

    def around_the_car(self, tours: pd.DataFrame) -> pd.DataFrame:
        """The time the round's tours have (``FREE_FROM``, ``HOME_BY``), narrowed to when their car is there."""
        used = self.cars_in_use() if len(self.done_tours) else pd.DataFrame()
        none = pd.DataFrame(columns=["row", "vehicle_id", "leave", "back"], dtype=float)
        self.cars = pd.DataFrame({"row": np.arange(len(tours)), "vehicle_id": tours.vehicle_id.to_numpy()}).merge(
            used, on="vehicle_id") if len(used) else none
        rows = np.arange(len(tours))
        leave = np.maximum(tours.start.to_numpy(dtype=np.float64) * self.period, tours[FREE_FROM].to_numpy())
        since, until = self.car_there(rows, leave)
        tours[FREE_FROM] = np.maximum(tours[FREE_FROM], since)
        tours[HOME_BY] = np.minimum(tours[HOME_BY], until)
        return tours

    def car_there(self, rows, leave):
        """For the round's tours at ``rows``, leaving at ``leave``: when their car is back from the settled tour
        before, and when it is needed again."""
        since, until = np.full(len(rows), -BIG), np.full(len(rows), BIG)
        where = np.full(int(max(self.cars.row.max() if len(self.cars) else -1, rows.max(initial=-1))) + 1, -1)
        where[rows] = np.arange(len(rows))
        k = self.cars[where[self.cars.row.to_numpy(dtype=np.int64)] >= 0]
        i = where[k.row.to_numpy(dtype=np.int64)]
        out, back = k.leave.to_numpy(dtype=np.float64), k.back.to_numpy(dtype=np.float64)
        before = out <= leave[i]
        np.maximum.at(since, i[before], back[before])
        np.minimum.at(until, i[~before], out[~before])
        return since, until

    # --- 1. place -----------------------------------------------------------------------------

    def place(self, tours: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """The round's tours, moved to the nearest hours that fit where their planned ones don't any more, with
        the time their people have for them (``FREE_FROM``, ``HOME_BY``)."""
        tours, ctx, tt, P = tours.copy(), self.ctx, self.day.travel, self.period
        self._known_options(tours)
        self.near = self._near(tours)
        o = ctx.skim_positions(tours.origin.to_numpy().astype(np.int64))
        d = ctx.skim_positions(tours.destination.to_numpy().astype(np.int64))
        start, end = (tours[c].to_numpy(dtype=np.float64) for c in ("start", "end"))
        n, last_hour = len(tours), len(tt.hour_label) - 1
        free_from, home_by = np.full(n, -BIG), np.full(n, BIG)

        def fits(rows, s, e):
            """Whether the tours at ``rows`` fit in hours ``s`` to ``e``, and the time they'd have there."""
            ok, since, until = self.time_there(rows, s, e)
            leave = np.maximum(s * P, since)
            there = tt.fastest(ctx, o[rows], d[rows], tt.hour_label[s.astype(int)], np.ones(len(rows), dtype=bool))
            home = tt.fastest(ctx, d[rows], o[rows], tt.hour_label[e.astype(int)], np.zeros(len(rows), dtype=bool))
            ok &= leave <= (s + 1) * P - 1
            ok &= np.maximum(e * P, leave + there + self.dwell) + home <= until
            return ok, since, until

        ok, free_from[:], home_by[:] = fits(np.arange(n), start, end)
        todo = np.flatnonzero(~ok)
        moved = np.zeros(n)
        for ds, de in moves(last_hour):
            if not len(todo):
                break
            s, e = start[todo] + ds, end[todo] + de
            can = (s >= 1) & (e <= last_hour) & (e >= s)
            rows, s, e = todo[can], s[can], e[can]
            if not len(rows):
                continue
            good, since, until = fits(rows, s, e)
            rows = rows[good]
            start[rows], end[rows], free_from[rows], home_by[rows] = s[good], e[good], since[good], until[good]
            moved[rows] = max(abs(ds), abs(de))
            todo = np.setdiff1d(todo, rows)
        self._set_hours(tours, start, end)
        tours[FREE_FROM], tours[HOME_BY] = free_from, home_by

        far = moved * P
        return tours, {"moved to fit": int((moved > 0).sum()), "by more than an hour": int((far > 60).sum()),
                       "no room": len(todo)}

    def _near(self, tours) -> pd.DataFrame:
        """The settled tours in the days of the round's tours' people, a row for each pair (``row``: the round's
        tour's place in ``tours``)."""
        people = pd.DataFrame({"tour": tours.index, "person_id": tours.person_id.to_numpy()})
        if self.members is not None:
            joint = tours.tour_category.astype(str).eq("joint").to_numpy()
            m = self.members[self.members.tour_id.isin(tours.index[joint])]
            people = pd.concat([people[~joint], pd.DataFrame({"tour": m.tour_id.to_numpy(),
                                                              "person_id": m.person_id.to_numpy()})])
        near = people.merge(self.settled(), on="person_id")
        near["row"] = tours.index.get_indexer(near.tour)
        return near

    def time_there(self, rows, s, e):
        """For the round's tours at ``rows``, in hours ``s`` to ``e``: whether their people have no settled tour in
        them, when they are free and when they must be home."""
        where = np.full(int(max(self.near.row.max() if len(self.near) else -1, rows.max(initial=-1))) + 1, -1)
        where[rows] = np.arange(len(rows))
        k = self.near[where[self.near.row] >= 0]
        i = where[k.row]
        S, E, back, latest = (k[c].to_numpy(dtype=np.float64) for c in ("start", "end", "back", "latest"))
        earlier = (S < s[i]) | ((S == s[i]) & ((E < e[i]) | ((E == e[i]) & (k.tour_id.to_numpy() < k.tour.to_numpy()))))
        ok = np.ones(len(rows), dtype=bool)
        np.logical_and.at(ok, i, np.where(earlier, E <= s[i], S >= e[i]))
        since, until = np.full(len(rows), -BIG), np.full(len(rows), BIG)
        np.maximum.at(since, i[earlier], back[earlier] + self.dwell)
        np.minimum.at(until, i[~earlier], latest[~earlier] - self.dwell)
        return ok, since, until

    def _known_options(self, tours):
        """1.x's scheduling options by their hours."""
        if not len(self.options):
            from .timetable import read_tdd_alternatives

            alts = read_tdd_alternatives(self.day.tdd_alternatives)
            self.options = pd.Series(np.arange(len(alts["start"])), index=pd.MultiIndex.from_arrays(
                [alts["start"].astype(np.int64), alts["end"].astype(np.int64)]))

    def _set_hours(self, tours, start, end):
        """Tours' hours, and 1.x's duration and option for them (those with none keep theirs)."""
        for c, v in (("start", start), ("end", end), ("duration", end - start)):
            if c in tours:
                tours[c] = np.asarray(v).astype(tours[c].dtype)
        if "tdd" in tours:
            tdd = self.options.reindex(pd.MultiIndex.from_arrays([start.astype(np.int64), end.astype(np.int64)])).to_numpy()
            tours["tdd"] = np.where(np.isnan(tdd), tours.tdd, tdd).astype(tours.tdd.dtype)

    # --- 3. settle ----------------------------------------------------------------------------

    def settle(self, tours: pd.DataFrame, trips: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """The round's trips at the hours they can really leave in, and their tours' hours with them."""
        P, dwell, tt, ctx = self.period, self.dwell, self.day.travel, self.ctx
        trips = trips.copy()
        trips.index.name = "trip_id"
        seq = day_sequence(trips[["person_id", "tour_id", "outbound", "trip_num", "depart", "origin", "destination",
                                  "trip_mode"]], tours)
        chain = seq.person_id.to_numpy()  # one tour a person in a round (a joint tour's: its own person's)
        first = np.r_[True, chain[1:] != chain[:-1]]
        tour_of = np.cumsum(first) - 1
        head = seq.tour_id.to_numpy()[first]  # each day's tour: its first trip's
        since, until = (tours.loc[head, c].to_numpy(dtype=np.float64).copy() for c in (FREE_FROM, HOME_BY))
        planned = seq.depart.to_numpy(dtype=np.float64)
        modes, out = seq.trip_mode.astype(object).to_numpy(), seq.outbound.to_numpy(dtype=bool)
        o = ctx.skim_positions(seq.origin.to_numpy().astype(np.int64))
        d = ctx.skim_positions(seq.destination.to_numpy().astype(np.int64))
        last_hour = len(tt.hour_label) - 1

        def minutes(rows, depart):
            return tt.minutes(ctx, modes[rows], o[rows], d[rows], tt.hour_label[depart.astype(int)], out[rows])

        every = np.arange(len(seq))
        pos = every - np.maximum.accumulate(np.where(first, every, 0))
        nth = [np.flatnonzero(pos == k) for k in range(int(pos.max()) + 1 if len(pos) else 0)]

        def later(depart, took, since, which):
            """Each trip in the first hour from its own that it can leave in, for the tours in ``which`` (a mask);
            when each tour is home (never, if a trip can't leave before the day ends)."""
            depart, took, ready, home = depart.copy(), took.copy(), since.copy(), np.full(len(head), np.nan)
            for r in nth:
                r = r[which[tour_of[r]]]
                t = tour_of[r]
                leave = np.maximum(depart[r] * P, ready[t])
                hour = np.where(leave > (depart[r] + 1) * P - 1, np.floor(leave / P), depart[r])
                hour = np.minimum(np.where(leave > (hour + 1) * P - 1, hour + 1, hour), last_hour)
                changed = hour != depart[r]
                depart[r] = hour
                if changed.any():
                    took[r[changed]] = minutes(r[changed], hour[changed])
                    leave = np.maximum(hour * P, ready[t])
                home[t] = np.where(leave > (hour + 1) * P - 1, np.inf, leave + took[r])
                ready[t] = home[t] + dwell
            return depart, took, home

        def earlier(depart, took, until, which):
            """Each trip no later than it can leave and have its tour home by ``until``."""
            depart, took, by = depart.copy(), took.copy(), until.copy()
            for r in reversed(nth):
                r = r[which[tour_of[r]]]
                t = tour_of[r]
                for _ in range(2):  # (its minutes depend on its hour)
                    leave = np.minimum((depart[r] + 1) * P - 1, by[t] - took[r])
                    hour = np.maximum(np.minimum(depart[r], np.floor(leave / P)), 1)
                    changed = hour != depart[r]
                    depart[r] = hour
                    if not changed.any():
                        break
                    took[r[changed]] = minutes(r[changed], hour[changed])
                by[t] = np.minimum((depart[r] + 1) * P - 1, by[t] - took[r]) - dwell
            return depart, took

        took = minutes(every, planned)
        depart, took_now, home = later(planned, took, since, np.ones(len(head), dtype=bool))
        misfit, elsewhere = home > until + 1e-6, np.zeros(len(head), dtype=bool)

        def take(which, d_, t_, home_, until_):
            """The tours in ``which`` (a mask) as worked out, where that has them home in time; which those are."""
            good = which & (home_ <= until_ + 1e-6)
            r = good[tour_of]
            depart[r], took_now[r] = d_[r], t_[r]
            misfit[good] = False
            return good

        if misfit.any():  # its trips earlier, as far as needed
            d2, t2 = earlier(planned, took, until, misfit)
            take(misfit, *later(d2, t2, since, misfit), until)
        rows = tours.index.get_indexer(head)
        s0, e0 = planned[first], planned[np.r_[first[1:], True][:len(first)]]
        for by in (b for shift in range(1, last_hour) for b in (shift, -shift)):  # the whole tour, to the nearest hours
            if not misfit.any():
                break
            c = np.flatnonzero(misfit & (s0 + by >= 1) & (e0 + by <= last_hour))
            if not len(c):
                continue
            free, since2, until2 = self.time_there(rows[c], s0[c] + by, e0[c] + by)
            if self.cars is not None:
                a, b = self.car_there(rows[c], np.maximum((s0[c] + by) * P, since2))
                since2, until2 = np.maximum(since2, a), np.minimum(until2, b)
            c, since2, until2 = c[free], since2[free], until2[free]
            which, s2, u2 = np.zeros(len(head), dtype=bool), since.copy(), until.copy()
            which[c], s2[c], u2[c] = True, since2, until2
            r = np.flatnonzero(which[tour_of])
            d2, t2 = planned.copy(), took.copy()
            d2[r] += by
            t2[r] = minutes(r, d2[r])
            elsewhere |= take(which, *later(d2, t2, s2, which), u2)
        keep = misfit[tour_of]  # nowhere to go: as chosen
        depart[keep], took_now[keep] = planned[keep], took[keep]

        at = trips.index.get_indexer(seq.trip_id.to_numpy())
        new = trips.depart.to_numpy(dtype=np.float64).copy()
        new[at] = depart
        trips["depart"] = new.astype(trips.depart.dtype)
        trips["minutes"] = 0.0
        trips.iloc[at, trips.columns.get_loc("minutes")] = took_now
        hours = pd.DataFrame({"tour": seq.tour_id.to_numpy(), "depart": depart}).groupby("tour").depart.agg(["min", "max"])
        hours = hours.reindex(tours.index)
        changed = ((hours["min"] != tours.start) | (hours["max"] != tours.end)).to_numpy() & hours["min"].notna().to_numpy()
        self._set_hours(tours, np.where(changed, hours["min"], tours.start), np.where(changed, hours["max"], tours.end))
        return tours, trips, {"trips": len(seq), "trips leaving at another hour": int((depart != planned).sum()),
                              "tours with new hours": int(changed.sum()), "of them moved whole": int(elsewhere.sum()),
                              "don't fit": int(misfit.sum())}


# --------------------------------------------------------------------------- helpers

def both_ways(person, depart, minutes, period, dwell):
    """For trips in the order of each person's day: the earliest each can leave, and the latest it can with every
    trip after it still in its hour."""
    n = len(person)
    first = np.r_[True, person[1:] != person[:-1]][:n]
    pos = np.arange(n) - np.maximum.accumulate(np.where(first, np.arange(n), 0))
    leave, latest = np.maximum(depart * period, -BIG), (depart + 1) * period - 1
    for k in range(1, int(pos.max()) + 1 if n else 0):
        r = np.flatnonzero(pos == k)
        leave[r] = np.maximum(leave[r], leave[r - 1] + minutes[r - 1] + dwell)
    for k in range(int(pos.max()) if n else 0, 0, -1):
        r = np.flatnonzero(pos == k)
        latest[r - 1] = np.minimum(latest[r - 1], latest[r] - dwell - minutes[r - 1])
    return leave, latest


def moves(most: int):
    """(hours to add to a tour's start, to its end), the nearest first: the whole tour later, then earlier, then
    shorter ones."""
    for c in range(1, most + 1):
        yield c, c
        yield -c, -c
        shorter = [(s, e) for s in range(-c, c + 1) for e in range(-c, c + 1) if max(abs(s), abs(e)) == c and e < s]
        yield from sorted(shorter, key=lambda m: (m[0] - m[1], abs(m[0] + m[1])))


def missing(like: pd.Series, n: int, keep_types: bool = False):
    """``n`` missing values for a column like ``like`` (``keep_types``: 0 or False where its type has none)."""
    if isinstance(like.dtype, pd.CategoricalDtype):
        return pd.Categorical.from_codes(np.full(n, -1), dtype=like.dtype)
    if like.dtype.kind in "iub":
        return np.zeros(n, dtype=like.dtype) if keep_types else np.full(n, np.nan)
    return np.full(n, np.nan if like.dtype.kind == "f" else None, dtype=like.dtype)


def stack(frames: list[pd.DataFrame], keep_types: bool = False) -> pd.DataFrame:
    """The frames' rows in one: a column's categories united, a column a frame lacks missing in its rows."""
    from pandas.api.types import union_categoricals

    likes = {}
    for f in frames:
        for c in f:
            likes.setdefault(c, f[c])
    if keep_types:  # only the first frame's columns, as it has them
        likes = {c: frames[0][c] for c in frames[0]}
    out = {}
    for c, like in likes.items():
        parts = [f[c].array if c in f else missing(like, len(f), keep_types) for f in frames]
        if isinstance(like.dtype, pd.CategoricalDtype):
            parts = [p if isinstance(p, pd.Categorical) else pd.Categorical(p) for p in parts]
            same = all(list(p.categories) == list(parts[0].categories) for p in parts)
            out[c] = (pd.Categorical.from_codes(np.concatenate([p.codes for p in parts]), dtype=like.dtype) if same
                      else union_categoricals([pd.Categorical(p, ordered=False) for p in parts], sort_categories=True))
        else:
            v = np.concatenate([np.asarray(p) for p in parts])
            out[c] = v.astype(like.dtype) if keep_types and v.dtype != like.dtype else v
    return pd.DataFrame(out, index=pd.Index(np.concatenate([f.index for f in frames]), name=frames[0].index.name))
