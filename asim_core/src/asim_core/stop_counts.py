"""
Numbers of stops the tour has time for (day_state.yaml, FEASIBLE_ONLY with MINUTES_PER_STOP).

1.x's stop frequency chooses how many stops a tour makes on its way out and back
before any stop has a place, and hardly looks at the tour's hours: a tour that
leaves and comes home in the same hour gets nearly as many stops as any other.
No later step can take a stop away, so its trips can't keep to their hours.

Here each tour is offered only the numbers of stops its time allows. The time a
number of stops takes is the direct way there and back by the tour's mode, and
``MINUTES_PER_STOP`` for each stop: what a stop typically adds by that mode
(stops spread evenly along the way, so with one stop on the way home, half of
that travel comes before the last trip leaves). It must do no worse than no
stops at all for each of the tour's times:

- its last trip leaves in the tour's end hour;
- its people are home in time for their next tour (which goes there and back
  directly), a joint tour's every participant;
- a work tour reaches work in time for its at-work subtours.

Tours choose in the order of the person's day, so a tour leaves when the tour
before it, with the stops it chose, is back; a work tour's subtours choose after
it, within the time its own stops leave them. No stops is always offered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import day_state
from .day_state import BIG, FREE_FROM, HOME_BY, DayState


def minutes_per_stop(setting, modes, default_mode) -> np.ndarray:
    """``MINUTES_PER_STOP`` for each mode: one number, or by mode (a mode not in it: ``DEFAULT_MODE``'s)."""
    if not isinstance(setting, dict):
        return np.full(len(modes), float(setting))
    minutes = pd.Series(np.asarray(modes, dtype=object)).map(setting)
    return minutes.fillna(setting[default_mode]).to_numpy(dtype=np.float64)


class StopCountFit:
    """
    ``tours``: every tour, indexed by tour ID (person_id, tour_category, origin, destination, start, end,
    and tour_mode, parent_tour_id where there are); ``members``: joint tours' participants; ``outs``,
    ``ins``: each alternative's stops; ``escorted``: by tour, the stops school escorting has already put
    on its way out (``out``) and back (``in``), NaN where the tour's own stops count.
    """

    def __init__(self, ctx, day: DayState, tours: pd.DataFrame, members, outs, ins, escorted=None):
        tt, n = day.travel, len(tours)
        self.period, self.dwell = float(day_state.PERIOD), day.dwell
        self.start, self.end = tours.start.to_numpy(dtype=np.float64), tours.end.to_numpy(dtype=np.float64)
        mode = tours.tour_mode.astype(object).to_numpy() if "tour_mode" in tours else np.full(n, None, dtype=object)
        o = ctx.skim_positions(tours.origin.to_numpy().astype(np.int64))
        d = ctx.skim_positions(tours.destination.to_numpy().astype(np.int64))
        self.there = tt.minutes(ctx, mode, o, d, tt.hour_label[self.start.astype(int)], np.ones(n, dtype=bool))
        self.home = tt.minutes(ctx, mode, d, o, tt.hour_label[self.end.astype(int)], np.zeros(n, dtype=bool))
        self.extra = minutes_per_stop(day.minutes_per_stop, mode, tt.default)
        self.out = np.repeat(np.asarray(outs, dtype=np.float64)[None, :], n, axis=0)  # (tours, alternatives)
        self.inn = np.repeat(np.asarray(ins, dtype=np.float64)[None, :], n, axis=0)
        if escorted is not None:
            for mine, col in ((self.out, "out"), (self.inn, "in")):
                e = escorted[col].reindex(tours.index).to_numpy(dtype=np.float64)
                mine[~np.isnan(e)] = e[~np.isnan(e), None]
        self.fewest = np.argmin(self.out + self.inn, axis=1)

        category = tours.tour_category.astype(str).to_numpy()
        self._subtours(tours, category)
        self._days(tours, category, members)

    def _subtours(self, tours, category):
        """Each work tour's at-work subtours, in order: ``subs[sub_first[t] : sub_first[t] + sub_count[t]]``."""
        n = len(tours)
        self.sub_count, self.sub_first = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
        self.subs = np.flatnonzero(category == "atwork")
        if len(self.subs):
            parent = tours.index.get_indexer(tours.parent_tour_id.to_numpy()[self.subs].astype(np.int64))
            order = np.lexsort((self.subs, self.end[self.subs], self.start[self.subs], parent))
            self.subs, parent = self.subs[order], parent[order]
            self.sub_count = np.bincount(parent, minlength=n)
            self.sub_first = np.r_[0, np.cumsum(self.sub_count)[:-1]]

    def _days(self, tours, category, members):
        """Each person's tours in order: ``turn``, the round each tour chooses in; ``prev`` pairs (tour, the
        person's tour before it); ``gone``, the latest its people can be home for the rest of their day, the
        tours in it without stops."""
        main = np.flatnonzero(category != "atwork")
        who, tour = tours.person_id.to_numpy()[main], main
        if members is not None and (category == "joint").any():  # a joint tour is in every participant's day
            alone = category[main] != "joint"
            row = tours.index.get_indexer(members.tour_id.to_numpy())
            joint = (row >= 0) & (category[row] == "joint")
            who = np.r_[who[alone], members.person_id.to_numpy()[joint]]
            tour = np.r_[tour[alone], row[joint]]
        order = np.lexsort((tour, self.end[tour], self.start[tour], who))
        who, tour = who[order], tour[order]
        same = who[1:] == who[:-1]
        before, after = tour[:-1][same], tour[1:][same]
        self.prev = (after, before)
        self.turn = np.full(len(tours), -1)
        self.turn[main] = 0
        while True:  # a joint tour waits for every participant's tours before it
            turn = self.turn.copy()
            np.maximum.at(turn, after, self.turn[before] + 1)
            if (turn == self.turn).all():
                break
            self.turn = turn
        P, dwell = self.period, self.dwell
        self.gone, latest = np.full(len(tours), BIG), np.full(len(tours), BIG)
        self.free_from = np.full(len(tours), -BIG)
        if FREE_FROM in tours:  # TOUR_BY_TOUR: the tours already settled before and after each
            self.free_from = np.nan_to_num(tours[FREE_FROM].to_numpy(dtype=np.float64), nan=-BIG)
            self.gone = np.nan_to_num(tours[HOME_BY].to_numpy(dtype=np.float64), nan=BIG) + dwell
        for k in range(int(self.turn.max(initial=-1)), -1, -1):  # back from each day's last tour
            rows = np.flatnonzero(self.turn == k)
            homeward = np.minimum((self.end[rows] + 1) * P - 1, self.gone[rows] - dwell - self.home[rows])
            there_by = self._subtours_due(rows, homeward)[1]
            latest[rows] = np.minimum((self.start[rows] + 1) * P - 1, there_by - dwell - self.there[rows])
            here = self.turn[after] == k
            np.minimum.at(self.gone, before[here], latest[after[here]])

    def _subtours_due(self, rows, latest):
        """For work tours that must leave work for home by ``latest``: when each of their subtours must be back
        (tours, subtours) to leave time for the ones after it, and when the tour must be at work."""
        P, most = self.period, int(self.sub_count[rows].max()) if len(rows) else 0
        due, latest = np.empty((len(rows), most)), np.array(latest, copy=True)
        for j in range(most - 1, -1, -1):
            due[:, j] = latest
            c = np.flatnonzero(self.sub_count[rows] > j)
            s = self.subs[self.sub_first[rows[c]] + j]
            go = np.minimum((self.end[s] + 1) * P - 1, latest[c] - self.dwell - self.home[s])
            latest[c] = np.minimum((self.start[s] + 1) * P - 1, go - self.dwell - self.there[s])
        return due, latest

    def _way_home(self, rows, stops):
        """Minutes on the way home before its last trip leaves, and on that trip, with ``stops`` on the way."""
        shape = (slice(None),) + (None,) * (np.ndim(stops) - 1)
        travel = self.home[rows][shape] + self.extra[rows][shape] * stops
        return travel * stops / (stops + 1) + self.dwell * stops, travel / (stops + 1)

    def _reach(self, rows, leave, stops):
        """When tours leaving home at ``leave`` can leave their destination again, with ``stops`` on the way."""
        shape = (slice(None),) + (None,) * (np.ndim(stops) - 1)
        return (leave + self.there[rows] + self.dwell)[shape] + (self.extra[rows][shape] + self.dwell) * stops

    def offered(self, rows, leave, gone, subtours=True) -> np.ndarray:
        """(tours, alternatives): whether the tours at ``rows``, leaving at ``leave``, have time for each
        number of stops, their people due to leave again at ``gone``."""
        P, base = self.period, self.fewest[rows]
        i = np.arange(len(rows))
        ok = np.ones((len(rows), self.out.shape[1]), dtype=bool)

        def by(at, minute, limit):  # no later than ``limit``, or than with the fewest stops
            over = np.maximum(minute - limit[:, None], 0.0)
            ok[at] &= over <= over[np.arange(len(at)), base[at]][:, None] + 1e-9

        free = self._reach(rows, leave, self.out[rows])
        for j in range(int(self.sub_count[rows].max()) if subtours and len(rows) else 0):
            c = np.flatnonzero(self.sub_count[rows] > j)
            s = self.subs[self.sub_first[rows[c]] + j]
            go = np.maximum(self.start[s, None] * P, free[c])
            by(c, go, (self.start[s] + 1) * P - 1)
            go = np.maximum(self.end[s, None] * P, go + (self.there[s] + self.dwell)[:, None])
            by(c, go, (self.end[s] + 1) * P - 1)
            free[c] = go + (self.home[s] + self.dwell)[:, None]
        before, last = self._way_home(rows, self.inn[rows])
        go = np.maximum(self.end[rows, None] * P, free + before)
        by(i, go, (self.end[rows] + 1) * P - 1)
        by(i, go + last + self.dwell, gone)
        return ok

    def choose(self, pick) -> np.ndarray:
        """Each tour's alternative. ``pick(rows, offered)`` chooses for the tours at ``rows``."""
        P = self.period
        chosen = np.full(len(self.start), -1, dtype=np.int64)
        ready = self.free_from.copy()  # when the people of each tour are all back from the tours before
        after, before = self.prev
        for k in range(int(self.turn.max(initial=-1)) + 1):
            rows = np.flatnonzero(self.turn == k)
            leave = np.maximum(self.start[rows] * P, ready[rows])
            chosen[rows] = pick(rows, self.offered(rows, leave, self.gone[rows]))
            free = self._reach(rows, leave, self.out[rows, chosen[rows]])
            way, last = self._way_home(rows, self.inn[rows, chosen[rows]])
            # the latest it can leave its destination for home; its subtours choose within that, in order
            latest = np.minimum((self.end[rows] + 1) * P - 1, self.gone[rows] - self.dwell - last) - way
            self._choose_subtours(rows, free, latest, chosen, pick)
            back = np.maximum(self.end[rows] * P, free + way) + last
            home = np.full(len(self.start), np.nan)
            home[rows] = back
            here = ~np.isnan(home[before])
            np.maximum.at(ready, after[here], home[before[here]] + self.dwell)
        return chosen

    def _choose_subtours(self, rows, free, latest, chosen, pick):
        """The subtours of the work tours at ``rows``, whose people are at work from ``free`` (moved on to when
        they are back from their subtours) and must leave it by ``latest``."""
        P, due = self.period, self._subtours_due(rows, latest)[0]
        for j in range(due.shape[1]):
            c = np.flatnonzero(self.sub_count[rows] > j)
            s = self.subs[self.sub_first[rows[c]] + j]
            leave = np.maximum(self.start[s] * P, free[c])
            chosen[s] = pick(s, self.offered(s, leave, due[c, j], subtours=False))
            way, last = self._way_home(s, self.inn[s, chosen[s]])
            reach = self._reach(s, leave, self.out[s, chosen[s]])
            free[c] = np.maximum(self.end[s] * P, reach + way) + last + self.dwell
