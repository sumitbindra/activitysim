"""
A tour's trip modes chosen together (day_state.yaml, VEHICLES: TRIP_MODES_TOGETHER).

1.x's trip mode choice chooses each trip on its own, so a drive-alone tour can
walk to its first stop and drive away from it, leave the car at a stop, or never
use it. Here the modes of a tour with a car are chosen as one set: 1.x's own
odds for every trip, given that the set works for the car. Each trip still gets
its own mode.

A set works if, taking the tour's trips in order (its at-work subtours' where
they fall, ``household_vehicle_trips.tour_sequences``), the car starting at home:

- a trip that drives alone starts where the car is, and takes it along; a
  shared ride takes it if it is there, and otherwise rides in another car;
- an outbound drive-to-transit trip starts where the car is and leaves it at the
  lot; an inbound one brings it back from there;
- the car is home at the end, and some trip has used it. So the tour leaves home
  and comes back with the car; a stop elsewhere in the home zone isn't home.

With each trip's odds ``p(mode)`` from trip mode choice, the odds of a set are
their product, and of the sets that work each is chosen in proportion to its
odds. No set is listed: going back from the tour's last trip,
``odds_ahead`` finds, for each place the car can be, the odds that the trips
still to come work out from there; going forward, each trip's modes are then
weighted by ``p(mode)`` times the odds ahead of where that mode leaves the car.

A tour whose trips work as 1.x first chose them keeps those choices, and only
the others choose again. The result has the same odds as choosing every tour
again: a first choice that works is itself a draw from the sets that work.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ALONE, SHARED, TRANSIT, OTHER = range(4)  # what a mode does with the car
HOME, LOT = 0, 1  # places: home, the park-and-ride lot, then the tour's other zones


def mode_classes(alternatives, drive_modes, shared_modes, transit_drive_modes) -> np.ndarray:
    """What each mode does with the car."""
    names = np.asarray(alternatives, dtype=object)
    out = np.full(len(names), OTHER)
    out[np.isin(names, list(transit_drive_modes))] = TRANSIT
    out[np.isin(names, list(shared_modes))] = SHARED
    out[np.isin(names, list(drive_modes))] = ALONE
    return out


@dataclass
class CarChains:
    """The trips of tours with a car, in the order the car meets them (one row per trip, by chain, then place)."""

    trip: np.ndarray      # the trip's row in the trips table
    chain: np.ndarray     # its tour from home: 0, 1, ...
    pos: np.ndarray       # its place in the chain
    length: np.ndarray    # by chain: its number of trips
    first: np.ndarray     # by chain: its first row here
    origin: np.ndarray    # the place it starts (HOME, LOT, 2...)
    dest: np.ndarray
    outbound: np.ndarray
    places: int

    @classmethod
    def from_sequences(cls, seq: pd.DataFrame, trip_ids) -> CarChains:
        """``seq``: ``tour_sequences``' rows; ``trip_ids``: the trips table's."""
        chain = pd.factorize(seq["chain"].to_numpy())[0]
        pos = seq["pos"].to_numpy()
        length = np.bincount(chain) if len(chain) else np.zeros(0, dtype=np.int64)
        first = np.r_[0, np.cumsum(length)[:-1]] if len(length) else np.zeros(0, dtype=np.int64)
        # each chain's zones numbered from 2. Home is a place of its own, where its first trip starts and its last
        # one ends: a stop elsewhere in the home zone isn't where the car is parked
        n = len(seq)
        at_home = np.r_[pos == 0, seq["last"].to_numpy(dtype=bool)]
        zone = np.r_[seq["origin"].to_numpy(), seq["destination"].to_numpy()].astype(np.int64)
        c2 = np.r_[chain, chain]
        order = np.lexsort((zone, c2))
        order = order[~at_home[order]]
        z, c = zone[order], c2[order]
        new_chain = np.r_[True, c[1:] != c[:-1]] if len(c) else np.zeros(0, dtype=bool)
        new_zone = np.r_[True, (z[1:] != z[:-1]) | new_chain[1:]] if len(c) else new_chain
        count = np.cumsum(new_zone)
        base = np.maximum.accumulate(np.where(new_chain, count - 1, 0)) if len(c) else count
        number = np.zeros(2 * n, dtype=np.int64)
        number[order] = count - base + 1
        return cls(trip=pd.Index(trip_ids).get_indexer(seq["trip_id"].to_numpy()), chain=chain, pos=pos,
                   length=length, first=first, origin=number[:n], dest=number[n:],
                   outbound=seq["outbound"].to_numpy(dtype=bool), places=int(number.max()) + 1 if n else 2)

    def __len__(self):
        return len(self.length)

    def subset(self, chains) -> CarChains:
        """Only these chains (a mask), numbered again."""
        rows = chains[self.chain]
        length = self.length[chains]
        return CarChains(trip=self.trip[rows], chain=(np.cumsum(chains) - 1)[self.chain[rows]], pos=self.pos[rows],
                         length=length, first=np.r_[0, np.cumsum(length)[:-1]] if len(length) else length,
                         origin=self.origin[rows], dest=self.dest[rows], outbound=self.outbound[rows],
                         places=self.places)

    def move(self, rows, car, what):
        """Trips at ``rows``, the car at ``car``, their modes' classes ``what``: whether the car is where the
        mode needs it, whether the trip takes it, and where it is after."""
        here = car == self.origin[rows]
        out = self.outbound[rows]
        fetch = (what == TRANSIT) & ~out  # drive to transit, going home: from the lot
        needs = (what == ALONE) | (what == TRANSIT)
        there = np.where(fetch, car == LOT, here)
        takes = there & (needs | (what == SHARED))
        after = np.where(takes, np.where((what == TRANSIT) & out, LOT, self.dest[rows]), car)
        return there | ~needs, takes, after

    def works(self, what) -> np.ndarray:
        """By chain: whether its trips' modes (``what``: their classes, by row) work for the car."""
        car = np.zeros(len(self), dtype=np.int64)
        used, ok = np.zeros(len(self), dtype=bool), np.ones(len(self), dtype=bool)
        for k in range(int(self.length.max()) if len(self) else 0):
            c = np.flatnonzero(self.length > k)
            r = self.first[c] + k
            there, takes, after = self.move(r, car[c], what[r])
            ok[c] &= there
            car[c] = after
            used[c] |= takes
        return ok & used & (car == HOME)

    def odds_ahead(self, odds, must_use=None) -> tuple[np.ndarray, np.ndarray]:
        """
        ``odds``: (rows, 4), each trip's odds of each class of mode. Returns ``ahead[row, place, used]``, the
        odds that the trips after this one work, with the car at ``place`` after it and used (1) or not (0)
        so far; and each chain's odds of working from its start. ``must_use`` (by chain): False where a tour
        that never uses its car is accepted.
        """
        n = len(self.trip)
        ahead = np.zeros((n, self.places, 2))
        start = np.zeros(len(self))
        now = np.zeros((len(self), self.places, 2))  # the odds from the start of the trip last looked at
        now[:, HOME, 1] = 1.0
        now[:, HOME, 0] = 0.0 if must_use is None else (~np.asarray(must_use, dtype=bool)).astype(np.float64)
        longest = int(self.length.max()) if len(self) else 0
        for k in range(longest - 1, -1, -1):
            c = np.flatnonzero(self.length > k)
            r = self.first[c] + k
            nxt = now[c]
            ahead[r] = nxt
            i = np.arange(len(c))
            p, o, d, out = odds[r], self.origin[r], self.dest[r], self.outbound[r]
            taken = nxt[i, d, 1]
            before = nxt * (p[:, OTHER] + p[:, SHARED])[:, None, None]  # the car stays where it is
            before[i, o, :] = (nxt[i, o, :] * p[:, OTHER, None] + ((p[:, ALONE] + p[:, SHARED]) * taken)[:, None]
                               + (out * p[:, TRANSIT] * nxt[:, LOT, 1])[:, None])
            before[:, LOT, :] += (~out * p[:, TRANSIT] * taken)[:, None]
            now[c] = before
        if longest:
            start = now[:, HOME, 0]
        return ahead, start

    def possible(self, probs, what) -> np.ndarray:
        """By chain: whether any set of modes works for its trips, using the car or not. ``probs``: every
        trip's odds of each mode; ``what``: the modes' classes."""
        p = probs[self.trip]
        by_class = np.stack([p[:, what == q].sum(axis=1) for q in range(4)], axis=1)
        return self.odds_ahead(by_class, must_use=np.zeros(len(self), dtype=bool))[1] > 0

    def stuck_with(self, marked, probs, what) -> np.ndarray:
        """The trips (rows of the trips table) of the chains that have a ``marked`` trip (a mask, by trip) and
        that no set of modes works for."""
        these = self.subset(np.bincount(self.chain, marked[self.trip], minlength=len(self)) > 0)
        return these.trip[~these.possible(probs, what)[these.chain]]

    def weights(self, rows, car, used, odds, what, ahead) -> np.ndarray:
        """Each mode's weight for the trips at ``rows``: its odds (``odds``: (rows, modes)) times the odds
        ahead of where it leaves the car. ``what``: the modes' classes."""
        i = np.arange(len(rows))
        a = ahead[rows]
        here, out = car == self.origin[rows], self.outbound[rows]
        stays, taken = a[i, car, used], a[i, self.dest[rows], 1]
        by_class = np.empty((len(rows), 4))
        by_class[:, OTHER] = stays
        by_class[:, ALONE] = np.where(here, taken, 0.0)
        by_class[:, SHARED] = np.where(here, taken, stays)
        by_class[:, TRANSIT] = np.where(out, np.where(here, a[:, LOT, 1], 0.0), np.where(car == LOT, taken, 0.0))
        return odds * by_class[:, what]


def log_odds(odds) -> np.ndarray:
    """Utilities that a choice by these odds (one row per chooser) is the same as."""
    with np.errstate(divide="ignore"):
        return np.log(odds / odds.sum(axis=1, keepdims=True))


def choose_together(chains: CarChains, choices, probs, what, choose, in_order, fits=None) -> dict:
    """
    ``choices`` (positions in the modes, one per trip) with every chain that
    doesn't work for its car chosen again as a set, in place. ``probs``: every
    trip's odds of each mode; ``what``: the modes' classes; ``choose(trips,
    odds)``: a mode for each trip, by odds of any scale, with new random
    numbers. ``in_order(todo)`` yields (trips, room) in an order that keeps
    each chain's; ``fits(trips, room)``, if given, is the modes that reach the
    next trip in time: the others are left out where a mode that works for the
    car remains. A chain with no set that uses its car is chosen without that
    rule; one with none at all keeps its first choices.
    Returns counts for the log, and ``redone``, the trips chosen again.
    """
    ok = chains.works(what[choices[chains.trip]])
    left = chains.subset(~ok)
    counts = {"tours": len(chains), "worked": int(ok.sum()), "again": 0, "unused": 0, "none": 0, "changed": 0,
              "redone": np.zeros(0, dtype=np.int64)}
    if not len(left):
        return counts
    p = probs[left.trip]
    by_class = np.stack([p[:, what == q].sum(axis=1) for q in range(4)], axis=1)
    _, can = left.odds_ahead(by_class)
    must = can > 0
    ahead, can = left.odds_ahead(by_class, must_use=must)
    if (can <= 0).any():
        counts["none"] = int((can <= 0).sum())
        keep = can > 0
        ahead = ahead[keep[left.chain]]
        left, must = left.subset(keep), must[keep]
        if not len(left):
            return counts
    counts["again"], counts["unused"] = len(left), int((~must).sum())
    row_of = np.full(len(choices), -1, dtype=np.int64)
    row_of[left.trip] = np.arange(len(left.trip))
    todo = row_of >= 0
    before = choices[left.trip].copy()
    car, used = np.zeros(len(left), dtype=np.int64), np.zeros(len(left), dtype=np.int64)
    for trips, room in in_order(todo.copy()):
        rows = row_of[trips]
        c = left.chain[rows]
        w = left.weights(rows, car[c], used[c], probs[trips], what, ahead)
        if fits is not None and room is not None:
            on_time = np.where(fits(trips, room), w, 0.0)
            some = on_time.sum(axis=1) > 0
            w = np.where(some[:, None], on_time, w)
        new = choose(trips, w)
        choices[trips] = new
        _, takes, after = left.move(rows, car[c], what[new])
        car[c] = after
        used[c] |= takes
    counts["changed"] = int((choices[left.trip] != before).sum())
    counts["redone"] = np.sort(left.trip)
    return counts
