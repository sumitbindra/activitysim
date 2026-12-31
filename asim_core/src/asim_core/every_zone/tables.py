"""Hands Forms (split.py) to the compiled loops (kernel.py), working zone tables out as travellers need them."""

import copy
import logging
import os
import sys
import time

import numpy as np

from ..skims import ZonePairs
from . import split
from .lots import Drawn

logger = logging.getLogger(__name__)


class Nests:
    """asim_core's nest tree as the kernel reads it, children first. `scale[m]`: 1 / the product of mode m's nests."""

    def __init__(self, alternatives, tree):
        self.kind, self.level, self.theta, self.modes, self.scale = [], [], [], [], []

        def visit(nest, depth, product):
            product *= nest.coefficient
            for a in nest.alternatives:
                if isinstance(a, str):
                    self._add(0, depth, 1.0)
                    self.modes.append(alternatives.index(a))
                    self.scale.append(1.0 / product)
                else:
                    visit(a, depth + 1, product)
            self._add(1, max(depth - 1, 0), nest.coefficient)

        visit(tree, 0, 1.0)
        if max(self.level) > 6:
            raise split.CantSplit("nests more than seven deep")

    def _add(self, kind, level, theta):
        self.kind.append(kind), self.level.append(level), self.theta.append(theta)


NOTHING, NOT_YET = np.uint64(2**64 - 1), np.uint64(2**64 - 2)  # a row with no zone possible; a row not worked out
BLOCK = 32  # rows worked out at a time, few enough for the processor's cache
DRAWS = 2**21  # random numbers drawn at a time, with explicit error terms
PAIR_ROOM = 2**26  # room (numbers) for the rows of single travellers: as many travellers at a time as fit in it


class Skims:
    """Rows of `matrix(name, period)`, a skim between `n` zones. `packed`: skims that can be read for zone pairs without
    the whole matrix (skim_access.PackedSkims); those it leaves out are read from their matrix."""

    def __init__(self, matrix, n, packed=None):
        self.matrix, self.n, self.packed, self.last = matrix, n, packed, {}

    def rows(self, name, period, rows, to_row):
        """From these zones to every zone, or (`to_row`) the other way round."""
        if self.packed is not None:
            here = np.arange(rows.start, rows.stop) if isinstance(rows, slice) else rows

            def pairs():  # in the order the packed file has them
                if to_row:
                    return np.repeat(np.arange(self.n), len(here)), np.tile(here, self.n)
                return np.repeat(here, self.n), np.tile(np.arange(self.n), len(here))

            values = self._unpacked(name, period, ("rows", to_row), here.tobytes(), pairs)
            if values is not None:
                return values.reshape(self.n, len(here)).T if to_row else values.reshape(len(here), self.n)
        m = self.matrix(name, period)
        return m[: self.n, rows].T if to_row else m[rows, : self.n]

    def pairs(self, name, period, a, b):
        if self.packed is not None:
            values = self._unpacked(name, period, "pairs", (a.tobytes(), b.tobytes()), lambda: (a, b))
            if values is not None:
                return values
        return self.matrix(name, period)[a, b]

    def _unpacked(self, name, period, kind, key, pairs):
        """A packed skim's values for these pairs, or None. The pairs last asked for are kept while the same ones are
        asked for again (`key`): the skims of a zone pair are unpacked together."""
        if kind not in self.last or self.last[kind][0] != key:
            self.last[kind] = key, ZonePairs(*pairs(), self.packed.shape[1])
        return self.packed.values_at(name if period is None else f"{name}__{period}", self.last[kind][1])


class SmallSkims:
    """The same between small zones (two_zone.TwoZoneSkims: those of their big zones, or distances of their own)."""

    def __init__(self, two_zone):
        self.two_zone, self.n = two_zone, len(two_zone.zone_ids)

    def rows(self, name, period, rows, to_row):
        rows = np.arange(rows.start, rows.stop) if isinstance(rows, slice) else rows
        here, every = np.repeat(rows, self.n), np.tile(np.arange(self.n), len(rows))
        values = self.pairs(name, period, *((every, here) if to_row else (here, every)))
        return values.reshape(len(rows), self.n)

    def pairs(self, name, period, a, b):
        return self.values(name, period, ZonePairs(a, b, self.n))

    def values(self, name, period, pairs):
        return self.two_zone.values_at(name if period is None else f"{name}__{period}", pairs)


class SkimsAtPicks:
    """The same for some travellers, only at the small zones drawn for them: `at`, a row for each."""

    def __init__(self, skims, at):
        self.skims, self.at, self.found = skims, at, {}

    def rows(self, name, period, rows, to_row):
        key = rows.tobytes(), to_row  # (looking pairs up is quicker when they are the same object)
        if key not in self.found:
            here, there = np.repeat(rows, self.at.shape[1]), self.at.ravel()
            self.found[key] = ZonePairs(*((there, here) if to_row else (here, there)), self.skims.n)
        return self.skims.values(name, period, self.found[key]).reshape(self.at.shape)

    def pairs(self, name, period, a, b):
        return self.skims.pairs(name, period, a, b)


class Picks:
    """Two-zone models: the small zone drawn in each big zone, by size, for every traveller (1.x's choose_MAZ_for_TAZ).
    Big zone d's small ones are `small[start[d] : start[d + 1]]`, `share` their shares of its size by kind of size (a
    traveller's `kind`), and `which(travellers)` the random numbers, a column per big zone."""

    def __init__(self, big_of, n_big, sizes, kind):
        self.small = np.argsort(big_of, kind="stable").astype(np.int64)
        self.start = np.searchsorted(big_of[self.small], np.arange(n_big + 1)).astype(np.int64)
        self.kind, self.which = kind, None
        total = np.add.reduceat(np.vstack([sizes[self.small], np.zeros((1, sizes.shape[1]))]), self.start[:-1])
        total[np.diff(self.start) == 0] = 0
        self.has = total > 0  # (big zone, kind): whether it has any size
        with np.errstate(divide="ignore", invalid="ignore"):
            self.shares = np.where(sizes > 0, sizes / total[big_of], 0.0)  # (small zone, kind)
        self.share = np.ascontiguousarray(self.shares[self.small].T)

    def draw(self, compiled, who):
        """Travellers `who`'s small zones, a column per big zone (-1: none of use to them)."""
        which = np.ascontiguousarray(self.which(who), np.float64)
        picked = np.empty(which.shape, np.int64)
        compiled.pick(self.start, self.small, self.share, self.kind[who].astype(np.int64), which, picked)
        return picked

    def of(self, i):
        """The same for travellers `i`."""
        out = copy.copy(self)
        out.kind, out.which = self.kind[i], lambda who: self.which(i[who])
        return out


class Kernel:
    """Zone tables are worked out row by row, only for zones travellers are at, and kept until they take up `gigabytes`.

    `skims`: a Skims, or in two-zone models {False: big zones', True: small zones'}, with `big_of` each small zone's big
    one. `picking`: the zones on offer are the big ones, with a small zone drawn in each (Picks); otherwise all of the
    (small) zones are."""

    def __init__(self, skims, threads=1, gigabytes=4, big_of=None, picking=False):
        self.skims = skims if isinstance(skims, dict) else {False: skims}
        self.big_of, self.picking, self.threads = big_of, picking, threads
        self.small_first = big_of is not None and not picking  # the zones on offer are small ones
        self.width = {small: s.n for small, s in self.skims.items()}
        self.n = self.width[self.small_first]
        self.arena = np.empty(int(gigabytes * 2**30 / 4), np.float32)  # only the part written to takes up memory
        self.used, self.most, self.tables = 0, 0, {}
        self.seconds = {"tables": 0.0, "pairs": 0.0, "draws": 0.0, "kernel": 0.0}
        t0 = time.perf_counter()
        if threads > 1 and "numba" not in sys.modules:  # the command line sets it to 1
            os.environ["NUMBA_NUM_THREADS"] = str(threads)
        from . import kernel  # compiled here the first time on a machine

        if threads > 1:
            import numba

            numba.set_num_threads(threads)
        self.compiled = kernel
        logger.info("every zone: the compiled loops were ready in %.1f s", time.perf_counter() - t0)

    def prepare(self, period, groups):
        """Works out the rows of zone tables that these travellers need: [(their Forms, their zones by row name)]."""
        groups = [(forms, self._by_size(rows)) for forms, rows in groups]
        t0 = time.perf_counter()
        pairs = any(self._own_row(recipe) for forms, _ in groups for f in forms for _, recipe in f.slots)
        size = len(self.arena) - (min(PAIR_ROOM, len(self.arena) // 4) if pairs else 0)
        for keep in (True, False):
            if not keep:
                self.used, self.tables = 0, {}
            missing = {}  # recipe -> which rows
            for forms, rows in groups:
                for values, recipe in (slot for f in forms for slot in f.slots):
                    if self._own_row(recipe) or not values.any():
                        continue
                    key, row = (period, split.recipe_key(recipe)), split.recipe_row(recipe)
                    small = split.recipe_small(recipe)
                    at = self.tables.setdefault(key, np.full(self.width[small], NOT_YET))
                    wanted = missing.setdefault(key, (recipe, np.zeros(self.width[small] if row else 1, dtype=bool)))[1]
                    wanted[rows[row, small][values != 0] if row else 0] = True
                    wanted &= at[: len(wanted)] == NOT_YET
            need = sum(int(wanted.sum()) * self.width[split.recipe_small(r)] for r, wanted in missing.values())
            if self.used + need <= size:
                break
        else:
            raise MemoryError("the zone tables of one time period don't fit in the room set aside")
        for recipes in self._together(missing):
            rows = np.flatnonzero(np.any([wanted for _, _, wanted in recipes], axis=0))
            small = split.recipe_small(recipes[0][1])
            n = self.width[small]
            for lo in range(0, len(rows), BLOCK):
                block = rows[lo : lo + BLOCK]
                env = split.Env(self.skims[small], period, block, n)  # the tables of a block share the skims they read
                for key, recipe, wanted in recipes:
                    mine = wanted[block]
                    zones = block[mine]
                    if not len(zones):
                        continue
                    values, left = split.cook(recipe, env, mine)
                    size = len(zones) * n
                    self.arena[self.used : self.used + size].reshape(len(zones), n)[...] = values[mine]
                    at = np.where(left[mine], (self.used + np.arange(len(zones)) * n).astype(np.uint64), NOTHING)
                    self.tables[key][zones if len(wanted) > 1 else slice(None)] = at
                    self.used += size
        self.most = max(self.most, self.used)
        self.seconds["tables"] += time.perf_counter() - t0

    def _own_row(self, recipe):
        """Whether each traveller needs a row of their own: for both of their zones, or for the zones or the
        park-and-ride lots drawn for them."""
        row = split.recipe_row(recipe)
        if row == split.PAIR or split.recipe_lot(recipe):
            return True
        return self.picking and row is not None and split.recipe_small(recipe)

    def _by_size(self, rows):
        """The travellers' zones by row name and whether they are small ones: `rows` has their positions."""
        if self.big_of is None:
            return {(k, False): v for k, v in rows.items()}
        return {(k, small): v if small else self.big_of[v] for k, v in rows.items() for small in (False, True)}

    @staticmethod
    def _together(missing):
        """The recipes in groups that need much the same rows: the ones most travellers need, and the rare ones."""
        most, groups = {}, {}
        for recipe, wanted in missing.values():
            row = split.recipe_row(recipe), split.recipe_small(recipe)
            most[row] = max(most.get(row, 0), int(wanted.sum()))
        for key, (recipe, wanted) in missing.items():
            row = split.recipe_row(recipe), split.recipe_small(recipe)
            common = wanted.sum() * 3 >= most[row]
            groups.setdefault((row, "common" if common else wanted.tobytes()), []).append((key, recipe, wanted))
        return groups.values()

    def choose(self, period, nests, legs, base, minutes, rows, weight, room, rand, least_logsum, picks=None, lots=None):
        """`legs`: per leg, the modes' Forms in the nests' order; `rows`: {'o': positions, 'p': ...}. The travellers all
        have the same period, and `prepare` has seen them. `rand`: a random number each, or with explicit error terms a
        function from travellers (their places) to a number for every (small) zone. `lots`: the same to their
        park-and-ride lots (Lots.draw). Returns each one's (small) zone's position (-1: none possible) and logsum."""
        t1 = time.perf_counter()
        forms = [f for leg in legs for f in leg] + [base, minutes]
        rows = self._by_size(rows)
        names, n = list(rows), len(room)
        start, row, x, place, via, pairs = [0], [], [], [], [], {}
        for f in forms:
            for values, recipe in f.slots:
                if values.any():
                    needs, small, own = split.recipe_row(recipe), split.recipe_small(recipe), self._own_row(recipe)
                    if own:
                        pairs[len(place)] = recipe
                    place.append(None if own else self.tables[period, split.recipe_key(recipe)])
                    row.append(len(names) if own else names.index((needs, small)) if needs else 0)
                    via.append(small != self.small_first and not (own and self.picking))
                    x.append(values)
            start.append(len(x))

        def table(columns, kind):
            return np.ascontiguousarray(np.column_stack(columns) if columns else np.zeros((n, 0)), dtype=kind)

        widest = max(self.width.values())
        across = self.n if self.picking else widest
        # everyone at once, or as many as there is room for a row of their own
        at_once = (
            max(min((len(self.arena) - self.used) // (across * len(pairs)), PAIR_ROOM // across, n), 1)
            if pairs
            else max(n, 1)
        )
        if callable(rand) or picks is not None or lots is not None:
            at_once = min(at_once, max(DRAWS // widest, 1))
        where = np.full((len(place), max(widest, at_once) if pairs else widest), NOTHING, np.uint64)
        for s, at in enumerate(place):
            if at is not None:
                where[s, : len(at)] = at
        zones = (
            np.array(via, np.int64),
            np.empty(0, np.int64) if self.big_of is None else self.big_of.astype(np.int64),
        )
        shape = (
            where,
            np.array(start, np.int64),
            np.array(row, np.int64),
            np.array(nests.kind, np.int64),
            np.array(nests.level, np.int64),
            np.array(nests.theta, np.float64),
        )
        choice, logsum = np.empty(n, np.int64), np.empty(n)
        mine = (
            table(x, np.float64),
            table([f.const for f in forms], np.float64),
            table([rows[k] for k in names] + [np.arange(n) % at_once], np.int64),
            np.ascontiguousarray(weight, np.float64).reshape(n, -1),
            np.ascontiguousarray(room, np.float64),
        )
        if np.isnan(mine[0]).any() or np.isnan(mine[1]).any():
            raise split.CantSplit("a utility formula gives no number (NaN) for some travellers")
        sizes = (self.n, len(legs), len(nests.modes), np.ascontiguousarray(least_logsum, np.float64))
        for lo in range(0, n, at_once):
            some = slice(lo, min(lo + at_once, n))
            t2 = time.perf_counter()
            who = np.arange(lo, some.stop)
            draws = np.ascontiguousarray(rand(who) if callable(rand) else rand[some, None], np.float64)
            picked = np.empty((0, self.n), np.int64) if picks is None else picks.draw(self.compiled, who)
            lot = None if lots is None or not pairs else lots.draw(self.compiled, who, picked)
            t3 = time.perf_counter()
            if pairs:
                there = {k: rows[k][some] for k in names}
                self._own_rows(period, pairs, there, mine[0][some], where, across, picked, lots and lots.table, lot)
            self.seconds["draws"] += t3 - t2
            self.seconds["pairs"] += time.perf_counter() - t3
            args = (self.arena, *shape, *zones, *(a[some] for a in mine), draws, picked, choice[some], logsum[some])
            if self.threads > 1:
                self.compiled.choose_threaded(*args, *sizes)
            else:
                self.compiled.choose_some(*args, *sizes, 0, some.stop - lo)
        self.seconds["kernel"] += time.perf_counter() - t1
        return choice, logsum

    def _own_rows(self, period, recipes, rows, x, where, widest, picked, lot_skims, lot):
        """Works out the tables with a row for each traveller, in the free part of the arena (the next travellers' rows
        take their place): those that depend on both of their zones, or on the small zones or park-and-ride lots drawn
        for them."""
        n, used = len(x), self.used
        start = {s: used + j * n * widest for j, s in enumerate(recipes)}
        for lo in range(0, n, BLOCK):
            block = np.arange(lo, min(lo + BLOCK, n))
            envs, lots = {}, None if lot is None else Drawn(lot_skims, lot[block])
            for small, skims in self.skims.items():
                mine, at, n_zones = {k: v[block] for (k, of), v in rows.items() if of == small}, None, skims.n
                if small and self.picking:
                    at = np.maximum(picked[block], 0)
                    skims, n_zones = SkimsAtPicks(skims, at), self.n
                envs[small] = split.Env(skims, period, mine, n_zones, at, lots)
            for s, recipe in recipes.items():
                needed = x[block, s] != 0
                if needed.any():
                    env = envs[split.recipe_small(recipe)]
                    values, left = split.cook(recipe, env, needed)
                    at = start[s] + block * env.n
                    self.arena[at[0] : at[-1] + env.n].reshape(len(block), env.n)[...] = values
                    where[s, block] = np.where(left, at.astype(np.uint64), NOTHING)
