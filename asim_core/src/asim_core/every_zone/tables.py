"""Hands Forms (split.py) to the compiled loops (kernel.py), working zone tables out as travellers need them."""

import logging
import os
import sys
import time

import numpy as np

from . import split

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
PAIR_ROOM = 2**26  # room (numbers) for the rows of single travellers: as many travellers at a time as fit in it


class Kernel:
    """`matrix(name, period)`: a skim. Zone tables are worked out row by row, only for zones travellers are at, and kept
    until they take up `gigabytes`."""

    def __init__(self, matrix, n_zones, threads=1, gigabytes=4):
        self.matrix, self.n, self.threads = matrix, n_zones, threads
        self.arena = np.empty(int(gigabytes * 2**30 / 4), np.float32)  # only the part written to takes up memory
        self.used, self.most, self.tables = 0, 0, {}
        self.seconds = {"tables": 0.0, "pairs": 0.0, "kernel": 0.0}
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
        t0 = time.perf_counter()
        pairs = any(
            split.recipe_row(recipe) == split.PAIR for forms, _ in groups for f in forms for _, recipe in f.slots
        )
        size = len(self.arena) - (min(PAIR_ROOM, len(self.arena) // 4) if pairs else 0)
        for keep in (True, False):
            if not keep:
                self.used, self.tables = 0, {}
            missing = {}  # recipe -> which rows
            for forms, rows in groups:
                for values, recipe in (slot for f in forms for slot in f.slots):
                    if split.recipe_row(recipe) == split.PAIR or not values.any():
                        continue
                    key, row = (period, split.recipe_key(recipe)), split.recipe_row(recipe)
                    at = self.tables.setdefault(key, np.full(self.n, NOT_YET))
                    wanted = missing.setdefault(key, (recipe, np.zeros(self.n if row else 1, dtype=bool)))[1]
                    wanted[rows[row][values != 0] if row else 0] = True
                    wanted &= at[: len(wanted)] == NOT_YET
            need = sum(int(wanted.sum()) for _, wanted in missing.values()) * self.n
            if self.used + need <= size:
                break
        else:
            raise MemoryError("the zone tables of one time period don't fit in the room set aside")
        for recipes in self._together(missing):
            rows = np.flatnonzero(np.any([wanted for _, _, wanted in recipes], axis=0))
            for lo in range(0, len(rows), BLOCK):
                block = rows[lo : lo + BLOCK]
                env = split.Env(self.matrix, period, block, self.n)  # the tables of a block share the skims they read
                for key, recipe, wanted in recipes:
                    mine = wanted[block]
                    zones = block[mine]
                    if not len(zones):
                        continue
                    values, left = split.cook(recipe, env)
                    size = len(zones) * self.n
                    self.arena[self.used : self.used + size].reshape(len(zones), self.n)[...] = values[mine]
                    at = np.where(left[mine], (self.used + np.arange(len(zones)) * self.n).astype(np.uint64), NOTHING)
                    self.tables[key][zones if len(wanted) > 1 else slice(None)] = at
                    self.used += size
        self.most = max(self.most, self.used)
        self.seconds["tables"] += time.perf_counter() - t0

    @staticmethod
    def _together(missing):
        """The recipes in groups that need much the same rows: the ones most travellers need, and the rare ones."""
        most, groups = {}, {}
        for recipe, wanted in missing.values():
            row = split.recipe_row(recipe)
            most[row] = max(most.get(row, 0), int(wanted.sum()))
        for key, (recipe, wanted) in missing.items():
            row = split.recipe_row(recipe)
            common = wanted.sum() * 3 >= most[row]
            groups.setdefault((row, "common" if common else wanted.tobytes()), []).append((key, recipe, wanted))
        return groups.values()

    def choose(self, period, nests, legs, base, minutes, rows, weight, room, rand, least_logsum):
        """`legs`: per leg, the modes' Forms in the nests' order; `rows`: {'o': positions, 'p': ...}. The travellers all
        have the same period, and `prepare` has seen them. Returns each one's zone position (-1: none possible) and
        logsum."""
        t1 = time.perf_counter()
        forms = [f for leg in legs for f in leg] + [base, minutes]
        names, n = list(rows), len(rand)
        start, row, x, place, pairs = [0], [], [], [], {}
        for f in forms:
            for values, recipe in f.slots:
                if values.any():
                    needs = split.recipe_row(recipe)
                    if needs == split.PAIR:
                        pairs[len(place)] = recipe
                    place.append(None if needs == split.PAIR else self.tables[period, split.recipe_key(recipe)])
                    row.append(len(names) if needs == split.PAIR else names.index(needs) if needs else 0)
                    x.append(values)
            start.append(len(x))

        def table(columns, kind):
            return np.ascontiguousarray(np.column_stack(columns) if columns else np.zeros((n, 0)), dtype=kind)

        # everyone at once, or as many as there is room for a row of their own (PAIR tables)
        at_once = (
            max(min((len(self.arena) - self.used) // (self.n * len(pairs)), PAIR_ROOM // self.n, n), 1)
            if pairs
            else max(n, 1)
        )
        where = np.full((len(place), max(self.n, at_once) if pairs else self.n), NOTHING, np.uint64)
        for s, at in enumerate(place):
            if at is not None:
                where[s, : self.n] = at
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
            np.ascontiguousarray(rand, np.float64),
            choice,
            logsum,
        )
        if np.isnan(mine[0]).any() or np.isnan(mine[1]).any():
            raise split.CantSplit("a utility formula gives no number (NaN) for some travellers")
        sizes = (self.n, len(legs), len(nests.modes), np.ascontiguousarray(least_logsum, np.float64))
        for lo in range(0, n, at_once):
            some = slice(lo, min(lo + at_once, n))
            if pairs:
                t2 = time.perf_counter()
                self._pair_rows(period, pairs, {k: rows[k][some] for k in names}, mine[0][some], where)
                self.seconds["pairs"] += time.perf_counter() - t2
            args = (self.arena, *shape, *(a[some] for a in mine), *sizes)
            if self.threads > 1:
                self.compiled.choose_threaded(*args)
            else:
                self.compiled.choose_some(*args, 0, some.stop - lo)
        self.seconds["kernel"] += time.perf_counter() - t1
        return choice, logsum

    def _pair_rows(self, period, pairs, rows, x, where):
        """Works out the tables that depend on both of a traveller's zones, a row for each traveller, in the free part
        of the arena. The next travellers' rows take their place."""
        n, used = len(x), self.used
        start = {s: used + j * n * self.n for j, s in enumerate(pairs)}
        for lo in range(0, n, BLOCK):
            block = np.arange(lo, min(lo + BLOCK, n))
            env = split.Env(self.matrix, period, {k: v[block] for k, v in rows.items()}, self.n)
            for s, recipe in pairs.items():
                if x[block, s].any():
                    values, left = split.cook(recipe, env)
                    at = start[s] + block * self.n
                    self.arena[at[0] : at[-1] + self.n].reshape(len(block), self.n)[...] = values
                    where[s, block] = np.where(left, at.astype(np.uint64), NOTHING)
