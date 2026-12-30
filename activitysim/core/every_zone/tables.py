# ActivitySim
# See full license in LICENSE.txt.
"""Works out zone tables as choosers need them, and hands them to the compiled loops."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from activitysim.core.every_zone import split
from activitysim.core.every_zone.split import LOT, PICKED, SMALL

logger = logging.getLogger(__name__)

NOTHING = np.uint64(2**64 - 1)  # a row with no zone possible
NOT_YET = np.uint64(2**64 - 2)  # a row that isn't worked out
BLOCK = 32  # rows worked out at a time, few enough for the processor's cache
AT_ONCE = 2**21  # random numbers, or numbers in choosers' own rows, at a time


class SmallZones:
    """
    The small zones (MAZ) of a model with two zone systems.

    `skim_dict` looks skims up by small zone, and `big` has each one's big zone (TAZ).
    `close` has distances between small zones that are close to each other, a column for
    each skim name, by origin * `ceiling` + destination.
    """

    def __init__(self, skim_dict, big: pd.Series, close=None, ceiling=None):
        self.skim_dict, self.big, self.close = skim_dict, big, close
        self.ceiling = ceiling

    def positions(self, zone_ids):
        at = self.big.index.get_indexer(np.asarray(zone_ids))
        if (at < 0).any():
            bad = np.asarray(zone_ids)[at < 0]
            raise split.CantSplit(f"zones that have no big zone: {bad[:5]}")
        return at


class Skims:
    """
    Rows of the skims, to and from the zones on offer.

    With small zones, those are the zones on offer. The skims are by big zone, but for
    distances between small zones that are close to each other.
    """

    def __init__(self, skim_dict, small: SmallZones | None = None):
        self.skim_dict, self.small = skim_dict, small
        self.dataset = getattr(skim_dict, "dataset", None)  # with sharrow
        if self.dataset is None:
            self.size = skim_dict.omx_shape[0]
        else:
            self.size = self.dataset.sizes[skim_dict.odim]
        self.zones, self.found, self.near = None, {}, {}
        self.usage = skim_dict.usage
        if small is not None:
            self.big_of = self.big_positions(small.big)
            self.usage = small.skim_dict.usage

    def offer(self, zones, picking):
        """
        The zones on offer, or if `picking` their big ones.

        Returns the column of each zone in rows of the skims.
        """
        if self.small is None:
            self.zones = _slice(self.positions(zones))
            return np.arange(len(zones))
        self.at = self.small.positions(zones)
        big = self.big_of[self.at]
        if picking:
            big, column = np.unique(big, return_inverse=True)
        else:
            column = np.arange(len(zones))
        self.zones = _slice(big)
        self.column = np.full(len(self.big_of), -1)
        self.column[self.at] = column
        return column

    def positions(self, zone_ids):
        """Where these zones, or the big zones of these small ones, are in the skims."""
        if self.small is None:
            return self.big_positions(zone_ids)
        return self.big_of[self.small.positions(zone_ids)]

    def big_positions(self, zone_ids):
        zone_ids = np.asarray(zone_ids).astype(np.int64)
        if self.dataset is None:
            at = np.asarray(self.skim_dict.offset_mapper.map(zone_ids))
        else:  # (sharrow's skims are read by position: zones are recoded)
            at = zone_ids
        bad = (at < 0) | (at >= self.size)
        if bad.any():
            raise split.CantSplit(
                f"zones that are not in the skims: {zone_ids[bad][:5]}"
            )
        return at.astype(np.int64)

    def by_period(self, name):
        if self.dataset is None:
            return name in self.skim_dict.skim_dim3
        return "time_period" in self.dataset[name].dims

    def matrix(self, name, period):
        if (name, period) not in self.found:
            self.usage.add(name)
            if self.dataset is None:
                key = name if period is None else (name, period)
                block = self.skim_dict.skim_info.block_offsets.get(key)
                if block is None:
                    raise KeyError(f"{key} not in skims")
                found = self.skim_dict.skim_data[block, :, :], None
            else:
                values = self.dataset[name]
                if period is not None:
                    times = self.skim_dict.time_map
                    period = times.get(period, period)
                    values = values.isel(time_period=int(period))
                values = values.transpose(self.skim_dict.odim, self.skim_dict.ddim)
                encoded = "digital_encoding" in values.attrs
                found = values.data, values.attrs if encoded else None
            self.found[name, period] = found
        return self.found[name, period]

    def rows(self, name, period, rows, to_row):
        """The skim from each of these zones to every zone on offer, or back."""
        m, encoding = self.matrix(name, period)
        rows = _slice(rows)
        found = m[self.zones][:, rows].T if to_row else m[rows][:, self.zones]
        return _decode(found, encoding)

    def between(self, name, period, a, b):
        m, encoding = self.matrix(name, period)
        return _decode(m[a, b][:, None], encoding)

    def pairs(self, name, period, a, b, small=False):
        """The skim between zones at these positions (-1: none, which gives no number)."""
        a, b = np.broadcast_arrays(a, b)
        if small:
            found = self.by_small_zone(name, a.ravel(), b.ravel()).reshape(a.shape)
        else:
            m, encoding = self.matrix(name, period)
            found = _decode(m[a, b], encoding)
        nowhere = (a < 0) | (b < 0)
        return np.where(nowhere, np.float32(np.nan), found) if nowhere.any() else found

    def find(self, zone_ids, small=False):
        """The positions of zones, or if `small` of small zones; -1 for none."""
        zone_ids = np.asarray(zone_ids).astype(np.int64)
        ids = zone_ids.ravel()
        if self.small is not None:
            at = self.small.big.index.get_indexer(ids)
            at = at if small else np.where(at < 0, -1, self.big_of[at])
        else:
            at = ids
            if self.dataset is None:
                at = np.asarray(self.skim_dict.offset_mapper.map(ids))
            at = np.where((at < 0) | (at >= self.size), -1, at)
        return at.reshape(zone_ids.shape)

    def offered(self, picked, small=False):
        """The positions of the zones on offer, or of the small ones `picked` from them."""
        if small:
            return self.at[None] if picked is None else self.at[picked]
        return np.arange(self.size)[self.zones][None]

    def is_close(self, name):
        """Whether a skim has distances between small zones."""
        small = self.small
        return small is not None and small.close is not None and name in small.close

    def by_small_zone(self, name, a, b):
        """A skim between pairs of small zones."""
        ids = self.small.big.index
        pairs = pd.DataFrame({"a": ids[a], "b": ids[b]})
        return self.small.skim_dict.wrap("a", "b").set_df(pairs)[name].to_numpy()

    def close_rows(self, name, rows, to_row, picked):
        """As `rows`, from (or to) small zones: near them distances of their own apply."""
        if name not in self.near:
            pairs = self.small.close[name].dropna().index.to_numpy(np.int64)
            pairs = np.divmod(pairs, self.small.ceiling)
            a, b = (self.small.big.index.get_indexer(x) for x in pairs)
            known = (a >= 0) & (b >= 0)
            a, b = a[known], b[known]
            values = self.by_small_zone(name, a, b)
            self.near[name] = [
                _by_first(*x, len(self.big_of)) for x in ((a, b), (b, a))
            ]
            self.near[name] = [
                (start, second, values[order])
                for start, second, order in self.near[name]
            ]
        try:
            out = np.array(self.rows(name, None, self.big_of[rows], to_row))
        except KeyError:  # (0, not available, between zones further apart)
            width = np.arange(self.size)[self.zones]
            out = np.zeros((len(rows), len(width)), np.float32)
        start, other, values = self.near[name][int(to_row)]
        count = start[rows + 1] - start[rows]
        row = np.repeat(np.arange(len(rows)), count)
        at = np.arange(len(row)) + np.repeat(
            start[rows] - count.cumsum() + count, count
        )
        other, values = other[at], values[at]
        column = self.column[other]
        here = column >= 0
        if picked is not None:
            here[here] = self.at[picked[row[here], column[here]]] == other[here]
        out[row[here], column[here]] = values[here]
        return out


def _by_first(first, second, n):
    """Pairs in the order of the first: where each one's start, the second, the order."""
    order = np.argsort(first, kind="stable")
    return np.searchsorted(first[order], np.arange(n + 1)), second[order], order


def _slice(positions):
    """Consecutive positions as a slice, which reads a matrix without copying it."""
    if len(positions) and (np.diff(positions) == 1).all():
        return slice(positions[0], positions[-1] + 1)
    return positions


def _decode(values, attrs):
    """Values that sharrow keeps in a compact form (its digital encoding) as numbers."""
    if attrs is None:
        return values
    import xarray as xr
    from sharrow.digital_encoding import array_decode

    return array_decode(xr.DataArray(values, attrs=attrs)).to_numpy()


class Nests:
    """
    A nest tree as the compiled loops read it, children first.

    `modes` are the alternatives' columns in that order, and `scale` is 1 / the product
    of the coefficients of the nests they are in.
    """

    def __init__(self, alternatives, nest_spec=None):
        self.kind, self.level, self.theta, self.modes, self.scale = [], [], [], [], []
        if nest_spec is None:  # a multinomial logit model
            nest_spec = {"coefficient": 1.0, "alternatives": alternatives}

        def visit(nest, depth, product):
            if not isinstance(nest, dict):
                nest = {k: getattr(nest, k) for k in ("coefficient", "alternatives")}
            theta = float(nest["coefficient"])
            for a in nest["alternatives"]:
                if isinstance(a, str):
                    self._add(0, depth, 1.0)
                    self.modes.append(alternatives.index(a))
                    self.scale.append(1.0 / (product * theta))
                else:
                    visit(a, depth + 1, product * theta)
            self._add(1, max(depth - 1, 0), theta)

        visit(nest_spec, 0, 1.0)
        if max(self.level) > 6:
            raise split.CantSplit("nests more than seven deep")

    def _add(self, kind, level, theta):
        self.kind.append(kind)
        self.level.append(level)
        self.theta.append(theta)


@dataclass
class Choosers:
    """What the compiled loops need to know about some choosers."""

    nests: Nests
    legs: list[list[split.Form]]
    """The modes' utilities for each leg, in the nests' order."""
    base: split.Form
    """The rest of the destination utility."""
    weight: np.ndarray
    """What each leg's logsum counts, a column per leg."""
    least: np.ndarray
    """The logsum below which a leg rules a zone out."""
    rows: dict[str, np.ndarray]
    """Positions of the choosers' own zones, by column name."""
    rand: Callable
    """A function from choosers, and the zones picked for them, to their random numbers."""
    periods: dict[str, np.ndarray] = field(default_factory=dict)
    """The choosers' time periods, by column name."""
    picks: Picks | None = None
    """The small zones to choose among, if not all."""
    lots: Lots | SameLot | None = None
    """The park and ride lots on the way, if the modes' utilities read them."""


@dataclass
class Picks:
    """
    One small zone in each big zone for every chooser, drawn by size.

    `start` and `zones` list the zones on offer by big zone, `share` has their shares of
    its size for each kind of size, and `kind` the choosers' kinds.
    """

    start: np.ndarray
    zones: np.ndarray
    share: np.ndarray
    kind: np.ndarray
    rand: Callable
    """A function from choosers to random numbers, a column per big zone."""

    def draw(self, compiled, who):
        """These choosers' zones, as positions among those on offer."""
        rand = np.ascontiguousarray(self.rand(who), np.float64)
        picked = np.empty(rand.shape, np.int64)
        compiled.pick(self.start, self.zones, self.share, self.kind[who], rand, picked)
        return picked


@dataclass
class Lots:
    """
    Park and ride lots: which one choosers would use on the way to every zone.

    The lots' utilities are forms of tables by lot and zone. Choosers with the same zones
    of their own share these.
    """

    count: int
    utility: split.Form
    part: split.Form
    """More than 0.5 for choosers who may use a lot at all."""
    offered: np.ndarray
    """Whether each zone on offer has a size: random numbers are for these."""
    eligible: np.ndarray
    """Whether there is a lot choice on the way to each zone on offer."""
    seeds: np.ndarray
    """Of the choosers' random numbers for the first zone. Zones have one stream each."""
    error_terms: bool
    shift: bool
    """Utilities are all relative to the largest, so that some lot is always possible."""
    none_is_fine: bool
    failed: list = field(default_factory=list)
    """Choosers without a possible lot for some zone, when they need one."""

    def draw(self, kernel, who, rows, periods, picked):
        """The lots of choosers `who`, a column for each zone (-1: none)."""
        n, forms = len(who), [f.of(who) for f in (self.utility, self.part)]
        out = np.full((n, kernel.width), -1)
        slots = [slot for f in forms for slot in f.slots]
        recipes = [recipe for _, recipe in slots]
        x = np.column_stack([values for values, _ in slots] or [np.zeros((n, 0))])
        const = np.column_stack([f.const for f in forms])
        at, turn = self._turns(kernel, n, picked)
        some = np.arange(n)
        if not forms[1].slots:
            some = np.flatnonzero(const[:, 1] > 0.5)
        if not len(at) or not len(some):
            return out

        # choosers with the same zones of their own go together
        names = {r for recipe in recipes for r in split.recipe_rows(recipe)}
        own = [rows[name] for name in sorted(names - {LOT, PICKED})]
        own = np.column_stack(own or [np.zeros(n, np.int64)])
        in_turn = np.lexsort([*np.column_stack([x, const])[some].T, *own[some].T])
        in_turn = some[in_turn]
        new = np.any(np.diff(own[in_turn], axis=0) != 0, axis=1)
        groups = np.split(in_turn, np.flatnonzero(new) + 1)
        # but one by one if tables depend on the small zones that were drawn for them
        apart = [PICKED in split.recipe_rows(recipe) for recipe in recipes]
        n_rand = self.count if self.error_terms else 1
        at_once = 1 if any(apart) else max(AT_ONCE // (len(at) * n_rand), 1)

        lot_rows = {LOT: np.arange(self.count)[:, None]}
        shared = split.Env(kernel.skims, lot_rows, periods, self.count)
        tables = np.empty((len(slots), self.count, len(at)))
        for group in groups:
            here = {
                name: np.full(self.count, zone[group[0]])
                for name, zone in rows.items()
                if name != PICKED
            }
            for lo in range(0, len(group), at_once):
                g = group[lo : lo + at_once]
                if lo == 0 or any(apart):
                    if picked is not None:
                        here[PICKED] = picked[g[:1]]
                    env = split.Env(
                        kernel.skims,
                        {**here, **lot_rows},
                        periods,
                        self.count,
                        kernel.whole,
                        shared,
                    )
                for s, (weights, _, _) in enumerate(recipes):
                    if lo == 0 or apart[s]:
                        self._add_up(weights, env, at, tables[s])
                seeds = (self.seeds[who[g], None] + turn[g]) % 2**32
                rand = np.empty((len(g), n_rand, len(at)))
                kernel.compiled.first_draws(
                    np.ascontiguousarray(seeds, np.uint32), rand
                )
                lot = np.empty((len(g), len(at)), np.int64)
                kernel.compiled.pick_lots(
                    tables,
                    len(self.utility.slots),
                    np.ascontiguousarray(x[g]),
                    np.ascontiguousarray(const[g]),
                    rand,
                    self.shift,
                    self.none_is_fine,
                    self.error_terms,
                    lot,
                )
                if picked is not None:
                    lot[~(self.offered & self.eligible)[picked[g]]] = -1
                self.failed.extend(who[g[(lot < -1).any(axis=1)]])
                out[g[:, None], at] = np.maximum(lot, -1)
        return out

    def _turns(self, kernel, n, picked):
        """
        The columns of zones that can have a lot, and each chooser's turns for them.

        The regular code has a row for each chooser and zone with a size, and a stream of
        random numbers for each row.
        """
        if picked is None:
            at = np.flatnonzero(self.offered & self.eligible)
            return at, np.broadcast_to((np.cumsum(self.offered) - 1)[at], (n, len(at)))
        ids = np.where(self.offered[picked], kernel.zones[picked], np.inf)
        turn = np.argsort(np.argsort(ids, axis=1), axis=1)
        return np.arange(kernel.width), turn

    @staticmethod
    def _add_up(weights, env, at, out):
        out[:] = 0.0
        for w, table in weights:
            values = np.asarray(table.values(env), np.float64)
            out += w * (values[:, at] if values.shape[1] > 1 else values)


@dataclass
class SameLot:
    """Choosers' park and ride lots when they are the same on the way to every zone."""

    lot: np.ndarray
    failed: tuple = ()

    def draw(self, kernel, who, rows, periods, picked):
        return np.repeat(self.lot[who, None], kernel.width, axis=1)


class _NoRoom(Exception):
    pass


class Kernel:
    """
    The zone tables and the compiled loops that read them.

    Tables are worked out row by row, only for the zones that choosers are at, and kept
    until they take up `gigabytes`.

    In a model with two zone systems, skims are by big zone and choosers choose among
    `small` zones: all of them or, if `picking`, one that is drawn in each big zone.
    """

    def __init__(self, skim_dict, gigabytes, small=None, picking=False):
        split.forget()
        self.skims, self.zones, self.picking = Skims(skim_dict, small), None, picking
        self.cap = int(gigabytes * 2**30 / 4)
        self.arena, self.used, self.most, self.tables = (
            np.empty(0, np.float32),
            0,
            0,
            {},
        )
        self.seconds = {"formulas": 0.0, "tables": 0.0, "loops": 0.0}
        t0 = time.perf_counter()
        from activitysim.core.every_zone import kernel  # compiled the first time

        self.compiled = kernel
        if time.perf_counter() - t0 > 1:
            logger.info(
                "every_zone: compiled its loops in %.1f s", time.perf_counter() - t0
            )

    def offer(self, zones):
        """The zones to choose among: tables for others are of no use."""
        zones = np.asarray(zones)
        if self.zones is None or not np.array_equal(zones, self.zones):
            self.zones, self.used, self.tables = zones, 0, {}
            self.column = self.skims.offer(zones, self.picking)
            self.width = int(self.column.max()) + 1

    def by_zone(self, key, values):
        """A table of a number for each zone on offer."""
        rows = (PICKED,) if self.picking else ()
        return split.Table(key, lambda env: values[env.picked], rows=rows)

    def picks(self, sizes, kind, order, big_ids, rand):
        """
        Set up the draw of a small zone in each big zone.

        `sizes` of the zones on offer have a column for each kind of size. Small zones have
        their turn in this `order`. `rand` gives choosers a random number for each of
        `big_ids`. Also returns the zones' shares of the size of their big zones.
        """
        zones = order[np.argsort(self.column[order], kind="stable")].astype(np.int64)
        start = np.searchsorted(self.column[zones], np.arange(self.width + 1))
        total = np.add.reduceat(sizes[zones], start[:-1], axis=0)[self.column]
        share = np.divide(sizes, total, where=total > 0, out=np.zeros(sizes.shape))
        big = np.arange(self.skims.size)[self.skims.zones]
        at = np.zeros(self.skims.size, np.int64)
        at[self.skims.big_positions(big_ids)] = np.arange(len(big_ids))
        return (
            Picks(
                start.astype(np.int64),
                zones,
                np.ascontiguousarray(share[zones].T),
                kind.astype(np.int64),
                lambda who: rand(who)[:, at[big]],
            ),
            share,
        )

    def choose(self, choosers: Choosers):
        """
        Choose a zone for everyone.

        Returns the zones' positions among those on offer (-1: none is possible), the
        logsums, and the mode choice logsums of each leg for the zone chosen.
        """
        n = len(choosers.base.const)
        self.whole = split.Env(None, {}, {}, 1)
        out = np.empty(n, np.int64), np.empty(n), np.empty((n, len(choosers.legs)))
        first = next(iter(choosers.rows.values()), np.zeros(n))
        names = list(choosers.periods)
        code, labels = np.zeros(n, np.int64), [()]
        for name in names:
            own, of = np.unique(np.asarray(choosers.periods[name]), return_inverse=True)
            code = code * len(own) + of
            labels = [(*label, x) for label in labels for x in own]
        for j in np.unique(code):  # the tables of one time period at a time
            who = np.flatnonzero(code == j)
            # (choosers from the same zone read the same rows)
            who = who[np.argsort(first[who], kind="stable")]
            self._choose(choosers, dict(zip(names, labels[j])), who, out)
        self.most = max(self.most, self.used)
        return out

    def _choose(self, choosers, periods, who, out):
        forms = [f.of(who) for leg in choosers.legs for f in leg]
        forms.append(choosers.base.of(who))
        rows = {name: at[who] for name, at in choosers.rows.items()}
        t0 = time.perf_counter()
        try:
            own = self._prepare(periods, forms, rows)
        except _NoRoom:
            if len(who) == 1:
                raise MemoryError(
                    "destination_kernel_gigabytes is too small for one chooser's tables"
                ) from None
            half = len(who) // 2
            self._choose(choosers, periods, who[:half], out)
            self._choose(choosers, periods, who[half:], out)
            return
        finally:
            self.seconds["tables"] += time.perf_counter() - t0
        self._run(choosers, periods, forms, rows, who, own, out)

    def _prepare(self, periods, forms, rows):
        """
        Work out the rows of zone tables that these choosers need.

        Returns how many choosers at a time have room for rows of their own.
        """
        width, labels = self.width, tuple(periods.values())
        slots = [slot for f in forms for slot in f.slots if slot[0].any()]
        own = sum(split.for_each_chooser(recipe) for _, recipe in slots)
        n = len(forms[0].const)
        at_once = min(max(AT_ONCE // (width * own), BLOCK), n) if own else 0
        for keep in (True, False):
            if not keep:
                self.used, self.tables = 0, {}
            missing = {}  # which rows of which tables
            for values, recipe in slots:
                if split.for_each_chooser(recipe):
                    continue
                name = split.recipe_rows(recipe)
                key = labels, split.recipe_key(recipe)
                size = self._size(name[0]) if name else 1
                at = self.tables.setdefault(key, np.full(size, NOT_YET))
                if key not in missing:
                    missing[key] = recipe, np.zeros(size, dtype=bool)
                wanted = missing[key][1]
                wanted[rows[name[0]][values != 0] if name else 0] = True
                wanted &= at == NOT_YET
            need = sum(int(wanted.sum()) for _, wanted in missing.values()) * width
            total = self.used + need + own * at_once * width
            if total <= self.cap:
                break
        else:
            raise _NoRoom()
        if total > len(self.arena):  # (taken in steps: Windows sets aside all at once)
            arena = np.empty(min(max(total, 2 * len(self.arena)), self.cap), np.float32)
            arena[: self.used] = self.arena[: self.used]
            self.arena = arena
        for name, recipes in self._together(missing):
            at = np.flatnonzero(np.any([wanted for _, _, wanted in recipes], axis=0))
            for lo in range(0, len(at), BLOCK):
                block = at[lo : lo + BLOCK]
                # the tables of a block share the skims they read
                at_block = {name: block}
                if name and name.endswith(SMALL):
                    at_block[name[: -len(SMALL)]] = self.skims.big_of[block]
                env = split.Env(self.skims, at_block, periods, len(block))
                for key, recipe, wanted in recipes:
                    mine = wanted[block]
                    if mine.any():
                        values, left = split.cook(recipe, env, width, mine)
                        place = self._put(values[mine], left[mine], self.used)
                        self.tables[key][block[mine]] = place
                        self.used += len(place) * width
        return at_once

    def _size(self, name):
        """How many zones choosers' own ones, by this name, are among."""
        return len(self.skims.big_of) if name.endswith(SMALL) else self.skims.size

    def _put(self, values, left, start):
        """Write rows of tables into the arena, and say where they are."""
        self.arena[start : start + values.size].reshape(values.shape)[...] = values
        at = start + np.arange(len(values)) * values.shape[1]
        return np.where(left, at.astype(np.uint64), NOTHING)

    @staticmethod
    def _together(missing):
        """
        The tables in groups that need much the same rows.

        These are the ones that most choosers need, and each kind of rare one.
        """
        most, groups = {}, {}
        for recipe, wanted in missing.values():
            name = split.recipe_rows(recipe)
            most[name] = max(most.get(name, 0), int(wanted.sum()))
        for key, (recipe, wanted) in missing.items():
            name = split.recipe_rows(recipe)
            common = wanted.sum() * 3 >= most[name]
            groups.setdefault((name, None if common else wanted.tobytes()), []).append(
                (key, recipe, wanted)
            )
        return [(name[0] if name else None, g) for (name, _), g in groups.items()]

    def _run(self, choosers, periods, forms, rows, who, own_at_once, out):
        """The compiled loops, for choosers whose tables are ready."""
        n, width, labels = len(who), self.width, tuple(periods.values())
        names, picks = list(rows), choosers.picks
        start, row, x, place, own = [0], [], [], [], {}
        for f in forms:
            for values, recipe in f.slots:
                if not values.any():
                    continue
                name = split.recipe_rows(recipe)
                if split.for_each_chooser(recipe):
                    own[len(place)] = recipe
                    place.append(None)
                    row.append(len(names))
                else:
                    place.append(self.tables[labels, split.recipe_key(recipe)])
                    row.append(names.index(name[0]) if name else len(names) + 1)
                x.append(values)
            start.append(len(x))
        at_once = max(AT_ONCE // width, 1)
        if own:
            at_once = min(at_once, own_at_once)
        size = max([at_once, *(len(at) for at in place if at is not None)])
        where = np.full((len(place), size), NOTHING, np.uint64)
        for s, at in enumerate(place):
            if at is not None:
                where[s, : len(at)] = at

        def table(columns, kind):
            columns = np.column_stack(columns) if columns else np.zeros((n, 0))
            return np.ascontiguousarray(columns, dtype=kind)

        x = table(x, np.float64)
        constant = table([f.const for f in forms], np.float64)
        if np.isnan(x).any() or np.isnan(constant).any():
            raise split.CantSplit(
                "a utility formula gives no number (NaN) for some choosers"
            )
        # the last two: a row of one's own, and tables with one row for everyone
        numbers = np.arange(n) % at_once, np.zeros(n)
        at = table([*rows.values(), *numbers], np.int64)
        nests = choosers.nests
        for lo in range(0, n, at_once):
            some = slice(lo, min(lo + at_once, n))
            t0 = time.perf_counter()
            mine, picked = {k: v[some] for k, v in rows.items()}, None
            order = np.empty((0, 0), np.int64)
            if picks is not None:
                mine[PICKED] = picked = picks.draw(self.compiled, who[some])
                order = np.argsort(self.zones[picked], axis=1)
            if choosers.lots is not None:
                mine[LOT] = choosers.lots.draw(self, who[some], mine, periods, picked)
            self._own_rows(own, at_once, mine, periods, x[some] != 0, where)
            t1 = time.perf_counter()
            self.seconds["tables"] += t1 - t0
            choice = np.empty(some.stop - lo, np.int64)
            logsum = np.empty(len(choice))
            chosen_logsum = np.empty((len(choice), len(choosers.legs)))
            self.compiled.choose(
                self.arena,
                where,
                np.array(start, np.int64),
                np.array(row, np.int64),
                np.array(nests.kind, np.int64),
                np.array(nests.level, np.int64),
                np.array(nests.theta, np.float64),
                x[some],
                constant[some],
                at[some],
                np.ascontiguousarray(choosers.weight[who[some]], np.float64),
                np.ascontiguousarray(choosers.rand(who[some], picked), np.float64),
                order,
                choice,
                logsum,
                chosen_logsum,
                width,
                len(choosers.legs),
                len(nests.modes),
                np.ascontiguousarray(choosers.least, np.float64),
            )
            if picks is not None:
                chosen = picked[np.arange(len(choice)), choice]
                choice = np.where(choice < 0, -1, chosen)
            for whole, part in zip(out, (choice, logsum, chosen_logsum)):
                whole[who[some]] = part
            self.seconds["loops"] += time.perf_counter() - t1

    def _own_rows(self, recipes, at_once, rows, periods, needed, where):
        """
        Work out tables with a row for each chooser, in the free part of the arena.

        The next choosers' rows take their place.
        """
        n, width = len(needed), self.width
        start = {s: self.used + j * at_once * width for j, s in enumerate(recipes)}
        for lo in range(0, n, BLOCK):
            block = slice(lo, min(lo + BLOCK, n))
            mine = {k: v[block] for k, v in rows.items()}
            # the tables of a block share the skims they read
            env = split.Env(self.skims, mine, periods, block.stop - lo, self.whole)
            for s, recipe in recipes.items():
                if needed[block, s].any():
                    values, left = split.cook(recipe, env, width, needed[block, s])
                    where[s, block] = self._put(values, left, start[s] + lo * width)
