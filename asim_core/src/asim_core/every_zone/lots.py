"""Park-and-ride lots in the mode choice logsums (include_pnr_for_logsums): for every zone on offer, the lot a traveller
would use to get there, drawn with its own random number as components/park_and_ride.py's LotChoice.choose does.

The lot choice model's formulas are split like the others, into (traveller number) x (table), a table here being by lot
and zone for the zone the traveller sets out from. Travellers from the same zone with the same numbers have the same
probabilities, so these are worked out once for them. The modes then read the skims at each traveller's lots
(``Drawn``)."""

import numpy as np
import pandas as pd

from ..components.park_and_ride import TEMP_CHANNEL
from ..components.tour_mode_choice import MODE_WRAPPERS
from ..random import row_seeds
from ..spec.translate import INDEX
from . import split
from .split import CantSplit, Split, Table, form, intern, plain_formula, splitting

DRAWS = 2**21  # random numbers drawn at a time


def lot_skim(name, period, near, to_lot, how="get", small=False):
    """The skim from or (`to_lot`) to the lot: at the other end the traveller's own zone (`near`: its row's name) or, if
    None, the zone on offer. `how`: as Step.skim_table's."""
    if how == "max":
        return np.maximum(
            lot_skim(name, period, near, not to_lot, small=small), lot_skim(name, period, near, to_lot, small=small)
        )
    to_lot = not to_lot if how == "reverse" else to_lot
    key = intern("lot skim", name, period, near, to_lot)
    return Split.table(
        Table(key, lambda env: env.lots.skim(env, name, period, near, to_lot), row=near, small=small, lot=True)
    )


def lot_number(small):
    """The column pnr_zone_id: the lot's zone number, -1 for none."""
    return Split.table(Table(intern("lot"), lambda env: env.lots.numbers(), small=small, lot=True))


def looked_up(tables, table, column, small):
    """`t(table, column, pnr_zone_id)`: a column of the lot's zone."""

    def values(env):
        ids = env.lots.numbers()
        return np.asarray(tables(table, column, ids.ravel())).reshape(ids.shape)

    return Split.table(Table(intern("t of the lot", table, column), values, small=small, lot=True))


class LotSkims:
    """The lots, and the skims between them and every zone (kept: they are few)."""

    def __init__(self, ctx, choice, skims):
        self.zones, self.rows = choice.lots(ctx)
        self.at, self.skims, self.kept = ctx.skim_positions(self.zones), skims, {}

    def to_every(self, name, period, to_lot):
        """A row for each lot."""
        key = name, period, to_lot
        if key not in self.kept:
            every = np.arange(self.skims.n)
            here, there = np.repeat(self.at, len(every)), np.tile(every, len(self.at))
            values = self.skims.pairs(name, period, *((there, here) if to_lot else (here, there)))
            self.kept[key] = np.asarray(values).reshape(len(self.at), len(every))
        return self.kept[key]

    def to_some(self, name, period, to_lot, zones):
        """A row for each of `zones`, a column for each lot."""
        here, there = np.repeat(zones, len(self.at)), np.tile(self.at, len(zones))
        values = self.skims.pairs(name, period, *((here, there) if to_lot else (there, here)))
        return np.asarray(values).reshape(len(zones), len(self.at))


class EachLot:
    """While choosing a lot: tables by lot and zone, for one zone the travellers set out from (`here`)."""

    def __init__(self, table, here, at):
        self.table, self.here, self.at = table, here, at

    def skim(self, env, name, period, near, to_lot):
        if near:
            return self.table.to_some(name, period, to_lot, np.array([self.here])).T
        return self.table.to_every(name, period, to_lot)[:, self.at]

    def numbers(self):
        return self.table.zones[:, None]


class Drawn:
    """Once chosen: tables by traveller and zone, at the traveller's lot for the zone (`lot`, a row for each)."""

    def __init__(self, table, lot):
        self.table, self.lot, self.any = table, lot, np.maximum(lot, 0)
        self.none = lot < 0

    def skim(self, env, name, period, near, to_lot):
        if not len(self.table.zones):
            return np.full(self.lot.shape, np.nan, np.float32)
        if near:
            values = np.take_along_axis(self.table.to_some(name, period, to_lot, env.rows[near]), self.any, axis=1)
        else:
            at = np.arange(self.lot.shape[1]) if env.at is None else env.at
            values = self.table.to_every(name, period, to_lot)[self.any, at]
        if self.none.any():  # as 1.x's lookups of a zone that isn't in the skims
            values = np.where(self.none, np.float32(np.nan), values)
        return values

    def numbers(self):
        if not len(self.table.zones):
            return self.lot
        return np.where(self.none, -1, self.table.zones[self.any])


class Here:
    """What the lot choice's tables get their numbers from (split.Env), for one zone the travellers set out from."""

    def __init__(self, lots, here, at, done):
        self.skims, self.here, self.at, self.done = lots.table.skims, here, at, done
        self.lots = EachLot(lots.table, here, at)

    def skim(self, name, period, row, to_row):
        here = np.full(len(self.at), self.here)
        return self.skims.pairs(name, period, *((self.at, here) if to_row else (here, self.at)))


class Lots:
    """The lots of one segment's travellers, for every zone on offer. `columns`: what the travellers have; `offered`:
    the zones with a size; `picks`: in two-zone models, the small zone drawn in each big one (tables.Picks)."""

    def __init__(self, step, ctx, model, bound, columns, varying, ids, channel, periods, offered, picks):
        self.ctx, self.model, self.bound, self.ids, self.channel = ctx, model, bound, np.asarray(ids), channel
        self.step, self.columns, self.varying, self.picks = step, columns, varying, picks
        self.choice, b = model.lot_choice(), bound.lot_bound
        self.table, self.n, self.failed = step.lot_skims(ctx, self.choice), len(self.ids), []
        self.start = ctx.skim_positions(np.asarray(columns[b.orig], dtype=np.int64))
        self.not_offered = np.flatnonzero(~offered)
        self.offered, small = np.flatnonzero(offered), step.two_zone is not None
        count = len(self.offered) if picks is None else int(picks.has[:, 0].sum())
        self.same = self.one_by_one() if count <= 1 or not len(self.table.zones) else None
        if self.same is not None:
            return
        if b.add_periods:
            raise CantSplit("park-and-ride lots for travellers with hours of their own")
        self.may = self.choice.eligible(ctx, step.zones, self.table.zones)

        from .steps import Columns, LandUse  # (steps.py reads this file)

        c = Columns({k: v for k, v in columns.items() if k != INDEX}, varying, step.zones, small)
        for pre in b.preprocessors:
            v = splitting(pre.function)(c, None, self.n, LandUse(ctx, step.zones), None, {})
            for name in pre.targets:
                c[name] = v[name] if isinstance(v[name], Split) else Split.single(v[name])
        keep = Split.single(True)
        if self.choice.filter_expr:
            keep = plain_formula(_as_frame, self.choice.filter_expr, {k: c[k] for k in b.filter_columns})
        by_lot = self.choice.columns_of_lots(ctx, b, self.table.zones, self.table.rows)
        read = {name: c[base] for name, base in b.chooser_terms.items()}
        for name in b.alt_terms:
            read[name] = self.lot_column(name, by_lot[name], small)

        def s(accessor, name, how="get"):
            a, z, period = MODE_WRAPPERS[accessor]
            period = periods[period] if period else None
            if "lot" in (a, z):
                other = z if a == "lot" else a
                return lot_skim(name, period, "o" if other == "orig" else None, z == "lot", how, small)
            return step.skim_table(name, period is not None, "o", a == "dest", period, how)

        terms, coefs, _ = b.terms
        values = splitting(terms)(read, self.n, None, s)
        self.utility = form(self.n, list(zip(coefs, values, strict=True)), rules=False)
        self.keep = form(self.n, [(1.0, keep)], rules=False)
        if any(np.isnan(x).any() for x in [self.utility.const, *(x for x, _ in self.utility.slots)]):
            raise CantSplit("a park-and-ride lot formula gives no number (NaN) for some travellers")
        self.recipes = [recipe for f in (self.utility, self.keep) for _, recipe in f.slots]
        # the tables that are the same wherever travellers set out from, once and for all
        self.done = {}
        if picks is None:
            self.may_use = np.flatnonzero(offered & self.may)
            every = Here(self, None, self.may_use, self.done)
            for recipe in self.recipes:
                for _, table in recipe[0]:
                    _work_out(table, every)
        # 1.x's rows: by traveller, then by zone
        multiplier = -(-count // 10) * 10
        self.seeds = row_seeds(ctx.random.base_seed, TEMP_CHANNEL, ctx.random.step, self.ids * multiplier)

    @staticmethod
    def lot_column(name, values, small):
        values = np.asarray(values)
        if values.dtype.kind not in "biuf":
            raise CantSplit(f"the lots' column {name}, which is a text, in the lot choice")
        key = intern("lot column", name, values.dtype.str, values.tobytes())
        return Split.table(Table(key, lambda env: values[:, None], small=small, lot=True), values.dtype.kind == "b")

    def one_by_one(self):
        """With one zone on offer (or no lots at all) each traveller has one row, and 1.x draws from their own numbers:
        asim_core's own code."""
        who, zone = np.arange(self.n), self.offered
        if not len(self.table.zones):
            who = np.zeros(len(zone), np.int64)  # nobody has one: what asim_core says to that, for one traveller
        elif self.picks is not None:
            zone = self.picks.draw(self.step.kernel.compiled, who).max(axis=1)
        rows = {k: np.asarray(v)[who] for k, v in self.columns.items() if k in self.bound.columns}
        rows[self.varying] = np.broadcast_to(self.step.zones[zone], len(who))
        lot = self.model.choose_lots(self.ctx, self.bound, rows, self.ids[who], self.channel)
        if not len(self.table.zones):
            return np.full(self.n, -1)
        return pd.Index(self.table.zones).get_indexer(lot)

    def of(self, i):
        """The same for travellers `i`."""
        return Some(self, i)

    def draw(self, compiled, who, picked):
        """The lots of travellers `who`: a row for each, a column for each zone on offer (-1: none)."""
        n = self.step.kernel.n
        if self.same is not None:
            return np.repeat(self.same[who, None], n, axis=1)
        error_terms, lots = self.ctx.explicit_error_terms, len(self.table.zones)
        out = np.full((len(who), n), -1)
        if self.picks is None:
            out[:, self.not_offered] = 0  # any: nobody goes there
        x = [
            np.column_stack([v[who] for v, _ in f.slots] or [np.zeros((len(who), 0))])
            for f in (self.utility, self.keep)
        ]
        const = [f.const[who] for f in (self.utility, self.keep)]
        split_at = len(self.utility.slots)
        slots = np.arange(split_at), np.arange(split_at, len(self.recipes))
        some = np.arange(len(who)) if len(slots[1]) else np.flatnonzero(const[1] > 0.5)  # those who may use one at all
        if self.picks is None:  # the travellers from one zone together, those with the same numbers in a row
            at_once = max(DRAWS // (max(len(self.may_use), 1) * (lots if error_terms else 1)), 1)
            order = some[np.lexsort([*np.column_stack([*x, *const])[some].T, self.start[who[some]]])]
            starts = np.flatnonzero(np.diff(self.start[who][order], prepend=-1))
            groups = [
                (g[lo : lo + at_once], lo == 0) for g in np.split(order, starts[1:]) for lo in range(0, len(g), at_once)
            ]
        else:
            groups = [(np.array([i]), True) for i in some]
        tables = None
        for g, new in groups:
            if self.picks is None:
                at = place = self.may_use
                number = np.searchsorted(self.offered, at)
            else:
                place = np.flatnonzero(picked[g[0]] >= 0)
                at = picked[g[0], place]
                number = np.empty(len(at), np.int64)
                number[np.argsort(at, kind="stable")] = np.arange(len(at))  # by the small zones' numbers
                at, place, number = (a[self.may[at]] for a in (at, place, number))
            if not len(at):
                continue
            if new:
                tables = self.tables(int(self.start[who[g[0]]]), at, tables)
            seeds = ((self.seeds[who[g], None] + number) % 2**32).astype(np.uint32)
            rand = self.numbers(compiled, seeds, lots if error_terms else 1)
            chosen = np.empty((len(g), len(at)), np.int64)
            compiled.pick_lots(
                tables,
                slots[0],
                np.ascontiguousarray(x[0][g]),
                const[0][g],
                slots[1],
                np.ascontiguousarray(x[1][g]),
                const[1][g],
                rand,
                self.choice.shift,
                self.choice.allow_zero_probs,
                error_terms,
                chosen,
            )
            if (chosen < -1).any():  # their households are left out in the end
                self.failed.extend(who[g[(chosen < -1).any(axis=1)]])
                chosen[chosen == -2], chosen[chosen == -3] = -1, 0
            out[g[:, None], place] = chosen
        return out

    def numbers(self, compiled, seeds, k):
        """The first `k` random numbers of each stream: these are used here only (1.x drops their channel)."""
        random = self.ctx.random
        if random.mersenne_twister:
            out = np.empty((len(seeds), k, seeds.shape[1]))
            compiled.first_draws(seeds, out)
            return out
        drawn = random.first(seeds.ravel().astype(np.int64), k).reshape(*seeds.shape, k)
        return np.ascontiguousarray(drawn.transpose(0, 2, 1))

    def tables(self, here, at, old):
        """The formulas' tables by lot and zone, for travellers who set out from `here`."""
        shape = len(self.recipes), len(self.table.zones), len(at)
        out = old if old is not None and old.shape == shape else np.empty(shape)
        env = Here(self, here, at, dict(self.done))
        for total, (tables, _, _) in zip(out, self.recipes, strict=True):
            total[:] = 0.0
            with np.errstate(all="ignore"):
                for w, t in tables:
                    total += np.float64(w) * np.asarray(t.values(env), dtype=np.float64)
            if np.isnan(total).any():
                raise CantSplit("a park-and-ride lot formula gives no number (NaN) for some lots")
        return out

    def report(self):
        """Travellers with no lot they could choose for a zone, in a model that needs one: as LotChoice.choose."""
        if self.failed:
            who = np.unique(self.failed)
            message = (
                f"{self.ctx.step}: park-and-ride lot choice: choosers with no usable probabilities "
                f"(IDs {self.ids[who][:5].tolist()}); ALLOW_ZERO_PROBS gives -1 to those with all zero"
            )
            if "household_id" in self.columns:
                self.ctx.failed_choices(message, household_ids=np.asarray(self.columns["household_id"])[who])
            else:
                self.ctx.failed_choices(message, table=self.channel, ids=self.ids[who])


class Some:
    """Some of the travellers' lots, or all of them in another order."""

    def __init__(self, lots, i):
        self.lots, self.i, self.table = lots, i, lots.table

    def draw(self, compiled, who, picked):
        return self.lots.draw(compiled, self.i[who], picked)


def _as_frame(text, columns):
    return np.asarray(pd.DataFrame(columns).eval(text), dtype=bool)


def _work_out(table, env):
    """Works out a table's parts that don't depend on where the travellers set out from."""
    if table.row is None:
        table.values(env)
        return
    for part in table.args:
        for t in [t for _, t in part.terms] if isinstance(part, split.Mix) else [part]:
            if isinstance(t, Table):
                _work_out(t, env)
