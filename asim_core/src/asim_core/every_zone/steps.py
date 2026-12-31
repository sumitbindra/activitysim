"""asim_core's destination steps on the one kernel (kernel.py). `Step` runs a mode choice model's own formulas with
Splits for one leg of a trip; `trip_round` stands in for asim_core's choose_destinations, with every zone."""

import logging
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..components.runtime import TableLookup
from ..components.tour_mode_choice import LOT
from ..components.trip_destination import PERIOD, SAMPLE_SKIMS
from ..spec.translate import INDEX
from . import split
from .lots import Lots, LotSkims, lot_number, lot_skim, looked_up
from .split import CantSplit, Split, Table, form, intern, splitting
from .tables import DRAWS, Kernel, Nests, Picks, Skims, SmallSkims

logger = logging.getLogger(__name__)


def _no_values(env):
    raise CantSplit("a formula does more with a mode choice logsum than add it up or rule zones out by it")


LOGSUMS = [Table(intern("logsum", leg), _no_values) for leg in range(2)]


class Columns(dict):
    """The travellers' columns as Splits, made when a formula first reads them."""

    def __init__(self, columns, varying, zones, small=False):
        super().__init__({varying: Split.table(Table(intern("zone"), lambda env: zones, small=small))})
        self.columns = columns

    def __missing__(self, name):
        self[name] = Split.column(intern("column", name), self.columns[name])
        return self[name]


class Draws:
    def __init__(self, leg, values):
        self.leg, self.values = leg, values

    def __getitem__(self, at):
        return Split.column(intern("draw", self.leg, at[1]), self.values[at])


class LandUse:
    """`t(table, column, zones)`: a number per traveller for a zone they have, a table for the zones on offer."""

    def __init__(self, ctx, zones):
        self.tables, self.zones = TableLookup(ctx), zones

    def __call__(self, table, column, ids):
        if ids.who_only():
            return Split.column(intern("t", table, column, ids.key()), self.tables(table, column, ids.number()))
        if len(ids.terms) == 1 and not ids.terms[0].who and ids.terms[0].table.key == intern("lot"):
            return looked_up(self.tables, table, column, ids.terms[0].table.small)
        if len(ids.terms) != 1 or ids.terms[0].who or ids.terms[0].table.key != intern("zone"):
            raise CantSplit(f"{table}.{column} looked up for something other than a zone")
        return Split.table(
            Table(
                intern("t", table, column),
                lambda env: np.asarray(self.tables(table, column, self.zones)),
                small=ids.terms[0].table.small,
            )
        )

    def __getattr__(self, name):
        """TableLookup's other lookups (a mean by group, a count, ...), for what the travellers have."""

        def look(*args, **kwargs):
            given = [*args, *kwargs.values()]
            if any(isinstance(x, Split) and not x.who_only() for x in given):
                raise CantSplit(f"a lookup in another table ({name}) that depends on the zone being chosen")
            plain = [x.number() if isinstance(x, Split) else x for x in given]
            value = getattr(self.tables, name)(
                *plain[: len(args)], **dict(zip(kwargs, plain[len(args) :], strict=True))
            )
            keys = tuple(x.key() if isinstance(x, Split) else repr(x) for x in given)
            return Split.column(intern("t", name, tuple(kwargs), keys), value) if np.ndim(value) else value

        return look


class Step:
    """A destination step's shared parts: the kernel and the zones. In two-zone models these are the small ones; with
    `presample` (1.x's want_dest_choice_presampling) a traveller chooses among one of them in each big zone.
    `big_zones`: all of these, in the order explicit error terms number them (1.x's full_taz_index)."""

    def __init__(self, ctx, zones, plan, presample=False, big_zones=None):
        self.zones, self.plan, self.presample = np.asarray(zones), plan, presample
        self.two_zone = two = ctx._skims if ctx.two_zone else None
        if not np.array_equal(ctx.skim_positions(self.zones), np.arange(len(self.zones))):
            raise CantSplit("zones in another order than the skims")
        if two is not None and (np.diff(self.zones) < 0).any():
            raise CantSplit("small zones (MAZ) that are not in the order of their numbers")
        big = two.taz if two is not None else ctx._skims
        access = two._taz_access if two is not None else ctx._skims
        skims = Skims(
            lambda name, period: big[name if period is None else f"{name}__{period}"],
            len(self.zones) if two is None else big.shape[1],
            access if hasattr(access, "values_for") else None,  # skim_access: packed
        )
        self.kernel = Kernel(
            skims if two is None else {False: skims, True: SmallSkims(two)},
            plan.kernel_threads,
            plan.kernel_gigabytes,
            None if two is None else np.asarray(two.taz_positions, dtype=np.int64),
            presample,
        )
        self.seconds, self.choices, self._lot_skims = {"formulas": 0.0}, 0, None
        if presample:
            self.big_draws = two.taz.positions(pd.unique(ctx.taz_of(self.zones)) if big_zones is None else big_zones)

    def lot_skims(self, ctx, choice):
        """The park-and-ride lots and the skims to and from them (the same for every segment)."""
        if self._lot_skims is None:
            self._lot_skims = LotSkims(ctx, choice, self.kernel.skims[self.two_zone is not None])
        return self._lot_skims

    def skim_table(self, name, by_period, row, to_row, period=None, how="get"):
        """A skim from the traveller's zone `row` to each zone, or (`to_row`) from each zone to `row`. `period`: a fixed
        one instead of the travellers'. `how`: asim_core's 'reverse' (the other way) and 'max' (the larger of both)."""
        if how == "max":
            return np.maximum(
                self.skim_table(name, by_period, row, not to_row, period),
                self.skim_table(name, by_period, row, to_row, period),
            )
        if how == "reverse":
            to_row = not to_row

        def values(env):
            return env.skim(name, (period or env.period) if by_period else None, row, to_row)

        key = intern("skim", name, by_period, row, to_row, period)
        return Split.table(Table(key, values, row=row, small=self.by_small_zone(name)))

    def by_small_zone(self, name):
        """Whether a skim has distances of its own between small zones (network_los.yaml's maz_to_maz)."""
        return self.two_zone is not None and name in self.two_zone.sparse

    def by_zone(self, name, values):
        """A column with a value per zone on offer. (Its key has the values in it: shadow prices change by round.)"""
        values = np.asarray(values, dtype=np.float64)
        key = intern("zone column", name, values.tobytes())
        return Split.table(Table(key, lambda env: values, small=self.two_zone is not None))

    def picks(self, ctx, channel, ids, sizes, kind, offered=None):
        """The small zones to choose among, one in each big zone, with the random numbers 1.x draws them with (its
        choose_MAZ_for_TAZ, every big zone being in the sample). `sizes`: a column per kind of size; `offered`: the
        small zones whose big zones get a random number (those with a size)."""
        if not self.presample:
            return None
        big_of, n_big = self.kernel.big_of, self.kernel.n
        out = Picks(big_of, n_big, sizes, kind)
        in_order = np.argsort(self.two_zone.taz.zone_ids[:n_big], kind="stable")  # 1.x: by the big zones' numbers
        if self.plan.zone_draws:  # explicit error terms: each big zone has a number of its own
            draw = ctx.random.uniform_later(channel, ids, len(self.big_draws))
            place = np.zeros(n_big, np.int64)
            place[self.big_draws] = np.arange(len(self.big_draws))
            out.which = lambda who: draw(who)[:, place]
            return out
        has = out.has if offered is None else np.zeros((n_big, 1), bool)
        if offered is not None:
            has[big_of[offered], 0] = True
        place, count = np.zeros((sizes.shape[1], n_big), np.int64), has.sum(axis=0)
        for k in range(sizes.shape[1]):
            mine = in_order[has[in_order, k]]
            place[k, mine] = np.arange(len(mine))
        draw = ctx.random.uniform_later(channel, ids, int(count[np.unique(kind)].max()))
        out.which = lambda who: np.take_along_axis(draw(who), place[kind[who]], axis=1)
        return out

    def random(self, ctx, channel, ids):
        """What the choice is made with: each traveller's next random number, or with explicit error terms a function
        from travellers to their own number for every zone (1.x: by zone ID, whichever zones are on offer)."""
        if not ctx.explicit_error_terms:
            return ctx.random.uniform(channel, ids)[:, 0]
        numbers = int(self.zones.max()) + 1  # zone numbers can go far beyond how many zones there are
        draw, at_once = ctx.random.uniform_later(channel, ids, numbers), max(DRAWS // numbers, 1)

        def rand(travellers):
            out = np.empty((len(travellers), len(self.zones)))
            for lo in range(0, len(travellers), at_once):
                out[lo : lo + at_once] = draw(travellers[lo : lo + at_once])[:, self.zones]
            return out

        return rand

    def log(self):
        k = self.kernel
        logger.info(
            "every zone: %s choices; formulas %.1f s, %s zone tables %.1f s (%.0f MB), loops %.1f s",
            f"{self.choices:,}",
            self.seconds["formulas"],
            len(k.tables),
            k.seconds["tables"],
            k.most * 4 / 2**20,
            k.seconds["kernel"],
        )

    def mode_utilities(self, ctx, model, bound, segment, columns, n, leg, row, draws, varying, one_way, periods=None):
        """The modes' Forms for one leg, by running the model's preprocessor and utility formulas.

        `one_way`: which end of the trip is the zone being chosen ('dest' or 'orig'). `periods`: {period column: its
        fixed label}, or None for the travellers' own."""
        if bound.lots not in (None, "choose") or (bound.lots and not periods):
            raise CantSplit("park-and-ride lots in the logsums of stops")
        seg, small = model.segments[segment], self.two_zone is not None
        nests = Nests(model.alternatives, seg["nests"])
        c = Columns(columns, varying, self.zones, small)
        if bound.lots:
            c[LOT] = lot_number(small)
        wrappers, ends = dict(model.skim_wrappers), {bound.orig: "orig", bound.dest: "dest", LOT: "lot"}
        for name, (a, b, period) in (bound.preprocessor.wrappers if bound.preprocessor is not None else {}).items():
            if a not in ends or b not in ends:
                raise CantSplit(f"skims from {a} to {b}, which are not the ends of the trip")
            wrappers[name] = ends[a], ends[b], period

        def s(accessor, name, how="get"):
            a, b, period = wrappers[accessor]
            fixed = periods[period] if periods and period else None
            if "lot" in (a, b):
                return lot_skim(name, fixed, None if one_way in (a, b) else row, b == "lot", how, small)
            return self.skim_table(name, period is not None, row, a == one_way, fixed, how)

        k = seg["values"]
        if bound.preprocessor is not None:
            v = splitting(bound.preprocessor.function)(c, s, n, LandUse(ctx, self.zones), Draws(leg, draws), k)
            for name in bound.preprocessor.targets:
                c[name] = v[name] if isinstance(v[name], Split) else Split.single(v[name])
        values = list(splitting(seg["terms"])(c, s, k))
        coef = seg["coef"]
        return nests, [
            form(n, [(coef[t, m], values[t]) for t in np.flatnonzero(coef[:, m])], scale)
            for m, scale in zip(nests.modes, nests.scale, strict=False)
        ]


def take_logsums(terms, n, n_legs):
    """Takes the logsums out of the destination utility's terms: their weights, the logsum below which a leg rules a
    zone out (the specs' "stop not accessible" rule, od_logsum < -100; -inf without one), and the rest of the terms."""
    weight, least, rest = np.zeros((n, n_legs)), np.full(n_legs, -np.inf), []

    def rule(t):
        """(leg, number) if the term is `that leg's logsum < number`."""
        if t.table is not None and t.table.name == "less" and not t.who:
            low, number = t.table.args
            leg = next(
                (
                    j
                    for j in range(n_legs)
                    if isinstance(low, split.Mix) and low.key == split.Mix(0.0, [(1.0, LOGSUMS[j])]).key
                ),
                None,
            )
            if leg is not None and isinstance(number, (int, float)):
                return leg, float(number)
        return None

    for coef, value in terms:
        keep = []
        for t in split._terms(value):
            leg = next((j for j in range(n_legs) if t.table is not None and t.table.key == LOGSUMS[j].key), None)
            if leg is not None and coef > split.UNAVAILABLE:
                weight[:, leg] += coef * t.w * split._product(t.who)
            elif coef * t.w <= split.UNAVAILABLE and rule(t):
                least[rule(t)[0]] = max(least[rule(t)[0]], rule(t)[1])
            else:
                keep.append(t)
        rest.append((coef, Split(keep or [split.Term(0.0)], getattr(value, "flag", False))))
    return weight, least, rest


class Sizes:
    """1.x's size_terms.get(zone, purpose) with every zone on offer."""

    def __init__(self, sizes, zones, small=False):
        self.values = sizes.values[np.searchsorted(sizes.zones, zones)]
        self.columns, self.small = sizes.column_positions, small

    def get(self, zone, purpose):
        return by_kind("size", self.columns(purpose.number()), self.values, self.small)


def by_kind(name, kind, values, small):
    """A column of `values` for each traveller, by their kind."""
    return Split(
        [
            split.Term(
                1.0,
                ((intern("kind", kind.tobytes(), int(j)), kind == j),),
                Table(intern(name, int(j), values[:, j].tobytes()), lambda env, j=j: values[:, j], small=small),
            )
            for j in np.unique(kind)
        ]
    )


def minutes_form(step, fit, n):
    """asim_core's day_state.StopFit: the minutes to the stop, and outbound from there on, by the tour's mode."""
    if fit is None:
        return split.Form(n), np.full(n, np.inf)
    stop_fit, room, rows = fit
    travel, mode = stop_fit.day.travel, np.asarray(stop_fit.mode[rows], dtype=object)
    case = np.array(
        [f"{m}|{j}|{out}" for m, j, out in zip(mode, stop_fit.label[rows], stop_fit.outbound[rows], strict=False)],
        dtype=object,
    )
    terms = []
    for name in np.unique(case):
        mine = case == name
        first = np.flatnonzero(mine)[0]
        j, out = stop_fit.label[rows][first], stop_fit.outbound[rows][first]
        cfg = travel.spec.get(mode[first]) or travel.spec[travel.default]
        for row, to_row in [("o", False)] + ([("p", True)] if out else []):
            skims = sum(
                step.skim_table(s, s not in travel.no_period, row, to_row, travel.labels[j])
                for s in (cfg.skims or (cfg.outbound if out else cfg.inbound))
            )
            terms.append(
                (1.0, Split.column(intern("case", name), mine) * (skims * cfg.scale + cfg.plus + stop_fit.day.dwell))
            )
    return form(n, terms), room


def tour_segment(
    step,
    ctx,
    ids,
    columns,
    logsum_columns,
    orig_zones,
    zone_columns,
    choice_terms,
    model,
    bound,
    purpose,
    periods,
    alt_col,
    channel,
    draw=True,
    closed=None,
):
    """A zone for each chooser of one segment, out of all of them: what asim_core's _sample, _logsums and _choose do for
    tours' destinations, workplaces and schools (``draw=False``: only the logsums, and no random number used).

    `zone_columns`: numbers per zone (or one for all) the destination utility reads (size_term, shadow prices).
    `periods`: the hours tours are taken to start and end at. `closed`: the small zones shadow pricing has closed."""
    t0 = time.perf_counter()
    n, rows = len(ids), {"o": ctx.skim_positions(np.asarray(orig_zones, dtype=np.int64))}
    out_p, in_p = periods
    labels = model.periods.labels_for(np.array([out_p, in_p]))
    given = {
        **logsum_columns,
        "out_period": np.full(n, labels[0], dtype=object),
        "in_period": np.full(n, labels[1], dtype=object),
        "duration": np.full(n, in_p - out_p, dtype=np.int64),
        INDEX: np.asarray(ids),
        "prob": np.ones(n),
        "pick_count": np.ones(n),
    }
    size = np.asarray(zone_columns["size_term"], dtype=np.float64)
    offered = size > 0
    if step.presample and closed is not None:
        size = np.where(closed, 0.0, size)
    picks = step.picks(ctx, channel, ids, size[:, None], np.zeros(n, np.int64), offered)
    fixed, lots = {"out_period": labels[0], "in_period": labels[1]}, None
    if bound.lots:
        lots = Lots(step, ctx, model, bound, given, alt_col, ids, channel, fixed, offered, picks)
    pre = bound.preprocessor
    draws = ctx.random.normal(channel, ids, pre.n_random) if pre is not None and pre.n_random else None
    nests, forms = step.mode_utilities(
        ctx,
        model,
        bound,
        purpose,
        given,
        n,
        0,
        "o",
        draws,
        alt_col,
        "dest",
        fixed,
    )
    rand = step.random(ctx, channel, ids) if draw else np.zeros(n)

    c = Columns(columns, alt_col, step.zones, step.two_zone is not None)
    c["mode_choice_logsum"] = Split.table(LOGSUMS[0])
    c["prob"] = c["pick_count"] = 1.0  # every zone is there once: no sampling to correct for
    if picks is not None:  # but for the small zones' shares of their big ones
        c["prob"] = step.by_zone("prob", np.where(offered, picks.shares[:, 0], 1.0))
    for name, values in zone_columns.items():
        c[name] = step.by_zone(name, values) if np.ndim(values) else float(values)
    fn, coefs, _ = choice_terms
    values = splitting(fn)(
        c, n, None, lambda accessor, name, how="get": step.skim_table(name, False, "o", False, how=how)
    )
    terms = list(zip(coefs, values, strict=True))
    if not offered.all():  # 1.x offers only the zones with a size, whether or not the formulas rule the others out
        terms.append((-999.0, step.by_zone("no size", ~offered)))
    weight, least, rest = take_logsums(terms, n, 1)
    base, minutes = form(n, rest), split.Form(n)
    step.seconds["formulas"] += time.perf_counter() - t0

    i = np.argsort(rows["o"], kind="stable")
    forms, base, minutes, rows = [some(f, i) for f in forms], some(base, i), some(minutes, i), {"o": rows["o"][i]}
    step.kernel.prepare(None, [(forms + [base, minutes], rows)])
    at, ls = step.kernel.choose(
        None,
        nests,
        [forms],
        base,
        minutes,
        rows,
        weight[i],
        np.full(n, np.inf),
        drawn(rand, i),
        least,
        some(picks, i),
        some(lots, i),
    )
    if lots is not None:
        lots.report()
    chosen, logsum = np.empty(n), np.empty(n)
    chosen[i], logsum[i] = np.where(at < 0, np.nan, step.zones[at]), np.where(at < 0, np.nan, ls)
    step.choices += n
    return chosen, logsum


def trip_round(
    step,
    ctx,
    trip_ids,
    cols,
    order,
    objs,
    choice_defs,
    model,
    bound,
    alt_col,
    orig_col,
    primary_dest,
    channel,
    fit=None,
):
    """A zone for each stop of one round (the stops with the same number on their way), out of all of them: asim_core's
    choose_destinations for every purpose, without the sampling."""
    t0 = time.perf_counter()
    chosen, logsum = np.full(len(trip_ids), -1, dtype=np.int64), np.full(len(trip_ids), np.nan)
    purpose_of, period_of = np.asarray(cols["primary_purpose"], dtype=object), np.asarray(cols[PERIOD], dtype=object)
    calls = []
    for purpose in order:
        sel = np.flatnonzero(purpose_of == purpose)
        if len(sel):
            mine = {k: np.asarray(v)[sel] for k, v in cols.items()}
            calls.append(
                (
                    sel,
                    trip_utilities(
                        step,
                        ctx,
                        purpose,
                        trip_ids[sel],
                        mine,
                        objs,
                        choice_defs[purpose][1],
                        model,
                        bound,
                        alt_col,
                        orig_col,
                        primary_dest,
                        channel,
                        None if fit is None else (fit[0], fit[1][sel], fit[2][sel]),
                    ),
                )
            )
    step.seconds["formulas"] += time.perf_counter() - t0
    for period in np.unique(period_of):  # one period's zone tables at a time
        groups = []
        for sel, (nests, legs, base, minutes, rows, weight, room, rand, least, picks) in calls:
            i = np.flatnonzero(period_of[sel] == period)
            if len(i):
                i = i[np.argsort(rows["o"][i], kind="stable")]  # stops from the same zone read the same rows
                groups.append(
                    (
                        sel[i],
                        nests,
                        [[some(f, i) for f in leg] for leg in legs],
                        some(base, i),
                        some(minutes, i),
                        {k: v[i] for k, v in rows.items()},
                        weight[i],
                        room[i],
                        drawn(rand, i),
                        least,
                        some(picks, i),
                    )
                )
        step.kernel.prepare(
            period,
            [
                ([f for leg in legs for f in leg] + [base, minutes], rows)
                for _, _, legs, base, minutes, rows, *_ in groups
            ],
        )
        for sel, *group in groups:
            at, ls = step.kernel.choose(period, *group)
            ok = at >= 0
            chosen[sel[ok]], logsum[sel[ok]] = step.zones[at[ok]], ls[ok]
    step.choices += len(trip_ids)
    return chosen, logsum


def trip_utilities(
    step, ctx, purpose, ids, columns, objs, choice_terms, model, bound, alt_col, orig_col, primary_dest, channel, fit
):
    """What the kernel needs for one purpose's stops: the modes' utilities for both legs, the rest of the destination
    utility, and the minutes, each as a Form."""
    n, small, picks = len(ids), step.two_zone is not None, None
    sizes = Sizes(objs.size_terms, step.zones, small)
    if step.presample:
        kind = sizes.columns(np.asarray(columns["purpose"], dtype=object))
        picks = step.picks(ctx, channel, ids, sizes.values.astype(np.float64), kind)
    columns = {**columns, "prob": np.ones(n), "pick_count": np.ones(n), INDEX: np.asarray(ids)}
    rows = {
        "o": ctx.skim_positions(columns[orig_col].astype(np.int64)),
        "p": ctx.skim_positions(columns[primary_dest].astype(np.int64)),
    }
    legs = []
    for leg, (name, row, varies) in enumerate((("od", "o", "dest"), ("dp", "p", "orig"))):
        pre = bound[name].preprocessor
        draws = ctx.random.normal(channel, ids, pre.n_random) if pre is not None and pre.n_random else None
        nests, forms = step.mode_utilities(
            ctx, model, bound[name], purpose, columns, n, leg, row, draws, alt_col, varies
        )
        legs.append(forms)
    rand = step.random(ctx, channel, ids)

    c = Columns(columns, alt_col, step.zones, small)
    c.update(od_logsum=Split.table(LOGSUMS[0]), dp_logsum=Split.table(LOGSUMS[1]))
    c["prob"] = c["pick_count"] = 1.0  # every zone is there once: no sampling to correct for
    if picks is not None:  # but for the small zones' shares of their big ones
        c["prob"] = by_kind("prob", kind, np.where(picks.shares > 0, picks.shares, 1.0), small)

    def s(accessor, name):
        a, b, period = SAMPLE_SKIMS[accessor]
        if "n" in (a, b):
            raise CantSplit(f"{accessor} in the destination utility")
        if "d" not in (a, b):  # between the stop's two fixed zones
            return Split.table(
                Table(
                    intern("skim between", name, period is not None, a, b),
                    row=split.PAIR,
                    small=step.by_small_zone(name),
                    fn=lambda env: env.between(name, env.period if period else None, a, b),
                )
            )
        return step.skim_table(name, period is not None, b if a == "d" else a, to_row=(a == "d"))

    fn, coefs, _ = choice_terms
    values = splitting(fn)(c, n, SimpleNamespace(size_terms=sizes), s)
    weight, least, rest = take_logsums(list(zip(coefs, values, strict=True)), n, 2)
    minutes, room = minutes_form(step, fit, n)
    return nests, legs, form(n, rest), minutes, rows, weight, room, rand, least, picks


def drawn(rand, i):
    """The random numbers of travellers `i`, as `Step.random` gives everyone's."""
    return (lambda travellers: rand(i[travellers])) if callable(rand) else rand[i]


def some(f, i):
    if f is None:
        return None
    if isinstance(f, (Picks, Lots)):
        return f.of(i)
    out = split.Form(len(i))
    out.const, out.slots = f.const[i], [(x[i], recipe) for x, recipe in f.slots]
    return out
