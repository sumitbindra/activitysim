# ActivitySim
# See full license in LICENSE.txt.
"""
Splits utility formulas into sums of (chooser number) x (zone table), by running them.

A model's formulas are run once with `Split` values in place of columns that depend on
the zone being chosen. A Split is a sum of terms

    number x chooser columns x zone table

where a zone table depends only on zones: a skim, a land use column, or something worked
out from them. Adding and multiplying keep that form. Anything else (clip, a comparison, a
lookup) is applied to the zone tables alone or, where choosers and zones mix inside it,
once for each distinct set of chooser values in it. A formula with more than MAX_PATTERNS
of those doesn't split, and CantSplit says so.

A table has a row for each zone that is fixed for a chooser (a home zone, say), so
choosers with the same home share it. A formula that mixes two such zones, such as the log
of the distance to a stop and onwards from there, has a row worked out for each chooser.
So has one that depends on the small zone (MAZ) that a chooser gets in each big one (TAZ),
in a model with two zone systems, or on the park and ride lot on the way to a zone.
"""
from __future__ import annotations

import hashlib
import itertools
import operator

import numpy as np
import pandas as pd

MAX_PATTERNS = 64
# more terms than this are added up where they go with the same chooser number (an "if"
# in an "if" doubles them)
MAX_TERMS = 8
# a coefficient at or below this rules the alternative out (specs use -999)
UNAVAILABLE = -500.0
HUGE = 1e8
# among the rows of a table: the small zones that were drawn for each chooser
PICKED = "(picked)"
# among the rows of a table: park and ride lots or, once they are chosen, each chooser's
# lots on the way to every zone
LOT = "(lot)"
# at the end of a row's name: small zones, where the name alone stands for their big ones
SMALL = " (small)"


class CantSplit(ValueError):
    """A model that the compiled loops of every_zone can't run."""


_ids: dict = {}
_new_ids = itertools.count()
# by chooser column: a function that gives the zones in it as a table, or None
own_zones: dict = {}


def intern(*key) -> int:
    """A small number standing for `key`, so that equal tables are recognized."""
    if key not in _ids:
        _ids[key] = next(_new_ids)
    return _ids[key]


def forget():
    """Start a model component: nothing of an earlier one is kept."""
    _ids.clear()
    own_zones.clear()


def fingerprint(x):
    """A key for a value that a formula uses, which no other value has."""
    if isinstance(x, Split):
        return "split", x.key()
    if isinstance(
        x, (np.ndarray, pd.Index, pd.Series, pd.api.extensions.ExtensionArray)
    ):
        hashed = pd.util.hash_pandas_object(
            pd.Series(x), index=isinstance(x, pd.Series)
        )
        return (
            type(x).__name__,
            hashlib.blake2b(hashed.to_numpy().tobytes(), digest_size=16).digest(),
        )
    if isinstance(x, dict):
        return "dict", tuple((fingerprint(k), fingerprint(v)) for k, v in x.items())
    if isinstance(x, (list, tuple, set, frozenset)):
        if any(isinstance(v, Split) for v in x):
            raise CantSplit("a list of values that depend on the zone being chosen")
        return type(x).__name__, tuple(fingerprint(v) for v in x)
    try:
        hash(x)
    except TypeError:
        raise CantSplit(f"a value of type {type(x).__name__}") from None
    # (the key keeps functions alive, so that no other one gets their place in memory)
    return type(x).__name__, x


class Table:
    """
    A zone table that is not worked out yet.

    `fn` (its `name`) gives it from other tables, or reads a skim or land use column.
    `rows` are the choosers' columns with the zones it has a row for: none if it depends
    only on the zone being chosen, and more than one if each chooser has a row. With PICKED
    or LOT among them, it depends on the small zones that were drawn for the chooser, or on
    their park and ride lots.
    """

    def __init__(self, key, fn, args=(), rows=(), name=None):
        self.key, self.fn, self.args, self.name = key, fn, args, name
        self.rows = joint(rows, *(a.rows for a in args if isinstance(a, (Table, Mix))))

    def values(self, env):
        if self.key not in env.done and self.rows == (PICKED,) and env.whole:
            # worked out once, for all zones on offer
            env.done[self.key] = self.values(env.whole)[0][env.picked]
        if self.key not in env.done and self.rows == (LOT,) and env.lots:
            env.done[self.key] = self.values(env.lots)
        if self.key not in env.done:
            args = [
                a.values(env) if isinstance(a, (Table, Mix)) else a for a in self.args
            ]
            with np.errstate(all="ignore"):
                env.done[self.key] = self.fn(env, *args)
        return env.done[self.key]


class Mix:
    """A number plus a weighted sum of tables."""

    def __init__(self, const, terms):
        self.const, self.terms = const, terms  # terms: [(weight, Table)]
        self.key = intern("mix", const, tuple((w, t.key) for w, t in terms))
        self.rows = joint(*(t.rows for _, t in terms))

    def values(self, env):
        if not self.terms:
            return self.const
        if self.const == 0 and len(self.terms) == 1 and self.terms[0][0] == 1:
            return self.terms[0][1].values(env)
        total = self.const
        for w, t in self.terms:
            total = total + (t.values(env) if w == 1 else float(w) * t.values(env))
        return total


def joint(*rows):
    """The rows of a table worked out from tables with these."""
    names = {r for some in rows for r in some}
    # (a small zone tells which big one it is in)
    return tuple(sorted(r for r in names if r + SMALL not in names))


class Env:
    """
    Where tables get their numbers.

    `rows` has the positions of the zones to work a table out for, by chooser column, and
    `periods` the time periods by chooser column. `whole` is where tables with a number for
    every zone on offer are kept, if choosers have some of these (`picked`) to choose among.
    `lots` is where tables of park and ride lots are kept that are the same for everyone.
    """

    def __init__(self, skims, rows, periods, count, whole=None, lots=None):
        self.skims, self.rows, self.periods, self.count = skims, rows, periods, count
        self.picked, self.whole, self.lots = rows.get(PICKED), whole, lots
        self.done = {}


class Term:
    __slots__ = ("w", "who", "table")

    def __init__(self, w, who=(), table=None):
        # who: ((key, column), ...), multiplied together
        self.w, self.who, self.table = w, who, table


# what pandas does to a column value by value
METHODS = set(
    """
    abs add apply astype between clip div divide eq fillna floordiv ge gt isin isna isnull
    le lt map mask mod mul multiply ne notna notnull pow radd rdiv replace rmul round rpow
    rsub rtruediv sub subtract truediv where
    """.split()
)


class Split(np.lib.mixins.NDArrayOperatorsMixin):
    __pandas_priority__ = 10000  # pandas leaves operators with a Split to it

    def __init__(self, terms, flag=False):
        self.terms = terms if len(terms) <= MAX_TERMS else gathered(terms)
        self.flag = flag  # whether it is a true/false value

    def __bool__(self):
        raise CantSplit("it tests a whole column as one true/false value")

    @staticmethod
    def column(key, values):
        values = np.asarray(values)
        return Split([Term(1.0, ((key, values),))], values.dtype.kind == "b")

    @staticmethod
    def single(value):
        """The same value for every chooser."""
        value = value[()] if isinstance(value, np.ndarray) else value
        if isinstance(value, str) or value is None:
            return Split.column(
                intern("single", value), np.asarray(value, dtype=object)
            )
        return Split([Term(float(value))], isinstance(value, (bool, np.bool_)))

    @staticmethod
    def table(table, flag=False):
        return Split([Term(1.0, (), table)], flag)

    def who_only(self):
        """Whether it doesn't depend on the zone being chosen."""
        return all(t.table is None for t in self.terms)

    def number(self):
        """The value as a plain column, if no zone table is in it."""
        if (
            len(self.terms) == 1
            and self.terms[0].w == 1
            and len(self.terms[0].who) == 1
        ):
            values = self.terms[0].who[0][1]
            return values != 0 if self.flag and values.dtype != bool else values
        total = 0.0
        for t in self.terms:
            total = total + t.w * product(t.who)
        return np.asarray(total) != 0 if self.flag else total

    def key(self):
        return intern(
            "split",
            tuple(
                (t.w, tuple(k for k, _ in t.who), t.table.key if t.table else None)
                for t in self.terms
            ),
        )

    @property
    def values(self):
        return self

    def to_numpy(self):
        return self

    def __getattr__(self, name):
        if name not in METHODS:
            raise AttributeError(f"{name} of a value that depends on the zone chosen")

        def method(*args, **kwargs):
            if name in ("isna", "isnull", "notna", "notnull"):
                return lift(name, getattr(pd, name), self)
            # what isn't a column of the choosers is part of the function
            fixed = {
                k: v
                for k, v in [*enumerate(args), *kwargs.items()]
                if not isinstance(v, Split)
            }
            own = [v for v in [*args, *kwargs.values()] if isinstance(v, Split)]

            def fn(x, *own):
                own = iter(own)
                a = [fixed[i] if i in fixed else next(own) for i in range(len(args))]
                k = {k: fixed[k] if k in fixed else next(own) for k in kwargs}
                return np.asarray(getattr(pd.Series(x), name)(*a, **k))

            return lift(("series", name, fingerprint(fixed)), fn, self, *own)

        return method

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        name = ufunc.__name__
        # as arrays compare: a number is not equal to a text
        ufunc = {"equal": operator.eq, "not_equal": operator.ne}.get(name, ufunc)
        a = inputs[0]
        if name == "multiply" and all(_numeric(x) for x in inputs):
            return Split(_multiply(*inputs))
        if name in ("divide", "true_divide") and np.isscalar(inputs[1]):
            return a * (1.0 / inputs[1])
        if all(not isinstance(x, Split) or x.who_only() for x in inputs):
            return lift(name, ufunc, *inputs)
        if name == "invert" and a.flag:
            return Split(
                [Term(1.0)] + [Term(-t.w, t.who, t.table) for t in a.terms], True
            )
        if name == "negative":
            return Split([Term(-t.w, t.who, t.table) for t in a.terms])
        if len(inputs) == 2 and all(
            isinstance(x, Split) or np.isscalar(x) for x in inputs
        ):
            b = inputs[1]
            both_flags = _flag(a) and _flag(b)
            if name in ("add", "subtract"):
                sign = 1.0 if name == "add" else -1.0
                return Split(
                    _terms(a) + [Term(sign * t.w, t.who, t.table) for t in _terms(b)]
                )
            if name in ("bitwise_or", "logical_or", "bitwise_and", "logical_and"):
                if _zones_only(a) and _zones_only(b):
                    # one table: apart, the pieces of a long chain of "or" are many
                    out = lift(
                        name,
                        lambda x, y: ufunc(np.asarray(x) != 0, np.asarray(y) != 0),
                        *inputs,
                    )
                    return Split(out.terms, True)
                if both_flags and name.endswith("and"):
                    return Split(_multiply(a, b), True)
                if both_flags:
                    less = [Term(-t.w, t.who, t.table) for t in _multiply(a, b)]
                    return Split(_terms(a) + _terms(b) + less, True)
            if name in ("divide", "true_divide") and len(b.terms) == 1:
                return a * lift("reciprocal", lambda x: 1.0 / x, b)
        return lift(name, ufunc, *inputs)

    def __array_function__(self, func, types_, args, kwargs):
        zones = any(isinstance(x, Split) and not x.who_only() for x in args)
        if func is np.where and len(args) == 3 and zones:
            return choose_values(*args)
        name = func.__name__, fingerprint(kwargs)
        return lift(name, lambda *x: func(*x, **kwargs), *args)


def gathered(terms):
    """The same sum, with one term per chooser number (and fixed zone)."""
    groups = {}
    for t in terms:
        who = t.who
        if len(who) > 1:  # conditions that never go together, or come to the same
            column = np.asarray(product(who), dtype=np.float64)
            if not column.any():
                continue
            digest = hashlib.blake2b(column.tobytes(), digest_size=16).digest()
            who = ((intern("column", digest), column),)
        key = tuple(k for k, _ in who), t.table and t.table.rows
        groups.setdefault(key, []).append(Term(t.w, who, t.table))
    out = []
    for group in groups.values():
        first = group[0]
        if len(group) == 1:
            out.append(first)
        elif first.table is None:
            out.append(Term(sum(t.w for t in group), first.who))
        else:
            weights = {}
            for t in group:
                w = weights.get(t.table.key, (0.0,))[0] + t.w
                weights[t.table.key] = w, t.table
            m = Mix(0.0, [x for x in weights.values() if x[0]])
            if m.terms:
                table = Table(intern("sum", m.key), lambda env, x: x, (m,), name="sum")
                out.append(Term(1.0, first.who, table))
    return out or [Term(0.0)]


def _numeric(x):
    if isinstance(x, Split):
        return all(
            np.asarray(v).dtype.kind in "biuf" for t in x.terms for _, v in t.who
        )
    return np.isscalar(x) and not isinstance(x, str)


def _flag(x):
    return x.flag if isinstance(x, Split) else isinstance(x, (bool, np.bool_))


def _zones_only(x):
    return isinstance(x, Split) and x.flag and not any(t.who for t in x.terms)


def _terms(x):
    return x.terms if isinstance(x, Split) else [Term(float(x))]


def product(who):
    if len(who) == 1:
        return who[0][1]
    total = 1.0
    for _, v in who:
        total = total * v
    return total


def _multiply(a, b):
    out = []
    for x in _terms(a):
        for y in _terms(b):
            if x.w * y.w == 0:
                continue
            if x.table is None or y.table is None:
                table = x.table or y.table
            else:
                key = intern("mul", *sorted((x.table.key, y.table.key)))
                table = Table(key, lambda env, p, q: p * q, (x.table, y.table))
            who = tuple(sorted(x.who + y.who, key=lambda p: p[0]))
            out.append(Term(x.w * y.w, who, table))
    return out or [Term(0.0)]


def choose_values(cond, a, b):
    """
    np.where.

    The side that isn't chosen may be no number at all (the log of a negative distance),
    so it can't just be multiplied by 0: it is left out zone by zone.
    """
    out = []
    for name, test, value in (
        ("true", lambda x: np.asarray(x) != 0, a),
        ("false", lambda x: np.asarray(x) == 0, b),
    ):
        for here in _terms(lift(name, test, cond)):
            for t in _terms(value):
                who = tuple(sorted(here.who + t.who, key=lambda p: p[0]))
                table = t.table
                if here.who and t.who and not np.isfinite(product(t.who)).all():
                    kept = np.where(product(here.who) != 0, product(t.who), 0.0)
                    who = ((intern("kept", tuple(k for k, _ in who)), kept),)
                if here.table is not None:
                    key = intern("if", here.table.key, t.table and t.table.key)
                    table = Table(key, _where_true, (here.table, t.table), name="if")
                out.append(Term(here.w * t.w, who, table))
    return Split(out, _flag(a) and _flag(b))


def _where_true(env, here, x):
    return np.where(here, 1.0 if x is None else x, 0.0)


def patterns(columns):
    """The distinct rows of some chooser columns, and which one each chooser has."""
    code = np.zeros(len(columns[0]), dtype=np.int64)
    values = np.empty((1, 0))
    for c in columns:
        own, of = np.unique(np.asarray(c).astype(np.float64), return_inverse=True)
        there = []
        if len(own) <= MAX_PATTERNS:
            code = code * len(own) + of
            there = np.flatnonzero(np.bincount(code, minlength=len(values) * len(own)))
        if not 0 < len(there) <= MAX_PATTERNS:
            raise CantSplit(
                f"it mixes choosers and zones in more than {MAX_PATTERNS} different ways"
            )
        values = np.column_stack([values[there // len(own)], own[there % len(own)]])
        code = np.searchsorted(there, code)
    return values, code


def _own_zones(x):
    """
    The choosers' own zones as tables, for a formula that compares them with others.

    Everyone with the same zone then shares a row, however many zones there are.
    """
    if not isinstance(x, Split):
        return x
    terms = []
    for t in x.terms:
        table = None
        if t.table is None and len(t.who) == 1:
            table = own_zones.get(t.who[0][0], lambda: None)()
        terms.append(t if table is None else Term(t.w, (), table))
    return Split(terms, x.flag)


def lift(name, fn, *args):
    """
    `fn` of values that may be Splits.

    It is applied to columns, to tables, or once per distinct pattern of chooser values.
    """
    splits = [a for a in args if isinstance(a, Split)]
    if any(isinstance(a, (np.ndarray, pd.Series, pd.Index)) and a.ndim for a in args):
        raise CantSplit("it brings in a column of its own")
    if all(a.who_only() for a in splits):
        keys = tuple(fingerprint(a) for a in args)
        numbers = [a.number() if isinstance(a, Split) else a for a in args]
        if splits and all(np.ndim(x) == 0 for x in numbers):  # the same for everyone
            value = np.ravel(
                fn(
                    *(
                        np.atleast_1d(x) if isinstance(a, Split) else x
                        for a, x in zip(args, numbers)
                    )
                )
            )
            return Split.single(value[0])
        value = fn(*numbers)
        if np.ndim(value):
            return Split.column(intern("fn", name, keys), value)
        return Split.single(value)
    keys = tuple(fingerprint(a) for a in args)
    who = {tuple(k for k, _ in t.who): t.who for a in splits for t in a.terms if t.who}
    names = list(who)
    out = []
    among = None  # the choosers with a zone table in it, None for all
    if names and all(t.who for a in splits for t in a.terms if t.table is not None):
        with_table = [
            np.abs(product(t.who))
            for a in splits
            for t in a.terms
            if t.table is not None
        ]
        with_table = sum(with_table) != 0
        if not with_table.all():
            among, plain = np.flatnonzero(with_table), np.flatnonzero(~with_table)
            column = np.zeros(len(with_table))
            column[plain] = fn(*(_of(a, plain) for a in args))
            out.append(Term(1.0, ((intern("plain", name, keys), column),)))
            if not len(among):
                return Split(out, _yes_or_no(name))
    values, code = np.empty((1, 0)), None
    if names:
        columns = [product(who[n]) for n in names]
        try:
            values, part = patterns(
                columns if among is None else [c[among] for c in columns]
            )
        except CantSplit:
            swapped = [_own_zones(a) for a in args]
            if any(fingerprint(a) != k for a, k in zip(swapped, keys)):
                return lift(name, fn, *swapped)
            tables = [t.table for a in splits for t in a.terms if t.table is not None]
            if among is not None or any(set(t.rows) - {PICKED} for t in tables):
                raise
            return by_kind_of_zone(name, fn, args, keys)
        code = part
        if among is not None:
            code = np.full(len(columns[0]), -1)
            code[among] = part
    for j, row in enumerate(values):
        at = dict(zip(names, row))
        mixes = []
        for a in args:
            if not isinstance(a, Split):
                mixes.append(a)
                continue
            const, tables = 0.0, []
            for t in a.terms:
                w = t.w * (at[tuple(k for k, _ in t.who)] if t.who else 1.0)
                if t.table is None:
                    const += w
                elif w:
                    tables.append((w, t.table))
            mixes.append(Mix(const, tables))
        key = tuple(m.key if isinstance(m, Mix) else fingerprint(m) for m in mixes)
        table = Table(
            intern("fn", name, key),
            lambda env, *x: _flat(fn, x),
            tuple(mixes),
            name=name,
        )
        mine = ((intern("is", tuple(names), tuple(row)), code == j),) if names else ()
        out.append(Term(1.0, mine, table))
    return Split(out, _yes_or_no(name))


def _of(a, choosers):
    """The value for some choosers, who have no zone table in it."""
    if not isinstance(a, Split):
        return a
    total = np.zeros(len(choosers))
    for t in a.terms:
        if t.table is None:
            total = total + t.w * product([(k, v[choosers]) for k, v in t.who])
    return total


def by_kind_of_zone(name, fn, args, keys):
    """
    The other way round, for a formula with too many kinds of choosers.

    It is worked out once per kind of zone, if its zone tables are land use columns with
    few distinct values (a random wait that depends on how dense the zone is, say).
    """
    env = Env(None, {}, {}, 1)
    splits = [a for a in args if isinstance(a, Split)]
    tables = {t.table.key: t.table for a in splits for t in a.terms if t.table}
    values, code = patterns([np.ravel(t.values(env)) for t in tables.values()])
    out = []
    for j, row in enumerate(values):
        at = dict(zip(tables, row))
        column = fn(
            *(
                sum(
                    t.w * product(t.who) * (at[t.table.key] if t.table else 1.0)
                    for t in a.terms
                )
                if isinstance(a, Split)
                else a
                for a in args
            )
        )
        zones = Table(
            intern("zones where", tuple(tables), tuple(row)),
            lambda env, mine=(code == j): mine[env.picked],
            rows=joint(*(t.rows for t in tables.values())),
        )
        if np.ndim(column) == 0 or np.all(column == column[0]):
            out.append(Term(float(np.ravel(column)[0]), (), zones))
        else:
            who = ((intern("with zones", name, keys, tuple(row)), column),)
            out.append(Term(1.0, who, zones))
    return Split(out, _yes_or_no(name))


BOOLEAN = set(
    """
    equal not_equal less less_equal greater greater_equal isnan isfinite isinf
    eq ne lt le gt ge between isin isna isnull notna notnull
    """.split()
)


def _yes_or_no(name):
    """Whether a function gives true/false values."""
    if isinstance(name, tuple):
        name = name[1] if name[0] == "series" else name[0]
    return name in BOOLEAN


def _flat(fn, args):
    """fn on one-dimensional arrays, as pandas expects them."""
    arrays = [a for a in args if isinstance(a, np.ndarray)]
    shape = np.broadcast_shapes(*(a.shape for a in arrays))
    out = np.asarray(
        fn(
            *(
                np.broadcast_to(a, shape).ravel() if isinstance(a, np.ndarray) else a
                for a in args
            )
        )
    )
    return out.reshape(shape) if out.size == np.prod(shape) else out


# ---------------------------------------------------------------------------------------
# one utility, ready for the compiled loops


class Form:
    """
    const + sum of (chooser number) x (table row): one utility for some choosers.

    `slots` holds (chooser numbers, recipe). A recipe is (weights and tables to add up,
    table of zones that are ruled out or None, what they get).
    """

    def __init__(self, n):
        self.const, self.slots = np.zeros(n), []

    def of(self, i):
        """The same for choosers `i`."""
        out = Form(0)
        out.const = self.const[i]
        out.slots = [(x[i], recipe) for x, recipe in self.slots]
        return out


def form(n, terms, scale=1.0, rules=True) -> Form:
    """
    Add up [(coefficient, value)] and multiply by `scale`.

    Tables that always go with the same chooser number are added into one. Zones ruled out
    by a very low coefficient are written into the first table as an endless utility, unless
    `rules` is False.
    """
    out, groups, ruling = Form(n), {}, []
    for coef, value in terms:
        if rules and coef <= UNAVAILABLE:
            if isinstance(value, Split) and value.flag and value.who_only():
                out.const[np.broadcast_to(value.number(), n)] = -np.inf
            else:
                ruling.append(value)
            continue
        for t in _terms(value):
            w = coef * t.w * scale
            if t.table is None:
                out.const += (w * product(t.who)).astype(float) if t.who else w
            elif w:
                key = tuple(k for k, _ in t.who), t.table.rows
                groups.setdefault(key, (t.who, []))[1].append((w, t.table))
    # land use columns join a table with rows that goes with the same chooser number
    for key in [k for k in groups if not k[1]]:
        others = [k for k in groups if k[0] == key[0] and k[1]]
        if others:
            groups[min(others, key=lambda k: len(k[1]))][1].extend(groups.pop(key)[1])
    masks = _ruled_out(out.const, ruling)
    alive = np.isfinite(out.const)
    for who, tables in groups.values():
        first = tables[0][0]
        x = np.broadcast_to(first * product(who) if who else first, (n,))
        x = x.astype(np.float64) * alive
        # (rounded, so that it is the same for purposes that only differ by rounding)
        recipe = tuple((float(f"{w / first:.10g}"), t) for w, t in tables)
        rows = joint(*(t.rows for _, t in recipe))
        for key in list(masks):
            # this group can carry the mask if it has a number of one sign for all who
            # need it
            mask, needed = masks[key]
            mine = needed & alive
            if not mine.any():
                del masks[key]
            elif mask.rows in ((), rows) and (
                np.all(x[mine] > 0) or np.all(x[mine] < 0)
            ):
                sign = -np.sign(x[mine][0])
                out.slots.append((np.where(mine, x, 0.0), (recipe, mask, sign)))
                x = np.where(mine, 0.0, x)
                del masks[key]
        if x.any():
            out.slots.append((x, (recipe, None, 0.0)))
    for mask, needed in masks.values():
        out.slots.append((np.where(needed & alive, 1.0, 0.0), ((), mask, -1.0)))
    return out


def _ruled_out(const, rules):
    """
    {key: (table of the zones ruled out, the choosers it is for)}.

    `const` becomes endless for choosers with no zone left.
    """
    alive, out = np.flatnonzero(np.isfinite(const)), {}

    def cases(terms):  # the choosers' distinct ones
        who = {tuple(k for k, _ in t.who): t.who for t in terms if t.who}
        if not who:
            return terms, who, np.empty((1, 0)), np.zeros(len(alive), int)
        return terms, who, *patterns([product(w)[alive] for w in who.values()])

    if not rules or not len(alive):
        return out
    try:
        todo = [cases([t for value in rules for t in _terms(value)])]
    except CantSplit:  # too many together: rule by rule
        if not all(_flag(value) for value in rules):
            raise
        todo = [cases(_terms(value)) for value in rules]
    for terms, who, values, code in todo:
        for j, row in enumerate(values):
            at = dict(zip(who, row))
            always, tables = 0.0, []
            for t in terms:
                w = t.w * (at[tuple(k for k, _ in t.who)] if t.who else 1.0)
                if t.table is None:
                    always += w
                elif w:
                    tables.append((w, t.table))
            if always > 0.5 and not any(w < 0 for w, _ in tables):
                const[alive[code == j]] = -np.inf
            elif tables:
                m = Mix(always, tables)
                table = Table(intern("out", m.key), lambda env, x: x > 0.5, (m,))
                _, needed = out.setdefault(m.key, (table, np.zeros(len(const), bool)))
                needed[alive[code == j]] = True
    return out


def recipe_key(recipe):
    tables, mask, fill = recipe
    return tuple((w, t.key) for w, t in tables), mask.key if mask else None, fill


def recipe_rows(recipe):
    tables, mask, _ = recipe
    return joint(*(t.rows for _, t in tables), mask.rows if mask else ())


def for_each_chooser(recipe):
    """Whether choosers can't share the rows of a recipe's table."""
    rows = recipe_rows(recipe)
    return len(rows) > 1 or rows in ((PICKED,), (LOT,))


def cook(recipe, env, n, needed=slice(None)):
    """
    Work out a recipe's table for the zones (or choosers) in env.rows.

    Returns it, and which rows have a zone left. `needed` are the rows that somebody
    reads; the others may not be numbers.
    """
    tables, mask, fill = recipe
    shape = env.count, n
    total = np.zeros(shape, np.float32)
    for w, t in tables:
        total += t.values(env) if w == 1 else w * t.values(env)
    left = np.ones(env.count, dtype=bool)
    if mask is not None:
        gone = np.broadcast_to(mask.values(env), shape)
        total[gone] = fill * HUGE
        left = ~gone.all(axis=1)
    if np.isnan(total[needed]).any():
        # (the compiled loops would take such a zone as impossible, without a word)
        raise CantSplit("a utility formula gives no number (NaN) for some zones")
    return total, left
