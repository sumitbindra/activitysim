"""Splits a model's utility formulas into (traveller number) x (zone table) sums, by running them.

The formulas are ActivitySim's, as asim_core generates them: Python functions of columns `c`, skims `s`, land use `t`,
random draws `r` and coefficients `k`. They are run once with `Split` values in place of columns: sums of

    number x traveller columns x zone table

where a zone table depends only on zones (a skim, a land use column, or something worked out from them). Adding and
multiplying keep that form. Anything else (clip, a comparison, a lookup) is applied to the zone tables alone, or, where
travellers and zones mix inside it, once for each distinct set of traveller values in it. More than MAX_PATTERNS of
those means the formula doesn't split, and `CantSplit` says so.

A formula that mixes both ends of a stop's way (the log of the distance there and onwards) has no table with a row per
zone: its row is worked out for each traveller (PAIR). So is one that depends on the park-and-ride lot a traveller would
use for each zone (`lot`, lots.py).
"""

import ast
import hashlib
import operator
import types

import numpy as np

from ..spec.fallback import _PLANS
from ..spec.translate import parse_pandas_query

MAX_PATTERNS = 64
MAX_TERMS = 8  # more are added up where they go with the same traveller number (an `if` in an `if` doubles them)
PAIR = "op"  # the row of a table that depends on both zones fixed for a traveller, 'o' and 'p'
UNAVAILABLE = -500.0  # a coefficient at or below this rules the alternative out (specs use -999)


class CantSplit(ValueError):
    """Not a NotImplementedError: asim_core would run such a step with 1.x's code, over every zone, for days."""


_ids: dict = {}


def intern(*key) -> int:
    """A small number standing for `key`, so that equal formulas are recognised wherever they come up."""
    return _ids.setdefault(key, len(_ids))


def joint_row(rows):
    """The row of a table made of tables with these rows."""
    rows = {r for r in rows if r}
    return PAIR if len(rows) > 1 else rows.pop() if rows else None


class Table:
    """A zone table not worked out yet: `fn` (its `name`) of other tables, or a skim or land use column. `row` names the
    zone that is fixed for a traveller ('o' or 'p', or PAIR); None: the table only depends on the zone being chosen.
    `small`, in two-zone models: it is by small zone (land use, distances between small zones), not by big one. `lot`:
    it
    depends on the park-and-ride lot (lots.py)."""

    def __init__(self, key, fn, args=(), row=None, name=None, small=False, lot=False):
        self.key, self.fn, self.args, self.name = key, fn, args, name
        tables = [a for a in args if isinstance(a, (Table, Mix))]
        self.row = joint_row([row, *(a.row for a in tables)])
        self.small = small or any(a.small for a in tables)
        self.lot = lot or any(a.lot for a in tables)

    def values(self, env):
        if self.key not in env.done:
            with np.errstate(all="ignore"):
                values = self.fn(env, *[a.values(env) if isinstance(a, (Table, Mix)) else a for a in self.args])
            if env.at is not None and self.row is None and not self.args and not self.lot:
                values = np.asarray(values)[env.at]
            env.done[self.key] = values
        return env.done[self.key]


class Mix:
    """A number plus a weighted sum of tables."""

    def __init__(self, const, terms):
        self.const, self.terms = const, terms  # terms: [(weight, Table)]
        self.key = intern("mix", const, tuple((w, t.key) for w, t in terms))
        self.row = joint_row(t.row for _, t in terms)
        self.small, self.lot = any(t.small for _, t in terms), any(t.lot for _, t in terms)

    def values(self, env):
        if not self.terms:
            return self.const
        if self.const == 0 and len(self.terms) == 1 and self.terms[0][0] == 1:
            return self.terms[0][1].values(env)
        total = self.const
        for w, t in self.terms:
            total = total + (t.values(env) if w == 1 else float(w) * t.values(env))
        return total


class Env:
    """Where tables get their numbers: `skims` (tables.Skims), `rows` the zones worked out, or for PAIR tables {'o': the
    travellers' zones, 'p': ...}; `n` zones across. `at`: each traveller's own zones across (tables.Picks). `lots`:
    their park-and-ride lots (lots.Drawn)."""

    def __init__(self, skims, period, rows, n, at=None, lots=None):
        self.skims, self.period, self.n, self.done, self.rows, self.at = skims, period, n, {}, rows, at
        self.lots = lots
        self.count = len(rows["o"] if isinstance(rows, dict) else rows)
        if not isinstance(rows, dict) and rows[-1] - rows[0] + 1 == len(rows):
            self.rows = slice(rows[0], rows[-1] + 1)  # (a slice reads the skim without copying it)

    def skim(self, name, period, row, to_row):
        """The skim from each of the rows' zones to every zone, or (`to_row`) the other way round."""
        return self.skims.rows(name, period, self.rows[row] if isinstance(self.rows, dict) else self.rows, to_row)

    def between(self, name, period, a, b):
        """The skim between the travellers' own two zones: one number for all zones on offer."""
        return self.skims.pairs(name, period, self.rows[a], self.rows[b])[:, None]


class Term:
    __slots__ = ("w", "who", "table")

    def __init__(self, w, who=(), table=None):
        self.w, self.who, self.table = w, who, table  # who: ((key, column), ...), multiplied together


class Split(np.lib.mixins.NDArrayOperatorsMixin):
    ndim = 1  # what asim_core's helpers ask before treating a value as a single number

    def __init__(self, terms, flag=False):
        self.terms, self.flag = (
            terms if len(terms) <= MAX_TERMS else gathered(terms),
            flag,
        )  # flag: True where the value is a true/false one

    def __bool__(self):  # `x and y`, `if x`: Python would take any object as true
        raise CantSplit("a formula tests a whole column as one true/false value")

    @staticmethod
    def column(key, values):
        values = np.asarray(values)
        return Split([Term(1.0, ((key, values),))], values.dtype.kind == "b")

    @staticmethod
    def single(value):
        """The same value for everyone."""
        value = value[()] if isinstance(value, np.ndarray) else value
        if isinstance(value, str) or value is None:
            return Split.column(intern("single", value), np.asarray(value, dtype=object))
        return Split([Term(float(value))], isinstance(value, (bool, np.bool_)))

    @staticmethod
    def table(table, flag=False):
        return Split([Term(1.0, (), table)], flag)

    def who_only(self):
        return all(t.table is None for t in self.terms)

    def number(self):
        """The value as a plain column (only if no zone table is in it)."""
        if len(self.terms) == 1 and self.terms[0].w == 1.0 and len(self.terms[0].who) == 1:
            values = self.terms[0].who[0][1]
            return values != 0 if self.flag and values.dtype != bool else values
        total = 0.0
        for t in self.terms:
            total = total + t.w * _product(t.who)
        return np.asarray(total) != 0 if self.flag else total

    def key(self):
        return intern(
            "split", tuple((t.w, tuple(k for k, _ in t.who), t.table.key if t.table else None) for t in self.terms)
        )

    def astype(self, dtype):
        return lift(("astype", str(dtype)), lambda x: np.asarray(x).astype(dtype), self)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        name = ufunc.__name__
        # as arrays compare: a number is not equal to a text (the ufunc itself has no such comparison)
        ufunc = {"equal": operator.eq, "not_equal": operator.ne}.get(name, ufunc)
        a = inputs[0]
        if name == "multiply" and all(_numeric(x) for x in inputs):
            return Split(_multiply(*inputs))
        if name in ("divide", "true_divide") and not isinstance(inputs[1], Split):
            return a * (1.0 / inputs[1])
        if all(not isinstance(x, Split) or x.who_only() for x in inputs):
            return lift(name, ufunc, *inputs)
        if name == "invert" and a.flag:
            return Split([Term(1.0)] + [Term(-t.w, t.who, t.table) for t in a.terms], True)
        if name == "negative":
            return Split([Term(-t.w, t.who, t.table) for t in a.terms])
        if len(inputs) == 2:
            b = inputs[1]
            if name in ("add", "subtract"):
                sign = 1.0 if name == "add" else -1.0
                return Split(_terms(a) + [Term(sign * t.w, t.who, t.table) for t in _terms(b)])
            if name in ("bitwise_or", "logical_or", "bitwise_and", "logical_and") and _zones_only(a) and _zones_only(b):
                # one table: apart, the pieces of a long chain of "or" are many
                both = lift(name, lambda x, y: ufunc(np.asarray(x) != 0, np.asarray(y) != 0), *inputs)
                return Split(both.terms, True)
            if name in ("bitwise_and", "logical_and") and _flag(a) and _flag(b):
                return Split(_multiply(a, b), True)
            if name in ("bitwise_or", "logical_or") and _flag(a) and _flag(b):
                return Split(_terms(a) + _terms(b) + [Term(-t.w, t.who, t.table) for t in _multiply(a, b)], True)
            if name in ("divide", "true_divide") and len(b.terms) == 1:
                return a * lift("reciprocal", lambda x: 1.0 / x, b)
        return lift(name, ufunc, *inputs)

    def __array_function__(self, func, types_, args, kwargs):
        if func is np.where and len(args) == 3 and not all(not isinstance(x, Split) or x.who_only() for x in args):
            return choose_values(*args)
        return lift((func.__name__, repr(sorted(kwargs.items()))), lambda *x: func(*x, **kwargs), *args)


def gathered(terms):
    """The same sum, one term per traveller number (and fixed zone, so that no table has more rows than it needs)."""
    groups = {}
    for t in terms:
        who = t.who
        if len(who) > 1:  # conditions that never go together, or that come to the same
            column = np.asarray(_product(who), dtype=np.float64)
            if not column.any():
                continue
            who = ((intern("column", hashlib.blake2b(column.tobytes(), digest_size=16).digest()), column),)
        key = tuple(k for k, _ in who), t.table and (t.table.row, t.table.small, t.table.lot)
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
                weights[t.table.key] = weights.get(t.table.key, (0.0,))[0] + t.w, t.table
            m = Mix(0.0, [x for x in weights.values() if x[0]])
            if m.terms:
                out.append(Term(1.0, first.who, Table(intern("sum", m.key), lambda env, x: x, (m,), name="sum")))
    return out or [Term(0.0)]


def _numeric(x):
    return not isinstance(x, Split) or all(np.asarray(v).dtype.kind in "biuf" for t in x.terms for _, v in t.who)


def _flag(x):
    return x.flag if isinstance(x, Split) else isinstance(x, (bool, np.bool_))


def _zones_only(x):
    return isinstance(x, Split) and x.flag and not any(t.who for t in x.terms)


def _terms(x):
    return x.terms if isinstance(x, Split) else [Term(float(x))]


def _product(who):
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
                table = Table(
                    intern("mul", *sorted((x.table.key, y.table.key))), lambda env, p, q: p * q, (x.table, y.table)
                )
            out.append(Term(x.w * y.w, tuple(sorted(x.who + y.who, key=lambda p: p[0])), table))
    return out or [Term(0.0)]


def choose_values(cond, a, b):
    """np.where. The side not chosen may be no number at all (the log of a negative distance), so it can't just be
    multiplied by 0: it is left out zone by zone."""
    flag = _flag(a) and _flag(b)
    if not isinstance(a, Split) and not isinstance(b, Split):
        return Split((cond * a + ~cond * b).terms, flag)
    out = []
    for name, test, value in (("true", lambda x: np.asarray(x) != 0, a), ("false", lambda x: np.asarray(x) == 0, b)):
        for here in lift(name, test, cond).terms:
            for t in _terms(value):
                who, table = tuple(sorted(here.who + t.who, key=lambda p: p[0])), t.table
                if here.who and t.who and not np.isfinite(_product(t.who)).all():
                    kept = np.where(_product(here.who) != 0, _product(t.who), 0.0)
                    who = ((intern("kept", tuple(k for k, _ in who)), kept),)
                if here.table is not None:
                    table = Table(
                        intern("if", here.table.key, t.table and t.table.key),
                        _where_true,
                        (here.table, t.table),
                        name="if",
                    )
                out.append(Term(here.w * t.w, who, table))
    return Split(out, flag)


def _where_true(env, here, x):
    return np.where(here, 1.0 if x is None else x, 0.0)


def patterns(columns):
    """The distinct rows of some traveller columns, and which one each traveller has."""
    code, values = np.zeros(len(columns[0]), dtype=np.int64), np.empty((1, 0))
    for c in columns:
        c = np.asarray(c)
        if c.dtype == bool:
            own, of = np.array([0.0, 1.0]), c.astype(np.int64)
        else:
            own, of = np.unique(c.astype(np.float64), return_inverse=True)
        code = code * len(own) + of
        if len(own) <= MAX_PATTERNS:
            there = np.flatnonzero(np.bincount(code, minlength=len(values) * len(own)))
        if len(own) > MAX_PATTERNS or len(there) > MAX_PATTERNS:
            raise CantSplit(f"a formula mixes travellers and zones in more than {MAX_PATTERNS} different ways")
        values = np.column_stack([values[there // len(own)], own[there % len(own)]])
        code = np.searchsorted(there, code)
    return values, code


def lift(name, fn, *args):
    """`fn` of values that may be Splits: applied to columns, to tables, or once per distinct traveller pattern."""
    splits = [a for a in args if isinstance(a, Split)]
    if any(isinstance(a, np.ndarray) and a.ndim for a in args):
        raise CantSplit("a formula brings in a column of its own")
    keys = tuple(a.key() if isinstance(a, Split) else repr(a) for a in args)
    if all(a.who_only() for a in splits):
        numbers = [a.number() if isinstance(a, Split) else a for a in args]
        if splits and all(np.ndim(x) == 0 for x in numbers):  # the same for everyone: helpers expect a column, of one
            value = fn(*[np.atleast_1d(x) if isinstance(a, Split) else x for a, x in zip(args, numbers, strict=True)])
            return Split.single(np.ravel(value)[0] if np.size(value) == 1 else value)
        value = fn(*numbers)
        return Split.column(intern("fn", name, keys), value) if np.ndim(value) else Split.single(value)
    who = {}
    for a in splits:
        for t in a.terms:
            if t.who:
                who[tuple(k for k, _ in t.who)] = t.who
    names = list(who)
    out, among = [], None  # among: the travellers with a zone table in it, None for all
    if names and all(t.who for a in splits for t in a.terms if t.table is not None):
        with_table = sum(np.abs(_product(t.who)) for a in splits for t in a.terms if t.table is not None) != 0
        if not with_table.all():
            among, plain = np.flatnonzero(with_table), np.flatnonzero(~with_table)
            numbers = [
                sum(
                    (t.w * _product([(k, v[plain]) for k, v in t.who]) for t in a.terms if t.table is None),
                    np.zeros(len(plain)),
                )
                if isinstance(a, Split)
                else a
                for a in args
            ]
            column = np.zeros(len(with_table))
            column[plain] = fn(*numbers)
            out.append(Term(1.0, ((intern("plain", name, keys), column),)))
            if not len(among):
                return Split(out, _yes_or_no(name))
    if names:
        columns = [_product(who[n]) for n in names]
        try:
            values, part = patterns(columns if among is None else [c[among] for c in columns])
        except CantSplit:
            tables = [t.table for a in splits for t in a.terms if t.table is not None]
            if among is not None or any(t.row or t.lot for t in tables):
                raise
            return by_zone_kind(name, fn, args, keys)
        code = part
        if among is not None:
            code = np.full(len(columns[0]), -1)
            code[among] = part
    else:
        values, code = np.empty((1, 0)), None
    for j, row in enumerate(values):
        at = dict(zip(names, row, strict=False))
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
        key = intern("fn", name, tuple(m.key if isinstance(m, Mix) else repr(m) for m in mixes))
        table = Table(key, lambda env, *x: _flat(fn, x), tuple(mixes), name=name)
        out.append(Term(1.0, ((intern("is", tuple(names), tuple(row)), code == j),) if names else (), table))
    return Split(out, _yes_or_no(name))


def by_zone_kind(name, fn, args, keys):
    """The other way round, for a formula with too many kinds of travellers: once per kind of zone, if its zone tables
    are land use columns with few distinct values (a random wait that depends on how dense the zone is)."""
    env = Env(None, None, np.zeros(1, int), None)
    tables = {t.table.key: t.table for a in args if isinstance(a, Split) for t in a.terms if t.table is not None}
    values, code = patterns([t.values(env) for t in tables.values()])
    out = []
    for j, row in enumerate(values):
        at = dict(zip(tables, row, strict=False))
        column = fn(
            *[
                sum(t.w * _product(t.who) * (1.0 if t.table is None else at[t.table.key]) for t in a.terms)
                if isinstance(a, Split)
                else a
                for a in args
            ]
        )
        small = any(t.small for t in tables.values())
        zones = Table(intern("zones where", tuple(tables), tuple(row)), lambda env, mine=(code == j): mine, small=small)
        if np.ndim(column) == 0 or np.all(column == column[0]):  # the travellers don't matter after all
            out.append(Term(float(np.ravel(column)[0]), (), zones))
        else:
            out.append(Term(1.0, ((intern("with zones", name, keys, tuple(row)), column),), zones))
    return Split(out, _yes_or_no(name))


BOOLEAN = {"equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "isin", "isnan", "_isnull"}


def _yes_or_no(name):
    """Whether the function gives true/false values: `name` is its name, or a tuple of that and its options."""
    return (name[0] if isinstance(name, tuple) else name) in BOOLEAN


def _flat(fn, args):
    """fn on one-dimensional arrays, as the formulas' helpers expect."""
    shape = np.broadcast_shapes(*[np.shape(a) for a in args if isinstance(a, np.ndarray)])
    out = np.asarray(fn(*[np.broadcast_to(a, shape).ravel() if isinstance(a, np.ndarray) else a for a in args]))
    return out.reshape(shape) if out.size == np.prod(shape) else out


class _Operators(ast.NodeTransformer):
    """A plain-style formula, as pandas reads it, in operators Splits have: `and` as &, `a < b < c` as two tests."""

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        out = node.values[0]
        for value in node.values[1:]:
            out = ast.BinOp(out, ast.BitAnd() if isinstance(node.op, ast.And) else ast.BitOr(), value)
        return out

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        return ast.UnaryOp(ast.Invert(), node.operand) if isinstance(node.op, ast.Not) else node

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        sides, out = [node.left, *node.comparators], None
        for a, op, b in zip(sides, node.ops, sides[1:], strict=False):
            if isinstance(op, (ast.In, ast.NotIn, ast.Is, ast.IsNot)):
                raise CantSplit("a plain formula with 'in' or 'is' that mixes travellers and zones")
            test = ast.Compare(a, [op], [b])
            out = test if out is None else ast.BinOp(out, ast.BitAnd(), test)
        return out


def plain_formula(helper, text, names):
    """asim_core's _pandas_eval with Splits among the columns `names`. On travellers' columns alone, pandas does it."""
    if all(not isinstance(v, Split) or v.who_only() for v in names.values()):
        return lift(
            ("_pandas_eval", text, tuple(names)),
            lambda *x: helper(text, dict(zip(names, x, strict=True))),
            *names.values(),
        )
    tree = _Operators().visit(parse_pandas_query(text))
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    if any(not isinstance(getattr(np, name, None), np.ufunc) for name in called):
        raise CantSplit(f"the formula {text!r} calls {sorted(called)}")
    code = compile(ast.fix_missing_locations(ast.Expression(tree)), "<plain formula>", "eval")
    return eval(code, {"__builtins__": {}, **{name: getattr(np, name) for name in called}}, dict(names))


def pandas_formula(helper, i, c, v, s, t, n, k=None):
    """A formula asim_core leaves to pandas (spec/fallback.py): fine if it reads nothing of the zone being chosen."""
    plan = _PLANS[i]
    if plan.skims or plan.df_columns is None:
        raise CantSplit("a formula evaluated with pandas reads skims, or the whole table")
    keys = []

    def plain(x):
        if isinstance(x, Split) and not x.who_only():
            raise CantSplit("a formula evaluated with pandas depends on the zone being chosen")
        keys.append(x.key() if isinstance(x, Split) else repr(x))
        return x.number() if isinstance(x, Split) else x

    columns = {x: plain(c[x]) for x in plan.df_columns}
    value = helper(i, columns, {x: plain(v[x]) for x in plan.earlier}, s, t.tables, n, k)
    if isinstance(value, dict):
        raise CantSplit("a formula evaluated with pandas gives several columns")
    return Split.column(intern("pandas", i, tuple(keys)), value) if np.ndim(value) else Split.single(value)


def splitting(fn):
    """The generated function with its helpers taking Splits too."""

    def wrap(name, helper):
        def call(*args, **kwargs):
            if name == "_full" and not isinstance(args[0], Split) and np.ndim(args[0]) == 0:
                return Split.single(args[0])
            if name == "_pandas_eval":
                return plain_formula(helper, *args)
            if name == "_eval_1x":
                return pandas_formula(helper, *args)
            if not any(isinstance(a, Split) for a in args):
                return helper(*args, **kwargs)
            if name == "_full" or (name == "_clip" and args[1] is None and args[2] is None):
                return args[0]
            if name == "_textop":
                a, b, op = args
                return a + b if op == "+" else a & b if op == "&" else a | b
            return lift((name, repr(sorted(kwargs.items()))), lambda *x: helper(*x, **kwargs), *args)

        return call

    names = set(fn.__code__.co_names)
    helpers = {k: wrap(k, v) for k, v in fn.__globals__.items() if k in names and k.startswith("_") and callable(v)}
    return types.FunctionType(fn.__code__, {**fn.__globals__, **helpers}, fn.__name__, fn.__defaults__, fn.__closure__)


# --------------------------------------------------------------------------- one utility, ready for the kernel


class Form:
    """const + sum of (traveller number) x (table row): one alternative's utility for some travellers. `slots` holds
    (traveller numbers, recipe); a recipe is (weights and tables to add up, table of zones ruled out or None, fill)."""

    def __init__(self, n):
        self.const, self.slots = np.zeros(n), []


def form(n, terms, scale=1.0, rules=True) -> Form:
    """`terms`: [(coefficient, value)], added up and multiplied by `scale`. Tables that always go with the same
    traveller number are added into one. Zones ruled out are written into the first table as an endless utility (without
    `rules`, a coefficient like that is a number as any other)."""
    out, groups, ruling = Form(n), {}, []
    for coef, value in terms:
        if rules and coef <= UNAVAILABLE:
            if isinstance(value, Split) and value.flag and value.who_only():  # a rule about the traveller alone
                out.const[np.broadcast_to(value.number(), n)] = -np.inf
            else:
                ruling.append(value)
            continue
        for t in _terms(value):
            w = coef * t.w * scale
            if t.table is None:
                out.const += w * _product(t.who)
            elif w:
                kind = t.table.row, t.table.small, t.table.lot
                g = groups.setdefault((tuple(k for k, _ in t.who), *kind), (t.who, []))
                g[1].append((w, t.table))
    # land use columns join a zone pair table that goes with them (not a big zones' table, if they are by small zone)
    for key in [k for k in groups if k[1] is None]:
        others = (k for k in groups if k[0] == key[0] and k[1] and k[2] >= key[2] and k[3] == key[3])
        other = min(others, key=lambda k: (k[1] == PAIR, k[2]), default=None)
        if other:
            groups[other][1].extend(groups.pop(key)[1])
    masks = _ruled_out(out.const, ruling)
    alive = np.isfinite(out.const)
    left = {id(m): m for m, _ in masks}
    who_has = {id(m): has for m, has in masks}

    def ruled(m):
        return who_has[id(m)] & alive

    for who_, tables in groups.values():
        first = tables[0][0]
        x = np.broadcast_to(first * _product(who_), (n,)).astype(np.float64) * alive
        recipe = tuple(
            (float(f"{w / first:.10g}"), t) for w, t in tables
        )  # (the same for purposes that only differ by rounding)
        for m in list(
            left.values()
        ):  # this group can carry the mask if it has a number of one sign for all who need it
            mine = ruled(m)
            if not mine.any():
                del left[id(m)]
            elif (
                m.row in (None, _row(recipe))
                and m.small <= _small(recipe)
                and m.lot == _lot(recipe)
                and (np.all(x[mine] > 0) or np.all(x[mine] < 0))
            ):
                out.slots.append((np.where(mine, x, 0.0), (recipe, m, -np.sign(x[mine][0]))))
                x = np.where(mine, 0.0, x)
                del left[id(m)]
        if x.any():
            out.slots.append((x, (recipe, None, 0.0)))
    for m in left.values():
        out.slots.append((np.where(ruled(m), 1.0, 0.0), ((), m, -1.0)))
    return out


def _ruled_out(const, rules):
    """[(table of the zones ruled out, the travellers it's for)]. `const` becomes endless where no zone is left."""
    alive, out = np.flatnonzero(np.isfinite(const)), {}

    def cases(ruled_out):  # the travellers' distinct ones
        who = {tuple(k for k, _ in t.who): t.who for t in ruled_out if t.who}
        if not who:
            return ruled_out, who, np.empty((1, 0)), np.zeros(len(alive), int)
        return ruled_out, who, *patterns([_product(w)[alive] for w in who.values()])

    try:
        todo = [cases([t for value in rules for t in _terms(value)])]
    except CantSplit:  # too many together: rule by rule
        if not all(_flag(value) for value in rules):
            raise
        todo = [cases(_terms(value)) for value in rules]
    for ruled_out, who, values, code in todo:
        for j, row in enumerate(values):
            at, always, tables = dict(zip(who, row, strict=False)), 0.0, []
            for t in ruled_out:
                w = t.w * (at[tuple(k for k, _ in t.who)] if t.who else 1.0)
                if t.table is None:
                    always += w
                elif w:
                    tables.append((w, t.table))
            if always > 0.5 and not any(w < 0 for w, _ in tables):
                const[alive[code == j]] = -np.inf
            elif tables:
                parts = [tables]
                if always == 0 and all(w > 0 for w, _ in tables):  # any of them rules a zone out: each kind apart
                    kinds = [(small, lot) for small in (False, True) for lot in (False, True)]
                    parts = [[x for x in tables if (x[1].small, x[1].lot) == kind] for kind in kinds]
                for m in (Mix(always, part) for part in parts if part):
                    table = Table(intern("out", m.key), lambda env, x: x > 0.5, (m,))
                    out.setdefault(m.key, (table, np.zeros(len(const), bool)))[1][alive[code == j]] = True
    return list(out.values())


def _row(recipe):
    return joint_row(t.row for _, t in recipe)


def _small(recipe):
    return any(t.small for _, t in recipe)


def _lot(recipe):
    return any(t.lot for _, t in recipe)


HUGE = 1e8


def recipe_key(recipe):
    tables, mask, fill = recipe
    return tuple((w, t.key) for w, t in tables), mask.key if mask else None, fill


def recipe_row(recipe):
    return joint_row([_row(recipe[0]), recipe[1].row if recipe[1] else None])


def recipe_small(recipe):
    return _small(recipe[0]) or bool(recipe[1] and recipe[1].small)


def recipe_lot(recipe):
    return _lot(recipe[0]) or bool(recipe[1] and recipe[1].lot)


def cook(recipe, env, needed=slice(None)):
    """The recipe's table for the zones in env.rows (or its single row), and which rows have a zone left. `needed`: the
    rows somebody reads (the others may not be numbers)."""
    tables, mask, fill = recipe
    shape = (env.count if recipe_row(recipe) or recipe_lot(recipe) else 1, env.n)
    total = np.zeros(shape, np.float32)
    for w, t in tables:
        total += t.values(env) if w == 1 else w * t.values(env)
    gone = np.broadcast_to(mask.values(env), shape) if mask is not None else np.zeros((1, 1), dtype=bool)
    if mask is not None:
        total[gone] = fill * HUGE
    if np.isnan(total[needed]).any():  # (the compiled loops would take such a zone as impossible, without a word)
        missing = ": a skim to or from a park-and-ride lot where there is none?" if recipe_lot(recipe) else ""
        raise CantSplit(f"a utility formula gives no number (NaN) for some zones{missing}")
    if mask is None:
        return total, np.ones(len(total), dtype=bool)
    return total, ~gone.all(axis=1)
