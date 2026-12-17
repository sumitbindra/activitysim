"""
Formula translator: turns today's spec formulas into plain NumPy code.

ActivitySim 1.x formulas come in two styles:

* plain, e.g. ``num_drivers==2``: evaluated by pandas against the chooser
  table, so every bare name is a column;
* starting with ``@``, e.g. ``@df.income_in_thousands.clip(0, 30)``: run as
  Python, with ``df`` (the choosers), ``np``, and named constants available.

Both are parsed with Python's built-in ``ast`` module (nothing is executed),
checked against a small list of allowed operations, and rewritten as a NumPy
expression over a mapping of column arrays ``c``. For example::

    @(df.num_workers==0)*df.density_index.clip(0, 10)
    ->  ((c['num_workers'] == 0) * _clip(c['density_index'], 0, 10))

Constants are written into the code as literal values. Anything outside the
supported subset raises ``FormulaError`` naming the formula and the part that
is not supported, so problems show up when a model loads, not mid-run.

Assignment specs (preprocessors, annotations, accessibility) are always
Python style, and can also use variables assigned by earlier rows (``v[name]``),
skim lookups such as ``skim_od[('SOVTOLL_TIME', 'AM')]`` (``s(accessor,
'SOVTOLL_TIME__AM')``) and bare functions such as ``exp`` (``np.exp``).

**Decided when the model loads.** Some formulas test what data exists, e.g.
``df.number_of_participants if 'tour_type' in df.columns else 1``. Given the
columns that will be present (``df_columns``, ``tables``), such tests are
worked out during translation and only the branch that applies is written
into the code. So the generated code is simpler, and the columns a step reads
are known exactly before it runs. A test that can't be worked out from
constants and column names is reported as unsupported.

Other names the generated code can use, supplied by the component:

* ``k['name']``: a coefficient used inside a formula (its value can differ by
  segment, e.g. tour purpose);
* ``t('land_use', 'TOPOLOGY', keys)``: a column of another table looked up by
  ID (1.x's ``reindex(land_use.TOPOLOGY, keys)``);
* ``r[:, i]``: the step's i-th set of random draws (``rng.lognormal_for_df``).
"""

from __future__ import annotations

import ast
import io
import tokenize
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class FormulaError(ValueError):
    pass


INDEX = "@index"  # the key under which generated code finds the rows' IDs (1.x: df.index)


class NeedsColumns(FormulaError):
    """The formula tests or reads columns that are only known once the run's tables are."""


class NotConstant(FormulaError):
    """The formula's value can't be worked out when the model loads."""


# numpy functions a formula may call as np.<name>(...)
NP_FUNCTIONS = {
    "where", "minimum", "maximum", "clip", "isin",
    "log", "log1p", "log10", "log2", "exp", "expm1", "sqrt", "abs", "floor", "ceil",
    "sin", "cos", "absolute", "isnan", "isfinite", "isinf", "nan_to_num", "power",
    # np.argmin(np.stack((a, b, c), axis=1), axis=1): which of several columns is smallest, row by row
    "argmin", "argmax", "stack", "asarray",
    # np.select([cond1, cond2], [value1, value2], default=x): the value of the first condition true, row by row
    "select",
}
NP_VALUES = {"inf", "nan", "pi"}  # np.inf, np.nan, np.pi
ASTYPE_NAMES = {"int", "float", "bool"}  # .astype(int) etc.
# 1.x's time-window functions formulas may call (components/overlap.py)
WINDOW_FUNCTIONS = {"hh_time_window_overlap", "person_time_window_overlap", "person_max_window",
                    "person_available_periods"}
ASTYPE_STRINGS = {"int", "float", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                  "float32", "float64", "bool"}

_BINOPS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//",
    ast.Mod: "%", ast.Pow: "**", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^",
}
_CMPOPS = {
    ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
}
_UNARY = {ast.USub: "-", ast.UAdd: "+", ast.Invert: "~"}
_NOT_CONSTANT = object()


@dataclass
class Translated:
    formula: str
    source: str
    columns: set[str] = field(default_factory=set)
    constants: set[str] = field(default_factory=set)
    skims: set[str] = field(default_factory=set)  # skim names, e.g. 'SOVTOLL_TIME__AM'
    names: set[str] = field(default_factory=set)  # earlier assigned variables used
    # (accessor, skim key, how): how is 'get', 'reverse' or 'max'
    skim_uses: set[tuple[str, str, str]] = field(default_factory=set)
    # columns read only through df.get('column', default) in a model's terms (translated when the model
    # loads): the code takes the default when the rows lack them, as 1.x's df.get does
    optional: set[str] = field(default_factory=set)
    coefficients: set[str] = field(default_factory=set)  # used as k['name']
    tables: set[tuple[str, str]] = field(default_factory=set)  # (table, column) looked up by ID
    random_draws: bool = False
    # a whole column's total (.sum(), .max(), ...): right only when the formula sees every row at once
    aggregates: bool = False
    # one True/False (or value) for the whole table: any(), X.any(), and/or/not of them (a flag later
    # rows' conditions can test)
    scalar: bool = False
    # why the translator didn't take it, when it's evaluated as 1.x does instead (fallback.py)
    fallback: str | None = None
    # a skim lookup the formula builds for the rows (1.x: skim_dict.wrap_3d(o, d, period).set_df(df)):
    # (origin column, destination column, period column or None); later rows look skims up through it
    wrapper: tuple | None = None
    # True: drawn with the spec's other draws, all at once (1.x: rng.lognormal_for_df(df, ...));
    # False: one draw per row per call (rng.lognormal_for_df(persons, ...), rng.random_for_df(...))
    random_broadcast: bool | None = None
    random_kind: str | None = None  # 'normal' (lognormal draws) or 'uniform' (rng.random_for_df)
    # asim_core's language: (table role, column) for each column read, e.g. ('person', 'age')
    qualified: set[tuple[str, str]] = field(default_factory=set)


def _literal(value) -> str:
    if isinstance(value, (bool, int, float, str)) or value is None:
        if isinstance(value, float) and not np.isfinite(value):
            return "np.nan" if np.isnan(value) else ("np.inf" if value > 0 else "(-np.inf)")
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_literal(k)}: {_literal(v)}" for k, v in value.items()) + "}"
    raise FormulaError(f"constant value {value!r} is not a number, string, list or dict")


class StringLambda:
    """
    A lambda that only builds text, e.g. 1.x's ``_Q = lambda s: "'{}'".format(s)``,
    used to write query strings. Checked when the model loads (its parameters,
    text and numbers, ``'...'.format(...)``, ``%`` and ``+`` only) and evaluated
    then, without Python's eval.
    """

    def __init__(self, formula: str):
        text = formula.strip().lstrip("@").strip()
        node = ast.parse(text, mode="eval").body
        if not isinstance(node, ast.Lambda) or node.args.vararg or node.args.kwarg or node.args.kwonlyargs \
                or node.args.defaults:
            raise ValueError("not a plain lambda")
        self.params = [a.arg for a in node.args.args]
        self.body = node.body
        self.formula = text
        self._check(self.body)

    def _check(self, n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (str, int, float)):
            return
        if isinstance(n, ast.Name) and n.id in self.params:
            return
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Mod, ast.Add)):
            self._check(n.left)
            self._check(n.right)
            return
        if isinstance(n, ast.Tuple):
            for e in n.elts:
                self._check(e)
            return
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "format"
                and not n.keywords):
            self._check(n.func.value)
            for a in n.args:
                self._check(a)
            return
        raise ValueError(f"not a text-only lambda: {ast.unparse(n)}")

    def _eval(self, n, env):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.Tuple):
            return tuple(self._eval(e, env) for e in n.elts)
        if isinstance(n, ast.BinOp):
            left, right = self._eval(n.left, env), self._eval(n.right, env)
            return left % right if isinstance(n.op, ast.Mod) else left + right
        target = self._eval(n.func.value, env)
        if not isinstance(target, str):
            raise ValueError(f"{self.formula}: format() on something that is not text")
        return target.format(*(self._eval(a, env) for a in n.args))

    def __call__(self, *args):
        if len(args) != len(self.params):
            raise ValueError(f"{self.formula}: takes {len(self.params)} arguments")
        return self._eval(self.body, dict(zip(self.params, args)))

    def __repr__(self):
        return self.formula


class ValueLambda:
    """
    A one-argument lambda applied to each value of a column (1.x:
    ``df.escort_participants.fillna('').apply(lambda x: len(x.split('_')) if len(x) > 0 else 0)``).
    Checked when the model loads: the argument, constants, ``len()``,
    ``.split()``, comparisons, + - * and ``a if c else b`` only; evaluated
    without Python's eval.
    """

    _OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b}
    _CMP = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
            ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b}

    def __init__(self, text: str):
        node = ast.parse(text, mode="eval").body
        if not (isinstance(node, ast.Lambda) and len(node.args.args) == 1 and not node.args.vararg
                and not node.args.kwarg and not node.args.kwonlyargs and not node.args.defaults):
            raise ValueError("not a one-argument lambda")
        self.param = node.args.args[0].arg
        self.body = node.body
        self.text = text
        self._check(self.body)

    def _check(self, n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (str, int, float, bool)):
            return
        if isinstance(n, ast.Name) and n.id == self.param:
            return
        if isinstance(n, ast.BinOp) and type(n.op) in self._OPS:
            return self._check(n.left) or self._check(n.right)
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in self._CMP:
            return self._check(n.left) or self._check(n.comparators[0])
        if isinstance(n, ast.IfExp):
            return self._check(n.test) or self._check(n.body) or self._check(n.orelse)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "len" and len(n.args) == 1 \
                and not n.keywords:
            return self._check(n.args[0])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "split" \
                and len(n.args) <= 1 and not n.keywords:
            self._check(n.func.value)
            return self._check(n.args[0]) if n.args else None
        raise ValueError(f"not supported in a lambda applied to a column: {ast.unparse(n)}")

    def _eval(self, n, x):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return x
        if isinstance(n, ast.BinOp):
            return self._OPS[type(n.op)](self._eval(n.left, x), self._eval(n.right, x))
        if isinstance(n, ast.Compare):
            return self._CMP[type(n.ops[0])](self._eval(n.left, x), self._eval(n.comparators[0], x))
        if isinstance(n, ast.IfExp):
            return self._eval(n.body, x) if self._eval(n.test, x) else self._eval(n.orelse, x)
        if isinstance(n.func, ast.Name):  # len()
            return len(self._eval(n.args[0], x))
        return self._eval(n.func.value, x).split(*(self._eval(a, x) for a in n.args))

    def __call__(self, x):
        return self._eval(self.body, x)


_VALUE_LAMBDAS: dict = {}


def _apply(x, text):
    """pandas' Series.apply(lambda ...) with a checked lambda (``ValueLambda``)."""
    fn = _VALUE_LAMBDAS.get(text)
    if fn is None:
        fn = _VALUE_LAMBDAS[text] = ValueLambda(text)
    return pd.Series(np.asarray(x, dtype=object)).apply(fn).to_numpy()


@dataclass(frozen=True)
class CountingLambda:
    """
    1.x's counting lambda, e.g. ``lambda ptype, activity, households, persons:
    persons.query('ptype == %s and cdap_activity==\'%s\'' % (ptype, activity))
    .groupby('household_id').size().reindex(households.index).fillna(0)``: for
    each row of one table (``counted``), how many rows of another
    (``queried``) with its ID in ``key`` meet a query, the query text built
    from the other arguments (``others``, by ``query``) when the model loads.
    """

    key: str
    queried: int
    counted: int | None  # None: the lambda gives the counts per key (a Series), for reindex_i()
    others: tuple
    query: StringLambda
    as_int8: bool
    n_args: int
    offset: int = 0  # added to each key's count before the reindex (missing keys stay 0)


def string_lambda(formula: str) -> StringLambda | None:
    """A StringLambda for the formula, or None if it isn't one."""
    if not formula.strip().lstrip("@").strip().startswith("lambda"):
        return None
    try:
        return StringLambda(formula)
    except (SyntaxError, ValueError):
        return None


def parse_pandas_query(text: str) -> ast.AST:
    """
    A pandas query or eval string as Python syntax, the way pandas reads it:
    ``&`` and ``|`` take the precedence of ``and`` and ``or`` (pandas swaps
    the tokens before parsing), so ``'age>=6 & age<=15'`` is
    ``(age>=6) & (age<=15)``, not Python's ``age >= (6 & age) <= 15``.
    """
    tokens = []
    for tok in tokenize.generate_tokens(io.StringIO(text.strip()).readline):
        if tok.type == tokenize.OP and tok.string in ("&", "|"):
            tokens.append((tokenize.NAME, "and" if tok.string == "&" else "or"))
        else:
            tokens.append((tok.type, tok.string))
    return ast.parse(tokenize.untokenize(tokens), mode="eval").body


class _Translator:
    def __init__(
        self,
        formula: str,
        constants: Mapping[str, object],
        python_mode: bool,
        assigned: set[str] = frozenset(),
        functions: Mapping[str, str] | None = None,
        skim_accessors: set[str] = frozenset(),
        coefficients: set[str] = frozenset(),
        df_columns: set[str] | None = None,
        tables: Mapping[str, set[str]] | None = None,
        settings: Mapping[str, object] | None = None,
        random_index: int | None = None,
        pandas_locals: bool = False,
        df_names: set[str] = frozenset({"df"}),
        objects: Mapping[str, set[str]] | None = None,
        count_functions: Mapping[str, str] | None = None,
        views: Mapping[str, str] | None = None,
        df_get_reads: bool = False,
        text_logic: bool = False,
        df_absent: set[str] = frozenset(),
        scalar_names: set[str] = frozenset(),
        whole_table: bool = False,
    ):
        self.formula = formula
        # earlier rows whose value is one True/False for the whole table (flags conditions can test)
        self.scalar_names = scalar_names
        # whole-column tests (any(), X.any()) see the rows evaluated together: when that isn't every row
        # at once (batches), the tested column must be the same on every row, as then any set of rows
        # gives 1.x's answer (_whole_test checks it)
        self.guard = not whole_table
        # columns known not to be there: df.get('x', default) gives the default
        self.df_absent = set(df_absent)
        # assignment formulas: &, | and + as pandas does them when a side is text (_textop); utility
        # formulas keep NumPy's operators (their sides are numbers and booleans)
        self.text_logic = text_logic
        # df.get('column', default) without the chooser's columns known: read the column (a model's
        # terms, translated when it loads; a chooser table without it stops the step's startup check)
        self.df_get_reads = df_get_reads
        # temporaries holding some rows of a table (1.x: tours[tours.tour_category == 'joint'])
        self.views = dict(views or {})
        # name -> key column: lambdas counting another table's rows per key (person_count)
        self.count_functions = dict(count_functions or {})
        self.random_broadcast: bool | None = None
        self.random_kind: str | None = None
        self.constants = constants
        self.python_mode = python_mode
        self.assigned = assigned
        self.functions = functions or {}
        self.skim_accessors = skim_accessors
        self.coefficient_names = coefficients
        self.df_columns = df_columns
        self.table_columns = dict(tables or {})
        self.settings = settings or {}
        self.random_index = random_index
        self.pandas_locals = pandas_locals
        self.df_names = set(df_names) | {"df"}
        self.objects = dict(objects or {})
        self.columns: set[str] = set()
        self.direct: set[str] = set()    # columns read other than through df.get
        self.optional: set[str] = set()  # columns read through df.get (model terms)
        self.used_constants: set[str] = set()
        self.skims: set[str] = set()
        self.skim_uses: set[tuple[str, str, str]] = set()
        self.names: set[str] = set()
        self.coefficients: set[str] = set()
        self.tables: set[tuple[str, str]] = set()
        self.random_draws = False
        self.aggregates = False
        self.wrapper: tuple | None = None
        self._lookup: tuple[str, str] | None = None  # (table, keys) inside reindex()

    def fail(self, node: ast.AST, why: str):
        part = ast.unparse(node) if isinstance(node, ast.AST) else str(node)
        raise FormulaError(f"formula {self.formula!r}: {why} (in '{part}')")

    def column(self, name: str) -> str:
        self.columns.add(name)
        self.direct.add(name)
        return f"c[{name!r}]"

    # --- values known when the model loads ------------------------------------

    def fold(self, node: ast.AST):
        """The node's value if it can be worked out now, else _NOT_CONSTANT."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and self.python_mode:
            if node.id in self.assigned or node.id in self.coefficient_names:
                return _NOT_CONSTANT
            if node.id in self.constants:
                self.used_constants.add(node.id)
                return self.constants[node.id]
            return _NOT_CONSTANT
        if isinstance(node, (ast.List, ast.Tuple)):
            vals = [self.fold(e) for e in node.elts]
            return _NOT_CONSTANT if any(v is _NOT_CONSTANT for v in vals) else vals
        if isinstance(node, ast.UnaryOp):
            v = self.fold(node.operand)
            if v is _NOT_CONSTANT:
                return v
            if isinstance(node.op, ast.Not):
                return not v
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            return _NOT_CONSTANT
        if isinstance(node, ast.BoolOp):
            # as Python: left to right, the first value that decides it (a constant False before a
            # column test decides 'and' when the model loads)
            out = None
            for v in node.values:
                f = self.fold(v)
                if f is _NOT_CONSTANT:
                    return _NOT_CONSTANT
                out = f
                if (not f) if isinstance(node.op, ast.And) else f:
                    return f
            return out
        if isinstance(node, ast.Compare):
            member = self.membership(node)
            if member is not None:
                return member
            vals = [self.fold(node.left)] + [self.fold(c) for c in node.comparators]
            if any(v is _NOT_CONSTANT for v in vals):
                return _NOT_CONSTANT
            ops = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
                   ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
                   ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
                   ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
            for a, op, b in zip(vals, node.ops, vals[1:]):
                if type(op) not in ops or not ops[type(op)](a, b):
                    return False if type(op) in ops else _NOT_CONSTANT
            return True
        if isinstance(node, ast.IfExp):
            test = self.fold(node.test)
            if test is _NOT_CONSTANT:
                return test
            return self.fold(node.body if test else node.orelse)
        if isinstance(node, ast.Subscript):  # an item of a constant: time_periods['EA']['first_hour']
            base, key = self.fold(node.value), self.fold(node.slice)
            if isinstance(base, (dict, list, tuple)) and key is not _NOT_CONSTANT:
                try:
                    return base[key]
                except (KeyError, IndexError, TypeError):
                    self.fail(node, f"{key!r} is not in the constant")
            return _NOT_CONSTANT
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.Add)):
            # text only ('tour_type==%s' % _Q('work')); numbers are left to run time
            left = self.fold(node.left)
            if not isinstance(left, str):
                return _NOT_CONSTANT
            right = self.fold(node.right)
            if right is _NOT_CONSTANT:
                return right
            if isinstance(node.op, ast.Add):
                return left + right if isinstance(right, str) else _NOT_CONSTANT
            return left % (tuple(right) if isinstance(right, list) else right)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "setting":
                return self.setting(node)
            if (isinstance(node.func, ast.Name) and node.func.id in ("float", "int", "str", "bool")
                    and node.func.id not in self.functions and len(node.args) == 1 and not node.keywords):
                # Python's conversion of a constant: float(0.0), int(10000 * INFLATION)
                value = self.fold_arithmetic(node.args[0])
                if value is _NOT_CONSTANT:
                    return value
                return {"float": float, "int": int, "str": str, "bool": bool}[node.func.id](value)
            if (isinstance(node.func, ast.Name) and self.python_mode and not node.keywords
                    and isinstance(self.constants.get(node.func.id), StringLambda)):
                args = [self.fold(a) for a in node.args]
                if any(a is _NOT_CONSTANT for a in args):
                    return _NOT_CONSTANT
                self.used_constants.add(node.func.id)
                return self.constants[node.func.id](*args)
        return _NOT_CONSTANT

    _ARITHMETIC = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
                   ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
                   ast.Pow: lambda a, b: a ** b}

    def fold_arithmetic(self, node: ast.AST):
        """As fold, and arithmetic on numbers too (Python's, as 1.x's eval), e.g. 10000 * INFLATION.
        Only where the value is converted at once (int(...)): elsewhere numbers are left to run time."""
        if isinstance(node, ast.BinOp) and type(node.op) in self._ARITHMETIC:
            a, b = self.fold_arithmetic(node.left), self.fold_arithmetic(node.right)
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)):
                try:
                    return self._ARITHMETIC[type(node.op)](a, b)
                except (ArithmeticError, ValueError):
                    return _NOT_CONSTANT
            if a is _NOT_CONSTANT or b is _NOT_CONSTANT:
                return _NOT_CONSTANT
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = self.fold_arithmetic(node.operand)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return -v if isinstance(node.op, ast.USub) else +v
        return self.fold(node)

    def membership(self, node: ast.Compare):
        """``'x' in df.columns``, ``'x' in df``, ``'x' in land_use``: True/False, or None."""
        if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.In, ast.NotIn)):
            return None
        container = node.comparators[0]
        # list(df.columns), set(df.columns), df.columns.tolist(): the same names
        if (isinstance(container, ast.Call) and isinstance(container.func, ast.Name) and not container.keywords
                and container.func.id in ("list", "set", "tuple", "sorted") and len(container.args) == 1
                and container.func.id not in self.functions):
            container = container.args[0]
        elif (isinstance(container, ast.Call) and isinstance(container.func, ast.Attribute)
                and container.func.attr == "tolist" and not container.args and not container.keywords):
            container = container.func.value
        if isinstance(container, ast.Attribute) and container.attr == "columns":
            container = container.value
        if not isinstance(container, ast.Name):
            return None
        if container.id in self.df_names:
            if self.df_columns is None:
                raise NeedsColumns(f"formula {self.formula!r}: testing which columns exist "
                                   f"needs the chooser's columns")
            columns = self.df_columns
        elif container.id in self.table_columns:
            columns = self.table_columns[container.id]
            if columns is None:
                raise NeedsColumns(f"formula {self.formula!r}: needs the columns of "
                                   f"table '{container.id}'")
        else:
            return None
        name = self.fold(node.left)
        if not isinstance(name, str):
            self.fail(node, "column test needs a column name in quotes")
        found = name in columns
        return found if isinstance(node.ops[0], ast.In) else not found

    def setting(self, node: ast.Call):
        if len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Constant):
            self.fail(node, "setting() takes one setting name in quotes")
        name = node.args[0].value
        if name not in self.settings:
            self.fail(node, f"setting '{name}' not found in settings.yaml")
        return self.settings[name]

    # --- translation ------------------------------------------------------------

    def visit(self, node: ast.AST) -> str:
        if isinstance(node, ast.Expression):
            return self.visit(node.body)

        if isinstance(node, ast.Constant):
            if node.value is None or isinstance(node.value, (bool, int, float, str)):
                return repr(node.value)
            self.fail(node, "unsupported literal")

        if isinstance(node, (ast.List, ast.Tuple)):
            return "[" + ", ".join(self.visit(e) for e in node.elts) + "]"

        if isinstance(node, ast.Name):
            if not self.python_mode:
                if self.pandas_locals:  # names the model defines come before columns
                    if node.id in self.assigned:
                        self.names.add(node.id)
                        return f"v[{node.id!r}]"
                    if node.id in self.coefficient_names:
                        self.coefficients.add(node.id)
                        return f"k[{node.id!r}]"
                    if node.id in self.constants:
                        self.used_constants.add(node.id)
                        return _literal(self.constants[node.id])
                return self.column(node.id)  # pandas style: bare names are columns
            if node.id in self.assigned:  # a variable assigned by an earlier row
                self.names.add(node.id)
                return f"v[{node.id!r}]"
            if node.id in self.coefficient_names:
                self.coefficients.add(node.id)
                return f"k[{node.id!r}]"
            if node.id in self.constants:
                self.used_constants.add(node.id)
                return _literal(self.constants[node.id])
            self.fail(node, f"unknown name '{node.id}' (not a constant or an earlier "
                            f"variable; columns are written df.name)")

        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in self.df_names:
                if node.attr == "index":  # the table's IDs
                    return self.column(INDEX)
                return self.column(node.attr)
            if isinstance(node.value, ast.Name) and node.value.id == "np" and node.attr in NP_VALUES:
                return f"np.{node.attr}"
            if isinstance(node.value, ast.Name) and node.value.id in self.table_columns:
                return self.table_column(node, node.value.id, node.attr)
            # the IDs of some rows of a table: school_escort_tours[school_escort_tours.x == 'y'].index
            if node.attr == "index" and isinstance(node.value, ast.Subscript):
                view = self.view_expr(node.value)
                if view is not None:
                    if view[0].startswith("_DfView"):
                        self.column(INDEX)  # some of the rows annotated: their IDs come from c
                    return f"{view[0]}.ids()"
            # a column of some rows of a table: _JOINT_TOURS.tour_type
            if isinstance(node.value, ast.Name) and node.value.id in self.views and node.value.id in self.assigned:
                self.view_column(node, self.views[node.value.id], node.attr)  # checks it, records it as read
                self.names.add(node.value.id)
                return f"v[{node.value.id!r}].col({node.attr!r})"
            if node.attr == "values":  # a column's values as an array (pandas' .values)
                return f"np.asarray({self.visit(node.value)})"
            # a column of some rows of a table: persons[persons.school_zone_id > 0].school_zone_id
            if isinstance(node.value, ast.Subscript):
                view = self.view_expr(node.value)
                if view is not None:
                    self.view_column(node, view[1], node.attr)
                    return f"{view[0]}.col({node.attr!r})"
            self.fail(node, "unsupported attribute")

        if isinstance(node, ast.Subscript):
            item = self.fold(node)
            if isinstance(item, (bool, int, float, str)):  # an item of a constant
                return repr(item)
            if isinstance(node.value, ast.Name) and node.value.id in self.df_names:
                name = self.fold(node.slice)
                if isinstance(name, str):
                    return self.column(name)
                view = self.view_expr(node)
                if view is not None:
                    return view[0]
                self.fail(node, "df[...] needs a column name or a condition on the rows")
            if isinstance(node.value, ast.Name) and node.value.id in self.skim_accessors:
                return self.skim(node)
            # V.column.mode()[0]: the column's most common value (the smallest of equally common ones)
            m = node.value
            if (isinstance(m, ast.Call) and isinstance(m.func, ast.Attribute) and m.func.attr == "mode"
                    and not m.args and not m.keywords and self.fold(node.slice) == 0):
                return f"_mode_first({self.visit(m.func.value)})"
            # X.str.split('_').str[0]: a piece of each text (pandas)
            split = node.value
            if (isinstance(split, ast.Attribute) and split.attr == "str" and isinstance(split.value, ast.Call)
                    and isinstance(split.value.func, ast.Attribute) and split.value.func.attr == "split"
                    and isinstance(split.value.func.value, ast.Attribute) and split.value.func.value.attr == "str"):
                sep = self.fold(split.value.args[0]) if len(split.value.args) == 1 and not split.value.keywords \
                    else None
                k = self.fold(node.slice)
                if not isinstance(sep, str) or not isinstance(k, int):
                    self.fail(node, "str.split('sep').str[k] takes a text in quotes and a whole number")
                return f"_str_split_part({self.visit(split.value.func.value.value)}, {sep!r}, {k})"
            if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                    and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "rng"
                    and node.value.func.attr == "random_for_df"):
                return self.uniform(node)
            if isinstance(node.value, ast.Name) and node.value.id in self.table_columns:
                name = self.fold(node.slice)
                if isinstance(name, str):
                    return self.table_column(node, node.value.id, name)
            # some rows of a table or view: tours[tours.tour_category == 'joint']
            view = self.view_expr(node)
            if view is not None:
                return view[0]
            # a column of an earlier row's result that has several: _HH_OVERLAPS['aa']
            if isinstance(node.value, ast.Name) and node.value.id in self.assigned:
                key = self.fold(node.slice)
                if isinstance(key, str):
                    self.names.add(node.value.id)
                    return f"_column_of({self.visit(node.value)}, {key!r})"
            # np.array([3, 0, 2])[codes]: a constant lookup table, an item per row (NumPy indexing)
            base = node.value
            if (isinstance(base, ast.Call) and isinstance(base.func, ast.Attribute)
                    and isinstance(base.func.value, ast.Name) and base.func.value.id == "np"
                    and base.func.attr in ("array", "asarray") and len(base.args) == 1 and not base.keywords
                    and isinstance(self.fold(base.args[0]), list) and not isinstance(node.slice, ast.Slice)):
                table = self.fold(base.args[0])
                return f"np.asarray({table!r})[np.asarray({self.visit(node.slice)})]"
            self.fail(node, "unsupported subscript (only df['column'] and skim lookups are allowed)")

        if isinstance(node, ast.IfExp):
            test = self.fold(node.test)
            if test is _NOT_CONSTANT:
                # a condition on coefficient values (one value per segment): decided when the
                # terms are evaluated, as 1.x's Python eval does
                names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
                if names and names <= set(self.coefficient_names) | set(self.constants):
                    return (f"({self.visit(node.body)} if bool({self.visit(node.test)}) "
                            f"else {self.visit(node.orelse)})")
                if self.scalar_test(node.test):
                    # a test of whole columns, e.g. all(_naics_code != 0), X.any(), or an earlier row's
                    # flag: decided when the rows run, as in 1.x; both branches' columns are read
                    return (f"({self.visit(node.body)} if bool({self.scalar_code(node.test)}) "
                            f"else {self.visit(node.orelse)})")
                self.fail(node, "the condition of 'x if condition else y' must be decided "
                                "when the model loads (constants and column names only), depend "
                                "on coefficients only, or test whole columns (any(), all(), X.any(), "
                                "X.all(), or an earlier row's such flag)")
            return self.visit(node.body if test else node.orelse)

        if isinstance(node, ast.BinOp):
            op = _BINOPS.get(type(node.op))
            if op is None:
                self.fail(node, "unsupported operator")
            if self.text_logic and isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.Add)):
                return f"_textop({self.visit(node.left)}, {self.visit(node.right)}, {op!r})"
            return f"({self.visit(node.left)} {op} {self.visit(node.right)})"

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                value = self.fold(node)
                if value is not _NOT_CONSTANT:
                    return repr(value)
                if self.python_mode and self.scalar_test(node):  # not of one value: Python's not
                    return self.scalar_code(node)
                return f"np.logical_not({self.visit(node.operand)})"
            return f"({_UNARY[type(node.op)]}{self.visit(node.operand)})"

        if isinstance(node, ast.BoolOp):
            if self.python_mode:
                value = self.fold(node)
                if value is not _NOT_CONSTANT:
                    return _literal(value)
                if self.scalar_test(node):  # whole-table tests and flags: Python's and/or, as 1.x
                    return self.scalar_code(node)
                self.fail(node, "'and'/'or' do not work on columns; use & and |")
            op = " & " if isinstance(node.op, ast.And) else " | "
            return "(" + op.join(self.visit(v) for v in node.values) + ")"

        if isinstance(node, ast.Compare):
            return self.compare(node)

        if isinstance(node, ast.Call):
            return self.call(node)

        self.fail(node, f"unsupported syntax ({type(node).__name__})")

    def scalar_test(self, node: ast.AST) -> bool:
        """Whether the node is one value for the whole table: any()/all() of a column, X.any()/X.all(),
        an earlier row's such flag, or not/and/or of them (with constants)."""
        if isinstance(node, ast.Call) and not node.keywords:
            f = node.func
            if (isinstance(f, ast.Name) and f.id in ("all", "any") and f.id not in self.functions
                    and len(node.args) == 1):
                return True
            if isinstance(f, ast.Attribute) and f.attr in ("all", "any") and not node.args:
                return True
        if isinstance(node, ast.Name):
            return node.id in self.scalar_names and node.id in self.assigned
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.scalar_test(node.operand)
        if isinstance(node, ast.BoolOp):
            tests = [self.scalar_test(v) for v in node.values]
            return any(tests) and all(t or self.fold(v) is not _NOT_CONSTANT for t, v in zip(tests, node.values))
        return False

    def scalar_code(self, node: ast.AST) -> str:
        """Python code for a whole-table test (scalar_test): and/or/not as Python does them."""
        value = self.fold(node)
        if value is not _NOT_CONSTANT:
            return repr(value)
        if isinstance(node, ast.BoolOp):
            op = " and " if isinstance(node.op, ast.And) else " or "
            return "(" + op.join(self.scalar_code(v) for v in node.values) + ")"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"(not {self.scalar_code(node.operand)})"
        return self.visit(node)  # any()/all(), X.any()/X.all(), an earlier row's flag

    def compare(self, node: ast.Compare) -> str:
        member = self.membership(node)
        if member is not None:
            return repr(member)
        if len(node.ops) > 1 and self.python_mode:
            self.fail(node, "chained comparisons are not supported")
        parts = []
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            lhs, rhs = self.visit(left), self.visit(right)
            if isinstance(op, ast.In) and not self.python_mode:
                parts.append(f"np.isin({lhs}, {rhs})")
            elif isinstance(op, ast.NotIn) and not self.python_mode:
                parts.append(f"(~np.isin({lhs}, {rhs}))")
            elif type(op) in _CMPOPS:
                parts.append(f"({lhs} {_CMPOPS[type(op)]} {rhs})")
            else:
                self.fail(node, "unsupported comparison")
            left = right
        return parts[0] if len(parts) == 1 else "(" + " & ".join(parts) + ")"

    @staticmethod
    def _skim_name(key: ast.AST) -> str | None:
        """'DIST' -> DIST; ('SOVTOLL_TIME', 'AM') -> SOVTOLL_TIME__AM (skim name and time period)."""
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value
        if (isinstance(key, ast.Tuple) and len(key.elts) == 2
                and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in key.elts)):
            return f"{key.elts[0].value}__{key.elts[1].value}"
        return None

    def skim(self, node: ast.Subscript) -> str:
        """skim_od['DIST'] or skim_od[('SOVTOLL_TIME', 'AM')] -> s('skim_od', 'SOVTOLL_TIME__AM')"""
        name = self._skim_name(node.slice)
        if name is None:
            self.fail(node, "skim keys must be 'NAME' or ('NAME', 'PERIOD')")
        self.skims.add(name)
        self.skim_uses.add((node.value.id, name, "get"))
        return f"s({node.value.id!r}, {name!r})"

    def skim_method(self, node: ast.Call, accessor: str, how: str) -> str:
        """od_skims.reverse('DIST') (destination to origin) and od_skims.max('DIST') (larger of both);
        the key can also be ('NAME', 'PERIOD')."""
        name = self._skim_name(node.args[0]) if len(node.args) == 1 and not node.keywords else None
        if name is None:
            self.fail(node, f".{how}() takes one skim key: 'NAME' or ('NAME', 'PERIOD')")
        self.skims.add(name)
        self.skim_uses.add((accessor, name, how))
        return f"s({accessor!r}, {name!r}, {how!r})"

    def skim_wrapper_definition(self, node: ast.AST) -> tuple | None:
        """1.x's skim_dict.wrap(o, d).set_df(df) or skim_dict.wrap_3d(o, d, period).set_df(df), with the
        columns named in quotes: (o, d, period or None); else None."""
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "set_df"
                and len(node.args) == 1 and not node.keywords and isinstance(node.args[0], ast.Name)
                and node.args[0].id in self.df_names):
            return None
        make = node.func.value
        if not (isinstance(make, ast.Call) and isinstance(make.func, ast.Attribute)
                and isinstance(make.func.value, ast.Name) and make.func.value.id == "skim_dict"
                and make.func.attr in ("wrap", "wrap_3d") and not make.keywords
                and "skim_dict" not in self.assigned and "skim_dict" not in self.df_names):
            return None
        want = 2 if make.func.attr == "wrap" else 3
        cols = [self.fold(a) for a in make.args]
        if len(cols) != want or not all(isinstance(x, str) for x in cols):
            self.fail(make, f"skim_dict.{make.func.attr}() takes {want} column names in quotes")
        return (cols[0], cols[1], cols[2] if want == 3 else None)

    def call(self, node: ast.Call) -> str:
        func = node.func
        # skim_dict.wrap_3d('origin', 'lot_zone', 'out_period').set_df(df): a skim lookup for these rows,
        # by the columns it names; later rows read skims through the row's name (wrapper)
        wrapper = self.skim_wrapper_definition(node)
        if wrapper is not None:
            for col in wrapper:
                if col is not None:
                    self.column(col)
            self.wrapper = wrapper
            return repr(wrapper)
        if isinstance(func, ast.Attribute) and not node.keywords:
            base = func.value
            # rng.random_for_df(df).flatten() (or .ravel()): a draw per row, as rng.random_for_df(df)[:, 0]
            if (func.attr in ("flatten", "ravel") and not node.args and isinstance(base, ast.Call)
                    and isinstance(base.func, ast.Attribute) and isinstance(base.func.value, ast.Name)
                    and base.func.value.id == "rng" and base.func.attr == "random_for_df"):
                first = ast.Subscript(value=base, slice=ast.Tuple(elts=[ast.Slice(), ast.Constant(0)], ctx=ast.Load()),
                                      ctx=ast.Load())
                return self.uniform(first)
            # np.empty(n).fill(x) (np.zeros, np.ones, np.full): NumPy's fill() returns None, so the
            # formula's value is None (1.x: a column of None)
            if (func.attr == "fill" and len(node.args) == 1 and isinstance(base, ast.Call)
                    and isinstance(base.func, ast.Attribute) and isinstance(base.func.value, ast.Name)
                    and base.func.value.id == "np" and base.func.attr in ("empty", "zeros", "ones", "full")):
                return "None"
            # X.any(), X.all(): one True/False for the whole column; NumPy's on an array NumPy made,
            # pandas' on a column (missing values skipped)
            if func.attr in ("any", "all") and not node.args:
                how = "numpy" if self.numpy_array(base) else "pandas"
                return f"_whole_test({self.visit(base)}, {func.attr!r}, {how!r}, {self.guard!r})"
        if isinstance(func, ast.Name) and func.id == "setting":
            return _literal(self.setting(node))
        if isinstance(func, ast.Name) and func.id in ("float", "int", "str", "bool") and func.id not in self.functions:
            value = self.fold(node)  # Python's conversion of a constant: float(0.0)
            if value is _NOT_CONSTANT:
                self.fail(node, f"{func.id}() of a column is not supported (use .astype({func.id}))")
            return _literal(value)
        # Python's max()/min() of values, e.g. max(df.x.sum(), 1): one value each (on columns, Python
        # raises, as it does in 1.x)
        if isinstance(func, ast.Name) and func.id in ("max", "min") and func.id not in self.functions:
            if len(node.args) < 2 or node.keywords:
                self.fail(node, f"{func.id}() is supported with two or more values")
            return f"{func.id}({', '.join(self.visit(a) for a in node.args)})"
        if isinstance(func, ast.Name) and func.id == "reindex":
            return self.reindex(node)
        if isinstance(func, ast.Name) and func.id == "reindex_i":
            return self.reindex_i(node)
        # 1.x's other_than(groups, flags): someone else in the group has the flag
        if isinstance(func, ast.Name) and func.id == "other_than" and func.id not in self.functions:
            if len(node.args) != 2 or node.keywords:
                self.fail(node, "other_than() takes the groups and the flags")
            return f"_other_than({self.visit(node.args[0])}, {self.visit(node.args[1])})"
        # 1.x's time-window functions
        if isinstance(func, ast.Name) and func.id in WINDOW_FUNCTIONS:
            return self.window_function(node, func.id)
        # a counting lambda defined by an earlier row: _PERSON_COUNT('16 <= age', persons, households)
        if isinstance(func, ast.Name) and func.id in self.count_functions:
            return self.count_call(node, self.count_functions[func.id])
        # size_terms.get_cols(names): each name's column position in the size terms (1.x: DataFrameMatrix)
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "size_terms"
                and func.attr == "get_cols" and func.value.id not in self.objects):
            columns = self.constants.get("size_terms")
            if columns is None or not hasattr(columns, "columns"):
                self.fail(node, "size_terms.get_cols() needs the size terms, which this step doesn't give")
            if len(node.args) != 1 or node.keywords:
                self.fail(node, "size_terms.get_cols() takes the column names")
            self.used_constants.add("size_terms")
            mapping = {c: i for i, c in enumerate(columns.columns)}
            return f"_get_cols({self.visit(node.args[0])}, {mapping!r})"
        # network_los.skim_time_period_label(times): each time's skim time period label (1.x: pd.cut)
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "network_los"
                and func.attr == "skim_time_period_label"):
            periods = self.constants.get("network_los")
            if periods is None or not hasattr(periods, "labels"):
                self.fail(node, "network_los.skim_time_period_label() needs the skim time periods, "
                                "which this step doesn't give its formulas")
            if len(node.args) != 1 or node.keywords:
                self.fail(node, "skim_time_period_label() takes the times (other arguments are not supported)")
            self.used_constants.add("network_los")
            return f"_period_label({self.visit(node.args[0])}, {list(periods.periods)!r}, {list(periods.labels)!r})"
        # methods of objects the model provides, e.g. tt.previous_tour_ends(...)
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id in self.objects):
            if func.attr not in self.objects[func.value.id]:
                self.fail(node, f"{func.value.id}.{func.attr}() is not supported "
                                f"(supported: {sorted(self.objects[func.value.id])})")
            if node.keywords:
                self.fail(node, f"{func.value.id}.{func.attr}() takes no keyword arguments")
            # the step's objects come in the terms function's ``tt`` argument: the timetable
            # itself (tt.<method>), or a namespace of objects (tt.size_terms.<method>)
            obj = "tt" if func.value.id == "tt" else f"tt.{func.value.id}"
            return f"{obj}.{func.attr}({', '.join(self.visit(a) for a in node.args)})"
        # skim_dict.lookup(origins, destinations, ('NAME', 'PERIOD'))
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id in self.skim_accessors and func.attr == "lookup"):
            return self.skim_lookup(node, func.value.id)
        # Python's all()/any() over a column: whether every (some) value is true
        if isinstance(func, ast.Name) and func.id in ("all", "any") and func.id not in self.functions:
            if len(node.args) != 1 or node.keywords:
                self.fail(node, f"{func.id}() takes one column")
            return f"_whole_test({self.visit(node.args[0])}, {func.id!r}, 'python', {self.guard!r})"
        # Python's abs() on a column is NumPy's absolute value (pandas Series.__abs__)
        if isinstance(func, ast.Name) and func.id == "abs" and func.id not in self.functions:
            if len(node.args) != 1 or node.keywords:
                self.fail(node, "abs() takes one value")
            return f"np.abs({self.visit(node.args[0])})"
        # df.get('column', default): the column if the table has it, else the default (decided when the
        # model loads, as 'column' in df.columns is)
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id in self.df_names and func.attr == "get"):
            return self.df_get(node)
        # X.str.contains('text'): pandas' text search, on each value (na: the result for missing values)
        if (isinstance(func, ast.Attribute) and func.attr == "contains" and isinstance(func.value, ast.Attribute)
                and func.value.attr == "str"):
            kw = {k.arg: self.fold(k.value) for k in node.keywords}
            pattern = self.fold(node.args[0]) if len(node.args) == 1 and set(kw) <= {"na"} else None
            if not isinstance(pattern, str) or not isinstance(kw.get("na", False), bool):
                self.fail(node, "str.contains() takes one text in quotes (and na=True or False)")
            if "na" in kw:
                return f"_str_contains({self.visit(func.value.value)}, {pattern!r}, {kw['na']!r})"
            return f"_str_contains({self.visit(func.value.value)}, {pattern!r})"
        # X.str.len(): each text's length (missing for missing values), as pandas
        if (isinstance(func, ast.Attribute) and func.attr == "len" and isinstance(func.value, ast.Attribute)
                and func.value.attr == "str" and not node.args and not node.keywords):
            return f"_str_len({self.visit(func.value.value)})"
        # bare functions made available by the model, e.g. exp(...) -> np.exp(...)
        if isinstance(func, ast.Name) and func.id in self.functions:
            if node.keywords:
                self.fail(node, f"{func.id}() takes no keyword arguments")
            return f"{self.functions[func.id]}({', '.join(self.visit(a) for a in node.args)})"
        # np.<function>(...)
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "np":
            # np.zeros(len(df)): a column of zeros for the table's rows
            if (func.attr == "zeros" and len(node.args) == 1 and not node.keywords
                    and isinstance(node.args[0], ast.Call) and isinstance(node.args[0].func, ast.Name)
                    and node.args[0].func.id == "len" and len(node.args[0].args) == 1
                    and isinstance(node.args[0].args[0], ast.Name)
                    and node.args[0].args[0].id in self.df_names):
                if self.random_index is None and not self.python_mode:
                    self.fail(node, "np.zeros(len(df)) is only available in assignment specs")
                return "np.zeros(n)"
            if func.attr not in NP_FUNCTIONS:
                self.fail(node, f"np.{func.attr} is not in the supported list {sorted(NP_FUNCTIONS)}")
            args = [self.visit(a) for a in node.args]
            args += [f"{k.arg}={self.visit(k.value)}" for k in node.keywords]
            return f"np.{func.attr}({', '.join(args)})"
        # pd.cut(x, bins=[...], labels=[...])
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "pd":
            if func.attr == "cut":
                return self.cut(node)
            if func.attr == "merge":
                return self.merge_view(node)[0]
            if func.attr in ("isna", "isnull", "notna", "notnull"):
                if len(node.args) != 1 or node.keywords:
                    self.fail(node, f"pd.{func.attr}() takes one value")
                return f"{'~' if func.attr.startswith('not') else ''}_isnull({self.visit(node.args[0])})"
            if func.attr == "Series":
                return self.series(node)
            self.fail(node, f"pd.{func.attr} is not supported (only pd.cut, pd.merge, pd.Series and "
                            f"pd.isna/notna)")
        # rng.lognormal_for_df(df, mu=..., sigma=..., broadcast=True, scale=...)
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "rng":
            return self.lognormal(node)
        # skim_accessor.reverse('NAME') / .max('NAME')
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id in self.skim_accessors and func.attr in ("reverse", "max")):
            return self.skim_method(node, func.value.id, func.attr)
        # T.column.groupby(T.key).sum().reindex(ids): a sum over another table's rows per ID
        if isinstance(func, ast.Attribute) and func.attr == "reindex":
            agg = self.group_agg(func.value)  # T.groupby('key').column.mean().reindex(ids), .agg('max') ...
            if agg is not None:
                if len(node.args) != 1 or node.keywords:
                    self.fail(node, "reindex() takes the IDs to look up")
                table, key, col, how = agg
                return f"t.agg_values({table!r}, {key!r}, {col!r}, {how!r}, {self.visit(node.args[0])})"
            grouped = self.group_sum(func.value)
            if grouped is not None:
                if len(node.args) != 1 or node.keywords:
                    self.fail(node, "reindex() takes the IDs to look up")
                table, x, key = grouped
                values = self.whole_columns(x, table)
                return f"t.sum_values({table!r}, {key!r}, {values}, {self.visit(node.args[0])})"
            # V.groupby('key').size().reindex(ids), V some rows of a table (tours[tours.x == 'y'])
            counted = self.group_size_expr(func.value)
            if counted is not None:
                if len(node.args) != 1 or node.keywords:
                    self.fail(node, "reindex() takes the IDs to look up")
                return f"_series_reindex({counted}, {self.visit(node.args[0])})"
            # T.groupby('key').size().reindex(ids): how many rows of another table per ID
            sized = func.value
            if (isinstance(sized, ast.Call) and isinstance(sized.func, ast.Attribute) and sized.func.attr == "size"
                    and not sized.args and isinstance(sized.func.value, ast.Call)):
                g = sized.func.value
                if (isinstance(g.func, ast.Attribute) and g.func.attr == "groupby" and len(g.args) == 1
                        and isinstance(g.func.value, ast.Name) and g.func.value.id in self.table_columns
                        and isinstance(self.fold(g.args[0]), str)):
                    if len(node.args) != 1 or node.keywords:
                        self.fail(node, "reindex() takes the IDs to look up")
                    table, key = g.func.value.id, self.fold(g.args[0])
                    if self.table_columns[table] is None:
                        raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table '{table}'")
                    if key not in self.table_columns[table]:
                        self.fail(node, f"table '{table}' has no column '{key}'")
                    self.tables.add((table, key))
                    return f"t.group_size({table!r}, {key!r}, {self.visit(node.args[0])})"
        # df.groupby('key')['col'].shift(n): each row, the value n rows before it among the rows with its key
        g = func.value.value if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Subscript) else None
        if (func is not None and isinstance(func, ast.Attribute) and func.attr == "shift" and isinstance(g, ast.Call)
                and isinstance(g.func, ast.Attribute) and g.func.attr == "groupby" and isinstance(g.func.value, ast.Name)
                and g.func.value.id in self.df_names and len(g.args) == 1 and not g.keywords):
            key, col = self.fold(g.args[0]), self.fold(func.value.slice)
            periods = self.fold(node.args[0]) if node.args else 1
            if not (isinstance(key, str) and isinstance(col, str) and isinstance(periods, int)) or node.keywords:
                self.fail(node, "groupby('column')['column'].shift(n) needs column names in quotes and a whole number")
            return f"_group_shift({self.column(col)}, {self.column(key)}, {periods})"
        # X.groupby(KEY).transform('sum'): each row, the sum of X over the rows with its KEY (pandas)
        if (isinstance(func, ast.Attribute) and func.attr == "transform" and isinstance(func.value, ast.Call)
                and isinstance(func.value.func, ast.Attribute) and func.value.func.attr == "groupby"):
            how = self.fold(node.args[0]) if len(node.args) == 1 and not node.keywords else None
            g = func.value
            if how not in ("sum", "max", "min", "count", "mean") or len(g.args) != 1 or g.keywords:
                self.fail(node, "groupby(key).transform() supports one of 'sum', 'max', 'min', 'count', 'mean'")
            return f"_group_transform({self.visit(g.func.value)}, {self.visit(g.args[0])}, {how!r})"
        # <column expression>.<method>(...)
        if isinstance(func, ast.Attribute):
            target = self.visit(func.value)
            method = func.attr
            kw = {k.arg: k.value for k in node.keywords}
            if method == "clip":
                names = ["lower", "upper"]
                vals = dict(zip(names, node.args))
                vals.update({k: v for k, v in kw.items() if k in names})
                if set(kw) - set(names) or len(node.args) > 2:
                    self.fail(node, "clip() only supports lower and upper")
                lower = self.visit(vals["lower"]) if "lower" in vals else "None"
                upper = self.visit(vals["upper"]) if "upper" in vals else "None"
                return f"_clip({target}, {lower}, {upper})"
            if method == "pow":
                if len(node.args) != 1 or kw:
                    self.fail(node, "pow() takes one exponent")
                return f"({target} ** {self.visit(node.args[0])})"
            if method == "isin":
                if len(node.args) != 1 or kw:
                    self.fail(node, "isin() takes one list")
                return f"np.isin({target}, {self.visit(node.args[0])})"
            if method == "between":
                if len(node.args) != 2:
                    self.fail(node, "between() needs a lower and an upper bound")
                inclusive = "both"
                if "inclusive" in kw:
                    v = kw["inclusive"]
                    if not (isinstance(v, ast.Constant) and v.value in ("both", "neither", "left", "right")):
                        self.fail(node, "inclusive must be 'both', 'neither', 'left' or 'right'")
                    inclusive = v.value
                lo, hi = self.visit(node.args[0]), self.visit(node.args[1])
                lop = ">=" if inclusive in ("both", "left") else ">"
                hop = "<=" if inclusive in ("both", "right") else "<"
                return f"(({target} {lop} {lo}) & ({target} {hop} {hi}))"
            if method in ("isnull", "isna", "notnull", "notna"):
                if node.args or kw:
                    self.fail(node, f"{method}() takes no arguments")
                return f"{'~' if method.startswith('not') else ''}_isnull({target})"
            if method in ("sum", "max", "min", "mean") and not node.args and not kw:
                # a whole column's total (one value): NumPy's on an array 1.x's formula makes with NumPy
                # (np.where(...).sum(): missing values count), pandas' on a column (missing values skipped)
                how = "_np_agg" if self.numpy_array(func.value) else "_pd_agg"
                self.aggregates = True
                return f"{how}({target}, {method!r})"
            if method == "fillna":
                if len(node.args) != 1 or kw:
                    self.fail(node, "fillna() takes one value")
                return f"_fillna({target}, {self.visit(node.args[0])})"
            if method == "where":
                # pandas Series.where(cond, other): the value where cond, else other
                args = list(node.args)
                if "cond" in kw:
                    args.insert(0, kw.pop("cond"))
                if "other" in kw:
                    args.append(kw.pop("other"))
                if len(args) != 2 or kw:
                    self.fail(node, "where() takes a condition and another value")
                return f"_where({target}, {self.visit(args[0])}, {self.visit(args[1])})"
            if method == "apply" and len(node.args) == 1 and not kw and isinstance(node.args[0], ast.Lambda):
                text = ast.unparse(node.args[0])
                try:
                    ValueLambda(text)  # checked now
                except ValueError as err:
                    self.fail(node, f"apply(): {err}")
                return f"_apply({target}, {text!r})"
            if method == "apply":
                # Series.apply(np.<ufunc>) applies the ufunc to the whole column
                f = node.args[0] if len(node.args) == 1 and not kw else None
                if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                        and f.value.id == "np" and f.attr in NP_FUNCTIONS):
                    self.fail(node, f"apply() supports np.<function> from {sorted(NP_FUNCTIONS)}")
                return f"np.{f.attr}({target})"
            if method == "replace":
                if len(node.args) != 2 or kw:
                    self.fail(node, "replace() takes the value to replace and its replacement")
                return f"_replace({target}, {self.visit(node.args[0])}, {self.visit(node.args[1])})"
            if method == "shift":
                periods = self.fold(node.args[0]) if node.args else kw.get("periods") and self.fold(kw["periods"])
                if not isinstance(periods, int) or (node.args and kw) or len(node.args) > 1:
                    self.fail(node, "shift() takes a whole number of rows")
                return f"_shift({target}, {periods})"
            if method == "map" and len(node.args) == 1 and not kw and isinstance(node.args[0], (ast.Attribute, ast.Subscript)) \
                    and isinstance(node.args[0].value, ast.Name) and node.args[0].value.id in self.table_columns:
                # trips.tour_id.map(tours.number_of_participants): pandas maps by the column's index,
                # as reindex(tours.number_of_participants, trips.tour_id) (missing IDs: missing values)
                return self.reindex(ast.Call(func=ast.Name(id="reindex", ctx=ast.Load()),
                                             args=[node.args[0], node.func.value], keywords=[]))
            if method == "map":
                # na_action='ignore' leaves missing values missing, as a dictionary does anyway
                if kw.keys() == {"na_action"} and isinstance(kw["na_action"], ast.Constant) \
                        and kw["na_action"].value == "ignore":
                    kw = {}
                if len(node.args) != 1 or kw:
                    self.fail(node, "map() takes one dictionary")
                return f"_map({target}, {_literal(self.mapping(node.args[0]))})"
            if method == "astype":
                if len(node.args) != 1 or kw:
                    self.fail(node, "astype() takes one type")
                a = node.args[0]
                if (isinstance(a, ast.Name) and a.id == "str") or (isinstance(a, ast.Constant) and a.value == "str"):
                    return f"_astype_str({target})"  # pandas: every value through str(), missing ones too
                if isinstance(a, ast.Name) and a.id in ASTYPE_NAMES:
                    return f"_astype({target}, {a.id})"
                if isinstance(a, ast.Constant) and a.value in ASTYPE_STRINGS:
                    return f"_astype({target}, {a.value!r})"
                if (isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name)
                        and a.value.id == "np" and a.attr in ASTYPE_STRINGS):
                    return f"_astype({target}, np.{a.attr})"
                self.fail(node, f"astype() supports {sorted(ASTYPE_NAMES)} and {sorted(ASTYPE_STRINGS)}")
            self.fail(node, f"method .{method}() is not supported")
        self.fail(node, "unsupported function call")

    _NUMPY_ARRAYS = {"where", "select", "array", "asarray", "stack", "argmin", "argmax", "zeros", "ones", "full"}

    def numpy_array(self, node: ast.AST) -> bool:
        """Whether 1.x's eval makes this value a NumPy array rather than a pandas column: NumPy's
        functions that build a new array (np.where, ...), .values, and arithmetic on those only."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            f = node.func
            if isinstance(f.value, ast.Name) and f.value.id == "np":
                return f.attr in self._NUMPY_ARRAYS
            return f.attr == "to_numpy"
        if isinstance(node, ast.Attribute):
            return node.attr == "values"
        if isinstance(node, ast.BinOp):
            sides = [node.left, node.right]
            return any(self.numpy_array(x) for x in sides) and all(
                self.numpy_array(x) or self.fold(x) is not _NOT_CONSTANT for x in sides)
        if isinstance(node, ast.UnaryOp):
            return self.numpy_array(node.operand)
        return False

    def df_get(self, node: ast.Call) -> str:
        """df.get('column', default): the column, or the default when the table doesn't have it."""
        kw = {k.arg: k.value for k in node.keywords}
        args = list(node.args) + ([kw.pop("default")] if "default" in kw else [])
        name = self.fold(args[0]) if args else None
        if kw or len(args) > 2 or not isinstance(name, str):
            self.fail(node, "df.get() takes a column name in quotes and a default")
        if self.df_columns is None:
            if name in self.df_absent:
                return self.visit(args[1]) if len(args) > 1 else "None"
            if self.df_get_reads:  # the rows' column if they have it, else the default (decided per run)
                self.columns.add(name)
                self.optional.add(name)
                default = self.visit(args[1]) if len(args) > 1 else "None"
                return f"(c[{name!r}] if {name!r} in c else {default})"
            raise NeedsColumns(f"formula {self.formula!r}: df.get() needs the chooser's columns")
        if name in self.df_columns:
            return self.column(name)
        return self.visit(args[1]) if len(args) > 1 else "None"

    def series(self, node: ast.Call) -> str:
        """
        pd.Series(x, df.index): x for the table's rows (a single value repeated);
        pd.Series(x, dtype='str'): x as text, missing values kept missing (pandas).
        """
        kw = {k.arg: k.value for k in node.keywords}
        if len(node.args) == 2 and not kw:
            kw["index"] = node.args[1]
        elif len(node.args) != 1:
            self.fail(node, "pd.Series() takes values and index=df.index or dtype='str'")
        values = self.visit(node.args[0])
        index = kw.pop("index", None)
        dtype = kw.pop("dtype", None)
        if kw or (index is None) == (dtype is None):
            self.fail(node, "pd.Series() is supported as pd.Series(x, df.index) or pd.Series(x, dtype='str')")
        if index is not None:
            if not (isinstance(index, ast.Attribute) and index.attr == "index" and isinstance(index.value, ast.Name)
                    and index.value.id in self.df_names):
                self.fail(node, "pd.Series(x, index) needs index=df.index")
            return f"_full({values}, n)"
        if self.fold(dtype) != "str":
            self.fail(node, "pd.Series(x, dtype=...) supports dtype='str'")
        return f"_as_str({values})"

    def count_call(self, node: ast.Call, cl: CountingLambda) -> str:
        """
        _PERSON_COUNT('16 <= age', persons, households): for each of the df's rows
        (households), how many rows of the table (persons) with the df's ID in
        ``key`` meet the query, as 8-bit integers (or as pandas gives them,
        without 1.x's ``astype(np.int8)``). The query is a pandas query on the
        table's columns, its text worked out when the model loads.
        """
        if cl.counted is None:
            self.fail(node, "this counting function gives counts per key: use it as reindex_i(f(...), ids)")
        return self._count_where(node, cl, self.column(INDEX))

    def _count_mask(self, node: ast.Call, cl: CountingLambda) -> tuple[str, str]:
        """The queried table and the query as NumPy code (its text worked out at load time)."""
        if len(node.args) != cl.n_args or node.keywords:
            self.fail(node, f"the counting function takes {cl.n_args} arguments")
        values = [self.fold(node.args[i]) for i in cl.others]
        if any(v is _NOT_CONSTANT for v in values):
            self.fail(node, "the counting function's query must be worked out when the model loads")
        try:
            query_text = cl.query(*values)
        except (TypeError, ValueError, KeyError, IndexError) as err:
            self.fail(node, f"the counting function's query can't be built: {err}")
        if not isinstance(query_text, str):
            self.fail(node, "the counting function's query must be text")
        table_node = node.args[cl.queried]
        if not (isinstance(table_node, ast.Name) and table_node.id in self.table_columns):
            self.fail(node, "the queried argument must be a table the model lists")
        if cl.counted is not None:
            df_node = node.args[cl.counted]
            if not (isinstance(df_node, ast.Name) and df_node.id in self.df_names):
                self.fail(node, "the counted-for argument must be the table being annotated")
        table = table_node.id
        if self.table_columns[table] is None:
            raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table '{table}'")
        try:
            query = parse_pandas_query(query_text)
        except (SyntaxError, tokenize.TokenError):
            self.fail(node, f"query {query_text!r} is not valid syntax")
        mask = self.query(query, table)
        if cl.key not in self.table_columns[table]:
            self.fail(node, f"table '{table}' has no column '{cl.key}'")
        self.tables.add((table, cl.key))
        return table, mask

    def _count_where(self, node: ast.Call, cl: CountingLambda, keys: str) -> str:
        table, mask = self._count_mask(node, cl)
        extra = ("" if cl.as_int8 else ", as_int8=False") + (f", offset={cl.offset}" if cl.offset else "")
        return f"t.count_where({table!r}, {cl.key!r}, {keys}, {mask}{extra})"

    def view_expr(self, node: ast.AST):
        """
        Code for some rows of a table (a TableView), or None: a view temporary
        (``_JOINT_TOURS``), ``T[mask]`` with a mask on table T's columns, or
        ``V[mask]`` on a view's columns. Returns (code, table) or None.
        """
        if isinstance(node, ast.Name) and node.id in self.views and node.id in self.assigned:
            self.names.add(node.id)
            return f"v[{node.id!r}]", self.views[node.id]
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            key = self.fold(node.slice)
            if isinstance(key, (str, list)):
                return None  # a column, or columns, not rows
            if node.value.id in self.views and node.value.id in self.assigned:
                base, prov = self.view_expr(node.value)
                return f"{base}.filter({self.visit(node.slice)})", prov
            if node.value.id in self.df_names:  # some of the rows being annotated: df[mask]
                if self.df_columns is None:
                    raise NeedsColumns(f"formula {self.formula!r}: needs the columns of the rows annotated")
                return f"_DfView(c, {self.visit(node.slice)})", {col: DF_ROWS for col in self.df_columns}
            if node.value.id in self.table_columns and not (node.value.id in self.df_names):
                table = node.value.id
                prov = self.provenance(table)  # raises NeedsColumns until the columns are known
                return f"t.view({table!r}, {self.whole_columns(node.slice, table)})", prov
        if isinstance(node, ast.Call):
            merged = self.merge_view(node)
            if merged is not None:
                return merged
        return None

    def provenance(self, table: str) -> dict:
        """Each column of a table, mapped to the table (for a view of its rows)."""
        cols = self.table_columns.get(table)
        if cols is None:
            raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table '{table}'")
        return {c: table for c in cols}

    def view_column(self, node, prov, name: str) -> str:
        """The table a view's column comes from (recorded as read)."""
        if prov is None:
            raise NeedsColumns(f"formula {self.formula!r}: needs the columns of the tables it selects from")
        table = prov.get(name)
        if table is None:
            self.fail(node, f"no column '{name}' among {sorted(prov)}")
        if table is DF_ROWS:
            self.column(name)  # a column of the rows annotated, read from c
        else:
            self.tables.add((table, name))
        return table

    def merge_view(self, node: ast.Call):
        """
        1.x's ``pd.merge(A[['k', ...]], B[[...]], left_on='k', right_index=True,
        how='left')``: A's rows, in order, with B's columns for A's key; as
        (code, provenance), or None if it isn't that.
        """
        func = node.func
        if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "pd"
                and func.attr == "merge"):
            return None
        kw = {k.arg: self.fold(k.value) for k in node.keywords}
        sides = []
        reset = []  # sides written T.reset_index()[[...]]: T's row IDs are a column
        for arg in node.args:
            cols = self.fold(arg.slice) if isinstance(arg, ast.Subscript) else None
            base = arg.value if isinstance(arg, ast.Subscript) else None
            if (isinstance(base, ast.Call) and isinstance(base.func, ast.Attribute) and base.func.attr == "reset_index"
                    and not base.args and not base.keywords and isinstance(base.func.value, ast.Name)):
                reset.append(len(sides))
                arg = ast.Subscript(value=base.func.value, slice=arg.slice, ctx=ast.Load())
            if not (isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name)
                    and arg.value.id in self.table_columns and isinstance(cols, list)
                    and all(isinstance(c, str) for c in cols)):
                self.fail(node, "pd.merge() is supported as pd.merge(A[[columns]], B[[columns]], left_on=..., "
                                "right_index=True, how='left')")
            sides.append((arg.value.id, cols))
        # pd.merge(A[[k, ...]], B.reset_index()[[k, ...]], on=k, how='left'), k B's row IDs: the same
        # rows and values as left_on=k, right_index=True
        if (len(sides) == 2 and reset == [1] and set(kw) == {"on", "how"} and kw["how"] == "left"
                and isinstance(kw["on"], str) and kw["on"] in sides[1][1]
                and kw["on"] not in (self.table_columns.get(sides[1][0]) or ())):
            key = kw["on"]
            sides[1] = (sides[1][0], [c for c in sides[1][1] if c != key])
            kw = {"left_on": key, "right_index": True, "how": "left"}
        elif reset:
            self.fail(node, "pd.merge() with T.reset_index() is supported as pd.merge(A[[k, ...]], "
                            "T.reset_index()[[k, ...]], on=k, how='left'), k T's row IDs")
        if len(sides) != 2 or kw != {"left_on": kw.get("left_on"), "right_index": True, "how": "left"} \
                or not isinstance(kw.get("left_on"), str):
            self.fail(node, "pd.merge() is supported as pd.merge(A[[columns]], B[[columns]], left_on=..., "
                            "right_index=True, how='left')")
        (left, lcols), (right, rcols) = sides
        key = kw["left_on"]
        lprov, rprov = self.provenance(left), self.provenance(right)
        for table, cols, prov in ((left, lcols, lprov), (right, rcols, rprov)):
            missing = [c for c in cols if c not in prov]
            if missing:
                self.fail(node, f"table '{table}' has no columns {missing}")
        if key not in lcols:
            self.fail(node, f"the key '{key}' must be one of the left table's columns")
        if set(lcols) & set(rcols):
            self.fail(node, "columns in both tables (pandas would rename them) are not supported")
        self.tables.add((left, key))
        prov = {c: left for c in lcols}
        prov.update({c: right for c in rcols})
        return f"t.merged_view({left!r}, {key!r}, {right!r}, {rcols!r})", prov

    def group_size_expr(self, node: ast.AST):
        """``X.groupby('key').size()`` on a view (or table): code giving 1.x's counts per key, or None."""
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "size"
                and not node.args and not node.keywords and isinstance(node.func.value, ast.Call)):
            return None
        g = node.func.value
        if not (isinstance(g.func, ast.Attribute) and g.func.attr == "groupby" and len(g.args) == 1
                and not g.keywords and self._group_key(g.args[0]) is not None):
            return None
        view = self.view_expr(g.func.value)
        if view is None:
            return None
        code, prov = view
        key = self._group_key(g.args[0])
        self.view_column(node, prov, key)
        return f"{code}.group_size({key!r})"

    def _group_key(self, node: ast.AST) -> str | None:
        """A groupby key: 'column', or ['column'] (pandas gives the same counts, by the column)."""
        key = self.fold(node)
        if isinstance(key, list) and len(key) == 1:
            key = key[0]
        return key if isinstance(key, str) else None

    def window_function(self, node: ast.Call, name: str) -> str:
        """
        1.x's time-window functions (components/overlap.py), reading the
        ``person_windows`` table, which the step lists for its formulas:
        hh_time_window_overlap(households, persons) and
        person_time_window_overlap(persons) give columns aa, cc and ac;
        person_max_window(persons) a column.
        """
        if "person_windows" not in self.table_columns:
            self.fail(node, f"{name}() needs the time windows, which this step doesn't provide")
        windows = self.table_columns["person_windows"]
        if windows is None:
            raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table 'person_windows'")
        self.tables.update(("person_windows", c) for c in windows)
        if name == "person_available_periods":  # person_available_periods(persons, start_bin=8, ...)
            kw = {k.arg: self.fold(k.value) for k in node.keywords}
            if set(kw) - {"start_bin", "end_bin", "continuous"} or any(v is _NOT_CONSTANT for v in kw.values()):
                self.fail(node, "person_available_periods() takes start_bin, end_bin and continuous (constants)")
            if not (len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id in self.df_names):
                self.fail(node, "person_available_periods() takes the persons being annotated (df)")
            options = ", ".join(f"{k}={v!r}" for k, v in kw.items())
            return f"t.person_available_periods({self.column(INDEX)}{', ' + options if options else ''})"
        if node.keywords:
            self.fail(node, f"{name}() takes no keyword arguments")
        args = node.args
        if name == "hh_time_window_overlap":
            if not (len(args) == 2 and isinstance(args[0], ast.Name) and args[0].id in self.df_names
                    and isinstance(args[1], ast.Name) and args[1].id in self.table_columns):
                self.fail(node, "hh_time_window_overlap() takes the households (df) and the persons table")
            table = args[1].id
            for c in ("household_id", "adult"):
                if c not in (self.table_columns[table] or ()):
                    self.fail(node, f"table '{table}' has no column '{c}'")
                self.tables.add((table, c))
            return f"t.hh_time_window_overlap({table!r}, {self.column(INDEX)})"
        if len(args) != 1 or not isinstance(args[0], ast.Name):
            self.fail(node, f"{name}() takes the persons")
        if args[0].id in self.df_names:  # the persons being annotated
            if name == "person_max_window":
                return f"t.person_max_window({self.column(INDEX)})"
            return (f"t.person_time_window_overlap({self.column(INDEX)}, {self.column('household_id')}, "
                    f"{self.column('adult')})")
        table = args[0].id
        if name == "person_time_window_overlap" and table in self.table_columns:  # a whole table's persons
            for c in ("household_id", "adult"):
                if c not in (self.table_columns[table] or ()):
                    self.fail(node, f"table '{table}' has no column '{c}'")
                self.tables.add((table, c))
            return f"t.person_time_window_overlap_of({table!r})"
        self.fail(node, f"{name}() of '{table}' is not supported")

    def query(self, node: ast.AST, table: str) -> str:
        """A pandas query string (bare names are the table's columns) as NumPy code."""
        if isinstance(node, ast.Name):
            if node.id not in self.table_columns[table]:
                self.fail(node, f"table '{table}' has no column '{node.id}'")
            self.tables.add((table, node.id))
            return f"t.col({table!r}, {node.id!r})"
        if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int, float, str)):
            return repr(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
            return f"(~{self.query(node.operand, table)})"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return f"(-{self.query(node.operand, table)})"
        if isinstance(node, ast.BoolOp):
            op = " & " if isinstance(node.op, ast.And) else " | "
            return "(" + op.join(self.query(v, table) for v in node.values) + ")"
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            op = " & " if isinstance(node.op, ast.BitAnd) else " | "
            return f"({self.query(node.left, table)}{op}{self.query(node.right, table)})"
        if isinstance(node, ast.Compare):
            ops = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
            parts, left = [], node.left
            for op, right in zip(node.ops, node.comparators):
                if type(op) not in ops:
                    self.fail(node, "unsupported comparison in a query")
                parts.append(f"({self.query(left, table)} {ops[type(op)]} {self.query(right, table)})")
                left = right
            return parts[0] if len(parts) == 1 else "(" + " & ".join(parts) + ")"
        self.fail(node, "unsupported syntax in a query")

    def group_sum(self, node) -> tuple[str, ast.AST, str] | None:
        """
        X.groupby(T.key).sum() -> (T, X, key), else None. X is a column of T
        or an expression on T's columns, e.g. (persons.adult & persons.active).astype(int).
        """
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "sum" and not node.args and not node.keywords):
            return None
        g = node.func.value
        if not (isinstance(g, ast.Call) and isinstance(g.func, ast.Attribute) and g.func.attr == "groupby"
                and len(g.args) == 1 and not g.keywords):
            return None
        x, key = g.func.value, g.args[0]
        if not (isinstance(key, ast.Attribute) and isinstance(key.value, ast.Name)
                and key.value.id in self.table_columns):
            return None
        table = key.value.id
        named = {n.id for n in ast.walk(x) if isinstance(n, ast.Name)}
        if named & (set(self.table_columns) - {table}) or named & ({"df"} | set(self.df_names)) \
                or table not in named:
            return None  # X must read this table's columns only
        cols = self.table_columns[table]
        if cols is None:
            raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table '{table}'")
        if key.attr not in cols:
            self.fail(node, f"table '{table}' has no column '{key.attr}'")
        self.tables.add((table, key.attr))
        return table, x, key.attr

    def whole_columns(self, node: ast.AST, table: str) -> str:
        """An expression on a table's columns, over all its rows (not looked up for some IDs)."""
        if self._lookup is not None:
            self.fail(node, "a grouped sum inside reindex() is not supported")
        self._lookup = (table, None)
        try:
            return self.visit(node)
        finally:
            self._lookup = None

    def reindex(self, node: ast.Call) -> str:
        """
        reindex(land_use.TOPOLOGY, df.destination) -> t('land_use', 'TOPOLOGY', c['destination']).
        The first argument can also be element-by-element arithmetic on one
        table's columns, e.g. reindex(land_use.LANDAREA * 640, ...): the
        columns are looked up first, then the arithmetic is done, which gives
        the same values.
        """
        if len(node.args) != 2 or node.keywords:
            self.fail(node, "reindex() takes a table column and the IDs to look up")
        if self._lookup is not None:
            self.fail(node, "reindex() inside reindex() is not supported")
        # a column of an earlier row's result, looked up by its IDs: reindex(_P_OVERLAPS.aa, df.person_id)
        first = node.args[0]
        if (isinstance(first, (ast.Attribute, ast.Subscript)) and isinstance(first.value, ast.Name)
                and first.value.id in self.assigned):
            key = first.attr if isinstance(first, ast.Attribute) else self.fold(first.slice)
            if not isinstance(key, str):
                self.fail(node, "reindex() of a result needs a column name")
            self.names.add(first.value.id)
            return f"_reindex_columns({self.visit(first.value)}, {key!r}, {self.visit(node.args[1])})"
        if (isinstance(first, (ast.Attribute, ast.Subscript)) and isinstance(first.value, ast.Name)
                and first.value.id in self.df_names):
            # the rows' own column, looked up by their IDs: reindex(df.selected_vehicle, df.parent_tour_id)
            return f"_series_reindex(pd.Series({self.visit(first)}, index={self.column(INDEX)}), " \
                   f"{self.visit(node.args[1])})"
        # how many of the rows have each key, looked up by a column: reindex(df.groupby('zone').size(), df.zone)
        if (isinstance(first, ast.Call) and isinstance(first.func, ast.Attribute) and first.func.attr == "size"
                and not first.args and isinstance(first.func.value, ast.Call)
                and isinstance(first.func.value.func, ast.Attribute) and first.func.value.func.attr == "groupby"
                and isinstance(first.func.value.func.value, ast.Name)
                and first.func.value.func.value.id in self.df_names
                and len(first.func.value.args) == 1 and not first.func.value.keywords):
            col = self.fold(first.func.value.args[0])
            if not isinstance(col, str):
                self.fail(node, "groupby() needs a column name in quotes")
            return f"_series_reindex(_group_size({self.column(col)}), {self.visit(node.args[1])})"
        # reindex(T[mask].set_index('key').column, ids): a column of some rows of a table, looked up by
        # another of its columns (pandas: an error if two of those rows have the same key)
        if (isinstance(first, (ast.Attribute, ast.Subscript)) and isinstance(first.value, ast.Call)
                and isinstance(first.value.func, ast.Attribute) and first.value.func.attr == "set_index"
                and len(first.value.args) == 1 and not first.value.keywords):
            view = self.view_expr(first.value.func.value)
            key = self.fold(first.value.args[0])
            col = first.attr if isinstance(first, ast.Attribute) else self.fold(first.slice)
            if view is not None and isinstance(key, str) and isinstance(col, str):
                code, prov = view
                for c in (key, col):
                    self.view_column(first, prov, c)
                return f"_keyed_reindex({code}.col({col!r}), {code}.col({key!r}), {self.visit(node.args[1])})"
        agg = self.group_agg(first)  # reindex(T.groupby('key')['column'].mean(), ids)
        if agg is not None:
            table, key, col, how = agg
            return f"t.agg_values({table!r}, {key!r}, {col!r}, {how!r}, {self.visit(node.args[1])})"
        tables = {n.id for n in ast.walk(node.args[0])
                  if isinstance(n, ast.Name) and n.id in self.table_columns}
        if len(tables) != 1:
            known = sorted(self.table_columns) or "none"
            self.fail(node, f"reindex() needs columns of one table the model lists (tables: {known})")
        table = tables.pop()
        if self.table_columns[table] is None:
            raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table '{table}'")
        self._lookup = (table, self.visit(node.args[1]))
        try:
            return self.visit(node.args[0])
        finally:
            self._lookup = None

    GROUP_AGGS = ("mean", "max", "min", "sum")

    def group_agg(self, node: ast.AST) -> tuple[str, str, str, str] | None:
        """T.groupby('key')['column'].mean() (or T.groupby('key').column.mean(); also max, min, sum, and
        .agg('max') ...): (T, key, column, how), or None for another expression."""
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, (ast.Subscript, ast.Attribute))):
            return None
        if node.func.attr in self.GROUP_AGGS and not node.args and not node.keywords:
            how = node.func.attr
        elif node.func.attr == "agg" and len(node.args) == 1 and not node.keywords:
            how = self.fold(node.args[0])
            if how not in self.GROUP_AGGS:
                return None
        else:
            return None
        g = node.func.value.value
        if not (isinstance(g, ast.Call) and isinstance(g.func, ast.Attribute) and g.func.attr == "groupby"
                and isinstance(g.func.value, ast.Name) and g.func.value.id in self.table_columns
                and len(g.args) == 1 and not g.keywords):
            return None
        picked = node.func.value
        col = self.fold(picked.slice) if isinstance(picked, ast.Subscript) else picked.attr
        table, key = g.func.value.id, self.fold(g.args[0])
        if not (isinstance(key, str) and isinstance(col, str)):
            self.fail(node, f"groupby('column')['column'].{how}() needs column names in quotes")
        if self.table_columns[table] is None:
            raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table '{table}'")
        for c in (key, col):
            if c not in self.table_columns[table]:
                self.fail(node, f"table '{table}' has no column '{c}'")
            self.tables.add((table, c))
        return table, key, col, how

    def reindex_i(self, node: ast.Call) -> str:
        """
        reindex_i(joint_tour_participants.groupby('person_id').size(), df.person_id):
        how many rows of a table each ID has (0 if none), as 8-bit integers,
        like 1.x's reindex_i. Also reindex_i(table.column, ids), with 0 for
        missing IDs.
        """
        if len(node.args) != 2 or node.keywords:
            self.fail(node, "reindex_i() takes a table column (or group size) and the IDs to look up")
        arg = node.args[0]
        keys = self.visit(node.args[1])
        # f(query, table) where f gives the counts per key: reindex_i(_HH_PERSON_COUNT('age < 5', persons), ids)
        if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id in self.count_functions
                and self.count_functions[arg.func.id].counted is None):
            table, mask = self._count_mask(arg, self.count_functions[arg.func.id])
            return f"_as_int8(t.count_where({table!r}, {self.count_functions[arg.func.id].key!r}, {keys}, {mask}, " \
                   f"as_int8=False))"
        # df.groupby('col').size(): how many of the rows have each value
        if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == "size"
                and not arg.args and isinstance(arg.func.value, ast.Call)
                and isinstance(arg.func.value.func, ast.Attribute) and arg.func.value.func.attr == "groupby"
                and isinstance(arg.func.value.func.value, ast.Name) and arg.func.value.func.value.id in self.df_names
                and len(arg.func.value.args) == 1 and not arg.func.value.keywords):
            col = self.fold(arg.func.value.args[0])
            if not isinstance(col, str):
                self.fail(node, "groupby() needs a column name in quotes")
            return f"_reindex_i(_group_size({self.column(col)}), {keys})"
        # V.groupby('col').size(), V some rows of a table (a view)
        if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == "size" \
                and isinstance(arg.func.value, ast.Call) and isinstance(arg.func.value.func, ast.Attribute) \
                and self.view_expr(arg.func.value.func.value) is not None \
                and not (isinstance(arg.func.value.func.value, ast.Name)
                         and arg.func.value.func.value.id in self.table_columns):
            return f"_reindex_i({self.group_size_expr(arg)}, {keys})"
        # T.groupby('col').size()
        if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == "size"
                and not arg.args and isinstance(arg.func.value, ast.Call)):
            g = arg.func.value
            if (isinstance(g.func, ast.Attribute) and g.func.attr == "groupby"
                    and isinstance(g.func.value, ast.Name) and g.func.value.id in self.table_columns
                    and len(g.args) == 1 and isinstance(self.fold(g.args[0]), str)):
                table, col = g.func.value.id, self.fold(g.args[0])
                if self.table_columns[table] is None:
                    raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table '{table}'")
                if col not in self.table_columns[table]:
                    self.fail(node, f"table '{table}' has no column '{col}'")
                self.tables.add((table, col))
                return f"_as_int8(t.count({table!r}, {col!r}, {keys}))"
        if (isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name)
                and arg.value.id in self.table_columns):
            table, col = arg.value.id, arg.attr
            if self.table_columns[table] is None:
                raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table '{table}'")
            if col not in self.table_columns[table]:
                self.fail(node, f"table '{table}' has no column '{col}'")
            self.tables.add((table, col))
            return f"_as_int8(t.fill({table!r}, {col!r}, {keys}, 0))"
        self.fail(node, "reindex_i() supports table.column or table.groupby('column').size()")

    def skim_lookup(self, node: ast.Call, accessor: str) -> str:
        """skim_dict.lookup(o, d, ('SOV_DIST', 'MD')) -> s.lookup('SOV_DIST__MD', o, d)"""
        if len(node.args) != 3 or node.keywords:
            self.fail(node, "lookup() takes origins, destinations and a skim name")
        key = self.fold(node.args[2])
        if isinstance(key, (list, tuple)) and len(key) == 2 and all(isinstance(x, str) for x in key):
            name = f"{key[0]}__{key[1]}"
        elif isinstance(key, str):
            name = key
        else:
            self.fail(node, "skim name must be 'NAME' or ('NAME', 'PERIOD')")
        self.skims.add(name)
        self.skim_uses.add((accessor, name, "lookup"))
        return f"s.lookup({name!r}, {self.visit(node.args[0])}, {self.visit(node.args[1])})"

    def table_column(self, node: ast.AST, table: str, name: str) -> str:
        """A table's column inside reindex(): looked up for the reindex keys."""
        lookup = self._lookup
        if lookup is None or lookup[0] != table:
            self.fail(node, f"columns of '{table}' can only be used inside reindex()")
        if self.table_columns[table] is None:
            raise NeedsColumns(f"formula {self.formula!r}: needs the columns of table '{table}'")
        if name not in self.table_columns[table]:
            self.fail(node, f"table '{table}' has no column '{name}'")
        self.tables.add((table, name))
        if lookup[1] is None:  # whole column (inside a grouped sum)
            return f"t.col({table!r}, {name!r})"
        return f"t({table!r}, {name!r}, {lookup[1]})"

    def mapping(self, node: ast.AST) -> dict:
        """A dictionary for .map(): a constant, a literal, or {k: v for k, v in CONSTANT.items()}."""
        if isinstance(node, ast.DictComp) and len(node.generators) == 1:
            gen = node.generators[0]
            it = gen.iter
            if (isinstance(gen.target, ast.Tuple) and len(gen.target.elts) == 2
                    and all(isinstance(e, ast.Name) for e in gen.target.elts)
                    and isinstance(node.key, ast.Name) and isinstance(node.value, ast.Name)
                    and node.key.id == gen.target.elts[0].id and node.value.id == gen.target.elts[1].id
                    and not gen.ifs and isinstance(it, ast.Call) and not it.args
                    and isinstance(it.func, ast.Attribute) and it.func.attr == "items"):
                node = it.func.value  # {k: v for k, v in X.items()} is X
            else:
                self.fail(node, "only {k: v for k, v in NAME.items()} is supported")
        if isinstance(node, ast.Dict):
            keys = [self.fold(k) for k in node.keys]
            vals = [self.fold(v) for v in node.values]
            if any(x is _NOT_CONSTANT for x in keys + vals):
                self.fail(node, "map() dictionary must hold constants")
            return dict(zip(keys, vals))
        value = self.fold(node)
        if not isinstance(value, dict):
            self.fail(node, "map() needs a dictionary constant")
        return value

    def cut(self, node: ast.Call) -> str:
        kw = {k.arg: k.value for k in node.keywords}
        if len(node.args) != 1 or set(kw) != {"bins", "labels"}:
            self.fail(node, "pd.cut() is supported as pd.cut(x, bins=[...], labels=[...])")
        return f"_cut({self.visit(node.args[0])}, {self.visit(kw['bins'])}, {self.visit(kw['labels'])})"

    def uniform(self, node: ast.Subscript) -> str:
        """rng.random_for_df(df)[:, 0]: a uniform draw for each row, from its stream (1.x: one per row
        per call, made when the row runs)."""
        call = node.value
        if self.random_index is None:
            self.fail(node, "random draws are only available in assignment specs")
        if not (len(call.args) == 1 and not call.keywords and isinstance(call.args[0], ast.Name)
                and call.args[0].id in self.df_names):
            self.fail(node, "rng.random_for_df() must draw one number for the table's rows (df)")
        key = node.slice
        if not (isinstance(key, ast.Tuple) and len(key.elts) == 2 and isinstance(key.elts[0], ast.Slice)
                and key.elts[0].lower is None and key.elts[0].upper is None and key.elts[0].step is None
                and self.fold(key.elts[1]) == 0):
            self.fail(node, "rng.random_for_df(df) is supported as rng.random_for_df(df)[:, 0]")
        self.random_draws = True
        self.random_broadcast = False
        self.random_kind = "uniform"
        return f"r[:, {self.random_index}]"

    def lognormal(self, node: ast.Call) -> str:
        func = node.func
        if func.attr != "lognormal_for_df":
            self.fail(node, f"rng.{func.attr}() is not supported (only rng.lognormal_for_df)")
        if self.random_index is None:
            self.fail(node, "random draws are only available in assignment specs")
        if not (len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id in self.df_names):
            self.fail(node, "lognormal_for_df() must draw for the table's rows (df)")
        kw = {k.arg: k.value for k in node.keywords}
        if not {"mu", "sigma"} <= set(kw) or set(kw) - {"mu", "sigma", "broadcast", "scale"}:
            self.fail(node, "lognormal_for_df() takes mu, sigma, broadcast and scale")
        broadcast = self.fold(kw["broadcast"]) if "broadcast" in kw else None
        if broadcast is not None and not isinstance(broadcast, bool):
            self.fail(node, "broadcast must be True or False")
        # 1.x's assign_variables draws a spec's rng.lognormal_for_df(df, ...) all at once, before
        # its rows run (whatever broadcast says; broadcast=False makes 1.x fail). Written with
        # another name for the table (rng.lognormal_for_df(persons, ...)), 1.x calls the random
        # manager instead: one draw per row per call, through NumPy's lognormal unless broadcast=True.
        own_exp = False
        if node.args[0].id == "df":
            if broadcast is False:
                self.fail(node, "rng.lognormal_for_df(df, ..., broadcast=False) fails in 1.x (its draws for "
                                "df are made all at once)")
            self.random_broadcast = True
        else:
            self.random_broadcast = False
            own_exp = not broadcast
        scale = self.fold(kw["scale"]) if "scale" in kw else False
        if not isinstance(scale, bool):
            self.fail(node, "scale must be True or False")
        self.random_draws = True
        self.random_kind = "normal"
        return (f"_lognormal(r[:, {self.random_index}], {self.visit(kw['mu'])}, "
                f"{self.visit(kw['sigma'])}, scale={scale}{', c_exp=True' if own_exp else ''})")


def translate(
    formula: str,
    constants: Mapping[str, object] | None = None,
    *,
    python_mode: bool | None = None,
    assigned: set[str] = frozenset(),
    functions: Mapping[str, str] | None = None,
    skim_accessors: set[str] = frozenset(),
    coefficients: set[str] = frozenset(),
    df_columns: set[str] | None = None,
    tables: Mapping[str, set[str]] | None = None,
    settings: Mapping[str, object] | None = None,
    random_index: int | None = None,
    pandas_locals: bool = False,
    df_names: set[str] = frozenset({"df"}),
    objects: Mapping[str, set[str]] | None = None,
    count_functions: Mapping[str, str] | None = None,
    views: Mapping[str, str] | None = None,
    df_get_reads: bool = False,
    text_logic: bool = False,
    df_absent: set[str] = frozenset(),
    scalar_names: set[str] = frozenset(),
    whole_table: bool = False,
    fallback: bool = False,
) -> Translated:
    """
    Translate one spec formula to a NumPy expression over column arrays ``c``.

    ``python_mode`` defaults to "starts with @" (utility specs). Assignment
    specs are always Python style; for those, ``assigned`` names earlier
    variables (referenced as ``v[name]``), ``functions`` maps bare function
    names to NumPy (e.g. ``{'exp': 'np.exp'}``) and ``skim_accessors`` names
    the skim lookups available (referenced as ``s(accessor, skim_name)``).

    ``coefficients`` are names whose values are supplied at run time
    (``k[name]``); they take precedence over constants of the same name.
    ``df_columns`` and ``tables`` (table name -> its columns) let formulas
    test which columns exist and look up other tables' columns; ``settings``
    answers ``setting('name')``; ``random_index`` is the position of this
    formula's random draws, for ``rng.lognormal_for_df``.

    Plain-style (pandas) formulas: with ``pandas_locals``, bare names the
    model defines (earlier temporaries, coefficients, constants) come before
    columns, as in 1.x's interaction models. A plain-style formula that does
    arithmetic is evaluated with ``pandas.eval``, exactly as 1.x evaluates it:
    pandas.eval uses numexpr, whose type rules differ from NumPy's (e.g. a
    float32 column times an int64 column is computed in 32 bits), so NumPy
    code would not give the same last bits. Comparisons and logic give the
    same values either way and are written as NumPy code.

    ``df_names`` are other names for the chooser table (1.x's DF setting);
    ``objects`` maps names of objects the model provides to the methods
    formulas may call (e.g. ``{'tt': {'previous_tour_ends', ...}}``).
    """
    text = formula.strip()
    if python_mode is None:
        python_mode = text.startswith("@")
    if text.startswith("@"):
        text = text[1:]
    try:
        if python_mode:
            tree = ast.parse(text.strip(), mode="eval")
        else:  # pandas.eval's reading: & and | with the precedence of and/or
            tree = ast.Expression(body=parse_pandas_query(text))
    except (SyntaxError, tokenize.TokenError) as err:
        raise FormulaError(f"formula {formula!r} is not valid syntax: {getattr(err, 'msg', err)}") from None
    t = _Translator(formula, constants or {}, python_mode, assigned, functions, skim_accessors,
                    coefficients, df_columns, tables, settings, random_index,
                    pandas_locals, df_names, objects, count_functions, views, df_get_reads, text_logic,
                    df_absent, scalar_names=scalar_names, whole_table=whole_table)
    try:
        source = t.visit(tree)
    except (NeedsColumns, NotConstant):
        raise
    except FormulaError as err:
        if not (fallback and python_mode):
            raise
        # not one the translator recognises: evaluated as 1.x does it, for this formula only
        from .fallback import plan

        return plan(formula, tree, t, why=str(err))
    scalar = bool(python_mode) and t.scalar_test(tree.body)
    if not python_mode and _has_arithmetic(tree):
        names = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})
        mapping = ", ".join(f"{n!r}: {t.visit(ast.Name(id=n, ctx=ast.Load()))}" for n in names)
        source = f"_pandas_eval({text.strip()!r}, {{{mapping}}})"
    return Translated(formula=formula, source=source, columns=t.columns,
                      constants=t.used_constants, skims=t.skims, names=t.names,
                      skim_uses=t.skim_uses, coefficients=t.coefficients, tables=t.tables,
                      random_draws=t.random_draws, random_broadcast=t.random_broadcast,
                      random_kind=t.random_kind, aggregates=t.aggregates, scalar=scalar, wrapper=t.wrapper,
                      optional=t.optional - t.direct)


_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)


def _has_arithmetic(tree: ast.AST) -> bool:
    return any(isinstance(n, ast.BinOp) and isinstance(n.op, _ARITHMETIC) for n in ast.walk(tree))


def fold_constant(formula: str, constants: Mapping[str, object] | None = None, **kw):
    """
    The value of a Python-style formula if it can be worked out now (from
    constants, settings and which columns exist), else raises FormulaError.
    """
    text = formula.strip().lstrip("@")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as err:
        raise FormulaError(f"formula {formula!r} is not valid syntax: {err.msg}") from None
    t = _Translator(formula, constants or {}, True, **kw)
    value = t.fold(tree.body)
    if value is _NOT_CONSTANT:
        raise NotConstant(f"formula {formula!r} can't be worked out when the model loads")
    return value, t.used_constants


# --- helpers used by generated code -------------------------------------------


def _clip(x, lower=None, upper=None):
    """pandas Series.clip semantics for arrays (NaN stays NaN)."""
    if lower is None and upper is None:
        return x
    return np.clip(x, lower, upper)


def _other_than(groups, flags):
    """
    1.x's other_than: for each row, whether some *other* row of its group has
    the flag (rows with the flag need two in the group, rows without need one).
    """
    groups = np.asarray(groups)
    flags = np.asarray(flags, dtype=bool)
    counts = pd.Series(groups[flags]).value_counts()
    n = pd.Series(groups).map(counts).fillna(0).to_numpy()
    return np.where(flags, n > 1, n > 0)


def _where(x, cond, other):
    """pandas Series.where: the value where the condition holds, else ``other``."""
    return np.where(cond, x, other)


def _isnull(x):
    """pandas' isnull: missing values (NaN, None) of a column."""
    return np.asarray(pd.isna(np.asarray(x)))


def _astype_str(x):
    """pandas' Series.astype(str): every value through str() (a missing value becomes 'nan')."""
    return pd.Series(np.asarray(x, dtype=object)).astype(str).to_numpy()


def _as_str(x):
    """pandas' pd.Series(x, dtype='str'): the values as text, missing values kept missing."""
    return pd.Series(x, dtype="str").to_numpy()


def _str_contains(x, pattern, na=None):
    """pandas' Series.str.contains(pattern): whether each text has the pattern (a regular expression);
    missing for missing values, as pandas gives them (or ``na``)."""
    s = pd.Series(np.asarray(x, dtype=object))
    return (s.str.contains(pattern) if na is None else s.str.contains(pattern, na=na)).to_numpy()


def _str_len(x):
    """pandas' Series.str.len(): each text's length, missing for missing values."""
    return pd.Series(np.asarray(x, dtype=object)).str.len().to_numpy()


def _textop(a, b, op):
    """
    ``a | b``, ``a & b`` or ``a + b`` in an assignment formula. Where a side is
    text (object values), as pandas does it on 1.x's columns: for | and &,
    missing values count as False and the others by their truth value (e.g.
    SANDAG's ``x.isna() | x == ''`` reads ``(x.isna() | x) == ''``: all True,
    then all False); for +, text joined, missing where a side is missing.
    Otherwise NumPy's operator.
    """
    import operator

    f = {"|": operator.or_, "&": operator.and_, "+": operator.add}[op]
    if not any(isinstance(x, np.ndarray) and x.dtype == object for x in (a, b)):
        return f(a, b)
    r = f(pd.Series(a) if np.ndim(a) else a, pd.Series(b) if np.ndim(b) else b)
    return r.to_numpy() if isinstance(r, pd.Series) else r


def _str_split_part(x, sep, k):
    """pandas' X.str.split(sep).str[k]: each text's k-th piece (missing where it has fewer pieces, and for
    missing values)."""
    return pd.Series(np.asarray(x, dtype=object)).str.split(sep).str[k].to_numpy()


def _replace(x, old, new):
    """pandas' Series.replace(old, new): each value equal to old becomes new."""
    return pd.Series(np.asarray(x)).replace(old, new).to_numpy()


def _fillna(x, value):
    """pandas' fillna: missing values become ``value`` (floats' NaN; text's NaN or None)."""
    x = np.asarray(x)
    if x.dtype.kind == "f":
        return np.where(np.isnan(x), value, x)
    if x.dtype == object:
        missing = pd.isna(x)
        if missing.any():
            x = x.copy()
            x[missing] = value
    return x


def _map(x, mapping):
    """pandas Series.map(dict): values not in the dictionary become NaN."""
    return pd.Series(np.asarray(x)).map(mapping).to_numpy()


def _cut(x, bins, labels):
    """pandas pd.cut (right-closed bins); returns labels as a pandas Categorical."""
    return pd.cut(np.asarray(x), bins=bins, labels=labels)


def _whole_test(x, how, kind, guard):
    """
    any()/all() of a whole column: Python's (kind 'python': each value's truth), NumPy's or pandas'
    (missing values skipped). ``guard``: the rows here may be some of the table's only (a batch), so
    the tested column must be the same on every row; otherwise its answer could depend on which rows
    are evaluated together (1.x: a segment, a chunk), and the run stops rather than differ from 1.x.
    """
    if guard and np.ndim(x) and len(x) > 1 and pd.Series(np.asarray(x).ravel()).nunique(dropna=False) > 1:
        raise ValueError(f"{how}() of a column whose rows differ, evaluated on some of the rows at a time: "
                         f"its answer could depend on which rows are evaluated together (1.x evaluates it on "
                         f"a segment or a chunk), so asim_core supports it only where it evaluates every row "
                         f"at once (annotations)")
    if kind == "python":
        return {"any": any, "all": all}[how](np.asarray(x).ravel())
    if kind == "numpy":
        return getattr(np, how)(np.asarray(x))
    return getattr(pd.Series(np.asarray(x)), how)()


def _np_agg(x, how):
    """NumPy's total of an array (np.where(...).sum()): a missing value makes it missing."""
    return getattr(np, how)(np.asarray(x))


def _pd_agg(x, how):
    """pandas' total of a column (df.x.sum()): missing values skipped."""
    return getattr(pd.Series(np.asarray(x)), how)()


def _astype(x, dtype):
    return np.asarray(x.astype(dtype))


def _lognormal(draws, mu, sigma, scale=False, c_exp=False):
    """
    Lognormal values from standard normal draws, as 1.x's assign_variables
    does for rng.lognormal_for_df (scale=True: mu and sigma are the mean and
    standard deviation of the lognormal distribution itself). ``c_exp``: as
    NumPy's RandomState.lognormal works them out (1.x's draws one call at a
    time): exp(mu + sigma * draw) with C's exp, which NumPy's np.exp can
    differ from in the last digit.
    """
    if scale:
        x = 1 + ((sigma * sigma) / (mu * mu))
        mu = np.log(mu / (np.sqrt(x)))
        sigma = np.sqrt(np.log(x))
    if c_exp:
        import math

        values = np.broadcast_to(mu + sigma * np.asarray(draws, dtype=np.float64), np.shape(draws))
        def c_exp(v):  # C's exp: inf past the largest float, where Python's math.exp raises
            try:
                return math.exp(v)
            except OverflowError:
                return float("inf")

        return np.fromiter((c_exp(v) for v in values), dtype=np.float64, count=values.size).reshape(values.shape)
    return np.exp(draws * sigma + mu)


def _pandas_eval(expr, names):
    """A plain-style formula evaluated with pandas.eval, as 1.x's fast_eval does."""
    n = next((len(v) for v in names.values() if np.ndim(v)), None)
    index = pd.RangeIndex(n) if n is not None else None
    resolvers = {k: (pd.Series(v, index=index, copy=False) if np.ndim(v) else v)
                 for k, v in names.items()}
    out = pd.eval(expr, resolvers=[resolvers])
    return out.to_numpy() if isinstance(out, pd.Series) else out


def _shift(x, periods):
    """pandas Series.shift: move values down (or up, if negative) by rows, filling with missing."""
    return pd.Series(x).shift(periods).to_numpy()


def _as_int8(x):
    """1.x's reindex_i: missing values become 0, then 8-bit integers."""
    x = np.asarray(x)
    if x.dtype.kind == "f":
        x = np.where(np.isnan(x), 0, x)
    return x.astype(np.int8)


DF_ROWS = object()  # provenance of a view's columns that are the annotated rows' own


class _DfView:
    """Some of the rows being annotated (1.x: ``df[df.tour_type == 'shopping']``): their columns from ``c``."""

    def __init__(self, c, mask):
        self.c = c
        self.mask = np.asarray(mask, dtype=bool)

    def col(self, name: str) -> np.ndarray:
        return np.asarray(self.c[name])[self.mask]

    def ids(self) -> np.ndarray:
        return self.col(INDEX)

    def filter(self, mask) -> _DfView:
        keep = np.zeros(len(self.mask), dtype=bool)
        keep[np.flatnonzero(self.mask)[np.asarray(mask, dtype=bool)]] = True
        return _DfView(self.c, keep)

    def group_size(self, key: str) -> pd.Series:
        k = self.col(key)
        return pd.Series(k).groupby(k).size()


def _keyed_reindex(values, keys, ids):
    """pandas' Series(values, index=keys).reindex(ids): each ID's value (missing if no row has it)."""
    return pd.Series(np.asarray(values), index=np.asarray(keys)).reindex(np.asarray(ids)).to_numpy()


def _mode_first(values):
    """pandas' Series.mode()[0]: the most common value (the smallest of equally common ones)."""
    return pd.Series(np.asarray(values)).mode()[0]


def _group_shift(values, keys, periods):
    """pandas' df.groupby(keys)[column].shift(periods): each row, the value that many rows before it among
    the rows with its key (missing where there is none)."""
    return pd.Series(np.asarray(values)).groupby(np.asarray(keys)).shift(periods).to_numpy()


def _group_transform(values, keys, how):
    """pandas' Series.groupby(keys).transform(how): each row, its group's result."""
    return pd.Series(np.asarray(values)).groupby(np.asarray(keys)).transform(how).to_numpy()


def _group_size(keys) -> pd.Series:
    """pandas' df.groupby(key).size(): how many rows have each value."""
    k = np.asarray(keys)
    return pd.Series(k).groupby(k).size()


def _get_cols(names, mapping):
    """1.x's DataFrameMatrix.get_cols: np.vectorize(dict.get) over the names."""
    return np.vectorize(mapping.get)(np.asarray(names, dtype=object))


def _period_label(times, periods, labels):
    """1.x's network_los.skim_time_period_label for a column: pd.cut, then text."""
    if np.ndim(times) == 0:
        raise ValueError("skim_time_period_label() of a single value is not supported")
    return np.asarray(pd.cut(np.asarray(times), periods, labels=labels, ordered=False).astype(str), dtype=object)


class TableView:
    """Some rows of another table (1.x: ``tours[tours.tour_category == 'joint']``), by position."""

    def __init__(self, lookup, table: str, positions, joins: dict | None = None):
        self.lookup = lookup
        self.table = table
        self.positions = np.asarray(positions, dtype=np.int64)
        self.joins = dict(joins or {})  # column -> (other table, key column of this one)

    def col(self, name: str) -> np.ndarray:
        if name in self.joins:  # another table's column, for this table's key (a left merge)
            other, key = self.joins[name]
            return np.asarray(self.lookup(other, name, self.col(key)))
        return np.asarray(self.lookup.col(self.table, name))[self.positions]

    def ids(self) -> np.ndarray:
        """The rows' IDs (1.x: the view's index)."""
        return self.lookup.ids(self.table)[self.positions]

    def filter(self, mask) -> TableView:
        return TableView(self.lookup, self.table, self.positions[np.asarray(mask, dtype=bool)], self.joins)

    def group_size(self, key: str) -> pd.Series:
        """pandas' ``df.groupby(key).size()`` on these rows: rows per key."""
        k = self.col(key)
        return pd.Series(k).groupby(k).size()


def _series_reindex(series: pd.Series, ids) -> np.ndarray:
    """1.x's ``series.reindex(ids)``: values for the IDs, missing (a float) where absent."""
    return series.reindex(np.asarray(ids)).to_numpy()


def _reindex_i(series: pd.Series, ids, dtype=np.int8) -> np.ndarray:
    """1.x's reindex_i: values for the IDs, 0 where absent, as 8-bit integers."""
    return series.reindex(np.asarray(ids)).fillna(0).astype(dtype).to_numpy()


class IndexedColumns:
    """A result with several columns and the IDs of its rows (1.x: a DataFrame), e.g. the
    time-window overlaps of a table's persons, looked up with reindex(result.column, ids)."""

    def __init__(self, index, columns: dict):
        self.index = np.asarray(index)
        self.columns = dict(columns)


def _column_of(x, key):
    """One column of a result with several (a dict of columns, or IndexedColumns)."""
    cols = x.columns if isinstance(x, IndexedColumns) else x
    if not isinstance(cols, dict) or key not in cols:
        raise KeyError(f"no column {key!r} in the result")
    return cols[key]


def _reindex_columns(x, key, ids):
    """1.x's reindex(result.column, ids): the column's values for the IDs (missing if absent)."""
    if not isinstance(x, IndexedColumns):
        raise TypeError("reindex() of a result needs one with row IDs")
    return pd.Series(x.columns[key], index=x.index).reindex(np.asarray(ids)).to_numpy()


def _full(x, n):
    """A scalar result becomes a column of n equal values (1.x promotes scalars to Series);
    a result with several columns (a dict) is kept as it is."""
    if isinstance(x, (dict, IndexedColumns, TableView)):
        return x
    if np.ndim(x) == 0:
        if isinstance(x, np.ndarray):
            return np.full(n, x[()], dtype=x.dtype)
        return np.full(n, x, dtype=object if isinstance(x, str) else None)
    return x


RUNTIME_NAMESPACE = {"np": np, "_clip": _clip, "_fillna": _fillna, "_map": _map, "_cut": _cut,
                     "_astype": _astype, "_lognormal": _lognormal, "_full": _full,
                     "_pandas_eval": _pandas_eval, "_as_int8": _as_int8, "_shift": _shift,
                     "_other_than": _other_than, "_where": _where, "_column_of": _column_of,
                     "_reindex_columns": _reindex_columns, "_series_reindex": _series_reindex,
                     "_reindex_i": _reindex_i, "_DfView": _DfView, "_isnull": _isnull, "_get_cols": _get_cols,
                     "_as_str": _as_str, "_astype_str": _astype_str, "_str_contains": _str_contains, "_str_len": _str_len, "_str_split_part": _str_split_part, "_textop": _textop,
                     "_replace": _replace,
                     "_group_size": _group_size, "pd": pd, "_group_transform": _group_transform, "_group_shift": _group_shift,
                     "_keyed_reindex": _keyed_reindex, "_mode_first": _mode_first, "_apply": _apply, "_period_label": _period_label,
                     "_np_agg": _np_agg, "_pd_agg": _pd_agg, "_whole_test": _whole_test}

from .fallback import _eval_1x  # noqa: E402  (formulas evaluated as 1.x does: fallback.py)

RUNTIME_NAMESPACE["_eval_1x"] = _eval_1x


def build_function(name: str, items: list[tuple[str, Translated]], doc: str = "") -> str:
    """
    Python source for a function ``name(c, s=None, k=None)`` that yields one
    array (or scalar) per formula, in order, so callers can use each term and
    discard it before the next is computed. ``items`` are (label, translated
    formula) pairs. ``s`` looks up skims and ``k`` holds coefficient values
    used inside formulas. The source is plain NumPy code meant to be read by
    people.
    """
    lines = [f"def {name}(c, s=None, k=None):"]
    if doc:
        lines.append(f'    """{doc}"""')
    for label, tr in items:
        lines.append(f"    # {label}: {tr.formula}")
        lines.append(f"    yield {tr.source}")
    if not items:
        lines.append("    yield from ()")
    return "\n".join(lines) + "\n"


def build_assignment_function(name: str, items: list[tuple[str, str, Translated | object]],
                              doc: str = "", given: bool = False) -> str:
    """
    Python source for ``name(c, s, n, t=None, r=None, k=None)``, which
    evaluates assignments in order and returns ``v``, a dict of every
    assigned variable (temporary ones, starting with ``_``, included).

    ``items`` are (target, description, translated formula); a non-Translated
    third item is a value worked out when the model loaded (a scalar
    temporary such as ``_DF_IS_TOUR``), recorded as a comment. ``c`` maps
    column names to arrays, ``s(accessor, skim_name)`` returns skim values,
    ``n`` is the number of rows, ``t(table, column, ids)`` looks up another
    table, ``r`` holds random draws and ``k`` coefficient values.

    As in 1.x, a scalar result is made into a column of ``n`` values, except
    for targets in capitals starting with ``_``, which stay scalars.

    ``given``: the function takes ``g``, variables already worked out (by
    rows not in ``items``), which ``v`` starts with.
    """
    lines = [f"def {name}(c, s, n, t=None, r=None, k=None{', g=None' if given else ''}):"]
    if doc:
        lines.append(f'    """{doc}"""')
    lines.append("    v = dict(g or {})" if given else "    v = {}")
    for target, description, tr in items:
        if not isinstance(tr, Translated):
            lines.append(f"    # {description + ': ' if description else ''}{target} = {tr!r} "
                         f"(worked out when the model loaded)")
            continue
        lines.append(f"    # {description + ': ' if description else ''}{tr.formula}")
        if target == "_":
            lines.append(f"    {tr.source}")
        elif target.startswith("_") and target.isupper():
            lines.append(f"    v[{target!r}] = {tr.source}")
        else:
            lines.append(f"    v[{target!r}] = _full({tr.source}, n)")
    lines.append("    return v")
    return "\n".join(lines) + "\n"


def compile_function(source: str, name: str, filename: str = "<asim_core-generated>"):
    namespace = dict(RUNTIME_NAMESPACE)
    exec(compile(source, filename, "exec"), namespace)
    fn = namespace[name]
    # kept so the source can be compiled another way (another implementation of a seam)
    fn._asim_source, fn._asim_name = source, name
    return fn
