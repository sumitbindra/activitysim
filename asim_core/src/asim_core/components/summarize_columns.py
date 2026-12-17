"""
Which columns summarize's expressions can read, and when each table or
temporary is last used, so summarize builds its merged tables with only
those columns and lets go of each table once nothing reads it.

summarize evaluates the region's expressions as Python (as 1.x does), so a
column can only be left out when the expressions provably can't depend on
it. This module reads the expressions without running them (Python's
``ast``) and follows each merged table (``persons_merged``,
``households_merged``, ``tours``/``tours_merged``, ``trips_merged``) and
every frame made from one through the expressions:

- allowed: columns by a literal name (``df['a']``, ``df[['a', 'b']]``,
  ``df.a``, ``df.loc[rows, 'a']``); rows by a condition on columns
  (``df[df.a > 1]``) or a slice; ``len(df)``, ``df.index``;
  ``df.groupby('a')`` (or a list of names) then a column, ``.size()``,
  ``.ngroup()`` or ``.cumcount()``; ``reset_index``, ``copy``,
  ``sort_index``, ``head``, ``tail``; ``sort_values``/``set_index`` by
  literal names; ``drop_duplicates``/``dropna`` with a literal ``subset``;
  ``pd.merge``/``df.merge`` on literal keys with literal suffixes.
- anything else done with such a frame (e.g. ``df.sum()``,
  ``df.columns``, writing it to a file, passing it to a function) makes the
  answer "every column", as today.

The columns kept are every string and attribute name in the expressions,
those names without a merge suffix (``_trip``/``_tour``, ``_x``/``_y`` or
an expression's own), and what the step itself reads (merge keys, the
preprocessor's columns, AGGREGATE/BIN sources, the skims' zones and
periods). Pruning the tables before they are merged keeps 1.x's merges
exactly: a column is kept or dropped on both sides of a merge, so the
suffixes and dropped duplicates come out as before.

``eval``, ``query``, ``locals()``/``vars()``/``globals()``, ``getattr``,
names with ``__`` and ``:=`` can reach tables and temporaries by a name
written in a string; with any of them nothing is pruned or let go early.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd
from pandas.core.groupby import DataFrameGroupBy

# 1.x's merges in summarize: trips_merged's suffixes; pd.merge's default
DEFAULT_SUFFIXES = ("_trip", "_tour", "_x", "_y")
# reach names, tables or columns through a string or the scope itself
DYNAMIC_NAMES = {"eval", "exec", "compile", "locals", "globals", "vars", "getattr", "setattr", "delattr",
                 "dir", "__import__", "breakpoint", "input", "open"}
DYNAMIC_ATTRS = {"eval", "query"}

FRAME, GROUPBY, LOC, DATA, MASK, OTHER = "frame", "groupby", "loc", "data", "mask", "other"
ROW_METHODS = {"reset_index", "copy", "sort_index", "head", "tail"}  # rows (and index) only
GROUPBY_METHODS = {"size", "ngroup", "cumcount"}
GROUPBY_ATTRS = {"groups", "ngroups", "indices"}
MASK_METHODS = {"isin", "isna", "notna", "isnull", "notnull", "between", "duplicated"}
MERGE_KEYWORDS = {"how", "on", "left_on", "right_on", "left_index", "right_index", "sort", "suffixes",
                  "indicator", "validate", "copy"}


class _Unsafe(Exception):
    """A merged table is used in a way that could read every column."""


@dataclass(frozen=True)
class Str:
    """One literal string, or a list or tuple of them."""
    names: frozenset


@dataclass
class ColumnPlan:
    columns: set[str] | None  # the columns the expressions can read (None: every column)
    reason: str               # why every column is kept ("" when pruned)
    free_after: dict[int, list[str]] = field(default_factory=dict)  # row -> names no row reads after it
    unused: list[str] = field(default_factory=list)  # tables no row reads
    names: set[str] = field(default_factory=set)     # the tables the rows read by name


def plan_columns(rows: Sequence[tuple[str, object]], merged: Iterable[str], whole: Iterable[str],
                 tables: Iterable[str]) -> ColumnPlan:
    """
    ``rows``: (Output, Expression) of each summarize.csv row, in order.
    ``merged``: the table names whose columns may be pruned; ``whole``: the
    other table names (always every column). ``tables``: every name the
    step puts in the expressions' scope that may be let go after its last use.
    """
    merged, whole, tables = set(merged), set(whole), set(tables)
    trees: list[ast.Expression | None] = []
    for out, expr in rows:
        if not isinstance(out, str):
            return ColumnPlan(None, "a row without an output name")
        if out == "_del":
            trees.append(None)
            continue
        if not isinstance(expr, str):
            return ColumnPlan(None, f"row {out!r}: no expression")
        try:
            trees.append(ast.parse(expr.strip(), mode="eval"))
        except SyntaxError:
            return ColumnPlan(None, f"row {out!r}: not a Python expression")
    for (out, _), tree in zip(rows, trees, strict=True):
        if tree is not None and (why := _dynamic(tree)):
            return ColumnPlan(None, f"row {out!r}: {why}")

    # when each name is last read
    last: dict[str, int] = {}
    read: set[str] = set()
    for i, tree in enumerate(trees):
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    last[node.id] = i
                    read.add(node.id)
    temps = {out for out, _ in rows if out.startswith("_") and out != "_del"}
    free_after: dict[int, list[str]] = {}
    for name, i in last.items():
        if name in tables or name in temps:
            free_after.setdefault(i, []).append(name)
    for i, (out, _) in enumerate(rows):  # a temporary no row reads after it is made
        if out in temps and last.get(out, -1) < i:
            free_after.setdefault(i, []).append(out)
    unused = sorted(t for t in tables if t not in read)

    plan = ColumnPlan(None, "", free_after, unused, read & tables)
    env: dict[str, object] = {t: FRAME for t in merged}
    env.update({t: DATA for t in whole})
    suffixes = set(DEFAULT_SUFFIXES)
    walker = _Walker(env, suffixes)
    try:
        for (out, expr), tree in zip(rows, trees, strict=True):
            if tree is None:
                for var in str(expr).split(","):
                    env.pop(var.strip(), None)
                continue
            try:
                value = walker.value(tree.body)
            except _Unsafe as e:
                raise _Unsafe(f"row {out!r}: {e}") from None
            if out.startswith("_"):
                env[out] = value
            elif value in (FRAME, GROUPBY, LOC):
                raise _Unsafe(f"row {out!r}: writes a whole merged table")
    except _Unsafe as e:
        plan.reason = str(e)
        return plan

    names = set()
    for tree in trees:
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    names.add(node.value)
                elif isinstance(node, ast.Attribute):
                    names.add(node.attr)
    plan.columns = with_stems(names, suffixes)
    return plan


def with_stems(names: Iterable[str], suffixes: Iterable[str] = DEFAULT_SUFFIXES) -> set[str]:
    """The names, and each name without a merge suffix (the column on both sides of the merge)."""
    names = set(names)
    return names | {n[: -len(s)] for n in names for s in suffixes if n.endswith(s) and len(n) > len(s)}


def bin_columns(meta: Mapping[str, Mapping], columns: set[str], pruned: Iterable[str]) -> dict[str, list]:
    """
    For each table in ``pruned``, the AGGREGATE/BIN entries whose label is
    read (in their order); their source columns are added to ``columns``.
    """
    pruned = set(pruned)
    chosen = {t: [] for t in meta if t in pruned}
    changed = True
    while changed:  # a label can be another entry's source, even another table's name
        changed = False
        for table in chosen:
            entries = [("AGGREGATE", e) for e in (meta[table] or {}).get("AGGREGATE") or []] + \
                      [("BIN", e) for e in (meta[table] or {}).get("BIN") or []]
            needed = []
            for kind, entry in reversed(entries):
                if entry["label"] in columns:
                    needed.append((kind, entry))
                    if entry["column"] not in columns:
                        columns.add(entry["column"])
                        changed = True
            chosen[table] = needed[::-1]
    return chosen


def _dynamic(tree: ast.AST) -> str:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (node.id in DYNAMIC_NAMES or node.id.startswith("__")):
            return f"uses {node.id}"
        if isinstance(node, ast.Attribute) and (node.attr in DYNAMIC_ATTRS or node.attr.startswith("__")):
            return f"uses .{node.attr}"
        if isinstance(node, ast.NamedExpr):
            return "uses :="
    return ""


def _is_data(v) -> bool:
    return v in (DATA, MASK)


class _Walker:
    def __init__(self, env: dict, suffixes: set[str]):
        self.env = env
        self.suffixes = suffixes

    def value(self, node: ast.AST):
        method = getattr(self, f"_{type(node).__name__}", None)
        return method(node) if method else self._other(node)

    # --- leaves -----------------------------------------------------------------
    def _Constant(self, node):
        return Str(frozenset([node.value])) if isinstance(node.value, str) else OTHER

    def _Name(self, node):
        return self.env.get(node.id, OTHER)

    def _List(self, node):
        values = [self.value(e) for e in node.elts]
        if values and all(isinstance(v, Str) for v in values):
            return Str(frozenset().union(*(v.names for v in values)))
        return self._combine(values, node)

    _Tuple = _List

    # --- tables -----------------------------------------------------------------
    def _Attribute(self, node):
        obj = self.value(node.value)
        attr = node.attr
        if obj == FRAME:
            if attr == "index":
                return DATA
            if attr == "loc":
                return LOC
            if hasattr(pd.DataFrame, attr):
                raise _Unsafe(f".{attr} of a merged table")
            return DATA  # a column
        if obj == GROUPBY:
            if attr in GROUPBY_ATTRS:
                return DATA
            if hasattr(DataFrameGroupBy, attr):
                raise _Unsafe(f".{attr} of a merged table's groups")
            return DATA  # a column's groups
        if obj == LOC:
            raise _Unsafe(".loc of a merged table")
        return DATA if _is_data(obj) else OTHER

    def _Subscript(self, node):
        obj = self.value(node.value)
        key = node.slice
        if obj == FRAME:
            if isinstance(key, ast.Slice):
                self._plain(key)
                return FRAME
            k = self.value(key)
            if isinstance(k, Str):
                return DATA
            if k == MASK:
                return FRAME
            raise _Unsafe("a merged table indexed by something other than column names or a condition")
        if obj == GROUPBY:
            if isinstance(self.value(key), Str):
                return DATA
            raise _Unsafe("a merged table's groups indexed by something other than column names")
        if obj == LOC:
            rows, cols = (key.elts[0], key.elts[1]) if isinstance(key, ast.Tuple) and len(key.elts) == 2 \
                else (key, None)
            if isinstance(rows, ast.Slice):
                self._plain(rows)
                r = MASK  # a slice of rows
            else:
                r = self.value(rows)
            if r in (FRAME, GROUPBY, LOC) or (r != MASK and (cols is None or r not in (DATA, OTHER))):
                raise _Unsafe(".loc of a merged table by row labels alone")
            if cols is None:
                return FRAME
            if isinstance(cols, ast.Slice) or not isinstance(self.value(cols), Str):
                raise _Unsafe(".loc of a merged table without column names")
            return DATA
        k = self._plain(key) if isinstance(key, ast.Slice) else self.value(key)
        if k in (FRAME, GROUPBY, LOC):
            raise _Unsafe("a merged table used as an index")
        return DATA if _is_data(obj) or _is_data(k) else OTHER

    def _Call(self, node):
        func = node.func
        if isinstance(func, ast.Name) and func.id == "len" and func.id not in self.env and len(node.args) == 1 \
                and not node.keywords and self.value(node.args[0]) == FRAME:
            return DATA
        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name) and func.value.id == "pd" and "pd" not in self.env \
                    and func.attr == "merge":
                return self._merge(node.args, node.keywords)
            obj = self.value(func.value)
            if obj == FRAME:
                return self._frame_method(func.attr, node)
            if obj == GROUPBY:
                if func.attr in GROUPBY_METHODS:
                    self._args(node)
                    return DATA
                raise _Unsafe(f".{func.attr}() of a merged table's groups")
            if obj == LOC:
                raise _Unsafe(".loc of a merged table called")
            args = self._args(node)
            if _is_data(obj) and func.attr in MASK_METHODS:
                return MASK
            return DATA if _is_data(obj) or any(_is_data(a) for a in args) else OTHER
        f = self.value(func)
        if f in (FRAME, GROUPBY, LOC):
            raise _Unsafe("a merged table called")
        args = self._args(node)
        return DATA if _is_data(f) or any(_is_data(a) for a in args) else OTHER

    def _frame_method(self, name: str, node: ast.Call):
        if name == "merge":
            return self._merge([node.func.value] + list(node.args), node.keywords)
        if name == "groupby":
            by = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "by"), None)
            if by is None or not isinstance(self.value(by), Str):
                raise _Unsafe("a merged table grouped by something other than column names")
            self._literal_args(node, skip=by)
            return GROUPBY
        if name in ROW_METHODS:
            self._literal_args(node)
            return FRAME
        if name in ("sort_values", "set_index"):
            key = node.args[0] if node.args else next((k.value for k in node.keywords
                                                       if k.arg in ("by", "keys")), None)
            if key is None or not isinstance(self.value(key), Str):
                raise _Unsafe(f".{name}() of a merged table by something other than column names")
            self._literal_args(node, skip=key)
            return FRAME
        if name in ("drop_duplicates", "dropna"):
            subset = next((k.value for k in node.keywords if k.arg == "subset"), None)
            if node.args or subset is None or not isinstance(self.value(subset), Str):
                raise _Unsafe(f".{name}() of a merged table without a literal subset")
            self._literal_args(node, skip=subset)
            return FRAME
        raise _Unsafe(f".{name}() of a merged table")

    def _merge(self, args: list, keywords: list):
        values = [self.value(a.value if isinstance(a, ast.Starred) else a) for a in args] + \
                 [self.value(k.value) for k in keywords]
        if not any(v in (FRAME, GROUPBY, LOC) for v in values):
            return DATA if any(_is_data(v) for v in values) else OTHER
        if len(args) != 2 or any(isinstance(a, ast.Starred) for a in args):
            raise _Unsafe("pd.merge of a merged table without the two tables first")
        if any(v in (GROUPBY, LOC) for v in values) or any(v == FRAME for v in values[2:]):
            raise _Unsafe("pd.merge of a merged table's groups, or with one in its options")
        keyed = False
        for kw in keywords:
            if kw.arg not in MERGE_KEYWORDS:
                raise _Unsafe(f"pd.merge of a merged table with {kw.arg or '**'}")
            if kw.arg in ("on", "left_on", "right_on"):
                if not isinstance(self.value(kw.value), Str):
                    raise _Unsafe("pd.merge of a merged table on something other than column names")
                keyed = True
            elif kw.arg == "suffixes":
                v = kw.value
                if not (isinstance(v, (ast.Tuple, ast.List)) and len(v.elts) == 2
                        and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in v.elts)):
                    raise _Unsafe("pd.merge of a merged table without two literal suffixes")
                self.suffixes.update(e.value for e in v.elts if e.value)
            else:
                if not isinstance(kw.value, ast.Constant):
                    raise _Unsafe(f"pd.merge of a merged table with a computed {kw.arg}")
                keyed |= kw.arg in ("left_index", "right_index") and kw.value.value is True
        if not keyed:
            raise _Unsafe("pd.merge of a merged table without keys")
        return FRAME

    # --- everything else --------------------------------------------------------
    def _Compare(self, node):
        values = [self.value(node.left)] + [self.value(c) for c in node.comparators]
        if any(v in (FRAME, GROUPBY, LOC) for v in values):
            raise _Unsafe("a merged table compared")
        return MASK if any(_is_data(v) for v in values) else OTHER

    def _BinOp(self, node):
        left, right = self.value(node.left), self.value(node.right)
        if any(v in (FRAME, GROUPBY, LOC) for v in (left, right)):
            raise _Unsafe("arithmetic on a merged table")
        if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)) and MASK in (left, right):
            return MASK
        return DATA if _is_data(left) or _is_data(right) else OTHER

    def _UnaryOp(self, node):
        v = self.value(node.operand)
        if v in (FRAME, GROUPBY, LOC):
            raise _Unsafe("an operator on a merged table")
        if isinstance(node.op, ast.Invert) and v == MASK:
            return MASK
        return DATA if _is_data(v) else OTHER

    def _BoolOp(self, node):
        return self._combine([self.value(v) for v in node.values], node)

    def _other(self, node):
        """Lambdas, comprehensions, f-strings, dicts, ...: not with a merged table anywhere inside."""
        values = [self.env.get(n.id, OTHER) for n in ast.walk(node) if isinstance(n, ast.Name)]
        return self._combine(values, node)

    def _combine(self, values, node):
        if any(v in (FRAME, GROUPBY, LOC) for v in values):
            raise _Unsafe(f"a merged table inside {type(node).__name__}")
        return DATA if any(_is_data(v) for v in values) else OTHER

    def _plain(self, node):
        """A slice or argument that mustn't involve a merged table."""
        values = [self.env.get(n.id, OTHER) for n in ast.walk(node) if isinstance(n, ast.Name)]
        if any(v in (FRAME, GROUPBY, LOC) for v in values):
            raise _Unsafe("a merged table inside an index")
        return None

    def _args(self, node: ast.Call) -> list:
        values = []
        for a in node.args:
            v = self.value(a.value if isinstance(a, ast.Starred) else a)
            values.append(v)
        for kw in node.keywords:
            values.append(self.value(kw.value))
        if any(v in (FRAME, GROUPBY, LOC) for v in values):
            raise _Unsafe("a merged table passed to a function")
        return values

    def _literal_args(self, node: ast.Call, skip=None):
        """A merged table's method: its other arguments must be literal values."""
        for a in list(node.args) + [k.value for k in node.keywords]:
            if a is skip:
                continue
            if isinstance(a, ast.Starred) or not isinstance(self.value(a), (Str,)) and self.value(a) != OTHER:
                raise _Unsafe("a merged table's method with a computed argument")
        if any(k.arg is None for k in node.keywords):
            raise _Unsafe("a merged table's method with **arguments")
