"""
Formulas the translator doesn't recognise, evaluated as ActivitySim 1.x
evaluates them: Python's ``eval`` over pandas objects (``df`` a DataFrame of
the rows, earlier rows' results as Series, other tables as DataFrames, skims
through 1.x-style wrappers, 1.x's helpers ``reindex``, ``reindex_i``,
``setting`` and ``other_than``), for that formula only. The rest of the spec
stays translated; a formula here runs at about 1.x's speed.

What the formula reads is worked out from its text when the model loads, so
the step's startup check and the columns it asks for stay exact; tests of
which columns exist (``'x' in df.columns``, ``df.get('x')``) are decided
then too, as the translator decides them. Not here:

* random draws (``rng``): they must come from the step's streams in 1.x's
  order, which only the translator does;
* whole-column operations (``.sum()``, ``groupby``, ...) where the step
  evaluates its rows in batches: 1.x sees other rows together (a segment, a
  chunk), so the answer could differ. Annotations see every row at once, so
  there they are 1.x's.

Each formula evaluated this way is listed (``FALLBACK_ROWS``) and logged once,
so a run says which formulas would be worth translating.
"""

from __future__ import annotations

import ast
import builtins
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger("asim_core")

INDEX = "@index"  # (translate.INDEX: the rows' IDs)
# helpers 1.x gives formulas (assign.local_utilities), besides the step's constants
HELPERS = {"np", "pd", "reindex", "reindex_i", "setting", "other_than"}
# operations over a whole column (or across rows): right in batches only if the batch is what 1.x sees
ACROSS_ROWS = {"sum", "mean", "max", "min", "any", "all", "count", "nunique", "unique", "value_counts",
               "groupby", "rank", "cumsum", "cumprod", "cummax", "cummin", "shift", "diff", "sort_values",
               "quantile", "median", "std", "var", "idxmax", "idxmin", "prod", "mode", "duplicated",
               "drop_duplicates", "rolling", "expanding", "nlargest", "nsmallest", "transform", "agg",
               "aggregate", "argmin", "argmax", "argsort", "sort", "cumulative_sum", "percentile"}
# Python's built-ins a formula may not use (1.x would run them; asim_core refuses files, code and
# reflection in model files, as the translator does)
UNSAFE = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars",
          "getattr", "setattr", "delattr", "exit", "quit", "help", "memoryview", "object", "type", "super",
          "classmethod", "staticmethod", "property"}


def _known_attributes() -> frozenset:
    """Methods and properties of what a formula's values can be: pandas Series and DataFrames (and their
    str, dt and cat accessors, group-bys, indexes), NumPy arrays, Python's numbers, texts and containers."""
    s = pd.Series([], dtype=object)
    kinds = [pd.Series, pd.DataFrame, pd.Index, pd.Categorical, np.ndarray, np.generic, s.str,
             pd.Series([], dtype="datetime64[ns]").dt, pd.Series([], dtype="category").cat,
             s.groupby(s), pd.DataFrame().groupby(s), str, int, float, bool, list, dict, tuple, set]
    return frozenset(a for k in kinds for a in dir(k) if not a.startswith("_"))


KNOWN_ATTRIBUTES = _known_attributes()
# (spec, row, target, formula, why the translator didn't take it): every formula evaluated this way
FALLBACK_ROWS: list[tuple[str, int, str, str, str]] = []
_LOGGED: set[tuple[str, str]] = set()


@dataclass
class _Plan:
    code: object                     # the compiled expression
    formula: str
    df_names: list[str]              # the names the rows go by (df and the spec's DF)
    df_columns: list[str] | None     # the rows' columns it reads (None: every one there is)
    tables: dict                     # table -> its columns read (None: every one)
    table_ids: set                   # tables whose .index it reads
    skims: list[str]                 # skim accessors it reads
    earlier: list[str]               # earlier rows' results it reads
    coefficients: list[str]
    constants: dict                  # the step's constants (as the translator has them)
    functions: dict                  # bare function name -> NumPy name (exp -> np.exp)
    settings: dict


_PLANS: list[_Plan] = []


def record(spec: str, row: int, target: str, formula: str, why: str) -> None:
    """A spec row evaluated the 1.x way: listed, and logged once per process."""
    entry = (spec, row, target, formula, why)
    if entry not in FALLBACK_ROWS:
        FALLBACK_ROWS.append(entry)
    if (spec, formula) not in _LOGGED:
        _LOGGED.add((spec, formula))
        logger.warning("%s row %d (%s): evaluated as 1.x does it (Python over pandas, slower): %s; "
                       "translator: %s", spec, row, target, formula, why)


class _Analysis(ast.NodeTransformer):
    """Decides the column tests, and finds what the formula reads."""

    def __init__(self, tr):
        self.tr = tr
        self.df_cols: set[str] = set()
        self.df_all = False
        self.index = False
        self.tables: dict[str, set[str] | None] = {}
        self.table_ids: set[str] = set()
        self.skims: set[str] = set()
        self.skim_uses: set[tuple[str, str, str]] = set()
        self.names: set[str] = set()
        self.used_constants: set[str] = set()
        self.coefficients: set[str] = set()
        self.across_rows: set[str] = set()
        self.bound: set[str] = set()  # names bound inside the formula (lambda, comprehension)

    # --- rewriting: tests decided when the model loads, as the translator decides them
    def visit_Compare(self, node):
        member = self.tr.membership(node)
        if member is not None:
            return ast.copy_location(ast.Constant(member), node)
        return self.generic_visit(node)

    def visit_Call(self, node):
        f = node.func
        if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in self.tr.df_names
                and f.attr == "get" and node.args and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str) and not node.keywords and len(node.args) <= 2):
            name = node.args[0].value
            if self.tr.df_columns is None:
                from .translate import NeedsColumns

                raise NeedsColumns(f"formula {self.tr.formula!r}: df.get() needs the chooser's columns")
            if name in self.tr.df_columns:
                new = ast.Subscript(value=f.value, slice=ast.Constant(name), ctx=ast.Load())
            else:
                new = node.args[1] if len(node.args) > 1 else ast.Constant(None)
            return self.visit(ast.copy_location(new, node))
        row_by_row = any(k.arg == "axis" and isinstance(k.value, ast.Constant) and k.value.value in (1, "columns")
                         for k in node.keywords)  # e.g. df[['a', 'b']].max(axis=1)
        if isinstance(f, ast.Attribute) and f.attr in ACROSS_ROWS and not row_by_row:
            self.across_rows.add(f.attr)
        if isinstance(f, ast.Name) and f.id in ("sum", "max", "min", "any", "all", "sorted") and node.args:
            self.across_rows.add(f.id)
        if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in self.tr.skim_accessors
                and f.attr in ("reverse", "max")):
            name = self.tr._skim_name(node.args[0]) if len(node.args) == 1 and not node.keywords else None
            if name is None:
                self.tr.fail(node, f"{f.value.id}.{f.attr}() needs a skim name in quotes")
            self._skim(f.value.id, name, f.attr)
            return node
        if isinstance(f, ast.Name) and f.id == "len" and len(node.args) == 1 and isinstance(node.args[0], ast.Name) \
                and node.args[0].id in self.tr.df_names:
            return node  # the number of rows: no columns read
        return self.generic_visit(node)

    def visit_Lambda(self, node):
        self.bound |= {a.arg for a in node.args.args}
        return self.generic_visit(node)

    def _comprehension(self, node):
        for g in node.generators:
            self.bound |= {n.id for n in ast.walk(g.target) if isinstance(n, ast.Name)}
        return self.generic_visit(node)

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comprehension

    # --- what it reads
    def _skim(self, accessor, name, how):
        self.skims.add(name)
        self.skim_uses.add((accessor, name, how))

    def visit_Attribute(self, node):
        attr = node.attr
        if attr.startswith("_"):
            self.tr.fail(node, f"'{attr}' is not allowed in a formula")
        if isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.tr.df_names:
                self._df_attr(node, attr)
                return node
            if base in self.tr.table_columns:
                self._table_attr(node, base, attr)
                return node
            if base == "rng":
                self.tr.fail(node, "random draws must follow 1.x's streams; only the translator makes them")
            if base in ("np", "pd"):
                if not hasattr(np if base == "np" else pd, attr):
                    self.tr.fail(node, f"{base}.{attr} doesn't exist")
                return node
            if base in self.tr.constants and base not in self.tr.assigned:
                return self.generic_visit(node)  # a constant object (its attributes are its own)
        if attr not in KNOWN_ATTRIBUTES:
            self.tr.fail(node, f"no method or property '{attr}' of pandas, NumPy or Python values")
        return self.generic_visit(node)

    def visit_Subscript(self, node):
        if isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.tr.skim_accessors:
                name = self.tr._skim_name(node.slice)
                if name is None:
                    self.tr.fail(node, "skim keys must be 'NAME' or ('NAME', 'PERIOD')")
                self._skim(base, name, "get")
                return node
            key = node.slice
            keys = [key.value] if isinstance(key, ast.Constant) and isinstance(key.value, str) else \
                [e.value for e in key.elts] if isinstance(key, ast.List) and all(
                    isinstance(e, ast.Constant) and isinstance(e.value, str) for e in key.elts) else None
            if base in self.tr.df_names:
                if keys is None:
                    self.df_all = True
                    return self.generic_visit(node)
                for k in keys:
                    self._df_column(node, k)
                return node
            if base in self.tr.table_columns:
                if keys is None:
                    self.tables[base] = None
                    return self.generic_visit(node)
                for k in keys:
                    self._table_attr(node, base, k, subscript=True)
                return node
        return self.generic_visit(node)

    def visit_Name(self, node):
        name = node.id
        tr = self.tr
        if name in self.bound or name in HELPERS or name in tr.functions:
            return node
        if name in tr.df_names:
            self.df_all = True  # the rows' table itself, not one of its columns
        elif name in tr.table_columns:
            self.tables[name] = None
        elif name in tr.assigned:
            self.names.add(name)
        elif name in tr.coefficient_names:
            self.coefficients.add(name)
        elif name in tr.constants:
            self.used_constants.add(name)
        elif name in tr.skim_accessors:
            tr.fail(node, f"the 1.x-style evaluation reads skims only as {name}[...], .reverse() or .max()")
        elif name == "rng":
            tr.fail(node, "random draws must follow 1.x's streams; only the translator makes them")
        elif name in UNSAFE:
            tr.fail(node, f"'{name}' is not allowed in a formula")
        elif not hasattr(builtins, name):
            tr.fail(node, f"unknown name '{name}'")
        return node

    def _df_attr(self, node, attr):
        cols = self.tr.df_columns
        if attr == "index":
            self.index = True
        elif cols is None or attr in cols:
            self._df_column(node, attr)
        elif hasattr(pd.DataFrame, attr):
            self.df_all = True  # a DataFrame property or method: give it every column there is
        else:
            self.tr.fail(node, f"the table has no column '{attr}'")

    def _df_column(self, node, name):
        cols = self.tr.df_columns
        if cols is not None and name not in cols:
            self.tr.fail(node, f"the table has no column '{name}'")
        self.df_cols.add(name)

    def _table_attr(self, node, table, attr, subscript=False):
        cols = self.tr.table_columns[table]
        if attr == "index" and not subscript:
            self.table_ids.add(table)
        elif cols is None or attr in cols:
            if self.tables.get(table, set()) is not None:
                self.tables.setdefault(table, set()).add(attr)
        elif not subscript and hasattr(pd.DataFrame, attr):
            self.tables[table] = None
        else:
            self.tr.fail(node, f"table '{table}' has no column '{attr}'")


def plan(formula: str, tree: ast.Expression, tr, why: str):
    """
    The formula as 1.x evaluates it, for the translator ``tr`` (its columns,
    tables, constants and names): a Translated whose code calls ``_eval_1x``,
    or FormulaError if it can't be evaluated this way either.
    """
    from .translate import FormulaError, Translated

    a = _Analysis(tr)
    try:
        body = a.visit(tree.body)
    except FormulaError as err:
        raise FormulaError(f"{why}; nor as 1.x evaluates it: {err}") from None
    if a.across_rows and tr.guard:
        if tr.df_columns is None:  # the spec checked on its own: whether every row is there comes with a step
            from .translate import NeedsColumns

            raise NeedsColumns(f"formula {formula!r}: works across rows; decided when a step binds it")
        raise FormulaError(f"{why}; nor as 1.x evaluates it: it works across rows "
                           f"({', '.join(sorted(a.across_rows))}), and this step evaluates its rows in "
                           f"batches, so its answer could differ from 1.x's")
    code = compile(ast.fix_missing_locations(ast.Expression(body=body)), "<1.x formula>", "eval")
    df_columns = None if a.df_all else sorted(a.df_cols)
    columns = set(tr.df_columns or a.df_cols) if a.df_all else set(a.df_cols)
    tables = {t: (sorted(tr.table_columns[t] or ()) if cols is None else sorted(cols)) for t, cols in a.tables.items()}
    p = _Plan(code=code, formula=formula, df_names=sorted(tr.df_names), df_columns=df_columns, tables=tables,
              table_ids=set(a.table_ids), skims=sorted({acc for acc, _, _ in a.skim_uses}), earlier=sorted(a.names),
              coefficients=sorted(a.coefficients), constants=tr.constants, functions=dict(tr.functions),
              settings=dict(tr.settings))
    _PLANS.append(p)
    tr.used_constants |= a.used_constants
    if a.index:
        columns.add(INDEX)
    return Translated(formula=formula, source=f"_eval_1x({len(_PLANS) - 1}, c, v, s, t, n, k)",
                      columns=columns, constants=set(a.used_constants), skims=set(a.skims), names=set(a.names),
                      skim_uses=set(a.skim_uses), coefficients=set(a.coefficients),
                      tables={(t, c) for t, cols in tables.items() for c in cols}, fallback=why)


# --- when the step runs ------------------------------------------------------------


def _reindex(series1, series2):
    """1.x's util.reindex: series1's values for series2's keys, on series2's index."""
    result = series1.reindex(series2)
    try:
        result.index = series2.index
    except AttributeError:
        pass
    return result


def _reindex_i(series1, series2, dtype=np.int8):
    """1.x's util.reindex_i."""
    return _reindex(series1, series2).fillna(0).astype(dtype)


def _other_than(groups, bools):
    """1.x's util.other_than: someone else in the group has the flag."""
    counts = groups[bools].value_counts()
    right = groups.to_frame(name="right")

    def pipeline(x):
        left = x.to_frame(name="left").merge(right, how="right", left_index=True, right_on="right")
        return left["left"].fillna(value=False)

    return pipeline(counts > 1).where(bools, other=pipeline(counts > 0))


class _Skims:
    """1.x's skim wrappers for the rows: skims['NAME'], skims[('NAME', 'PERIOD')], .reverse(), .max()."""

    def __init__(self, s, accessor, index):
        self.s, self.accessor, self.index = s, accessor, index

    @staticmethod
    def _name(key):
        return f"{key[0]}__{key[1]}" if isinstance(key, tuple) else key

    def __getitem__(self, key):
        return pd.Series(np.asarray(self.s(self.accessor, self._name(key), "get")), index=self.index)

    def reverse(self, key):
        return pd.Series(np.asarray(self.s(self.accessor, self._name(key), "reverse")), index=self.index)

    def max(self, key):
        return pd.Series(np.asarray(self.s(self.accessor, self._name(key), "max")), index=self.index)


def _series(value, index, n):
    """An earlier row's result as 1.x has it: a Series on the rows' index (a scalar stays one)."""
    if isinstance(value, dict):
        return pd.DataFrame({k: _series(x, index, n) for k, x in value.items()}, index=index)
    if np.ndim(value) == 1 and len(value) == n:
        return pd.Series(value, index=index)
    return value


def _result(value, n):
    """1.x's result back as asim_core's: arrays (a Categorical kept), scalars as they are."""
    if isinstance(value, pd.DataFrame):
        return {c: _result(value[c], n) for c in value.columns}
    if isinstance(value, pd.Series):
        if len(value) != n:
            raise ValueError(f"a formula evaluated as 1.x does gave {len(value)} values for {n} rows")
        return value.array if isinstance(value.dtype, pd.CategoricalDtype) else value.to_numpy()
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    return value


def _eval_1x(i, c, v, s, t, n, k=None):
    """Evaluate plan ``i`` for these rows (generated code calls it in place of a translated formula)."""
    p = _PLANS[i]
    ids = c.get(INDEX)
    index = pd.Index(np.asarray(ids)) if ids is not None else pd.RangeIndex(n)
    names = p.df_columns if p.df_columns is not None else [x for x in c if x != INDEX]
    df = pd.DataFrame({x: c[x] for x in names}, index=index)
    loc = dict(p.constants)
    loc.update(np=np, pd=pd, reindex=_reindex, reindex_i=_reindex_i, other_than=_other_than,
               setting=lambda name, default=None: p.settings.get(name, default))
    for name, target in p.functions.items():
        loc[name] = eval(target, {"np": np})  # e.g. exp -> np.exp
    for alias in p.df_names:
        loc[alias] = df
    for table, cols in p.tables.items():
        ids_t = t.ids(table)
        loc[table] = pd.DataFrame({x: t._column(table, x) for x in cols}, index=pd.Index(ids_t))
    for table in p.table_ids - set(p.tables):
        loc[table] = pd.DataFrame(index=pd.Index(t.ids(table)))
    for accessor in p.skims:
        loc[accessor] = _Skims(s, accessor, index)
    for name in p.earlier:
        loc[name] = _series(v[name], index, n)
    for name in p.coefficients:
        loc[name] = k[name]
    return _result(eval(p.code, {"__builtins__": builtins, **loc}, loc), n)
