# ActivitySim
# See full license in LICENSE.txt.
"""
Runs a model's own formulas for choosers and every zone, without a row for each pair.

A formula that reads nothing of the zone being chosen is evaluated as always, on the
table of choosers. Any other is evaluated with stand-ins (split.py) for what depends on
the zone: columns of `df`, skims, size terms and lookups in the land use table.
"""
from __future__ import annotations

import ast
import io
import logging
import tokenize

import numpy as np
import pandas as pd

from activitysim.core import assign, expressions, util
from activitysim.core.every_zone import split
from activitysim.core.every_zone.split import (
    PICKED,
    SMALL,
    CantSplit,
    Mix,
    Split,
    Table,
    intern,
    lift,
)
from activitysim.core.fast_eval import fast_eval
from activitysim.core.skim_dictionary import DataFrameMatrix

logger = logging.getLogger(__name__)

RANDOM = "rng.lognormal_for_df(df,"


class Formulas:
    """
    A table of choosers that also has columns that depend on the zone being chosen.

    It stands in for `df` in the formulas that read those. `rows` and `periods` collect
    the choosers' own zones and time periods that the formulas read skims by. The choosers
    may get new columns. `random`: whether formulas may draw the choosers' random numbers.
    """

    def __init__(
        self, state, kernel, choosers, alt_col, by_zone, rows, periods, random=True
    ):
        self._state, self._kernel, self._choosers = state, kernel, choosers
        self._random = random
        self._versions, self._rows, self._periods = {}, rows, periods
        alt = kernel.by_zone(intern("zone"), kernel.zones)
        self._alt_col, self._splits = alt_col, {alt_col: Split.table(alt), **by_zone}

    # ----------------------------------------------------------------- as `df`

    def __getitem__(self, name):
        if name.__hash__ is None or (
            name not in self._splits and name not in self._choosers.columns
        ):
            raise CantSplit(f"there is no column {name}")
        if name in self._splits:
            return self._splits[name]
        return self._column(name, self._versions.get(name, 0), self._choosers[name])

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self[name]

    def __len__(self):
        return len(self._choosers)

    def __contains__(self, name):
        return name in self._splits or name in self._choosers.columns

    @property
    def columns(self):
        return self._choosers.columns.union(list(self._splits))

    def get(self, name, default=None):
        return self[name] if name in self else default

    # ----------------------------------------------------------------- columns

    def _column(self, name, version, values):
        """A chooser column, which can have rows of zone tables if it has zones."""
        key = intern("column", name, version)
        split.own_zones[key] = lambda: self._own_zone(name, values)
        return Split.column(key, values)

    def _own_zone(self, name, values):
        values = np.asarray(values)
        if values.dtype.kind not in "iuf":
            return None
        try:
            row = self._row(name, values, small=True)
        except (CantSplit, ValueError):
            return None
        at = self._rows[row]
        ids = np.full(at.max(initial=0) + 1, np.nan)
        ids[at] = values
        key = intern("own zone", row, split.fingerprint(ids))
        return Table(key, lambda env: ids[env.rows[row]][:, None], rows=(row,))

    def _row(self, column, zones, small=False):
        """
        The name for rows of tables by choosers' own zones, from a column.

        In a model with two zone systems, `small` tells the small zones apart.
        """
        skims = self._kernel.skims
        if skims.small is None:
            return _named(self._rows, column, skims.positions(zones))
        at = skims.small.positions(zones)
        name = _named(self._rows, column, at, SMALL)
        self._rows[name[: -len(SMALL)]] = skims.big_of[at]
        return name if small else name[: -len(SMALL)]

    def _set(self, name, value):
        if isinstance(value, Split) and not value.who_only():
            self._splits[name] = value
            if name in self._choosers.columns:
                del self._choosers[name]
            return
        self._splits.pop(name, None)
        if name in self._choosers.columns:
            self._versions[name] = self._versions.get(name, 0) + 1
        self._choosers[name] = value.number() if isinstance(value, Split) else value

    def _skim(self, wrapper, key, reverse=False):
        """What a skim wrapper gives for a chooser and each zone."""
        ends = wrapper.orig_key, wrapper.dest_key
        a, b = ends[::-1] if reverse else ends
        column = getattr(wrapper, "dim3_key", None) or getattr(
            wrapper, "time_key", None
        )
        name, period = key if isinstance(key, tuple) else (key, None)
        skims = self._kernel.skims
        if period is None and column and skims.by_period(name):
            labels = np.asarray(self._choosers[column])
            column = _named(self._periods, column, labels)
        else:
            column = None
        close = key == name and not column and skims.is_close(name)
        if any(end != self._alt_col and end in self._splits for end in (a, b)):
            return self._skim_by_pair(name, column, period, a, b, close)
        ends = [
            None if end == self._alt_col else self._row(end, self._choosers[end], close)
            for end in (a, b)
        ]
        rows = tuple(end for end in ends if end is not None)
        if not rows:
            raise CantSplit(f"the skim {name} within the zone being chosen")

        def values(env):
            label = env.periods[column] if column else period
            own = [env.rows[row] for row in rows]
            if len(rows) == 2 and close:
                return env.skims.by_small_zone(name, *own)[:, None]
            if len(rows) == 2:
                return env.skims.between(name, label, *own)
            if close:
                return env.skims.close_rows(name, own[0], ends[0] is None, env.picked)
            return env.skims.rows(name, label, own[0], ends[0] is None)

        key = intern("skim", name, column, period, *ends)
        picked = (PICKED,) if close and self._kernel.picking and None in ends else ()
        return Split.table(Table(key, values, rows=(*rows, *picked)))

    def _skim_by_pair(self, name, column, period, a, b, close):
        """A skim from or to a zone that depends on the one being chosen: a lot, say."""
        rows, tables, ends = [], [], []
        for end in (a, b):
            if end == self._alt_col:
                rows += [PICKED] if close and self._kernel.picking else []
                ends.append(lambda env, at: env.skims.offered(env.picked, close))
            elif end in self._splits:
                terms = self._splits[end].terms
                if len(terms) > 1 or terms[0].who or terms[0].table is None:
                    raise CantSplit(f"skims by {end}, which mixes choosers and zones")
                key = intern("position", terms[0].table.key, close)
                tables.append(
                    Table(key, _positions_of(close), (Mix(0.0, [(1, terms[0].table)]),))
                )
                ends.append(lambda env, at, j=len(tables) - 1: at[j])
            else:
                row = self._row(end, self._choosers[end], close)
                rows.append(row)
                ends.append(lambda env, at, row=row: env.rows[row][:, None])

        def values(env, *at):
            label = env.periods[column] if column else period
            return env.skims.pairs(name, label, *(end(env, at) for end in ends), close)

        key = intern(
            "skim by pair", name, column, period, a, b, *rows, *(t.key for t in tables)
        )
        return Split.table(Table(key, values, tuple(tables), rows=tuple(rows)))

    # ---------------------------------------------------------------- formulas

    def _names(self, names):
        """What formulas can name, with stand-ins for skims."""
        return {
            k: _Skims(self, v) if hasattr(v, "orig_key") and hasattr(v, "set_df") else v
            for k, v in names.items()
        }

    def _evaluate(self, text, names, own, plain=False):
        """
        The value of a formula, a Split if it depends on the zone being chosen.

        `own` has versions of the names that were assigned a chooser column. `plain`: a
        formula without "@", which pandas reads its own way.
        """
        try:
            tree = _pandas_tree(text) if plain else ast.parse(text.strip(), mode="eval")
        except SyntaxError as err:
            raise CantSplit(f"the formula {text!r}: {err}") from err
        if not self._reads_zone(tree, names, plain):
            try:
                if plain:
                    return fast_eval(self._choosers, text, resolvers=[names])
                return eval(text.strip(), {"np": np, "pd": pd}, names)
            except Exception:
                logger.error(f"error evaluating {text!r}")
                raise
        if plain:
            tree = _Operators().visit(tree)
        code = compile(ast.fix_missing_locations(tree), "<formula>", "eval")
        helpers = {"np": np, "pd": _pandas, **(_MATH if plain else {})}
        try:
            return eval(code, helpers, _StandIns(self, names, own, plain))
        except CantSplit as err:
            raise CantSplit(f"the formula {text!r}: {err}") from err
        except Exception as err:
            raise CantSplit(
                f"the formula {text!r}: {type(err).__name__}: {err}"
            ) from err

    def _reads_zone(self, tree, names, plain):
        def is_table(node):
            return isinstance(node, ast.Name) and names.get(node.id) is self._choosers

        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if isinstance(names.get(node.id), (Split, _Skims)):
                    return True
                if plain and node.id not in names and node.id in self._splits:
                    return True
            elif isinstance(node, ast.Attribute) and is_table(node.value):
                if node.attr in self._splits:
                    return True
            elif isinstance(node, ast.Subscript) and is_table(node.value):
                for key in ast.walk(node.slice):
                    if isinstance(key, ast.Constant):
                        key = key.value
                    elif isinstance(key, ast.Name):
                        key = names.get(key.id)
                    if isinstance(key, str) and key in self._splits:
                        return True
        return False

    def annotate(self, settings, locals_dict, trace_label):
        """Add the columns of preprocessors, as expressions.annotate_preprocessors does."""
        if not settings:
            return
        for one in settings if isinstance(settings, list) else [settings]:
            spec, names, _ = expressions.column_expressions(
                self._state, self._choosers, one, locals_dict, trace_label
            )
            self._assign(list(zip(spec.target, spec.expression)), names)

    def _assign(self, lines, names):
        """What assign.assign_variables does."""
        names, own, targets = self._names(names), {}, {}
        n_random = sum(RANDOM in expression for _, expression in lines)
        if n_random:
            if not self._random:
                raise CantSplit("random numbers in the preprocessor of the lot choice")
            draws = self._state.get_rn_generator().normal_for_df(
                self._choosers, broadcast=True, size=n_random
            )
            names.update(random_draws=draws, rng_lognormal=_lognormal)
        draw = 0
        for target, expression in lines:
            if RANDOM in expression:
                expression = expression.replace(
                    RANDOM, f"rng_lognormal(random_draws[{draw}],"
                )
                draw += 1
            if "rng." in expression:
                raise CantSplit(f"the random numbers in {expression!r}")
            value = self._evaluate(expression, names, own)
            if target == "_":
                continue
            if not (target.startswith("_") and target.isupper()):
                if not isinstance(value, Split):
                    value = pd.Series(value, index=self._choosers.index)
                if isinstance(value, pd.Series):
                    own[target] = own.get(target, 0) + 1
                if not target.startswith("_"):
                    targets[target] = value
            names[target] = value
        for target, value in targets.items():
            self._set(target, value)

    def join(self, by_zone):
        """Add columns of the alternatives, as logit.interaction_dataset does."""
        for name, value in by_zone.items():
            if name in self:
                self._set(f"{name}_chooser", self[name])
            self._set(name, value)

    def chosen(self, expression):
        """Whether a chooser is in, by a filter as DataFrame.query's."""
        value = self._evaluate(expression, {}, {}, plain=True)
        if not isinstance(value, Split):
            value = Split.column(intern("filter"), np.asarray(value))
        return value

    def utilities(self, spec, locals_dict, joined=False):
        """
        The rows of a utility specification, as [(coefficients, value)].

        `joined`: they are for choosers joined with alternatives (interaction_simulate),
        not for choosers alone (simulate). There, a formula without "@" can use names
        that are not columns, and a row can give one a value: "_DIST@skims['DIST']".
        """
        names = assign.local_utilities(self._state)
        names.update(locals_dict)
        names["df"] = self._choosers
        names, own, out = self._names(names), {}, []
        texts = spec.index
        if isinstance(texts, pd.MultiIndex):
            texts = texts.get_level_values("Expression")
        for j, (text, coefficients) in enumerate(zip(texts, spec.to_numpy(float))):
            if joined and text.startswith("_") and "@" in text:
                target, text = text.split("@", 1)
                names[target] = value = self._evaluate(text, names, own)
                if isinstance(value, pd.Series):
                    own[target] = own.get(target, 0) + 1
                continue
            if not coefficients.any():
                continue
            plain = not text.startswith("@")
            if plain:
                value = self._evaluate(text, names if joined else {}, own, plain)
            else:
                value = self._evaluate(text[1:], names, own)
            if not isinstance(value, Split):
                if np.ndim(value):
                    value = Split.column(intern("line", j), value)
                else:
                    value = Split.single(value)
            out.append((coefficients, value))
        return out


def _positions_of(small):
    return lambda env, ids: env.skims.find(ids, small)


def _named(columns, name, values, end=""):
    """Keep the values of a chooser column, by a name that others don't have."""
    while name + end in columns and not np.array_equal(columns[name + end], values):
        name += "'"
    columns[name + end] = values
    return name + end


class _Skims:
    """Stands in for a skim wrapper: skims[name] for a chooser and every zone."""

    def __init__(self, formulas, wrapper):
        self.formulas, self.wrapper = formulas, wrapper

    def __getitem__(self, key):
        return self.formulas._skim(self.wrapper, key)

    def lookup(self, key, reverse=False):
        return self.formulas._skim(self.wrapper, key, reverse)

    def reverse(self, key):
        return self.lookup(key, reverse=True)

    def max(self, key):
        return np.maximum(self[key], self.reverse(key))


class _StandIns:
    """The names in a formula, with stand-ins for what holds a value for each chooser."""

    def __init__(self, formulas, names, own, plain):
        self.formulas, self.names, self.own = formulas, names, own
        self.plain = plain

    def __getitem__(self, name):
        if name not in self.names:
            if self.plain and name in self.formulas:
                return self.formulas[name]
            raise KeyError(name)
        value = self.names[name]
        if value is self.formulas._choosers:
            return self.formulas
        if name in self.own and isinstance(value, pd.Series):
            return Split.column(intern("name", name, self.own[name]), value)
        if name == "random_draws":
            return {j: Split.column(intern("draw", j), value[j]) for j in value}
        if value is pd:
            return _pandas
        if value is util.reindex or value is util.reindex_i:
            return lambda series, ids, *args: lift(
                (value.__name__, split.fingerprint(series), args),
                lambda x: np.asarray(value(series, pd.Series(x), *args)),
                ids,
            )
        if isinstance(value, DataFrameMatrix):
            return _SizeTerms(value)
        return value


class _SizeTerms:
    """Stands in for size_terms: size_terms.get(zone, purpose)."""

    def __init__(self, matrix):
        self.matrix = matrix

    def get(self, zones, purposes):
        def terms(purpose):
            values = self.matrix.df[purpose]
            return lift(
                ("size", split.fingerprint(values)),
                lambda x: values.reindex(x).to_numpy(),
                zones,
            )

        if not isinstance(purposes, Split):
            return terms(purposes)
        of = purposes.number()
        total = 0.0
        for purpose in pd.unique(of):
            mine = Split.column(
                intern("purpose", purposes.key(), purpose), of == purpose
            )
            total = total + mine * terms(purpose)
        return total


class _Pandas:
    """pandas functions of one column, for a column that depends on the zone chosen."""

    def __getattr__(self, name):
        if name not in ("cut", "isna", "isnull", "notna", "notnull", "to_numeric"):
            return getattr(pd, name)

        def function(x, *args, **kwargs):
            if not isinstance(x, Split):
                return getattr(pd, name)(x, *args, **kwargs)
            return lift(
                (name, split.fingerprint(args), split.fingerprint(kwargs)),
                lambda x: np.asarray(getattr(pd, name)(x, *args, **kwargs)),
                x,
            )

        return function


_pandas = _Pandas()
_MATH = {
    name: getattr(np, name) for name in "sin cos exp log expm1 log1p sqrt abs".split()
}


def _lognormal(draws, mu, sigma, broadcast=True, scale=False):
    """As in assign.assign_variables."""
    if scale:
        x = 1 + ((sigma * sigma) / (mu * mu))
        mu = np.log(mu / (np.sqrt(x)))
        sigma = np.sqrt(np.log(x))
    return np.exp(draws * sigma + mu)


def _pandas_tree(text):
    """
    A formula as pandas reads it: & and | have the precedence of "and" and "or".

    So "age >= 6 & age <= 15" is (age >= 6) and (age <= 15).
    """
    swap, tokens = {"&": "and", "|": "or"}, []
    for t in tokenize.generate_tokens(io.StringIO(text.strip()).readline):
        if t.type == tokenize.OP and t.string in swap:
            tokens.append((tokenize.NAME, swap[t.string]))
        elif t.type != tokenize.COMMENT:
            tokens.append((t.type, t.string))
    return ast.parse(tokenize.untokenize(tokens).strip(), mode="eval")


class _Operators(ast.NodeTransformer):
    """What pandas allows between columns, in operators that work value by value."""

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        out = node.values[0]
        for value in node.values[1:]:
            op = ast.BitAnd() if isinstance(node.op, ast.And) else ast.BitOr()
            out = ast.BinOp(out, op, value)
        return out

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return ast.UnaryOp(ast.Invert(), node.operand)
        return node

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        left, out = node.left, None
        for op, right in zip(node.ops, node.comparators):
            if isinstance(op, (ast.In, ast.NotIn)):
                test = ast.Call(ast.Attribute(left, "isin", ast.Load()), [right], [])
                if isinstance(op, ast.NotIn):
                    test = ast.UnaryOp(ast.Invert(), test)
            else:
                test = ast.Compare(left, [op], [right])
            out = test if out is None else ast.BinOp(out, ast.BitAnd(), test)
            left = right
        return out
