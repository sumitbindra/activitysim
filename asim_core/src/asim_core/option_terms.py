"""
Utilities of (tour, option) rows, each formula worked out once per distinct
input: the ``option_utilities`` piece.

Tour scheduling gives every tour a utility for each departure-return option
that fits its person's day: about a thousand options a tour, by a hundred or
more formulas. Most formulas read a few of the tour's columns (income group,
person type) and a few of the option's (its start), so a batch's million rows
hold only some hundreds of different inputs. The reference works each formula
out once per distinct pair of (the tour's values, the option's values) and adds
it to the rows that share them; ``every_row`` works it out for every row, as
1.x does.

The results are identical: a formula's value depends on its own row only, the
products are computed in the same types, and the terms are added to each row's
total in the spec's order (a term that is zero for a tour is not added, which
changes nothing). A formula that isn't known to depend on its own row only
(``by_row``: temporaries, shifts down the rows, functions not listed below), or
that reads a column with a value per (tour, option) row (the mode choice
logsum), is worked out for every row.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping

import numpy as np
import pandas as pd

from .logit import FormulaValues
from .seams import register
from .spec.definition import InteractionModelDefinition
from .spec.translate import compile_function
from .timetable import FORMULA_FUNCTIONS

BLOCK = 64  # tours whose options are added up together: small enough for the processor's cache
# what a formula may call and still depend on its own row only
ELEMENTWISE_NUMPY = {"abs", "exp", "log", "log10", "maximum", "minimum", "sqrt", "where"}
ELEMENTWISE = {"_astype", "_textop"}
_ARITHMETIC = (ast.Expression, ast.Name, ast.Load, ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.BitAnd, ast.BitOr, ast.Invert, ast.USub, ast.UAdd, ast.And,
               ast.Or, ast.Not, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def own_row_only(source: str) -> bool:
    """Whether a translated formula's value depends on its own row's columns only."""
    tree = ast.parse(source, mode="eval")
    read = {id(x.value) for x in ast.walk(tree) if isinstance(x, ast.Subscript)}  # the c of each c['column']
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "c" and id(node) not in read:
            return False  # e.g. whether the rows have a column
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id == "_pandas_eval":
                text = node.args[0].value
                if not all(isinstance(x, _ARITHMETIC) for x in ast.walk(ast.parse(text, mode="eval"))):
                    return False
            elif isinstance(f, ast.Name):
                if f.id not in ELEMENTWISE:
                    return False
            elif not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                      and f.attr in {"np": ELEMENTWISE_NUMPY, "tt": FORMULA_FUNCTIONS}.get(f.value.id, ())):
                return False
        elif isinstance(node, ast.Subscript):
            if not (isinstance(node.value, ast.Name) and node.value.id == "c" and isinstance(node.slice, ast.Constant)):
                return False
        elif isinstance(node, (ast.Lambda, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
            return False
    return True


class OptionTerms:
    """A scheduling spec's computed terms, compiled one by one (``items``: function, coefficient or None for
    a temporary, the columns it reads, whether it needs every row) and together (``every_row``)."""

    def __init__(self, definition: InteractionModelDefinition):
        self.every_row, self.coefficients, self.source = definition.utility_terms()
        self.items = []
        coefs = definition.coefficient_values()
        for i, (term, tr, kept) in enumerate(zip(definition.terms, definition.translated, definition.kept())):
            if not kept:
                continue
            result = f"_full({tr.source}, n)" if term.target else tr.source
            fn = compile_function(f"def term(c, n, tt, v):\n    # {term.formula}\n    return {result}\n", "term",
                                  f"<{definition.name} term {i + 1}>")
            self.items.append((fn, None if term.target else float(coefs[i]), term.target, frozenset(tr.columns),
                               bool(term.target) or not own_row_only(tr.source)))


class Rows(dict):
    """The columns of the (tour, option) rows, each spread out when a formula first reads it. A name is the
    row's own if it has it, else the option's, else the tour's."""

    def __init__(self, tour: Mapping, option: Mapping, rows: Mapping, tour_ix, option_ix):
        super().__init__(rows)
        self.tour, self.option, self.tour_ix, self.option_ix = tour, option, tour_ix, option_ix

    def __contains__(self, name):
        return super().__contains__(name) or name in self.option or name in self.tour

    def get(self, name, default=None):
        return self[name] if name in self else default

    def __missing__(self, name):
        self[name] = (self.option[name][self.option_ix] if name in self.option
                      else self.tour[name][self.tour_ix])
        return self[name]


def _distinct(columns: list, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The first row with each distinct combination of the columns' values, and each row's combination."""
    code = np.zeros(n, dtype=np.int64)
    for x in columns:
        k, values = pd.factorize(x, use_na_sentinel=False)
        code = code * max(len(values), 1) + k
        if len(columns) > 1:
            code = np.unique(code, return_inverse=True)[1].reshape(-1)  # small numbers again
    _, first, inverse = np.unique(code, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


@register("option_utilities", "distinct_inputs", reference=True,
          description="each formula worked out once per distinct (tour values, option values) and added to the "
                      "rows that share them")
def option_utilities(terms: OptionTerms, tour, option, rows, fits, tour_ix, option_ix, tt, engine) -> np.ndarray:
    """
    The utility of each (tour, option) row that fits (``fits``: tours x options; ``tour_ix``, ``option_ix``:
    its rows, in order). ``tour``, ``option``, ``rows``: columns with a value per tour, per option and per row.
    """
    n_tours, n_options = fits.shape
    n = len(tour_ix)
    total = np.zeros((n_tours, n_options))
    everything = n == fits.size
    at = None if everything else np.flatnonzero(fits)
    each = Rows(tour, option, rows, tour_ix, option_ix)
    assigned: dict = {}  # temporaries
    distinct: dict = {}  # (side, columns) -> _distinct
    waiting: list = []  # terms by distinct inputs, not yet added

    def groups(side, columns, table, size):
        key = (side, columns)
        if key not in distinct:
            distinct[key] = _distinct([table[c] for c in sorted(columns)], size)
        return distinct[key]

    for fn, coefficient, target, columns, by_row in terms.items:
        if not by_row and not (columns & rows.keys()):
            ours = frozenset(c for c in columns if c not in option)
            theirs = columns - ours
            t_first, t_code = groups("tour", ours, tour, n_tours)
            o_first, o_code = groups("option", theirs, option, n_options)
            cells = len(t_first) * len(o_first)
            if cells <= n // 2:
                c = {k: tour[k][np.repeat(t_first, len(o_first))] for k in ours}
                c.update({k: option[k][np.tile(o_first, len(t_first))] for k in theirs})
                values = np.asarray(fn(c, cells, tt, None) * coefficient, dtype=np.float64)
                values = np.broadcast_to(values, cells).reshape(len(t_first), len(o_first))
                waiting.append((values, t_code, o_code, values.any(axis=1)))
                continue
        _add(total, waiting)
        value = fn(each, n, tt, assigned)
        if target:
            assigned[target] = value
            continue
        product = np.asarray(value * coefficient, dtype=np.float64)
        if everything:
            total += product.reshape(total.shape) if product.ndim else product
        else:
            total.reshape(-1)[at] += product
    _add(total, waiting)
    return total.reshape(-1) if everything else total[fits]


def _add(total: np.ndarray, waiting: list) -> None:
    """Add the waiting terms to the total, in order, a few tours at a time; none are left waiting."""
    n_tours, n_options = total.shape
    ready = [(v[:, o_code] if len(v) <= BLOCK else v, t_code, None if len(v) <= BLOCK else o_code, some, some.all())
             for v, t_code, o_code, some in waiting]
    waiting.clear()
    for start in range(0, n_tours if ready else 0, BLOCK):
        block = total[start:start + BLOCK]
        for values, t_code, o_code, some, every in ready:
            code = t_code[start:start + BLOCK]
            here = slice(None)
            if not every:  # leave out the tours the term is zero for
                mine = some[code]
                if not mine.all():
                    here = np.flatnonzero(mine)
                    if not len(here):
                        continue
                    code = code[here]
            add = values[code]
            block[here] += add if o_code is None else add[:, o_code]


@register("option_utilities", "every_row", agreement="exact",
          description="each formula worked out for every (tour, option) row, as 1.x's eval_interaction_utilities "
                      "(through the interaction_utilities piece)")
def every_row_utilities(terms: OptionTerms, tour, option, rows, fits, tour_ix, option_ix, tt, engine) -> np.ndarray:
    c = {name: values[tour_ix] for name, values in tour.items()}
    c.update({name: values[option_ix] for name, values in option.items()})
    c.update(rows)
    n = len(tour_ix)
    return engine.interaction_utilities(FormulaValues(terms.every_row, c, n, tt), terms.coefficients, n)
