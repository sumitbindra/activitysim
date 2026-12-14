"""
Text columns of an interaction table (every chooser with every alternative, as 1.x's interaction_dataset
builds it): an alternative's column is its values tiled, once per chooser; a chooser's column is its
values repeated, once per alternative. Formulas compare such columns with a text value row by row
(``body_type == 'Van'``), which NumPy does with a Python comparison per row for text. ``RepeatedText``
is the same full column, but compared with one text value (``==``, ``!=``) the comparison is made once
on the distinct values and the True/False values tiled or repeated the same way: the same result,
value for value, without a comparison per row. Anything else (a view, a slice, any other operation)
works on the full column as before. The full column is read-only, so it can't change after the
distinct values were taken from it.
"""

from __future__ import annotations

import operator

import numpy as np


class RepeatedText(np.ndarray):
    @classmethod
    def tiled(cls, values, times: int) -> np.ndarray:
        """``values`` once per chooser (np.tile), comparable a short way when text."""
        return cls._made(np.asarray(values), "tile", times)

    @classmethod
    def repeated(cls, values, times: int) -> np.ndarray:
        """Each of ``values`` ``times`` times in a row (np.repeat), comparable a short way when text."""
        return cls._made(np.asarray(values), "repeat", times)

    @classmethod
    def _made(cls, base: np.ndarray, how: str, times: int) -> np.ndarray:
        full = np.tile(base, times) if how == "tile" else np.repeat(base, times)
        if base.dtype != object and base.dtype.kind not in "US":
            return full  # (numbers: NumPy compares them fast already)
        out = full.view(cls)
        out._parts = (base.copy(), how, times)
        out.flags.writeable = False
        return out

    def __array_finalize__(self, obj):
        self._parts = None  # a view or a result: not known to be a repetition

    def _short(self, other, op):
        parts = getattr(self, "_parts", None)
        if parts is None or not isinstance(other, str):
            return None
        base, how, times = parts
        small = op(base, other)
        if np.shape(small) != base.shape:  # (not compared value by value: as NumPy does on the full column)
            return None
        small = np.asarray(small, dtype=bool)
        return np.tile(small, times) if how == "tile" else np.repeat(small, times)

    def __eq__(self, other):
        short = self._short(other, operator.eq)
        return short if short is not None else self.view(np.ndarray) == other

    def __ne__(self, other):
        short = self._short(other, operator.ne)
        return short if short is not None else self.view(np.ndarray) != other

    __hash__ = None
