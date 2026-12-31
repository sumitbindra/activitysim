"""Every-zone destinations with packed skims (skim_access 'packed'): the same numbers as from the whole skims."""

import gc

import numpy as np
import pytest
from test_skim_packed import Z, bits, store  # noqa: F401  (store: a fixture)

pytest.importorskip("numba")

from asim_core.every_zone.tables import Skims
from asim_core.skim_access import PackedSkims


@pytest.mark.parametrize("n", [Z, Z - 7])  # (a model can have fewer zones than its skims)
def test_rows_and_pairs_are_those_of_the_whole_skims(store, n):  # noqa: F811
    whole_reads = []

    def full(name, period):
        return store[name if period is None else f"{name}__{period}"]

    def seen(name, period):
        whole_reads.append(name)
        return full(name, period)

    packed = PackedSkims(store, store.names)
    whole, new = Skims(full, n), Skims(seen, n, packed)
    names = [(name.split("__")[0], "AM" if "__AM" in name else "MD" if "__MD" in name else None) for name in store.names]
    a, b = np.array([3, 3, 0, 9, n - 1]), np.array([5, 4, 0, 1, 2])
    for rows in (slice(2, 9), np.array([1, 4, n - 1]), slice(5, 6), np.array([1, 4, n - 2])):
        for name, period in names:
            for to_row in (False, True):
                expected = whole.rows(name, period, rows, to_row)
                np.testing.assert_array_equal(bits(new.rows(name, period, rows, to_row)), bits(expected))
            np.testing.assert_array_equal(bits(new.pairs(name, period, a, b)), bits(whole.pairs(name, period, a, b)))
    assert set(whole_reads) <= {"CAR", "DIST"}  # the full ones aren't packed
    gc.collect()
    assert len(packed._held) <= 3 * 3  # only what was unpacked for the last pairs of each kind, by period
    del new
    assert not packed._held and packed._bytes == 0
