"""
RepeatedText (interaction-table text columns compared once per distinct value) gives exactly what
the plain tiled or repeated column gives, for every comparison and every derived array.
"""

import operator

import numpy as np
import pandas as pd
import pytest

from asim_core.components.non_mandatory_tour_frequency import _interaction_rows
from asim_core.repeated import RepeatedText

BASES = {
    "object": np.array(["red", "blue", None, np.nan, "red", ""], dtype=object),
    "unicode": np.array(["red", "blue", "green", "red"]),
    "one value": np.array(["red"], dtype=object),
    "empty": np.array([], dtype=object),
}
OTHERS = ["red", "blue", "", "nothing like it", np.str_("red")]


def _plain(base, how, times):
    return np.tile(base, times) if how == "tile" else np.repeat(base, times)


def _made(base, how, times):
    return RepeatedText.tiled(base, times) if how == "tile" else RepeatedText.repeated(base, times)


def _same_values(got, expected):
    """Equal value for value, missing values (None, NaN) included, and of the same type."""
    got, expected = np.asarray(got), np.asarray(expected)
    assert got.dtype == expected.dtype and got.shape == expected.shape
    assert [repr(x) for x in got.ravel()] == [repr(x) for x in expected.ravel()]


def _same(got, expected):
    assert type(got) is type(expected)
    if isinstance(expected, np.ndarray):
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        np.testing.assert_array_equal(got, expected)
    else:
        assert got == expected


@pytest.mark.parametrize("how", ["tile", "repeat"])
@pytest.mark.parametrize("times", [0, 1, 3])
@pytest.mark.parametrize("kind", list(BASES))
def test_comparisons_with_a_text_value_are_the_plain_comparisons(kind, times, how):
    base = BASES[kind]
    plain, made = _plain(base, how, times), _made(base, how, times)
    _same_values(made.view(np.ndarray), plain)
    for other in OTHERS:
        for op in (operator.eq, operator.ne):
            _same(op(made, other), op(plain, other))
            _same(op(other, made), op(other, plain))


@pytest.mark.parametrize("how", ["tile", "repeat"])
def test_views_slices_and_results_compare_as_plain_arrays(how):
    base = BASES["object"]
    plain, made = _plain(base, how, 4), _made(base, how, 4)
    mask = np.arange(len(plain)) % 3 == 0
    for pick in (slice(3, None), slice(None, None, 2), slice(5, 6), mask, np.array([7, 0, 7])):
        for op in (operator.eq, operator.ne):
            _same(op(made[pick], "red"), op(plain[pick], "red"))
    for op in (operator.eq, operator.ne):
        _same(op(made.reshape(4, -1), "red"), op(plain.reshape(4, -1), "red"))
        _same(op(made.copy(), "red"), op(plain.copy(), "red"))
        _same(op(np.where(made == "red", "blue", made), "blue"), op(np.where(plain == "red", "blue", plain), "blue"))


def test_comparisons_with_anything_but_one_text_value_are_numpys_own():
    plain, made = _plain(BASES["object"], "tile", 2), _made(BASES["object"], "tile", 2)
    for other in (None, 3, np.nan, plain, plain[::-1].copy(), ["red"] * len(plain), np.array("red")):
        for op in (operator.eq, operator.ne):
            _same(op(made, other), op(plain, other))
    series = pd.Series(plain[::-1])
    pd.testing.assert_series_equal(made == series, plain == series)
    pd.testing.assert_series_equal(series != made, series != plain)


def test_pandas_compares_it_as_the_plain_column():
    plain, made = _plain(BASES["object"], "repeat", 3), _made(BASES["object"], "repeat", 3)
    pd.testing.assert_series_equal(pd.Series(made, copy=False) == "red", pd.Series(plain) == "red")
    pd.testing.assert_frame_equal(pd.DataFrame({"c": made}), pd.DataFrame({"c": plain}))
    np.testing.assert_array_equal(np.isin(made, ["red", "blue"]), np.isin(plain, ["red", "blue"]))


def test_numbers_stay_plain_arrays():
    values = np.array([1.5, 2.0, np.nan])
    for how in ("tile", "repeat"):
        made = _made(values, how, 2)
        assert type(made) is np.ndarray
        np.testing.assert_array_equal(made, _plain(values, how, 2))


def test_the_column_cant_change_after_its_distinct_values_were_taken():
    base = np.array(["red", "blue"], dtype=object)
    made = RepeatedText.tiled(base, 3)
    with pytest.raises(ValueError):
        made[0] = "blue"
    base[0] = "blue"  # the caller's array is not the one compared
    np.testing.assert_array_equal(made == "red", [True, False] * 3)


def test_interaction_rows_are_the_tiled_and_repeated_columns():
    alt_values = {"colour": np.array(["red", "blue", "green"], dtype=object), "size": np.array([1, 2, 3])}
    ch = {"colour": np.array(["blue", None, "red", "red"], dtype=object),
          "name": np.array(["p", "q", "r", "s"]), "age": np.array([30, 40, 50, 60]), "unused": np.zeros(4),
          "constant": 7}
    batch = np.array([3, 0, 2])
    rows = _interaction_rows(ch, batch, alt_values, {"colour", "size", "colour_chooser", "name", "age", "constant"})
    assert list(rows) == ["colour", "size", "colour_chooser", "name", "age", "constant"]
    expected = {"colour": np.tile(alt_values["colour"], 3), "size": np.tile(alt_values["size"], 3),
                "colour_chooser": np.repeat(ch["colour"][batch], 3), "name": np.repeat(ch["name"][batch], 3),
                "age": np.repeat(ch["age"][batch], 3)}
    for c, v in expected.items():
        _same_values(rows[c], v)
        _same(rows[c] == "red", v == "red")
        _same(rows[c] != "red", v != "red")
    assert rows["constant"] == 7
