"""Tour scheduling's utilities, each formula worked out once per distinct input: the same as row by row."""
import numpy as np
import pandas as pd
import pytest

from asim_core.option_terms import OptionTerms, every_row_utilities, option_utilities, own_row_only
from asim_core.seams import Engine
from asim_core.spec.definition import Coefficient, InteractionModelDefinition, InteractionTerm
from asim_core.timetable import FORMULA_FUNCTIONS, I_MIDDLE, TimeTable

START, END = (np.array(x, dtype=np.int8) for x in zip(*[(s, e) for s in range(5, 24) for e in range(s, 24)]))
OPTION = {"start": START, "end": END, "duration": (END - START).astype(np.int8), "tdd": np.arange(len(START)),
          "shift": np.minimum(START - 7, 5) * (START > 7)}
FORMULAS = [
    ("@df.mode_choice_logsum", 0.23),                                    # a value per (tour, option)
    ("start < 6", -1.1),
    ("@(df.income < 25000) * (df.start < 9)", 0.7),
    ("@(df.female) & (df.age >= 16) & (df.age <= 18) & (df.start > 9)", -0.4),
    ("@np.where(df.start == 9, 1, 0) * df.shift", 0.31),
    ("@np.minimum(df.duration - 3, 8) * (df.duration > 3) * df.rate", 0.0173),  # a 32-bit column
    ("(tour_type == 'eat') & (end > 20)", 0.9),
    ("start == end_previous", -0.6),
    ("roundtrip * duration", 0.011),
    ("_late@(df.end > 19) * df.roundtrip", 1),                                 # a temporary, and a row that reads it
    ("@_late * (df.age > 60)", -0.021),
    ("@tt.previous_tour_ends(df.person_id, df.start)", 0.8),
    ("@np.log10(10 * tt.remaining_periods_available(df.person_id, df.start, df.end) + 1)", 0.15),
    ("@(df.age > 200) * 1.0", 5.0),                                      # true for no one
    ("@df.start.shift(1).fillna(0)", 0.001),                             # reads the row above
]


def case(seed, n=150, share=0.7):
    rng = np.random.default_rng(seed)
    tour = {"person_id": np.arange(n) + 1000, "income": rng.integers(0, 9, n) * 10000.0, "female": rng.random(n) < 0.5,
            "age": rng.integers(1, 90, n), "rate": rng.random(n).astype(np.float32).round(1),
            "tour_type": pd.Categorical(rng.choice(["eat", "shop", "social"], n)),
            "roundtrip": rng.random(n) * 90, "end_previous": rng.integers(5, 24, n).astype(np.int8)}
    tt = TimeTable(tour["person_id"], (rng.random((n, 21)) < 0.1) * I_MIDDLE, list(range(4, 25)),
                   {k: OPTION[k] for k in ("start", "end", "duration")})
    fits = rng.random((n, len(START))) < share
    fits[:, 0] = True
    t, o = np.nonzero(fits)
    return tour, OPTION, {"mode_choice_logsum": rng.random(len(t))}, fits, t, o, tt


def model(formulas):
    terms = []
    for i, (f, c) in enumerate(formulas):
        target, _, rest = f.partition("@") if f.startswith("_") else (None, None, f)
        terms.append(InteractionTerm(label=f"t{i}", formula=rest if target else f, coefficient=f"c{i}",
                                     target=target))
    return InteractionModelDefinition(name="m", terms=terms, objects={"tt": sorted(FORMULA_FUNCTIONS)},
                                      coefficients={f"c{i}": Coefficient(value=c) for i, (_, c) in enumerate(formulas)})


@pytest.mark.parametrize("share", [1.0, 0.7, 0.05])  # every option fits; most; few
def test_the_same_as_row_by_row(share):
    terms = OptionTerms(model(FORMULAS))
    assert [by_row for *_, by_row in terms.items].count(True) == 3  # the temporary, its reader, the shift
    for seed in range(4):
        args = case(seed, share=share)
        got = option_utilities(terms, *args, Engine())
        np.testing.assert_array_equal(got, every_row_utilities(terms, *args, Engine()))
        assert len(got) == args[3].sum() and np.unique(got).size > 100


def test_a_formula_is_worked_out_once_per_distinct_input():
    terms = OptionTerms(model([("@(df.female) * (df.start < 9)", 0.5)]))
    fn, *rest = terms.items[0]
    sizes = []
    terms.items[0] = (lambda c, n, tt, v: sizes.append(n) or fn(c, n, tt, v), *rest)
    option_utilities(terms, *case(0), Engine())
    assert sizes == [2 * len(np.unique(START))]  # female or not, by start


@pytest.mark.parametrize("source, own", [
    ("(c['a'] < 3) * np.minimum(c['b'], 2)", True),
    ("_pandas_eval('a * b + 1', {'a': c['a'], 'b': c['b']})", True),
    ("_pandas_eval('a.max() * b', {'a': c['a'], 'b': c['b']})", False),
    ("tt.previous_tour_ends(c['person_id'], c['start'])", True),
    ("c['a'].max()", False),
    ("np.sum(c['a'])", False),
    ("_shift(c['a'], 1)", False),
    ("v['_late'] * c['a']", False),
    ("c['a'] if 'a' in c else 0", False),
])
def test_which_formulas_depend_on_their_own_row_only(source, own):
    assert own_row_only(source) is own
