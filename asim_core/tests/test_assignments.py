import numpy as np
import pandas as pd
import pytest

from asim_core.spec.definition import Assignment, AssignmentSpec
from asim_core.spec.translate import FormulaError, translate

CONSTANTS = {"weight": 2.0, "SCALE": 100}


def spec(rows, **kw):
    return AssignmentSpec(
        name="toy",
        assignments=[Assignment(target=t, formula=f) for t, f in rows],
        constants=CONSTANTS,
        skim_accessors=["skim_od", "skim_do"],
        **kw,
    )


def test_skim_keys_and_names_translate():
    tr = translate("skim_od[('TIME', 'AM')] + skim_do['DIST'] * weight + _x", CONSTANTS,
                   python_mode=True, assigned={"_x"}, skim_accessors={"skim_od", "skim_do"})
    assert tr.skims == {"TIME__AM", "DIST"}
    assert tr.names == {"_x"}
    assert "s('skim_od', 'TIME__AM')" in tr.source and "v['_x']" in tr.source


def test_rows_only_see_earlier_variables():
    with pytest.raises(ValueError, match="unknown name '_later'"):
        spec([("_a", "_later + 1"), ("_later", "df.x"), ("out", "_a")])


def test_bad_skim_key_is_rejected():
    with pytest.raises(FormulaError, match="skim keys"):
        translate("skim_od[1]", {}, python_mode=True, skim_accessors={"skim_od"})


def test_targets_and_evaluation_match_python():
    rows = [
        ("_t", "skim_od[('TIME', 'AM')] + skim_do[('TIME', 'PM')]"),
        ("_decay", "exp(_t * -0.05)"),
        ("a", "df.jobs * _decay"),
        ("_t", "skim_od['DIST'] * weight"),
        ("_decay", "(_t <= 3) * exp(_t * -1.0)"),
        ("b", "df.jobs * _decay / SCALE"),
        ("a", "a + 1"),  # reassigning keeps the first position
        ("_", "a * 0"),  # thrown away
    ]
    s = spec(rows)
    assert s.targets == ["a", "b"]
    assert s.skims_used() == {"TIME__AM", "TIME__PM", "DIST"}

    rng = np.random.default_rng(0)
    n = 50
    skims = {"TIME__AM": rng.random(n).astype(np.float32) * 20,
             "TIME__PM": rng.random(n).astype(np.float32) * 20,
             "DIST": rng.random(n).astype(np.float32) * 5}
    od = {k: v for k, v in skims.items()}
    do = {k: v[::-1].copy() for k, v in skims.items()}
    jobs = rng.integers(0, 1000, n)
    f, source = s.function()
    v = f({"jobs": jobs}, lambda acc, name: od[name] if acc == "skim_od" else do[name], n)

    # the same rows evaluated the way 1.x does: Python eval over pandas Series
    df = pd.DataFrame({"jobs": jobs})
    loc = {"df": df, "exp": np.exp, **CONSTANTS,
           "skim_od": {("TIME", "AM"): pd.Series(od["TIME__AM"]), ("TIME", "PM"): pd.Series(od["TIME__PM"]),
                       "DIST": pd.Series(od["DIST"])},
           "skim_do": {("TIME", "AM"): pd.Series(do["TIME__AM"]), ("TIME", "PM"): pd.Series(do["TIME__PM"]),
                       "DIST": pd.Series(do["DIST"])}}
    for target, formula in rows:
        val = eval(formula, {}, loc)
        if target != "_":
            loc[target] = val
    for t in s.targets:
        np.testing.assert_array_equal(np.asarray(v[t]), np.asarray(loc[t]))
        assert np.asarray(v[t]).dtype == np.asarray(loc[t]).dtype
    assert "def toy_assign(c, s, n, t=None, r=None, k=None):" in source


def test_annotated_columns_take_1x_types():
    """1.x's assign_in_place: new text columns become categorical; text for a categorical column
    joins the categories (sorted); missing new values keep the old ones."""
    pytest.importorskip("activitysim")
    from activitysim.core.util import assign_in_place

    from asim_core.components.annotate import _assigned

    df = pd.DataFrame({"a": pd.Categorical(["x", "y", None, "y"]), "t": np.array(["p", "q", "r", None], dtype=object),
                       "n": [1.0, 2.0, 3.0, 4.0]})
    df2 = pd.DataFrame({"a": np.array([None, "z", "x", np.nan], dtype=object),
                        "t": np.array([None, "s", np.nan, "u"], dtype=object),
                        "n": [np.nan, 5.0, 6.0, np.nan],
                        "new": np.array(["b", None, "a", "b"], dtype=object)})
    ref = df.copy()
    assign_in_place(ref, df2.copy())

    def old(c):
        if c not in df:
            return None
        return df[c].array if isinstance(df[c].dtype, pd.CategoricalDtype) else df[c].to_numpy()

    got = {c: _assigned(old(c), df2[c].to_numpy()) for c in df2.columns}
    for c in df2.columns:
        if isinstance(ref[c].dtype, pd.CategoricalDtype):
            assert isinstance(got[c], pd.Categorical), c
            assert list(got[c].categories) == list(ref[c].cat.categories), c
        assert pd.Series(np.asarray(got[c], dtype=object)).equals(pd.Series(ref[c].astype(object).to_numpy())), c
