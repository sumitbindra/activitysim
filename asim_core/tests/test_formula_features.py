"""
Formula features 1.x accepts that its examples don't use: Python's max() of a
column's sum, np.argmin over stacked columns, np.select, int() of constant arithmetic
inside pd.cut, np.expm1, and a constant lookup table indexed per row. Each is
checked against the same rows evaluated the way 1.x does (Python eval over
pandas Series, earlier rows' results as locals). The formulas and their
constants are made up.
"""

import numpy as np
import pandas as pd
import pytest

from asim_core.spec.definition import Assignment, AssignmentSpec
from asim_core.spec.translate import FormulaError, translate

CONSTANTS = {"SCALE": 1.5, "RATE": 0.05, "CAP": 90}

ROWS = [
    # a share of a total that may be zero: Python's max() of a column's sum
    ("core_share", "np.where(df.core > 0, df.jobs, 0) / max(np.where(df.core > 0, df.jobs, 0).sum(), 1)"),
    # which of several times is smallest, row by row (ties: the first)
    ("_t1", "df.t1"),
    ("_t2", "df.t2"),
    ("_t3", "df.t3"),
    ("fastest", "np.argmin(np.stack((_t1, _t2, _t3), axis=1), axis=1)"),
    ("fastest_time", "np.where(fastest == 0, _t1, 0) + np.where(fastest == 1, _t2, 0) + "
                     "np.where(fastest == 2, _t3, 0)"),
    # bins and labels from constants: int() of arithmetic on them
    ("income_mid", "pd.cut(df.income_k, bins=[-np.inf, 30*SCALE, 80*SCALE, np.inf], "
                   "labels=[int(15000*SCALE), int(55000*SCALE), int(120000*SCALE)]).astype(np.float32)"),
    # back from an accessibility (a sum of exp(-d * t)) to minutes
    ("minutes", "np.minimum(-np.log(np.expm1(df.acc)) / RATE, CAP)"),
    # a lookup table indexed by a code per row
    ("_band", "np.where(df.income >= 100000 * SCALE, 4, df.income_segment)"),
    ("band_code", "np.array([2, 0, 1, 1, 3])[np.asarray(_band).astype(int)]"),
    # the value of the first condition that holds, row by row (np.select), whole numbers and decimals
    ("picked_count", "np.select([df.core > 0, df.jobs > 250], [df.jobs, df.income_segment], default=-1)"),
    ("picked_time", "np.select([df.income_segment == 1, df.income_segment == 2], [df.t1, df.t2], default=-1)"),
]


def _spec(rows):
    return AssignmentSpec(name="features", assignments=[Assignment(target=t, formula=f) for t, f in rows],
                          constants=CONSTANTS)


def _frame(n, core=True):
    rng = np.random.default_rng(7)
    t1 = rng.integers(10, 60, n).astype(float)
    t2 = t1.copy()
    t2[::3] = rng.integers(10, 60, len(t2[::3]))  # ties on the other rows
    return pd.DataFrame({
        "core": (rng.random(n) < 0.2).astype(int) if core else np.zeros(n, dtype=int),
        "jobs": rng.integers(0, 500, n),
        "t1": t1, "t2": t2, "t3": rng.integers(10, 60, n).astype(float),
        "income_k": rng.random(n) * 250,
        "acc": rng.random(n) * 0.5 + 1e-6,
        "income": rng.integers(0, 300_000, n),
        "income_segment": rng.integers(1, 5, n),
    })


def _python_eval(rows, df):
    """1.x's assign_variables, in short: each formula evaluated with Python over pandas Series,
    with earlier rows' results as locals."""
    loc = {"df": df, "pd": pd, "np": np, **CONSTANTS}
    out = {}
    with np.errstate(all="ignore"):
        for target, formula in rows:
            val = eval(formula, {}, loc)
            loc[target] = val
            if not target.startswith("_"):
                out[target] = val
    return out


@pytest.mark.parametrize("core", [True, False], ids=["some core zones", "none (max picks 1)"])
def test_values_match_python_eval(core):
    df = _frame(60, core)
    b = _spec(ROWS).bind(set(df.columns), whole_table=True)  # as annotations
    with np.errstate(all="ignore"):
        v = b.function({c: df[c].to_numpy() for c in df.columns}, None, len(df))
    expected = _python_eval(ROWS, df)
    for target, want in expected.items():
        got = np.asarray(v[target])
        want = np.asarray(want)
        assert got.dtype == want.dtype, (target, got.dtype, want.dtype)
        np.testing.assert_array_equal(got, want, err_msg=target)


def test_int_of_a_column_is_still_refused():
    with pytest.raises(FormulaError, match=r"int\(\) of a column"):
        translate("int(df.x)", {}, python_mode=True)


def test_max_takes_two_or_more_values():
    with pytest.raises(FormulaError, match="two or more"):
        translate("max(df.x)", {}, python_mode=True)


def test_a_lookup_table_needs_constants():
    with pytest.raises(FormulaError, match="unsupported subscript"):
        translate("np.array([df.a, 1])[df.b]", {}, python_mode=True)


def test_expm1_in_a_utility_formula():
    tr = translate("@np.minimum(-np.log(np.expm1(df.acc)) / RATE, CAP)", CONSTANTS)
    assert tr.columns == {"acc"} and "np.expm1" in tr.source


def test_totals_treat_missing_values_as_1x():
    """df.x.sum() is pandas' (missing values skipped); np.where(...).sum() NumPy's (missing makes missing)."""
    rows = [("pd_share", "df.x / max(df.x.sum(), 1)"),
            ("np_share", "df.x / max(np.where(df.flag == 1, df.x, 0).sum(), 1)"),
            ("pd_mean", "df.x - df.x.mean()")]
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0], "flag": [1, 1, 0, 1]})
    b = _spec(rows).bind(set(df.columns), whole_table=True)
    v = b.function({c: df[c].to_numpy() for c in df.columns}, None, len(df))
    expected = _python_eval(rows, df)
    for target, want in expected.items():
        np.testing.assert_array_equal(np.asarray(v[target]), np.asarray(want), err_msg=target)
    assert np.isnan(np.asarray(v["np_share"])).all()  # NumPy's total is missing
    assert not np.isnan(np.asarray(v["pd_share"])[[0, 2, 3]]).any()


def test_totals_only_where_every_row_is_evaluated_at_once():
    """A step that evaluates its rows in batches would total each batch: refused when the model loads,
    except in annotations (every row at once, as 1.x)."""
    with pytest.raises(ValueError, match="only supported in annotations"):
        _spec([("share", "df.x / df.x.sum()")]).bind({"x"})
    _spec([("share", "df.x / df.x.sum()")]).bind({"x"}, whole_table=True)


def test_a_model_using_them_gives_1x_files(tmp_path):
    """MTC's example with made-up rows of these kinds added: a land use
    annotation totalling a column, household income bins with int() labels, accessibility picking the
    fastest of three times with np.argmin, an auto ownership term with np.expm1, a trip mode choice
    preprocessor lookup table. Every step runs in asim_core; every output file is 1.x's."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import subprocess
    import sys
    from pathlib import Path

    import yaml

    repo = Path(__file__).resolve().parents[2]
    mtc = repo / "activitysim" / "examples" / "prototype_mtc"
    src = mtc / "configs"
    overlay = tmp_path / "overlay"
    overlay.mkdir()

    def add_rows(name, rows):
        text = (src / name).read_text(encoding="utf-8").rstrip("\n") + "\n" + "\n".join(rows) + "\n"
        (overlay / name).write_text(text, encoding="utf-8")

    (overlay / "constants.yaml").write_text((src / "constants.yaml").read_text(encoding="utf-8") + "\nSCALE: 1.5\n",
                                            encoding="utf-8")
    add_rows("annotate_landuse.csv", [
        ',core_share,"np.where(land_use.area_type <= 1, land_use.TOTEMP, 0) / '
        'max(np.where(land_use.area_type <= 1, land_use.TOTEMP, 0).sum(), 1)"'])
    add_rows("annotate_households.csv", [
        ',income_mid,"pd.cut(income_in_thousands, bins=[-np.inf, 30*SCALE, 80*SCALE, np.inf], '
        'labels=[int(15000*SCALE), int(55000*SCALE), int(120000*SCALE)]).astype(np.float32)"'])
    acc = yaml.safe_load((src / "accessibility.yaml").read_text(encoding="utf-8"))
    acc["land_use_columns"] = [*acc["land_use_columns"], "core_share"]
    (overlay / "accessibility.yaml").write_text(yaml.safe_dump(acc), encoding="utf-8")
    add_rows("accessibility.csv", [
        ",_t1,\"skim_od[('SOV_TIME', 'AM')]\"",
        ",_t2,\"skim_od[('HOV2_TIME', 'AM')]\"",
        ",_t3,\"skim_od[('SOVTOLL_TIME', 'AM')]\"",
        ',_fastest,"np.argmin(np.stack((_t1,_t2,_t3), axis=1), axis=1)"',
        ',_tmin,"np.where(_fastest == 0, _t1, 0) + np.where(_fastest == 1, _t2, 0) + np.where(_fastest == 2, _t3, 0)"',
        'core access,coreAcc,"df.core_share * np.exp(-0.05 * _tmin)"',
        # an origin's total of -1 (one destination this near) gives -inf, below -1 NaN, as 1.x's log1p
        ",near_penalty,\"np.where(skim_od['DIST'] < 0.5, -1.0, 0.0)\"",
        ",near_small,\"np.where(skim_od['DIST'] < 0.5, -0.01, 0.0)\""])
    add_rows("auto_ownership.csv", [
        'util_core_time,core time,"@np.minimum(-np.log(np.expm1(df.coreAcc)) / 0.05, 90) / 30",'
        ',coef_cars1_core,coef_cars2_core,coef_cars3_core,coef_cars4_core'])
    add_rows("auto_ownership_coefficients.csv", ["coef_cars1_core,-0.1,F", "coef_cars2_core,-0.2,F",
                                                 "coef_cars3_core,-0.3,F", "coef_cars4_core,-0.3,F"])
    add_rows("trip_mode_choice_annotate_trips_preprocessor.csv", [
        ',_party,"np.where(df.number_of_participants >= 3, 4, df.number_of_participants)"',
        ',party_code,"np.array([2, 0, 1, 1, 3])[np.asarray(_party).astype(int)]"',
        # skim lookups a preprocessor builds for its rows (1.x: skim_dict.wrap_3d / wrap with set_df),
        # read by later rows whose values the utilities use
        ',_MY_TRIP_ODT,"skim_dict.wrap_3d(\'origin\', \'destination\', \'trip_period\').set_df(df)"',
        ',sov_available,"_MY_TRIP_ODT[\'SOV_TIME\'] > 0"'])
    add_rows("tour_mode_choice_annotate_choosers_preprocessor.csv", [
        ',_MY_ODT,"skim_dict.wrap_3d(\'home_zone_id\', \'destination\', \'out_period\').set_df(df) '
        'if _DF_IS_TOUR else 0"',
        ',_MY_OD,"skim_dict.wrap(\'home_zone_id\', \'destination\').set_df(df) if _DF_IS_TOUR else 0"',
        ',sov_available,"((_MY_ODT[\'SOV_TIME\'] > 0) & (dot_skims[\'SOV_TIME\'] > 0)) if _DF_IS_TOUR '
        'else sov_available"',
        ',distance,"_MY_OD[\'DIST\'] if _DF_IS_TOUR else distance"'])

    # at-work subtour scheduling with LOGSUM_SETTINGS, an ALTS_PREPROCESSOR and a term on the logsum: 1.x
    # computes no logsums there (each option's is 0) and runs no options preprocessor
    atwork = yaml.safe_load((src / "tour_scheduling_atwork.yaml").read_text(encoding="utf-8"))
    atwork.update(LOGSUM_SETTINGS="tour_mode_choice.yaml", DESTINATION_FOR_TOUR_PURPOSE="destination",
                  ALTS_PREPROCESSOR={"SPEC": "tour_scheduling_atwork_alts_made_up", "DF": "df"})
    (overlay / "tour_scheduling_atwork.yaml").write_text(yaml.safe_dump(atwork, sort_keys=False), encoding="utf-8")
    (overlay / "tour_scheduling_atwork_alts_made_up.csv").write_text(
        "Description,Target,Expression\n,made_up,df.duration * 2\n", encoding="utf-8")
    add_rows("tour_scheduling_atwork.csv", ["util_mode_logsum,Mode choice logsum,mode_choice_logsum,coef_made_up_logsum"])
    add_rows("tour_scheduling_atwork_coefficients.csv", ["coef_made_up_logsum,0.8,F"])

    # a trip matrices preprocessor that reads no skims (MTC's reads od_skims['DIST'])
    pre = (src / "write_trip_matrices_annotate_trips_preprocessor.csv").read_text(encoding="utf-8")
    assert "od_skims['DIST']" in pre
    (overlay / "write_trip_matrices_annotate_trips_preprocessor.csv").write_text(
        pre.replace("od_skims['DIST']", "df.depart * 0 + 1.5"), encoding="utf-8")

    # an annotation after trip mode choice using network_los, which 1.x gives every formula
    tmc = yaml.safe_load((src / "trip_mode_choice.yaml").read_text(encoding="utf-8"))
    tmc["annotate_trips"] = {"SPEC": "trip_mode_choice_annotate_trips_after", "DF": "df", "TABLES": ["land_use"]}
    (overlay / "trip_mode_choice.yaml").write_text(yaml.safe_dump(tmc, sort_keys=False), encoding="utf-8")
    (overlay / "trip_mode_choice_annotate_trips_after.csv").write_text(
        "Description,Target,Expression\n,time_period,network_los.skim_time_period_label(df.depart)\n",
        encoding="utf-8")

    common = ["-c", str(overlay), "-c", "configs", "-c", str(Path(__file__).parent / "as_1x"), "-d", "data"]
    check = subprocess.run([sys.executable, "-m", "asim_core", "check", "-w", str(mtc), *common],
                           capture_output=True, text=True)
    assert check.returncode == 0 and ", 0 with 1.x's code" in check.stdout, check.stdout[-3000:]
    ours = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(mtc), *common, "-o",
                           str(tmp_path / "asim_core")], capture_output=True, text=True)
    assert ours.returncode == 0, ours.stderr[-3000:]
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *common, "-o", str(tmp_path / "asim1")],
                            cwd=mtc, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    land_use = pd.read_csv(tmp_path / "asim_core" / "final_land_use.csv")
    assert land_use.core_share.gt(0).any() and abs(land_use.core_share.sum() - 1) < 1e-9
    acc = pd.read_csv(tmp_path / "asim_core" / "final_accessibility.csv")
    assert "coreAcc" in acc.columns
    assert np.isneginf(acc.near_penalty).any() and acc.near_penalty.isna().any() and acc.near_small.notna().all()
    assert pd.read_csv(tmp_path / "asim_core" / "final_households.csv").income_mid.nunique() == 3
    assert set(pd.read_csv(tmp_path / "asim_core" / "final_trips.csv").time_period) <= {"EA", "AM", "MD", "PM", "EV"}
    sys.path.insert(0, str(repo / "asim_core" / "harness"))
    from compare_outputs import compare_output_files

    rows = compare_output_files(tmp_path / "asim_core", tmp_path / "asim1")
    different = [r for r in rows if r[1] != "exact"]
    assert len(rows) >= 39 and not different, different


# --- forms of the same things: column tests, NumPy's fill(), a draw per row, whole-table conditions

WHOLE_TABLE_ROWS = [
    ("has_choice_col", "'choice' in list(df.columns)"),
    ("_USE_EXTRA", "'extra_zone' in df.columns and not df.is_child.any()"),
    ("extra_part", "df.a * 2 if _USE_EXTRA else 0"),
    ("other_part", "0 if not _USE_EXTRA else df.a + 1"),
    ("_EITHER", "_USE_EXTRA or df.flag.all()"),
    ("either_part", "df.a if _EITHER else -1"),
    ("choice_kind", "df.get('choice') if df.flag.any() else 'unset'"),
    ("nothing", "np.empty(len(df), dtype='str').fill('x')"),
]


def _whole_table_frame(n=8, flag_varies=False, extra=True):
    df = pd.DataFrame({"a": np.arange(n, dtype=np.int64), "is_child": np.zeros(n, dtype=bool),
                       "flag": np.ones(n, dtype=bool), "choice": np.arange(n) % 2})
    if flag_varies:
        df.loc[0, "flag"] = False
    if extra:
        df["extra_zone"] = 5
    return df


@pytest.mark.parametrize("extra", [True, False], ids=["column there", "column absent: decided when bound"])
def test_whole_table_conditions_match_python_eval(extra):
    df = _whole_table_frame(extra=extra)
    b = _spec(WHOLE_TABLE_ROWS).bind(set(df.columns))
    v = b.function({c: df[c].to_numpy() for c in df.columns}, None, len(df))
    expected = _python_eval(WHOLE_TABLE_ROWS, df)
    for target, want in expected.items():
        got = np.asarray(v[target])
        want = np.asarray(pd.Series([want] * len(df)) if want is None or np.isscalar(want) else want)
        np.testing.assert_array_equal(got, want, err_msg=target)
    assert v["nothing"].dtype == object and all(x is None for x in v["nothing"])  # fill() returns None
    if not extra:  # 'extra_zone' isn't there: _USE_EXTRA is False when the model loads, its branches not read
        code = "\n".join(line for line in b.source.splitlines() if not line.strip().startswith("#"))
        assert "_USE_EXTRA = False" in b.source and "c['a'] * 2" not in code


def test_a_whole_table_test_on_a_column_that_differs_stops_in_batches_only():
    """In batches (a step's preprocessor) the tested column must be the same on every row; annotations
    see every row at once, so there it is 1.x's answer whatever the column."""
    df = _whole_table_frame(flag_varies=True)
    cols = {c: df[c].to_numpy() for c in df.columns}
    with pytest.raises(ValueError, match="evaluated on some of the rows at a time"):
        _spec(WHOLE_TABLE_ROWS).bind(set(df.columns)).function(cols, None, len(df))
    v = _spec(WHOLE_TABLE_ROWS).bind(set(df.columns), whole_table=True).function(cols, None, len(df))
    assert list(v["choice_kind"]) == list(df["choice"])  # flag.any() is True over the whole table


def test_a_draw_per_row_flattened_is_the_same_draw():
    flat = AssignmentSpec(name="r", assignments=[Assignment(target="u", formula="rng.random_for_df(df).flatten()")]).bind(set())
    first = AssignmentSpec(name="r", assignments=[Assignment(target="u", formula="rng.random_for_df(df)[:, 0]")]).bind(set())
    draws = np.array([[0.25], [0.75]])
    assert flat.n_random == first.n_random == 1
    np.testing.assert_array_equal(flat.function({}, None, 2, None, draws)["u"], first.function({}, None, 2, None, draws)["u"])


def test_every_annotation_problem_of_a_step_is_reported_together():
    from asim_core.components import annotate

    bad = [annotate.Annotation("persons", AssignmentSpec(name="persons_rows", assignments=[
               Assignment(target="x", formula="df.age.unknown_method() if 'age' in df.columns else 0")])),
           annotate.Annotation("households", AssignmentSpec(name="household_rows", assignments=[
               Assignment(target="y", formula="df.size.another_unknown() if 'size' in df.columns else 0")]))]
    with pytest.raises(ValueError) as err:
        annotate.bind(bad, {"persons": {"age"}, "households": {"size"}}, {})
    assert "persons_rows" in str(err.value) and "household_rows" in str(err.value)



def test_accessibility_totals_at_or_below_minus_one_as_1x():
    """An origin's total of -1 gives -inf, below -1 (or -inf) NaN, as the C log1p 1.x's Numba code calls;
    every other total Python's math.log1p, digit for digit."""
    from asim_core.components.accessibility import log1p_c

    totals = np.array([-1.0, -1.0000001, -2.0, -999.0, -np.inf, np.nan, np.inf, -0.9999999, -0.5, 0.0, 1e-300, 3.7])
    ours = np.array([log1p_c(x) for x in totals])
    try:
        from activitysim.abm.models.accessibility import _accumulate_accessibility
    except ImportError:
        expected = np.log1p(totals)  # NumPy's, which C's agrees with at these edges
    else:
        expected = _accumulate_accessibility(totals, len(totals), 1)  # one destination per origin: its total
    np.testing.assert_array_equal(ours, expected)
