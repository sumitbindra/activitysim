"""
Formulas the translator doesn't recognise, evaluated as 1.x evaluates them
(spec/fallback.py): the same values as Python's eval over pandas, what they
read found when the model loads, and the cases it refuses. Made-up formulas.
"""

import numpy as np
import pandas as pd
import pytest

from asim_core.spec.definition import Assignment, AssignmentSpec
from asim_core.spec.fallback import FALLBACK_ROWS, _reindex
from asim_core.spec.translate import INDEX

CONSTANTS = {"BANDS": ["lo", "mid"], "LIMIT": 5}

ROWS = [
    ("band", "np.select([df.a < 2, df.a < LIMIT], BANDS, default='hi')"),  # np.select: not translated
    ("up", "df.name.str.upper()"),                                          # .str.upper(): not translated
    ("label", "band + '_' + up"),                                           # translated, reading both
    ("row_max", "df[['a', 'b']].max(axis=1)"),                              # row by row (axis=1)
    ("zone_area", "reindex(land_use.area, df.zone).fillna(0).astype(int)"),  # translated
    ("near", "np.select([skims['DIST'] < 1.5], [1], default=0) + (0 if 'x' in df.columns else 10)"),
    ("named", "df.get('missing', pd.Series(7, index=df.index)).map(lambda x: x * 2)"),
    ("first_word", "df.name.apply(lambda s: s.split('-')[0])"),
]


def _spec(rows, **kw):
    return AssignmentSpec(name="fallback_rows", assignments=[Assignment(target=t, formula=f) for t, f in rows],
                          constants=CONSTANTS, tables=["land_use"], skim_accessors=["skims"], **kw)


def _data():
    df = pd.DataFrame({"a": [1, 3, 6, 4], "b": [5, 1, 2, 9], "name": ["x-1", "y-2", "z-3", "w-4"],
                       "zone": [10, 20, 10, 30]}, index=pd.Index([101, 102, 103, 104], name="tour_id"))
    land_use = pd.DataFrame({"area": [1, 2, 3]}, index=pd.Index([10, 20, 30], name="zone_id"))
    dist = np.array([0.5, 2.0, 1.0, 3.0])
    return df, land_use, dist


class _Tables:
    def __init__(self, land_use):
        self.lu = land_use

    def __call__(self, table, column, ids):
        return self.lu[column].reindex(np.asarray(ids)).to_numpy()

    def ids(self, table):
        return self.lu.index.to_numpy()

    def _column(self, table, column):
        return self.lu[column].to_numpy()


def test_values_match_python_eval_and_what_they_read_is_known():
    df, land_use, dist = _data()
    b = _spec(ROWS).bind(set(df.columns), {"land_use": {"area"}})
    assert b.columns_used() - {INDEX} == {"a", "b", "name", "zone"}
    assert b.tables_used() == {("land_use", "area")} and b.skims_used() == {"DIST"}
    c = {col: df[col].to_numpy() for col in df.columns}
    c[INDEX] = df.index.to_numpy()

    def s(accessor, name, how="get"):
        assert (accessor, name, how) == ("skims", "DIST", "get")
        return dist

    v = b.function(c, s, len(df), _Tables(land_use))
    # 1.x: Python eval over pandas, earlier rows' results as locals
    loc = {"df": df, "np": np, "pd": pd, "reindex": _reindex, "land_use": land_use,
           "skims": {"DIST": pd.Series(dist, index=df.index)}, **CONSTANTS}
    for target, formula in ROWS:
        loc[target] = eval(formula, dict(loc), loc)
        np.testing.assert_array_equal(np.asarray(v[target]), np.asarray(loc[target]), err_msg=target)
    fell_back = {target for spec, _, target, _, _ in FALLBACK_ROWS if spec == "fallback_rows"}
    assert fell_back == {"band", "up", "row_max", "near", "named", "first_word"}


def test_a_missing_column_is_still_found_when_the_model_loads():
    with pytest.raises(ValueError, match="no column 'nope'"):
        _spec([("x", "np.select([df.nope > 1], [1], default=0)")]).bind({"a"})


def test_random_draws_are_left_to_the_translator():
    with pytest.raises(ValueError, match="random draws must follow 1.x's streams"):
        _spec([("x", "np.select([rng.random_for_df(df)[:, 0] > 0.5], [1], default=0)")]).bind({"a"})


def test_across_rows_only_where_every_row_is_evaluated_at_once():
    rows = [("share", "df.a.rank(pct=True)")]
    with pytest.raises(ValueError, match="works across rows"):
        _spec(rows).bind({"a"})
    df, _, _ = _data()
    v = _spec(rows).bind({"a"}, whole_table=True).function({"a": df.a.to_numpy()}, None, len(df))
    np.testing.assert_array_equal(v["share"], df.a.rank(pct=True).to_numpy())


def test_an_unknown_name_is_found_when_the_model_loads():
    with pytest.raises(ValueError, match="unknown name 'NOT_A_CONSTANT'"):
        _spec([("x", "np.select([df.a > NOT_A_CONSTANT], [1], default=0)")]).bind({"a"})


def test_a_model_with_formulas_only_1x_evaluates_gives_1x_files(tmp_path):
    """MTC's example with rows the translator doesn't recognise, in an annotation (every row at once)
    and in tour and trip mode choice's preprocessors (in batches), each giving a value the model then
    uses; every step in asim_core, every output file 1.x's."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    mtc = repo / "activitysim" / "examples" / "prototype_mtc"
    src = mtc / "configs"
    overlay = tmp_path / "overlay"
    overlay.mkdir()

    def add_rows(name, rows):
        text = (src / name).read_text(encoding="utf-8").rstrip("\n") + "\n" + "\n".join(rows) + "\n"
        (overlay / name).write_text(text, encoding="utf-8")

    add_rows("annotate_persons.csv", [
        ',age_band,"np.select([persons.age < 18, persons.age < 65], [\'child\', \'adult\'], default=\'senior\')"',
        ',age_rank,"persons.age.rank(method=\'first\')"'])  # across rows: an annotation sees every row
    # the same values as rows the model has, made in ways only 1.x evaluates (so the choices use them)
    add_rows("tour_mode_choice_annotate_choosers_preprocessor.csv", [
        ',is_joint,"np.select([df.tour_category == \'joint\'], [True], default=False) '
        'if \'tour_category\' in df.columns else False"'])
    add_rows("trip_mode_choice_annotate_trips_preprocessor.csv", [
        ',is_joint,"df[[\'number_of_participants\']].max(axis=1).gt(1)"'])

    common = ["-c", str(overlay), "-c", "configs", "-d", "data"]
    check = subprocess.run([sys.executable, "-m", "asim_core", "check", "-w", str(mtc), *common],
                           capture_output=True, text=True)
    assert check.returncode == 0 and ", 0 with 1.x's code" in check.stdout, check.stdout[-3000:]
    ours = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(mtc), *common, "-o",
                           str(tmp_path / "asim_core")], capture_output=True, text=True)
    assert ours.returncode == 0, ours.stderr[-3000:]
    assert "evaluated as 1.x does it" in ours.stderr
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *common, "-o", str(tmp_path / "asim1")],
                            cwd=mtc, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    persons = pd.read_csv(tmp_path / "asim_core" / "final_persons.csv")
    assert set(persons.age_band) == {"child", "adult", "senior"} and persons.age_rank.notna().all()
    sys.path.insert(0, str(repo / "asim_core" / "harness"))
    from compare_outputs import compare_output_files

    rows = compare_output_files(tmp_path / "asim_core", tmp_path / "asim1")
    different = [r for r in rows if r[1] != "exact"]
    assert len(rows) >= 39 and not different, different
