"""
Preprocessor features used by mode choice: tests decided when the model
loads, scalar promotion, table lookups, dictionaries, pd.cut, random
lognormal draws. Each is checked against the same rows evaluated the way 1.x
does (Python eval over pandas Series).
"""

import numpy as np
import pandas as pd
import pytest

from asim_core.spec.definition import Assignment, AssignmentSpec
from asim_core.spec.translate import INDEX, FormulaError, _lognormal, translate

CONSTANTS = {"shortWalk": 0.333, "waits": {1: 5.5, 2: 9.5, 3: 13.3}, "dest_col_name": "destination"}


def spec(rows, **kw):
    return AssignmentSpec(
        name="pre",
        assignments=[Assignment(target=t, formula=f) for t, f in rows],
        constants=CONSTANTS,
        tables=["land_use"],
        settings={"cbd_threshold": 2},
        **kw,
    )


ROWS = [
    ("_DF_IS_TOUR", "'tour_type' in df.columns"),
    ("number_of_participants", "df.number_of_participants if _DF_IS_TOUR else 1"),
    ("_parent_mode", "reindex(land_use.mode, df.parent_id) if 'parent_id' in df.columns else ''"),
    ("parent_is_bike", "_parent_mode == 'BIKE'"),
    ("_dist", "reindex(land_use.access, df[dest_col_name]) if 'access' in land_use else shortWalk"),
    ("walk_time", "_dist * 60 / 3"),
    ("topology", "reindex(land_use.TOPOLOGY, df[dest_col_name])"),
    ("in_cbd", "(reindex(land_use.area_type, df[dest_col_name]) < setting('cbd_threshold')) * 1"),
    ("density", "pd.cut(df.density, bins=[-np.inf, 10, 20, np.inf], labels=[3, 2, 1]).astype(int)"),
    ("wait_mean", "density.map({k: v for k, v in waits.items()})"),
]


def test_tests_are_decided_when_bound():
    s = spec(ROWS)
    with pytest.raises(ValueError, match="depend on the run's columns"):
        s.function()  # needs the run's columns first
    b = s.bind({"tour_type", "number_of_participants", "destination", "density"},
               {"land_use": {"TOPOLOGY", "area_type"}})
    assert "_DF_IS_TOUR = True" in b.source  # worked out, not computed
    code = "\n".join(line for line in b.source.splitlines() if not line.strip().startswith("#"))
    assert "parent_id" not in code and "access" not in code  # branches not taken are gone
    assert "v['_parent_mode'] = _full('', n)" in code
    assert b.columns_used() == {"number_of_participants", "destination", "density"}
    assert b.tables_used() == {("land_use", "TOPOLOGY"), ("land_use", "area_type")}


def test_values_match_python_eval():
    rng = np.random.default_rng(1)
    n = 40
    zones = np.arange(1, 6)
    land_use = pd.DataFrame({"TOPOLOGY": [1, 2, 3, 1, 2], "area_type": [0, 1, 2, 3, 4]}, index=zones)
    df = pd.DataFrame({
        "tour_type": "work", "number_of_participants": rng.integers(1, 4, n),
        "destination": rng.choice(zones, n), "density": rng.random(n) * 30,
    })
    b = spec(ROWS).bind(set(df.columns), {"land_use": set(land_use.columns)})

    def t(table, column, keys):
        return land_use[column].to_numpy()[land_use.index.get_indexer(keys)]

    v = b.function({c: df[c].to_numpy() for c in df.columns}, None, n, t)

    # 1.x: eval with pandas, scalar results made into Series
    from activitysim.core.util import reindex  # noqa: F401  (skip if 1.x is not installed)

    loc = {"df": df, "pd": pd, "np": np, "reindex": reindex, "land_use": land_use,
           "setting": lambda k: {"cbd_threshold": 2}[k], **CONSTANTS}
    for target, formula in ROWS:
        val = eval(formula, {}, loc)
        if not (target.startswith("_") and target.isupper()) and np.isscalar(val):
            val = pd.Series(val, index=df.index)
        loc[target] = val
    for target in b.targets:
        ours, ref = np.asarray(v[target]), np.asarray(loc[target])
        np.testing.assert_array_equal(ours, ref)
        assert ours.dtype == ref.dtype, target


def test_random_draws_are_numbered_in_order():
    rows = [("a", "rng.lognormal_for_df(df, mu=df.m, sigma=df.s, broadcast=True, scale=True)"),
            ("b", "df.m * 2"),
            ("c", "rng.lognormal_for_df(df, mu=df.m, sigma=df.s, broadcast=True, scale=True).clip(0, 50)")]
    b = AssignmentSpec(name="r", assignments=[Assignment(target=t, formula=f) for t, f in rows]).bind(set())
    assert b.n_random == 2
    assert "r[:, 0]" in b.source and "r[:, 1]" in b.source
    m, s = np.array([5.5, 9.5]), np.array([0, 2])
    draws = np.array([[0.1, -0.3], [1.2, 0.4]])
    v = b.function({"m": m, "s": s}, None, 2, None, draws)
    np.testing.assert_array_equal(v["a"], _lognormal(draws[:, 0], m, s, scale=True))
    # with no spread, the value is the mean (up to exp(log(x)) rounding)
    np.testing.assert_allclose(v["a"][0], 5.5)


def test_undecidable_condition_is_rejected():
    with pytest.raises(FormulaError, match="decided"):
        translate("df.a if df.b > 0 else 1", {}, python_mode=True, df_columns={"a", "b"})


def test_random_draw_modes():
    def bound(*formulas):
        return AssignmentSpec(name="r", df_names=["persons"], assignments=[
            Assignment(target=f"a{i}", formula=f) for i, f in enumerate(formulas)]).bind(set())

    # rng.lognormal_for_df(df, ...): 1.x's assign_variables draws them all at once, broadcast or not
    b = bound("rng.lognormal_for_df(df, mu=1, sigma=0)", "rng.lognormal_for_df(df, mu=2, sigma=1, broadcast=True)")
    assert b.n_random == 2 and not b.draws_per_call and b.draw_kinds == ["normal", "normal"]
    with pytest.raises(ValueError, match="fails in 1.x"):
        bound("rng.lognormal_for_df(df, mu=1, sigma=0, broadcast=False)")
    # another name for the table: 1.x calls the random manager, one draw per row per call
    b = bound("rng.lognormal_for_df(persons, mu=1, sigma=0.5, scale=True)", "rng.random_for_df(persons)[:,0] < 0.3")
    assert b.n_random == 2 and b.draws_per_call and b.draw_kinds == ["normal", "uniform"]
    assert "c_exp=True" in b.source  # NumPy's own lognormal (C's exp)
    assert "c_exp" not in bound("rng.lognormal_for_df(persons, mu=1, sigma=0.5, broadcast=True)").source
    with pytest.raises(ValueError, match="mixes random draws"):
        bound("rng.lognormal_for_df(df, mu=1, sigma=0)", "rng.random_for_df(persons)[:,0]").draws_per_call


def test_lognormal_one_call_at_a_time_is_numpys():
    """1.x's per-call lognormal is RandomState.lognormal: exp(mu + sigma * gauss) with C's exp."""
    mu, sigma = np.array([0.3, -1.2, 2.5, 0.0]), np.array([0.8, 0.1, 1.7, 2.2])
    want = [np.random.RandomState(9 + i).lognormal(mean=mu[i], sigma=sigma[i]) for i in range(4)]
    draws = np.array([np.random.RandomState(9 + i).standard_normal() for i in range(4)])
    assert _lognormal(draws, mu, sigma, c_exp=True).tolist() == want


def test_whole_column_condition_is_decided_when_the_rows_run():
    s = AssignmentSpec(name="r", assignments=[Assignment(target="_code", formula="df.code"),
                                              Assignment(target="code", formula="_code.astype('int') if all(_code!=0) else 0")])
    b = s.bind({"code"}, whole_table=True)  # an annotation (SANDAG's households): every row at once
    for codes, want in [(np.array([3, "42"], dtype=object), [3, 42]), (np.array([3, 0], dtype=object), [0, 0])]:
        v = b.function({"code": codes}, None, 2)
        assert np.asarray(v["code"]).tolist() == want
    # in batches, a column that differs between rows could give another answer than 1.x's: it stops
    with pytest.raises(ValueError, match="some of the rows at a time"):
        s.bind({"code"}).function({"code": np.array([3, 0], dtype=object)}, None, 2)


def test_constant_items_and_mapping_by_a_tables_column_match_python_eval():
    """write_trip_matrices' preprocessors: time_periods['EA']['first_hour'] and trips.tour_id.map(tours.x)."""
    periods = {"EA": {"first_hour": 3, "last_hour": 5}, "EV": {"first_hour": 19, "last_hour": 2}}
    rows = [("tour_participants", "trips.tour_id.map(tours.number_of_participants)"),
            ("is_ea", "trips.depart.between(time_periods['EA']['first_hour'], time_periods['EA']['last_hour'])"),
            ("is_ev", "(trips.depart >= time_periods['EV']['first_hour']) | (trips.depart <= time_periods['EV']['last_hour'])"),
            ("count", "is_ea * tour_participants / 2.0")]
    s = AssignmentSpec(name="pre", assignments=[Assignment(target=t, formula=f) for t, f in rows],
                       constants={"time_periods": periods}, tables=["tours"], df_names=["trips"])
    rng = np.random.default_rng(3)
    tours = pd.DataFrame({"number_of_participants": rng.integers(1, 4, 6)}, index=np.arange(10, 16))
    trips = pd.DataFrame({"tour_id": rng.choice(tours.index, 30), "depart": rng.integers(1, 24, 30)})
    b = s.bind(set(trips.columns), {"tours": set(tours.columns)})

    def t(table, column, keys):
        return tours[column].to_numpy()[tours.index.get_indexer(keys)]

    v = b.function({c: trips[c].to_numpy() for c in trips.columns}, None, len(trips), t)
    loc = {"trips": trips, "tours": tours, "time_periods": periods, "np": np, "pd": pd}
    for target, formula in rows:
        loc[target] = eval(formula, {}, loc)
        ours, ref = np.asarray(v[target]), np.asarray(loc[target])
        np.testing.assert_array_equal(ours, ref)
        assert ours.dtype == ref.dtype, target


# --- SANDAG's mode choice and scheduling formulas ---------------------------------

SANDAG_ROWS = [
    ("_parent_veh", "reindex(df.selected_vehicle, df.parent_tour_id) if 'selected_vehicle' in df.columns else np.nan"),
    ("is_atwork", "df.tour_category == 'atwork'"),
    ("sov_veh", "np.where(is_atwork, _parent_veh, df.get('vehicle_occup_1', np.nan))"),
    ("sr2_veh", "np.where(is_atwork, _parent_veh, df.get('vehicle_occup_2', np.nan))"),  # a column df lacks
    ("sov_av", "np.where(pd.notna(df.get('vehicle_occup_1', np.nan)), "
               "pd.Series(sov_veh, dtype = 'str').str.contains('AV'), False)"),
    ("sr2_av", "np.where(pd.notna(df.get('vehicle_occup_2', np.nan)), "
               "pd.Series(sr2_veh, dtype = 'str').str.contains('AV'), False)"),
    ("ivt_factor", "np.where(sov_av, 0.75, 1.0)"),
    ("tour_type", "df.get('tour_type', default='work')"),
    ("sov_cost", "reindex(vehicles.groupby('vehicle_type')['auto_operating_cost'].mean(), "
                 "pd.Series(sov_veh, df.index)) if 'vehicle_occup_1' in df.columns else np.nan"),
    ("sov_cost", "np.where(sov_cost.isna() | (pd.Series(sov_veh, df.index) == 'non_hh_veh'), 12.5, sov_cost)"),
    ("cost_sensitivity", "np.maximum(df.income,1000).pow(0.6)"),
    ("xfers", "np.clip(df.xfers + 1, a_min=None,a_max=4)"),
    ("num_tours", "reindex_i(df.groupby('person_id').size(), df.person_id)"),
    ("outbound_escort", "df.index.isin(school_escort_tours[school_escort_tours['school_escort_direction'] == "
                        "'outbound'].index)"),
]


class _Ctx:
    """The little of a StepContext that TableLookup uses."""

    def __init__(self, tables):
        self.tables = tables

    def ids(self, table):
        return self.tables[table].index.to_numpy()

    def column(self, table, column):
        return self.tables[table][column].to_numpy()

    def positions(self, table, ids):
        return self.tables[table].index.get_indexer(ids)

    def column_at(self, table, column, positions):
        if (positions < 0).any():
            raise KeyError(column)
        return self.tables[table][column].to_numpy()[positions]


def test_sandag_formulas_match_python_eval():
    from activitysim.core.util import reindex, reindex_i  # noqa: F401  (1.x's own functions)

    from asim_core.components.runtime import TableLookup

    rng = np.random.default_rng(7)
    n = 60
    ids = np.arange(100, 100 + n)
    vehicle_types = np.array(["Car_ICE_5", "Car_AV_10", "SUV_BEV_2", "non_hh_veh"], dtype=object)
    category = rng.choice(["mandatory", "atwork", "joint"], n)
    df = pd.DataFrame({
        "tour_category": category,
        "parent_tour_id": np.where(category == "atwork", rng.choice(ids, n), np.nan),
        "selected_vehicle": np.where(rng.random(n) < 0.3, np.nan, rng.choice(vehicle_types, n)).astype(object),
        "vehicle_occup_1": np.where(rng.random(n) < 0.2, np.nan, rng.choice(vehicle_types, n)).astype(object),
        "income": rng.integers(0, 200_000, n), "xfers": rng.integers(0, 6, n).astype(np.float32),
        "person_id": rng.integers(1, 15, n),
    }, index=pd.Index(ids, name="tour_id"))
    vehicles = pd.DataFrame({"vehicle_type": rng.choice(vehicle_types[:3], 25),
                             "auto_operating_cost": rng.random(25) * 20}, index=np.arange(1, 26))
    escort = pd.DataFrame({"school_escort_direction": rng.choice(["outbound", "inbound"], 20)},
                          index=rng.choice(ids, 20, replace=False))
    s = AssignmentSpec(name="pre", assignments=[Assignment(target=t, formula=f) for t, f in SANDAG_ROWS],
                       tables=["vehicles", "school_escort_tours"])
    b = s.bind(set(df.columns), {"vehicles": set(vehicles.columns),
                                 "school_escort_tours": set(escort.columns)})
    code = "\n".join(line for line in b.source.splitlines() if not line.strip().startswith("#"))
    assert "vehicle_occup_2" not in code  # df.get of a column df lacks: its default, decided when bound
    assert b.tables_used() == {("vehicles", "vehicle_type"), ("vehicles", "auto_operating_cost"),
                               ("school_escort_tours", "school_escort_direction")}
    c = {col: df[col].to_numpy() for col in df.columns}
    c["@index"] = ids
    t = TableLookup(_Ctx({"vehicles": vehicles, "school_escort_tours": escort}))
    v = b.function(c, None, n, t)

    # 1.x: eval over pandas, scalar results made into Series (assign.py's to_series)
    loc = {"df": df, "pd": pd, "np": np, "reindex": reindex, "reindex_i": reindex_i, "vehicles": vehicles,
           "school_escort_tours": escort}
    for target, formula in SANDAG_ROWS:
        val = eval(formula, {}, loc)
        if np.isscalar(val):
            val = pd.Series(val, index=df.index)
        loc[target] = val
    for target in b.targets:
        ours, ref = np.asarray(v[target]), np.asarray(loc[target])
        assert ours.dtype == ref.dtype, target
        assert pd.Series(ours).equals(pd.Series(ref)), target
    # the AV test where 1.x's missing values count as true (np.where on an object array)
    assert set(np.asarray(loc["sov_av"]).tolist()) >= {True, False}


def test_df_get_needs_the_columns():
    s = AssignmentSpec(name="pre", assignments=[Assignment(target="x", formula="df.get('a', 0)")])
    assert "c['a']" in s.bind({"a"}).source
    assert "v['x'] = _full(0, n)" in s.bind(set()).source


def test_apply_lambda_and_fillna_text_match_python_eval():
    """df.x.fillna('').apply(lambda ...) (SANDAG's escort participants count), as pandas."""
    rows = [("n", "df.parts.fillna('').apply(lambda x: len(x.split('_')) if len(x)>0 else 0)"),
            ("t", "df.parts.fillna('none')")]
    s = AssignmentSpec(name="r", assignments=[Assignment(target=t, formula=f) for t, f in rows])
    parts = np.array(["1_2", np.nan, "3", "", None, "4_5_6"], dtype=object)
    v = s.bind({"parts"}).function({"parts": parts}, None, len(parts))
    df = pd.DataFrame({"parts": parts})
    for target, formula in rows:
        ref = eval(formula, {}, {"df": df})
        assert np.asarray(v[target]).tolist() == ref.tolist(), target
    with pytest.raises(ValueError, match="not supported in a lambda"):
        AssignmentSpec(name="r", assignments=[Assignment(target="x", formula="df.a.apply(lambda x: open(x))")]).bind({"a"})


def test_text_pieces_replace_and_power_match_python_eval():
    """SANDAG's write_trip_matrices and trip_destination formulas: str.split('_').str[k], replace(),
    fillna().astype(int), np.power, as pandas and NumPy give them."""
    rows = [("body", "df.veh.str.split('_').str[0]"),
            ("_age", "df.veh.str.split('_').str[1]"),
            ("_age", "_age.replace('hh', -9)"),
            ("age", "_age.fillna(-9).astype(int)"),
            ("sq", "np.power(df.d, 2)")]
    s = AssignmentSpec(name="r", assignments=[Assignment(target=t, formula=f) for t, f in rows])
    veh = np.array(["Car_10_Gas", np.nan, "SUV_hh", "non", "Van_3_BEV"], dtype=object)
    d = np.array([0.5, 1.25, 3.0, np.nan, 7.1])
    v = s.bind({"veh", "d"}).function({"veh": veh, "d": d}, None, len(veh))
    df = pd.DataFrame({"veh": veh, "d": d})
    body = df.veh.str.split("_").str[0]
    age = df.veh.str.split("_").str[1].replace("hh", -9).fillna(-9).astype(int)
    assert pd.Series(v["body"]).equals(pd.Series(body.to_numpy()))
    assert np.asarray(v["age"]).tolist() == age.tolist()
    np.testing.assert_array_equal(v["sq"], np.power(d, 2))


def test_table_group_aggregations_match_pandas():
    """reindex(T.groupby('k')['c'].mean(), ids) and T.groupby('k')['c'].agg('max').reindex(ids) (SANDAG's
    trip destination sampling preprocessor), as pandas."""
    from types import SimpleNamespace

    from asim_core.components.runtime import TableLookup

    land_use = pd.DataFrame({"TAZ": [3, 1, 3, 2, 1], "t": [4.0, 2.5, np.nan, 7.0, 9.0]}, index=[10, 11, 12, 13, 14])
    ctx = SimpleNamespace(ids=lambda table: land_use.index.to_numpy(),
                          column=lambda table, c: land_use[c].to_numpy())
    rows = [("mx", "land_use.groupby('TAZ')['t'].agg('max').reindex(df.index)"),
            ("mean", "reindex(land_use.groupby('TAZ').t.mean(), df.index)"),
            ("mn", "land_use.groupby('TAZ')['t'].min().reindex(df.index)")]
    s = AssignmentSpec(name="r", assignments=[Assignment(target=t, formula=f) for t, f in rows],
                       tables=["land_use"])
    ids = np.array([1, 2, 3, 4])
    v = s.bind(set(), {"land_use": {"TAZ", "t"}}).function({INDEX: ids}, None, len(ids), TableLookup(ctx))
    g = land_use.groupby("TAZ")["t"]
    np.testing.assert_array_equal(v["mx"], g.agg("max").reindex(ids).to_numpy())
    np.testing.assert_array_equal(v["mean"], g.mean().reindex(ids).to_numpy())
    np.testing.assert_array_equal(v["mn"], g.min().reindex(ids).to_numpy())


def test_logic_with_text_matches_pandas():
    """& and | with a text column, as pandas does them (SANDAG's write_trip_matrices escort participants)."""
    rows = [("e", "np.where(df.p.isna() | df.p == '', df.p, '_' + df.p)"),
            ("b", "(df.n > 1) & df.p"),
            ("j", "'_' + df.p")]  # (text on the left of | fails in pandas too)
    s = AssignmentSpec(name="r", assignments=[Assignment(target=t, formula=f) for t, f in rows])
    p = np.array([None, "1_2", "", "3", np.nan], dtype=object)
    n = np.array([0, 2, 3, 1, 5])
    v = s.bind({"p", "n"}).function({"p": p, "n": n}, None, len(p))
    df = pd.DataFrame({"p": p, "n": n})
    for target, formula in rows:
        ref = eval(formula, {"np": np}, {"df": df})
        got = pd.Series(np.asarray(v[target]))
        assert got.equals(pd.Series(np.asarray(ref))), (target, got.tolist(), list(ref))


def test_text_methods_match_pandas():
    """SANDAG's vehicle preprocessors: .values, astype(str), str.len(), str.contains(..., na=False), as pandas."""
    rows = [("v", "df.n.values * 2"),
            ("s", "df.t.astype(str)"),
            ("age", "df.t.astype(str).str.split('_').str[1].fillna(0).astype(int)"),
            ("ln", "df.t.str.len()"),
            ("van", "df.t.str.contains('Van', na=False)")]
    s = AssignmentSpec(name="r", assignments=[Assignment(target=t, formula=f) for t, f in rows])
    t = np.array(["Van_3_Gas", np.nan, "Car_10_BEV", "", "SUV"], dtype=object)
    n = np.array([1, 2, 3, 4, 5])
    v = s.bind({"t", "n"}).function({"t": t, "n": n}, None, len(t))
    df = pd.DataFrame({"t": t, "n": n})
    for target, formula in rows:
        ref = eval(formula, {"np": np}, {"df": df})
        got = pd.Series(np.asarray(v[target]))
        assert got.equals(pd.Series(np.asarray(ref))), (target, got.tolist(), list(ref))
