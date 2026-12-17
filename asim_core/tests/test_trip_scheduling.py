"""
Trip scheduling's two seams on made-up trips: every combination gives the same departures.

The probability table puts most of each row's chance on a few periods, so many trips fail and are
retried: inbound trips are held back while outbound trips are still retried (trip_retries), and rejoin
either when no outbound trip is left (their streams moved on by the draws they skipped) or on the last
attempt. Both paths are checked to happen.
"""

from __future__ import annotations

import importlib
import itertools
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from asim_core.random import StepRandom
from asim_core.seams import Engine

ts = importlib.import_module("asim_core.components.trip_scheduling")
BASE = 5
PERIODS = [f"HR{h}" for h in range(5, 24)]


def made_up(seed: int, n_tours: int = 400):
    rng = np.random.default_rng(seed)
    start = rng.integers(5, 15, n_tours)
    end = np.minimum(23, start + rng.integers(1, 9, n_tours))
    purpose = rng.choice(["work", "shopping"], n_tours)
    tours = pd.DataFrame({"start": start, "end": end, "primary_purpose": purpose, "tour_num": 1, "tour_count": 1,
                          "parent_tour_id": np.nan}, index=pd.Index(np.arange(1, n_tours + 1) * 10, name="tour_id"))
    rows = []
    for tid, t in tours.iterrows():
        for outbound in (True, False):
            count = int(rng.integers(1, 5))
            for num in range(1, count + 1):
                rows.append({"trip_id": tid * 100 + (0 if outbound else 50) + num, "tour_id": tid,
                             "person_id": tid // 10, "primary_purpose": t.primary_purpose, "outbound": outbound,
                             "trip_num": num, "trip_count": count})
    trips = pd.DataFrame(rows).set_index("trip_id").sort_index()
    spec = []
    for purpose_, outbound, hour, num in itertools.product(["work", "shopping"], [True, False], range(5, 24),
                                                           range(1, 5)):
        if outbound:  # the tour's first two hours: outbound retries end after a few attempts
            p = np.zeros(len(PERIODS))
            p[hour - 5:hour - 3] = 1.0
            p /= p.sum()
        else:  # most of the chance on a few periods: many inbound trips fail
            p = rng.dirichlet(np.full(len(PERIODS), 0.15))
        spec.append({"primary_purpose": purpose_, "outbound": outbound, "tour_hour": hour, "trip_num": num,
                     **dict(zip(PERIODS, p))})
    return trips, tours, pd.DataFrame(spec)


def schedule(trips, tours, spec, seams, max_iterations, logic_version=1):
    engine = Engine(seams)
    rand = StepRandom("trip_scheduling", 7, engine.random_positions())
    events = []  # ("skip", draws) when held trips rejoin, ("attempt", last) for each attempt
    real_skip = rand.skip
    rand.skip = lambda channel, ids, n: (events.append(("skip", n)), real_skip(channel, ids, n))
    ctx = SimpleNamespace(engine=engine, random=rand)
    stats = {"iterations": 0, "coerced": 0}
    attempts = engine.trip_attempts(ctx, trips, tours, spec, ts.JOIN_COLUMNS, BASE, logic_version, stats)
    real_attempt = attempts.attempt
    attempts.attempt = lambda m, last: (events.append(("attempt", last)), real_attempt(m, last))[1]
    depart = ts.schedule_attempts(ctx, attempts, max_iterations, logic_version, stats)
    return depart, stats, events


@pytest.mark.parametrize("seed,max_iterations,logic_version", [(1, 40, 1), (2, 3, 1), (3, 40, 2), (4, 100, 1)])
def test_every_combination_gives_the_same_departures(seed, max_iterations, logic_version):
    trips, tours, spec = made_up(seed)
    ref, ref_stats, _ = schedule(trips, tours, spec, {"trip_attempts": "pandas", "trip_retries": "every_attempt"},
                                 max_iterations, logic_version)
    assert not np.isnan(ref).any()
    for attempts, retries in itertools.product(["pandas", "arrays"], ["every_attempt", "skip_certain_failures"]):
        got, stats, events = schedule(trips, tours, spec, {"trip_attempts": attempts, "trip_retries": retries},
                                      max_iterations, logic_version)
        np.testing.assert_array_equal(got, ref, err_msg=f"{attempts}, {retries}")
        assert stats == ref_stats
        if retries == "every_attempt" or logic_version != 1:
            assert not [e for e in events if e[0] == "skip"]


@pytest.mark.parametrize("seed,max_iterations,on_last", [(1, 40, False), (2, 3, True)])
def test_held_trips_rejoin(seed, max_iterations, on_last):
    """Held trips rejoin when no outbound trip is left to retry (seed 1) or on the last attempt (seed 2)."""
    trips, tours, spec = made_up(seed)
    _, _, events = schedule(trips, tours, spec, {}, max_iterations)
    rejoined = {next(x for x in events[k + 1:] if x[0] == "attempt") for k, e in enumerate(events) if e[0] == "skip"}
    assert rejoined, "no held trips rejoined"
    assert ("attempt", on_last) in rejoined


def test_row_sums_add_left_to_right():
    """_row_sums adds columns in order, as pandas does for the tables the pandas attempts build (a merge of the
    trips with the probability table); NumPy's own sum adds in another order and can differ in the last bit."""
    trips, tours, spec = made_up(5)
    choosers = trips.reset_index().assign(tour_hour=8).merge(spec, on=ts.JOIN_COLUMNS, how="left")
    probs = choosers[PERIODS]
    np.testing.assert_array_equal(ts._row_sums(probs.to_numpy()), probs.sum(axis=1).to_numpy())
    rows_in_order = np.ascontiguousarray(probs.to_numpy())  # as the arrays attempts hold them
    assert not np.array_equal(rows_in_order.sum(axis=1), probs.sum(axis=1).to_numpy())  # why it matters


# --- relative mode (SANDAG): asim_core against 1.x's own functions --------------------

RELATIVE_PRE = """Description,Target,Expression
,periods_left,(df.latest - df.earliest)
,periods_left_min,"np.where(df['outbound'], periods_left.clip(upper=25), periods_left.clip(upper=34))"
,tour_purpose_grouped,"np.where(df.primary_purpose.isin(['work','school','univ']), 'mand', 'non_mand')"
,half_tour_stops_remaining_grouped,(df.trip_count - df.trip_num).clip(upper=1)
"""
RELATIVE_JOIN = ["periods_left_min", "outbound", "tour_purpose_grouped", "half_tour_stops_remaining_grouped"]


def _relative_pre_1x(state, df, locals_dict, skims, model_settings, trace_label, **kw):
    """RELATIVE_PRE in pandas, standing in for 1.x's annotate_preprocessors (in place, as 1.x)."""
    periods_left = df.latest - df.earliest
    df["periods_left"] = periods_left
    df["periods_left_min"] = np.where(df["outbound"], periods_left.clip(upper=25), periods_left.clip(upper=34))
    df["tour_purpose_grouped"] = np.where(df.primary_purpose.isin(["work", "school", "univ"]), "mand", "non_mand")
    df["half_tour_stops_remaining_grouped"] = (df.trip_count - df.trip_num).clip(upper=1)


def relative_made_up(seed: int, n_tours: int = 300):
    rng = np.random.default_rng(seed)
    start = rng.integers(0, 30, n_tours)
    end = np.minimum(47, start + rng.integers(0, 20, n_tours))
    purpose = rng.choice(["work", "school", "shopping", "othdiscr"], n_tours)
    tours = pd.DataFrame({"start": start, "end": end, "primary_purpose": purpose, "tour_num": 1, "tour_count": 1,
                          "parent_tour_id": np.nan}, index=pd.Index(np.arange(1, n_tours + 1) * 10, name="tour_id"))
    rows = []
    for tid, t in tours.iterrows():
        for outbound in (True, False):
            count = int(rng.integers(1, 5))
            for num in range(1, count + 1):
                rows.append({"trip_id": tid * 100 + (0 if outbound else 50) + num, "tour_id": tid,
                             "person_id": tid // 10, "primary_purpose": t.primary_purpose, "outbound": outbound,
                             "trip_num": num, "trip_count": count})
    trips = pd.DataFrame(rows).set_index("trip_id").sort_index()
    spec = []
    for left, outbound, grouped, half in itertools.product(range(35), [True, False], ["mand", "non_mand"], [0, 1]):
        if outbound and left > 25:
            continue
        p = np.zeros(35)
        p[:left + 1] = rng.dirichlet(np.full(left + 1, 0.5))  # offsets that keep the trip in its window
        spec.append({"periods_left_min": left, "outbound": outbound, "tour_purpose_grouped": grouped,
                     "half_tour_stops_remaining_grouped": half, **{str(k): p[k] for k in range(35)}, "All": 1.0})
    return trips, tours, pd.DataFrame(spec)


@pytest.mark.parametrize("seed,max_iterations", [(1, 100), (2, 1)])
def test_relative_mode_matches_1x(seed, max_iterations, tmp_path, monkeypatch):
    """1.x's run_trip_scheduling in relative mode (with the preprocessor rerun each round) and asim_core's
    relative_departures give the same departures from the same draws."""
    from activitysim.abm.models import trip_scheduling as ts1

    from asim_core.spec.legacy import load_assignment_spec

    trips, tours, spec = relative_made_up(seed)

    # 1.x
    monkeypatch.setattr(ts1.expressions, "annotate_preprocessors", _relative_pre_1x)
    rand1 = StepRandom("trip_scheduling", 7, Engine({}).random_positions())
    state = SimpleNamespace(
        settings=SimpleNamespace(trace_hh_id=None, skip_failed_choices=True),
        get_injectable=lambda name: None,
        get_rn_generator=lambda: SimpleNamespace(
            random_for_df=lambda df, n=1: np.asarray(rand1.uniform("trips", df.index.to_numpy())).reshape(-1, 1)))
    settings = ts1.TripSchedulingSettings(scheduling_mode="relative", DEPART_ALT_BASE=0, logic_version=2,
                                          probs_join_cols=RELATIVE_JOIN, MAX_ITERATIONS=max_iterations)
    sizer = SimpleNamespace(log_df=lambda *a, **k: None)
    want = ts1.run_trip_scheduling(state, trips.copy(), tours, spec, settings, estimator=None,
                                   is_last_iteration=max_iterations == 1, trace_label="t", chunk_sizer=sizer)

    # asim_core
    (tmp_path / "pre.csv").write_text(RELATIVE_PRE)
    bound = load_assignment_spec([tmp_path], "pre.csv", {}, name="pre", df_names=["df"]).bind(
        set(trips.columns) | set(ts.MADE_COLUMNS), {})
    ctx = SimpleNamespace(engine=Engine({}), random=StepRandom("trip_scheduling", 7, Engine({}).random_positions()))
    stats = {"iterations": 0, "coerced": 0}
    got = ts.relative_departures(ctx, trips, tours, spec, RELATIVE_JOIN, 0, max_iterations, bound, stats)

    np.testing.assert_array_equal(got, want.reindex(trips.index).to_numpy(dtype=np.float64))
    assert (got >= tours.start.reindex(trips.tour_id).to_numpy()).all()
    assert (got <= tours.end.reindex(trips.tour_id).to_numpy()).all()
    assert stats["coerced"] == 0
