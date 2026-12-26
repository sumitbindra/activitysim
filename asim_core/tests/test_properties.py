"""
Property tests: rules that must hold for any input, checked over inputs Hypothesis generates (100 per
test in everyday runs, 3,000 with ``--hypothesis-profile=thorough``; see conftest.py). When a rule fails,
Hypothesis shrinks the input to a small one that still fails and prints it.

They look for what fixed examples miss: a short batch, a row with no usable alternative, a draw equal
to a running sum, a table of one row, a process given no rows. Skipped without Hypothesis (asim_core's
``test`` extra); the comparisons with 1.x's own functions are skipped without ActivitySim 1.x.
"""

import importlib
import tempfile
import warnings
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from hypothesis.extra import numpy as hnp  # noqa: E402

from asim_core import logit  # noqa: E402
from asim_core.component import StepContext  # noqa: E402
from asim_core.seams import Engine, implementations, reference_name  # noqa: E402

# asim_core.components.trip_destination is also the name of the step's function
td = importlib.import_module("asim_core.components.trip_destination")

UNAVAILABLE = -999.0  # a formula's utility for an alternative that can't be chosen (exp: 0)
NO_TIME_LIMIT = settings(suppress_health_check=[HealthCheck.too_slow])

# 1.x's functions are given a State only for its skip_failed_choices setting (off: problems raise)
STATE_1X = SimpleNamespace(settings=SimpleNamespace(skip_failed_choices=False))


def _rows(n, elements):
    return hnp.arrays(np.float64, n, elements=elements)


# --- 1. choosing among sampled zones (trip destination) ------------------------------------------------


@st.composite
def sampled_trips(draw):
    """Some trips of a segment (their positions in it), each with its sampled zones (one row each, at most
    once per trip, by trip, as trip_destination's sample), the zones' utilities and each trip's draw."""
    m = draw(st.integers(1, 15))
    sel = np.array(sorted(draw(st.sets(st.integers(0, m - 1), min_size=1))))
    counts = draw(st.lists(st.integers(1, 7), min_size=len(sel), max_size=len(sel)))
    trip_of_row = np.repeat(sel, counts)
    zones = np.concatenate([draw(st.lists(st.integers(1, 40), min_size=k, max_size=k, unique=True))
                            for k in counts]).astype(np.int64)
    utility = st.one_of(st.floats(-30, 30), st.just(UNAVAILABLE), st.just(np.nan))
    utils = draw(_rows(len(trip_of_row), utility))
    rands = draw(_rows(m, st.floats(0, 1, exclude_max=True)))
    return sel, trip_of_row, zones, utils, rands


def _choose_among_sample(trips, max_rows):
    sel, trip_of_row, zones, utils, rands = trips
    n = len(zones)
    engine = Engine()
    # the rows' utilities ride in a sample column, so each batch gets its own rows'
    fake = SimpleNamespace(interaction_utilities=lambda fv, coefs, k: fv.args[0]["od_logsum"],
                           probabilities=engine.probabilities, choose=engine.choose)
    ctx = SimpleNamespace(engine=fake, skim_positions=np.asarray,
                          random=SimpleNamespace(uniform=lambda channel, ids, *a: rands[np.asarray(ids) - 1000]),
                          explicit_error_terms=False)
    ctx.choose = MethodType(StepContext.choose, ctx)
    sample = {"tour": trip_of_row, "zone": zones, "prob": np.ones(n), "pick_count": np.ones(n, dtype=np.uint32),
              "od_logsum": utils, "dp_logsum": np.zeros(n)}
    seg_ids = 1000 + np.arange(len(rands))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(td, "_skims", lambda *a, **k: None)
        return td.choose_among_sample(ctx, sel, seg_ids, {}, {}, sample, None, (None, None, None), max_rows,
                                      "dest", None)


@given(sampled_trips(), st.integers(1, 40))
def test_each_trip_gets_one_of_its_own_zones_or_none_in_batches_of_any_size(trips, max_rows):
    """1.x's interaction_sample_simulate with zero probabilities allowed: a trip gets one of its own sampled
    zones, or no destination (and no logsum) when none of them can be chosen, and the choices are the same
    whatever the batch size (a short batch is how failed trips are chosen again: the -99 crash)."""
    sel, trip_of_row, zones, utils, _ = trips
    chosen, logsums = _choose_among_sample(trips, max_rows)
    for i, t in enumerate(sel):
        u = utils[trip_of_row == t]
        if (u != UNAVAILABLE).any() and not np.isnan(u).any():
            assert chosen[i] in zones[trip_of_row == t]
            assert np.isfinite(logsums[i])
        else:
            assert chosen[i] == td.NO_DESTINATION
            assert np.isnan(logsums[i])
    in_one_batch = _choose_among_sample(trips, 10**9)
    np.testing.assert_array_equal(chosen, in_one_batch[0])
    np.testing.assert_array_equal(logsums, in_one_batch[1])


# --- 2. logit probabilities and choices, against 1.x's own functions --------------------------------


# finite utilities whose exponentials add up without overflow (1.x raises on those), the unavailable value,
# and values whose exponentials 1.x counts as zero (below 1e-300: under about -690.8)
UTILITY_1X = st.one_of(st.floats(-700, 700), st.sampled_from([UNAVAILABLE, 0.0, -0.0, -690.7755, -690.7756]))


@given(hnp.arrays(np.float64, st.tuples(st.integers(1, 6), st.integers(1, 6)), elements=UTILITY_1X), st.booleans())
def test_probabilities_and_logsums_are_1x_utils_to_probs(utils, shift):
    """Bit for bit 1.x's utils_to_probs: with overflow protection (``shift``), and without it with zero
    probabilities allowed (how 1.x runs with skip_failed_choices, its default); rows with no usable
    alternative are flagged."""
    logit_1x = pytest.importorskip("activitysim.core.logit")
    probs, bad, logsums = logit.probabilities(utils, shift=shift, with_logsums=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref, ref_logsums = logit_1x.utils_to_probs(STATE_1X, pd.DataFrame(utils.copy()), allow_zero_probs=not shift,
                                                   overflow_protection=shift, return_logsums=True)
    assert np.array_equal(probs, ref.to_numpy())
    np.testing.assert_array_equal(logsums, ref_logsums.to_numpy())
    assert bad.tolist() == (ref.to_numpy().sum(axis=1) == 0).tolist()


@st.composite
def probabilities_and_draws(draw):
    """Probabilities as asim_core makes them, some rows scaled so they don't add up to 1 (or only nearly),
    and draws, some exactly on a running sum."""
    n, k = draw(st.integers(1, 6)), draw(st.integers(1, 6))
    probs, _ = logit.probabilities(draw(hnp.arrays(np.float64, (n, k), elements=UTILITY_1X)), shift=True)
    off = draw(hnp.arrays(np.bool_, n))
    probs[off] *= draw(st.one_of(st.floats(0, 2), st.sampled_from([0.9995, 0.999, 1.0005])))
    rands = draw(_rows(n, st.floats(0, 1, exclude_max=True)))
    on_sum = draw(hnp.arrays(np.bool_, n))
    running = np.cumsum(probs, axis=1)[:, draw(st.integers(0, k - 1))]
    rands = np.where(on_sum & (running < 1), running, rands)
    return probs, rands


@given(probabilities_and_draws())
def test_choices_are_1x_choice_maker(probs_and_draws):
    """Each row's choice is 1.x's (make_choices: choice_maker, then -99 for rows not adding up to 1 within
    0.001), including draws on a running sum and draws above a row's total."""
    choosing = pytest.importorskip("activitysim.core.choosing")
    probs, rands = probs_and_draws
    ref = choosing.choice_maker(probs, rands).astype(np.int32)
    ref[np.abs(probs.sum(axis=1) - 1.0) > 0.001] = -99
    np.testing.assert_array_equal(logit.choose(probs, rands), ref)


@st.composite
def formula_values(draw):
    """Term values (arrays, or one value for every row) and coefficients for some alternatives."""
    n, k, a = draw(st.integers(1, 5)), draw(st.integers(0, 6)), draw(st.integers(1, 4))
    value = st.one_of(st.floats(-1e3, 1e3), st.sampled_from([0.0, 1.0]))
    terms = [draw(st.one_of(_rows(n, value), value)) for _ in range(k)]
    coefficients = draw(hnp.arrays(np.float64, (k, a), elements=st.one_of(st.floats(-10, 10), st.just(0.0))))
    return terms, coefficients, n


@given(formula_values())
def test_every_utilities_version_agrees_with_the_reference(values):
    """Each registered way of adding up utilities: exactly the reference's when it says ``exact``, within
    rounding when ``approximate`` (each term's share at most 1e-12 off)."""
    terms, coefficients, n = values
    ref_name = reference_name("utilities")
    versions = {i.name: i for i in implementations("utilities")}
    ref = versions[ref_name].fn(iter(terms), coefficients, n)
    scale = sum(np.abs(np.broadcast_to(t, n))[:, None] * np.abs(coefficients[j]) for j, t in enumerate(terms)) \
        if terms else np.zeros((n, coefficients.shape[1]))
    for name, version in versions.items():
        if name == "jax":
            continue  # (JAX's 32-bit default: its own test, test_jax_backend.py)
        got = np.asarray(version.fn(iter(terms), coefficients, n))
        if version.agreement == "exact":
            assert np.array_equal(got, ref), name
        else:
            assert (np.abs(got - ref) <= 1e-12 * (scale + 1e-300)).all(), name


# --- 3. sampling of alternatives ---------------------------------------------------------------------


@st.composite
def sampling_inputs(draw, missing=True):
    """Probability rows (zeros anywhere and at the end; with ``missing``, rows of all zeros and missing
    values), normalised, and draws in [0, 1], some exactly on a running sum or at 0 or 1."""
    n, k, d = draw(st.integers(1, 5)), draw(st.integers(1, 40)), draw(st.integers(1, 8))
    p = draw(hnp.arrays(np.float64, (n, k), elements=st.one_of(st.just(0.0), st.floats(1e-12, 1))))
    if not missing:  # every row has a total
        empty = np.flatnonzero(p.sum(axis=1) == 0)
        p[empty, draw(st.integers(0, k - 1))] = 1.0
    total = p.sum(axis=1, keepdims=True)
    p = np.divide(p, total, out=np.zeros_like(p), where=total > 0)
    if missing and draw(st.booleans()):
        p[draw(st.integers(0, n - 1)), draw(st.integers(0, k - 1))] = np.nan
    rands = draw(hnp.arrays(np.float64, (n, d), elements=st.floats(0, 1)))
    cum = np.cumsum(p, axis=1)
    for r in range(n):
        edges = [0.0, 1.0] + [min(c, 1.0) for c in cum[r].tolist() if np.isfinite(c)]
        for j in draw(st.lists(st.integers(0, d - 1), max_size=d)):
            rands[r, j] = draw(st.sampled_from(edges))
    return p, rands


@given(sampling_inputs(), st.integers(1, 2_000))
def test_binary_search_sampling_picks_what_inverse_cdf_picks(inputs, max_cells):
    """The default sampler (a binary search of each row's running sums) and 1.x's way (each draw compared
    with every running sum, in pieces of ``max_cells``): the same picks and probabilities, edges included."""
    probs, rands = inputs
    ref = logit.sample(probs, rands, max_cells=max_cells)
    got = logit.sample_binary_search(probs, rands)
    np.testing.assert_array_equal(got[0], ref[0])
    np.testing.assert_array_equal(got[1], ref[1])


@given(sampling_inputs(missing=False))
def test_sampling_picks_what_1x_picks(inputs):
    """1.x's sample_choices_maker_preserve_ordering, for rows with probabilities (alternatives as zone IDs)."""
    choosing = pytest.importorskip("activitysim.core.choosing")
    probs, rands = inputs
    alts = np.arange(101, 101 + probs.shape[1], dtype=np.int64)
    ref_choices, ref_probs = choosing.sample_choices_maker_preserve_ordering(probs, rands, alts)
    picks, picked = logit.sample_binary_search(probs, rands)
    np.testing.assert_array_equal(alts[picks], ref_choices.T)
    np.testing.assert_array_equal(picked, ref_probs.T)


# --- 4. write_tables: the CSV written in pieces is the whole table's CSV ------------------------------


TEXT = st.text(alphabet='ab ,"\n\té', max_size=4)  # with the characters CSV quotes


@st.composite
def trips_store(draw):
    """A trips table with ties in the sort keys, zone positions to decode (-1: none), periods, and columns of
    each kind write_tables meets: floats with missing and infinite values, small integers, text with commas,
    quotes and line breaks, true/false with missing values, categories (some unused), 32-bit floats."""
    from asim_core.store import Store, Table

    n = draw(st.integers(0, 40))
    ints = lambda lo, hi: hnp.arrays(np.int64, n, elements=st.integers(lo, hi))  # noqa: E731
    cols = {"household_id": draw(ints(1, 4)), "person_id": draw(ints(1, 6)), "origin": draw(ints(0, 4)),
            "destination": draw(ints(-1, 4)), "depart": draw(ints(0, 3))}
    kinds = draw(st.sets(st.sampled_from(["value", "count", "mode", "flag", "purpose", "ok", "weight"])))
    if "value" in kinds:
        cols["value"] = draw(_rows(n, st.one_of(st.floats(-1e6, 1e6), st.sampled_from([np.nan, np.inf, 0.5]))))
    if "count" in kinds:
        cols["count"] = draw(hnp.arrays(np.int8, n, elements=st.integers(-128, 127)))
    if "mode" in kinds:
        cols["mode"] = np.array(draw(st.lists(st.one_of(st.none(), TEXT), min_size=n, max_size=n)) + [0],
                                dtype=object)[:n]
    if "flag" in kinds:
        cols["flag"] = np.array(draw(st.lists(st.sampled_from([True, False, None]), min_size=n, max_size=n)) + [0],
                                dtype=object)[:n]
    if "purpose" in kinds:
        cats = draw(st.lists(st.text(alphabet="abc", min_size=1, max_size=3), min_size=1, max_size=4, unique=True))
        codes = draw(hnp.arrays(np.int64, n, elements=st.integers(-1, len(cats) - 1)))
        cols["purpose"] = pd.Categorical.from_codes(codes, categories=cats)
    if "ok" in kinds:
        cols["ok"] = draw(hnp.arrays(np.bool_, n))
    if "weight" in kinds:
        cols["weight"] = draw(hnp.arrays(np.float32, n, elements=st.floats(-1e3, 1e3, width=32)))
    ids = np.array(draw(st.permutations(range(n))), dtype=np.int64) * 3 + 10
    land_use = Table("land_use", np.arange(5), "zone_id", {"_original_zone_id": np.array([101, 102, 205, 309, 410])})
    return Store([land_use, Table("trips", ids, "trip_id", cols)])


@NO_TIME_LIMIT
@given(trips_store(), st.sampled_from([None, ["household_id", "person_id", "trip_id"], ["household_id", "person_id"],
                                       ["person_id"]]),
       st.sampled_from([{}, {"origin": "land_use.zone_id", "destination": "nonnegative | land_use.zone_id",
                             "depart": "time_period"}]),
       st.integers(1, 30), st.sampled_from(["0", "3"]))
def test_csv_in_pieces_is_the_whole_tables_csv(store, sort_by, decode, rows_per_piece, threads):
    """write_tables' CSV made a piece at a time (pieces of any size, made one after another or by threads)
    is byte for byte the CSV of the whole table (1.x's way), sorted and decoded or not."""
    from asim_core.component import Component
    from asim_core.components import output
    from asim_core.runner import Runner

    labels = ["EA", "AM", "MD", "PM"]
    with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as mp:
        mp.setenv(output.THREADS_VARIABLE, threads)

        def run(ctx):
            mp.setattr(output, "PIECE_BYTES", 8 * (len(store["trips"].column_names) + 1) * rows_per_piece)
            output.write_table(ctx, "trips", None, decode, "pieces_", "csv", labels, sort_by=sort_by)
            output._write_whole(ctx, "trips", None, decode, "whole_", "csv", labels, sort_by=sort_by)
            return {}

        needs = {"trips": store["trips"].column_names, "land_use": ["_original_zone_id"]}
        Runner([Component("write_tables", run, needs=needs)], Path(d)).run(["write_tables"], store)
        pieces = (Path(d) / "output" / "pieces_trips.csv").read_bytes()
        whole = (Path(d) / "output" / "whole_trips.csv").read_bytes()
    assert pieces == whole


# --- 5. splitting tables between processes and putting them back -------------------------------------


@st.composite
def households_store(draw):
    """Households, their persons and tours (persons and tours by household, some households with none), a
    table every process gets whole; columns of several kinds, categories included. And a process count no
    larger than the households."""
    from asim_core.store import Store, Table

    procs = draw(st.integers(1, 4))
    h = draw(st.integers(procs, 10))
    hh_ids = np.array(draw(st.lists(st.integers(1, 10**6), min_size=h, max_size=h, unique=True)), dtype=np.int64)
    kinds = pd.CategoricalDtype(["one", "two", "three"])
    households = Table("households", hh_ids, "household_id", {
        "income": draw(_rows(h, st.one_of(st.floats(0, 1e6), st.just(np.nan)))),
        "size": draw(hnp.arrays(np.int8, h, elements=st.integers(1, 9))),
        "kind": pd.Categorical.from_codes(draw(hnp.arrays(np.int64, h, elements=st.integers(-1, 2))), dtype=kinds)})
    p = draw(st.integers(0, 25))
    person_hh = hh_ids[draw(hnp.arrays(np.int64, p, elements=st.integers(0, h - 1)))]
    person_ids = np.array(draw(st.lists(st.integers(1, 10**7), min_size=p, max_size=p, unique=True)), dtype=np.int64)
    persons = Table("persons", person_ids, "person_id", {
        "household_id": person_hh,
        "age": draw(hnp.arrays(np.int16, p, elements=st.integers(0, 99))),
        "name": np.array(draw(st.lists(st.one_of(st.none(), TEXT), min_size=p, max_size=p)) + [0], dtype=object)[:p],
        "works": draw(hnp.arrays(np.bool_, p)),
        "ptype": pd.Categorical.from_codes(draw(hnp.arrays(np.int64, p, elements=st.integers(0, 2))), dtype=kinds)})
    t = draw(st.integers(0, 2 * p)) if p else 0
    picks = draw(hnp.arrays(np.int64, t, elements=st.integers(0, max(p - 1, 0))))
    tours = Table("tours", np.arange(t, dtype=np.int64) + 500, "tour_id", {
        "person_id": person_ids[picks], "household_id": person_hh[picks],
        "duration": draw(_rows(t, st.floats(0, 24)))})
    land_use = Table("land_use", np.arange(1, 4), "zone_id", {"area": np.array([1.5, 2.0, 0.25])})
    return Store([households, persons, tours, land_use]), procs


@NO_TIME_LIMIT
@given(households_store())
def test_split_tables_come_back_in_1x_order_with_their_types(store_and_procs):
    """1.x's split by households (each household's persons and tours go with it; land use goes whole) and
    its coalescing, through the files the workers read and write: every row goes to exactly one process,
    and the tables put back are the ones run in the main process ordered as 1.x's split leaves them, with
    the same types (categories, 8- and 16-bit integers, text with missing values), whatever the sizes."""
    from asim_core import multiprocess as mp
    from asim_core.store import Store

    store, procs = store_and_procs
    slice_tables = ["households", "persons"]
    rules = mp.slice_rules(store, slice_tables)
    assert rules["land_use"] is None and all(rules[t] for t in ("households", "persons", "tours"))
    parts = mp.split_store(store, rules, procs)
    for name, rule in rules.items():
        if rule:
            rows = np.concatenate([parts[k][name] for k in range(procs)])
            assert sorted(rows.tolist()) == list(range(len(store[name])))
    for k in range(procs):
        theirs = set(store["households"].index[parts[k]["households"]].tolist())
        for name in ("persons", "tours"):
            assert set(np.asarray(store[name]["household_id"])[parts[k][name]].tolist()) <= theirs
    with tempfile.TemporaryDirectory() as d:
        stores = []
        for k in range(procs):
            part = Store([mp.take_rows(store[t], parts[k][t]) for t in rules])
            names = mp.write_tables(part, Path(d) / f"in{k}")
            worked = mp.read_tables(Path(d) / f"in{k}", names)  # (a worker's steps would run here)
            mp.write_tables(worked, Path(d) / f"out{k}")
            stores.append(mp.read_tables(Path(d) / f"out{k}", names))
        put_back = mp.coalesce(stores, mp.slice_rules(stores[0], slice_tables), before=list(store.tables))
    expected = mp.reorder_as_split(store, mp.Group("households", [], slice_tables, num_processes=procs))
    assert list(put_back.tables) == list(expected.tables)
    for name in expected.tables:
        pd.testing.assert_frame_equal(put_back[name].to_pandas(), expected[name].to_pandas(), check_exact=True)


# --- interaction tables' text columns (repeated.py) ---------------------------------------------------


@given(st.lists(st.one_of(st.none(), st.just(np.nan), TEXT), max_size=6), st.integers(0, 4),
       st.sampled_from(["tile", "repeat"]), TEXT)
def test_repeated_text_compares_as_the_full_column(values, times, how, other):
    """An interaction table's text column compared with one value (== and !=) gives the full column's
    comparison, value for value, missing values included."""
    from asim_core.repeated import RepeatedText

    base = np.array(values + [0], dtype=object)[:len(values)]
    full = np.tile(base, times) if how == "tile" else np.repeat(base, times)
    made = RepeatedText.tiled(base, times) if how == "tile" else RepeatedText.repeated(base, times)
    for got, expected in ((made == other, full == other), (made != other, full != other),
                          (other == made, other == full)):
        assert type(got) is type(expected) and got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)
