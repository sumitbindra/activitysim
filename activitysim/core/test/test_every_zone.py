# ActivitySim
# See full license in LICENSE.txt.
"""Choices among every zone (core.every_zone) against the regular code, one by one."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from activitysim.core import simulate, skim_dictionary, util, workflow
from activitysim.core.configuration.base import ComputeSettings
from activitysim.core.every_zone import split
from activitysim.core.every_zone.formulas import Formulas
from activitysim.core.every_zone.kernel import fast_exp, fast_ln, first_draws
from activitysim.core.every_zone.split import CantSplit, Split, Table, form, intern
from activitysim.core.every_zone.tables import Choosers, Kernel, Nests
from activitysim.core.interaction_sample_simulate import interaction_sample_simulate
from activitysim.core.logit import AltsContext

N_CHOOSERS, N_ZONES = 80, 90
ZONES = np.arange(N_ZONES) * 3 + 5  # zone numbers with gaps
PERIODS = ["AM", "PM"]


class FakeSkimInfo:
    dtype_name = "float32"
    offset_map = None
    omx_shape = (N_ZONES, N_ZONES)
    block_offsets = {"DIST": 0, ("TIME", "AM"): 1, ("TIME", "PM"): 2}


@pytest.fixture
def state():
    state = workflow.State().default_settings()
    state.settings.check_for_variability = False
    state.settings.trace_hh_id = None
    return state


@pytest.fixture
def skim_dict(state):
    data = np.random.default_rng(1).uniform(0.1, 30, (3, N_ZONES, N_ZONES))
    skims = skim_dictionary.SkimDict(
        state, "taz", FakeSkimInfo(), data.astype(np.float32)
    )
    skims.offset_mapper.set_offset_list(list(ZONES))
    return skims


@pytest.fixture
def land_use():
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        {
            "jobs": rng.uniform(0, 100, N_ZONES),
            "area": rng.integers(0, 4, N_ZONES),
        },
        index=pd.Index(ZONES, name="zone_id"),
    )


@pytest.fixture
def choosers(state):
    rng = np.random.default_rng(3)
    n = N_CHOOSERS
    df = pd.DataFrame(
        {
            "household_id": np.arange(n),
            "home": rng.choice(ZONES, n),
            "work": rng.choice(ZONES, n),
            "age": rng.integers(5, 90, n),
            "income": rng.uniform(5, 200, n),
            "kind": rng.choice(["a", "b", "c"], n),
            "period": rng.choice(PERIODS, n),
        },
        index=pd.Index(np.arange(n) * 7 + 100, name="person_id"),
    )
    state.get_rn_generator().add_channel("persons", df)
    state.get_rn_generator().begin_step("test")
    return df


DESTINATION_LINES = {
    "@df.jobs.apply(np.log1p)": 0.7,
    "_DIST@skims['DIST']": 1.0,
    "@_DIST.clip(0, 10)": -0.12,
    "@(_DIST - 10).clip(lower=0)": -0.07,
    "@np.where(df.kind == 'a', np.log1p(_DIST), _DIST / 9)": -0.3,
    "@df.income / 100 * df.jobs / 50": 0.2,
    "@(df.kind.isin(['a', 'b'])) & (_DIST > 5)": -0.4,
    "kind == 'c' and jobs > 50": 0.3,
    "age >= 16 & age <= 40 | jobs < 3": 0.25,
    "@pd.cut(df.jobs, [-1, 10, 60, 1000], labels=False)": 0.1,
    "@reindex(land_use.area, df.zone) == reindex(land_use.area, df.home)": 0.5,
    # more kinds of choosers and zones than are told apart one by one
    "@df.zone == df.home": 0.9,
    "@(df.home != df.zone) * (df.work != df.zone)": 0.4,
    "@skims.reverse('DIST') + skims.max('DIST')": -0.01,
    "@np.log(skims['DIST'] + work_skims['DIST'])": -0.35,
    "@time_skims['TIME'] * SCALE": -0.05,
    "@df.jobs < 1": -999,
    "@(df.age < 12) & (_DIST > 25)": -999,
}


def spec_of(lines):
    index = pd.Index(list(lines), name="Expression")
    return pd.DataFrame({"coefficient": list(lines.values())}, index=index, dtype=float)


def names_for(skim_dict, land_use):
    return {
        "skims": skim_dict.wrap("home", "zone"),
        "work_skims": skim_dict.wrap("zone", "work"),
        "time_skims": skim_dict.wrap_3d("home", "zone", "period"),
        "land_use": land_use,
        "reindex": util.reindex,
        "SCALE": 0.5,
    }


def start(state, skim_dict, choosers, land_use, gigabytes=1):
    kernel = Kernel(skim_dict, gigabytes)
    kernel.offer(ZONES)
    jobs = land_use.jobs.to_numpy()
    by_zone = {"jobs": Split.table(Table(intern("jobs"), lambda env: jobs[None]))}
    rows, periods = {}, {}
    formulas = Formulas(state, kernel, choosers, "zone", by_zone, rows, periods)
    return kernel, formulas, rows, periods


def random_numbers(state, choosers, by_zone):
    def rand(who, picked):
        rng, some = state.get_rn_generator(), choosers.iloc[who]
        if by_zone:
            return rng.random_for_df(some, n=ZONES.max() + 1)[:, ZONES]
        return rng.random_for_df(some)

    return rand


def every_pair(choosers, land_use):
    """A row for each chooser and zone, as the regular code has them."""
    return pd.DataFrame(
        {
            "zone": np.tile(ZONES, len(choosers)),
            "jobs": np.tile(land_use.jobs, len(choosers)),
        },
        index=choosers.index.repeat(N_ZONES),
    )


@pytest.mark.parametrize("gigabytes", [1, 5e-5], ids=["", "little memory"])
@pytest.mark.parametrize("explicit_error_terms", [False, True], ids=["mc", "eet"])
def test_same_choices(
    state, skim_dict, land_use, choosers, explicit_error_terms, gigabytes
):
    state.settings.use_explicit_error_terms = explicit_error_terms
    names, spec = names_for(skim_dict, land_use), spec_of(DESTINATION_LINES)

    kernel, formulas, rows, periods = start(
        state, skim_dict, choosers.copy(), land_use, gigabytes
    )
    lines = formulas.utilities(spec, names, joined=True)
    n = len(choosers)
    at, logsums, _ = kernel.choose(
        Choosers(
            nests=Nests(["none"]),
            legs=[],
            base=form(n, [(c[0], value) for c, value in lines]),
            weight=np.zeros((n, 0)),
            least=np.zeros(0),
            rows=rows,
            periods=periods,
            rand=random_numbers(state, choosers, explicit_error_terms),
        )
    )

    state.get_rn_generator().reset_offsets_for_df(choosers)
    expected = interaction_sample_simulate(
        state,
        choosers,
        every_pair(choosers, land_use),
        spec,
        choice_column="zone",
        want_logsums=True,
        skims={k: v for k, v in names.items() if "skims" in k},
        locals_d=names,
        alts_context=AltsContext.from_series(pd.Index(ZONES)),
        compute_settings=ComputeSettings(drop_unused_columns=False),
    )
    np.testing.assert_array_equal(ZONES[at], expected.choice)
    np.testing.assert_allclose(logsums, expected.logsum, atol=1e-5)
    assert len(np.unique(at)) > 20


MODE_LINES = {
    # the coefficients of car, bus and walk
    "@skims['DIST'] / 3 * costs[0]": (-0.2, 0, 0),
    "@time_skims['TIME'] + df.wait": (0, -0.1, 0),
    "age < 16": (-999, 0, 0),
    "@skims['DIST'] > 12": (0, 0, -999),
    "@(df.kind == 'c') & (skims['DIST'] < 6)": (0, -999, 0),
    "@skims['DIST']": (0, 0, -0.6),
    "@df.income > 100": (0.5, -0.2, 0),
}
NESTS = {
    "name": "root",
    "coefficient": 1.0,
    "alternatives": [
        "car",
        {"name": "other", "coefficient": 0.6, "alternatives": ["bus", "walk"]},
    ],
}


@pytest.mark.parametrize("nests", [NESTS, None], ids=["nested", "multinomial"])
def test_same_logsums(state, skim_dict, land_use, choosers, nests):
    names = {**names_for(skim_dict, land_use), "costs": [1.5]}
    choosers["wait"] = np.arange(len(choosers)) % 5
    spec = pd.DataFrame(
        MODE_LINES.values(),
        columns=["car", "bus", "walk"],
        index=pd.Index(list(MODE_LINES), name="Expression"),
        dtype=float,
    )

    kernel, formulas, rows, periods = start(state, skim_dict, choosers.copy(), land_use)
    lines, tree = formulas.utilities(spec, names), Nests(list(spec.columns), nests)
    n = len(choosers)
    at, _, found = kernel.choose(
        Choosers(
            nests=tree,
            legs=[
                [
                    form(n, [(c[m], value) for c, value in lines], scale)
                    for m, scale in zip(tree.modes, tree.scale)
                ]
            ],
            base=form(n, []),
            weight=np.full((n, 1), 0.1),
            least=np.full(1, -np.inf),
            rows=rows,
            periods=periods,
            rand=random_numbers(state, choosers, False),
        )
    )

    chosen = choosers.assign(zone=ZONES[at])
    skims = {k: v for k, v in names.items() if "skims" in k}
    simulate.set_skim_wrapper_targets(chosen, skims)
    expected = simulate.simple_simulate_logsums(
        state, chosen, spec, nests, skims=skims, locals_d=names
    )
    np.testing.assert_allclose(found[:, 0], expected, atol=1e-5)


def test_preprocessor(state, skim_dict, land_use, choosers):
    """Columns that a preprocessor adds, also ones that depend on the zone chosen."""
    lines = [
        ("_RATE", "0.25"),
        ("wait", "rng.lognormal_for_df(df, mu=1, sigma=0.5, broadcast=True)"),
        ("_far", "skims['DIST'] > 10"),
        ("far_wait", "np.where(_far, wait * _RATE, 0)"),
        ("age", "df.age // 10"),
        ("old_and_far", "(age > 4) & _far"),
    ]
    names = names_for(skim_dict, land_use)
    names["df"] = own = choosers.copy()
    kernel, formulas, rows, periods = start(state, skim_dict, own, land_use)
    formulas._assign(lines, names)
    assert list(own.age) == list(choosers.age // 10)
    assert set(own.columns) - set(choosers.columns) == {"wait"}

    state.get_rn_generator().reset_offsets_for_df(choosers)
    wait = np.exp(
        state.get_rn_generator().normal_for_df(choosers, broadcast=True, size=1)[0]
        * 0.5
        + 1
    )
    np.testing.assert_allclose(own.wait, wait)
    distance = skim_dict.skim_data[0, :, :][
        skim_dict.offset_mapper.map(choosers.home.to_numpy())
    ]
    far = distance > 10
    for name, expected in {
        "far_wait": np.where(far, wait.to_numpy()[:, None] * 0.25, 0),
        "old_and_far": (choosers.age.to_numpy()[:, None] // 10 > 4) & far,
    }.items():
        np.testing.assert_allclose(
            values_of(formulas[name], rows, kernel), expected, rtol=1e-6
        )


def values_of(value, rows, kernel):
    """A Split written out, with a row for each chooser."""
    n = N_CHOOSERS
    env = split.Env(kernel.skims, rows, {}, n)
    total = np.zeros((n, N_ZONES))
    for t in value.terms:
        x = np.reshape(split.product(t.who) if t.who else 1.0, (-1, 1))
        total = total + t.w * x * (1.0 if t.table is None else t.table.values(env))
    return total


@pytest.mark.parametrize(
    "line, why",
    [
        ("@np.sqrt(df.income * skims['DIST'])", "more than 64 different ways"),
        ("@skims['DIST'].rank()", "rank"),
        ("@df.nothing * skims['DIST']", "no column nothing"),
        ("@df.jobs.sum() * df.age", "sum"),
    ],
)
def test_says_what_it_cannot_split(state, skim_dict, land_use, choosers, line, why):
    _, formulas, *_ = start(state, skim_dict, choosers, land_use)
    with pytest.raises(CantSplit) as err:
        formulas.utilities(
            spec_of({line: 1.0}), names_for(skim_dict, land_use), joined=True
        )
    assert why in str(err.value) and line[1:] in str(err.value)


def test_exp_and_ln():
    x = np.linspace(-699, 700, 20_001)
    np.testing.assert_allclose([fast_exp(v) for v in x], np.exp(x), rtol=2e-15)
    assert fast_exp(-701.0) == fast_exp(-1e9) == 0
    x = np.concatenate([np.logspace(-300, 300, 10_001), np.linspace(0.5, 2, 10_001)])
    found = np.array([fast_ln(v) for v in x])
    np.testing.assert_allclose(found, np.log(x), rtol=2e-15, atol=2e-15)


@pytest.mark.parametrize("k", [1, 5, 200, 700])
def test_first_draws(k):
    """The numbers that NumPy's generator draws first, for many seeds at once."""
    seeds = np.random.default_rng(4).integers(0, 2**32, (3, 300), dtype=np.uint32)
    found = np.empty((3, k, 300))
    first_draws(seeds, found)
    for i, d in [(0, 0), (1, 255), (1, 256), (2, 299)]:
        expected = np.random.RandomState(seeds[i, d]).rand(k)
        np.testing.assert_array_equal(found[i, :, d], expected)
