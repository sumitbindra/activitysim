"""
One choice per chooser with explicit error terms (``choices.py``) and the three ways of sampling destinations
(``sampling.py``), against ActivitySim 1.x's own functions: the same draws, so the same choices, bit for bit.
"""

import copy
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_nested_logit import ALTS, NESTS, definition

from asim_core import choices, sampling
from asim_core.component import StepContext
from asim_core.random import StepRandom, VectorizedRandom
from asim_core.seams import Engine

STEP = "auto_ownership_simulate"
IDS = np.array([2717868, 763899, 2222791, 112064, 370497, 11, 12, 13, 14, 15])


def asim1_state():
    """A 1.x state whose random streams are this file's step's, for the choosers in IDS."""
    workflow = pytest.importorskip("activitysim.core.workflow")
    from activitysim.core.configuration import Settings

    state = workflow.State()
    state.settings = Settings()
    state.rng().add_channel("households", pd.DataFrame({"x": 0}, index=pd.Index(IDS, name="household_id")))
    state.rng().begin_step(STEP)
    return state


class NoChunks:
    """1.x's chunk sizer, which these functions tell about their tables."""

    def log_df(self, *args):
        pass


def table(values, columns=None):
    return pd.DataFrame(values, index=pd.Index(IDS, name="household_id"), columns=columns)


def utilities(k, seed=0, unavailable=0.2):
    rng = np.random.default_rng(seed)
    u = rng.normal(scale=2.0, size=(len(IDS), k))
    u[rng.random(u.shape) < unavailable] = -999.0
    u[:, 0] = 0.0
    return u


def choose(utils, **kw):
    return choices.with_error_terms(Engine(), StepRandom(STEP), utils, "households", IDS, **kw)


def context(explicit, random=None):
    return SimpleNamespace(engine=Engine(), random=random or StepRandom(STEP), explicit_error_terms=explicit, notes=[],
                           warn=lambda text: None)


# --- one choice per chooser ---------------------------------------------------------------------------


def test_multinomial_choices_are_1x():
    logit = pytest.importorskip("activitysim.core.logit")
    state, random = asim1_state(), StepRandom(STEP)
    for seed in range(3):  # the streams go on from one choice to the next
        utils = utilities(6, seed)
        ref, _ = logit.make_choices_utility_based(
            state, logit.validate_utils(state, table(utils), allow_zero_probs=True))
        ours = choices.with_error_terms(Engine(), random, utils, "households", IDS)
        np.testing.assert_array_equal(ours.positions, ref.to_numpy())
        assert not ours.bad.any() and not ours.rands.any()
    np.testing.assert_array_equal(ours.probs, Engine().probabilities(utils)[0])


@pytest.mark.parametrize("inner", [0.72, 1.0])  # 1: a nest that takes its two draws and doesn't use them
def test_nested_choices_and_error_terms_are_1x(inner):
    logit = pytest.importorskip("activitysim.core.logit")
    from activitysim.core import simulate

    nests = simulate.eval_nest_coefficients(copy.deepcopy(NESTS), {"coef_nest_auto": inner}, "test")
    ours_nests = copy.deepcopy(NESTS)
    ours_nests["alternatives"][0]["coefficient"] = inner
    tree = definition(nests=ours_nests).nest_tree()
    utils = utilities(len(ALTS))
    terms = logit.sample_nested_logit_exact_leaf_error_terms(asim1_state(), table(utils, ALTS), nests)
    draws = StepRandom(STEP).uniform("households", IDS, 2 * 3 + len(ALTS))
    np.testing.assert_array_equal(choices.nested_error_terms(draws, ALTS, tree), terms.to_numpy())

    state = asim1_state()
    ref, _ = logit.make_choices_utility_based(
        state, logit.validate_utils(state, table(utils, ALTS), allow_zero_probs=True), nest_spec=nests)
    ours = choose(utils, alternatives=ALTS, nests=tree, logsums=True)
    np.testing.assert_array_equal(ours.positions, ref.to_numpy())
    values = table(choices.available(utils)[0], ALTS)
    np.testing.assert_array_equal(ours.logsums, simulate.compute_nested_utilities(values, nests)["root"].to_numpy())


def test_a_choice_among_some_alternatives_uses_each_ones_own_draw_as_1x():
    """Each chooser sees some zones in its own places; the draws are the zones' own, by ID."""
    logit = pytest.importorskip("activitysim.core.logit")
    rng = np.random.default_rng(4)
    all_zones = np.array([3, 4, 7, 9, 12, 20, 31])
    counts = rng.integers(1, 6, len(IDS))
    numbers = np.full((len(IDS), counts.max()), -999)
    for i, k in enumerate(counts):
        numbers[i, :k] = np.sort(rng.choice(all_zones, k, replace=False))
    utils = np.where(numbers >= 0, rng.normal(size=numbers.shape), -999.0)
    state = asim1_state()
    ref, _ = logit.make_choices_utility_based(
        state, logit.validate_utils(state, table(utils), allow_zero_probs=True),
        alts_context=logit.AltsContext.from_series(pd.Series(all_zones)), alt_nrs_df=table(numbers))
    rows, places = np.nonzero(numbers >= 0)
    numbered = choices.Numbered.zones(rows, places, numbers[rows, places], all_zones)
    assert numbered.n == 32
    np.testing.assert_array_equal(choose(utils, numbered=numbered).positions, ref.to_numpy())


def test_the_alternatives_a_chooser_doesnt_see_change_nothing_else():
    """Taking away an alternative that isn't chosen leaves the choice, whatever its place in the row."""
    utils = utilities(8, unavailable=0)
    zones = np.arange(10, 18)
    everything = zones[choose(utils, numbered=choices.Numbered.alike(len(IDS), zones, 18)).positions]
    for gone in range(8):
        left = np.delete(np.arange(8), gone)
        got = zones[left][choose(utils[:, left], numbered=choices.Numbered.alike(len(IDS), zones[left], 18)).positions]
        others = everything != zones[gone]
        np.testing.assert_array_equal(got[others], everything[others])


def test_choosers_with_nothing_to_choose_are_reported():
    utils = utilities(4)
    utils[2] = -999.0
    utils[5, 1] = np.nan
    choice = choose(utils)
    assert np.flatnonzero(choice.bad).tolist() == [2, 5]
    assert choice.positions[[2, 5]].tolist() == [0, 0]


def test_a_better_alternative_only_gains_choosers():
    """What error terms are for: between two scenarios nobody moves among the alternatives that didn't change."""
    ids = np.arange(20_000)
    utils = np.random.default_rng(1).normal(size=(len(ids), 4))
    better = utils + [0, 0.5, 0, 0]
    before = choices.with_error_terms(Engine(), StepRandom(STEP), utils, "households", ids).positions
    after = choices.with_error_terms(Engine(), StepRandom(STEP), better, "households", ids).positions
    moved = before != after
    assert moved.any() and (after[moved] == 1).all()
    by_draw = [choices.by_probabilities(Engine(), StepRandom(STEP), u, "households", ids).positions
               for u in (utils, better)]
    others = by_draw[0] != by_draw[1]
    assert (by_draw[1][others] != 1).any()  # with one draw per chooser some move elsewhere


@pytest.mark.parametrize("nested", [False, True])
def test_shares_are_the_probabilities(nested):
    ids = np.arange(200_000)
    utils = np.tile([0.0, 0.8, -0.3, 0.4, -999.0, 0.2, 0.9], (len(ids), 1))
    how = {"alternatives": ALTS, "nests": definition().nest_tree()} if nested else {}
    choice = choices.with_error_terms(Engine(), VectorizedRandom(STEP), utils, "households", ids, **how)
    shares = np.bincount(choice.positions, minlength=7) / len(ids)
    p = choice.probs[0]
    assert (np.abs(shares - p) <= 4 * np.sqrt(p * (1 - p) / len(ids))).all()  # four standard errors


def test_the_steps_context_chooses_the_way_the_run_asks_for():
    utils = utilities(5)
    for explicit, ref in [(False, choices.by_probabilities), (True, choices.with_error_terms)]:
        got = StepContext.choose(context(explicit), utils, "households", IDS)
        want = ref(Engine(), StepRandom(STEP), utils, "households", IDS)
        np.testing.assert_array_equal(got.positions, want.positions)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_choosing_again_among_fewer_with_the_same_random_numbers(explicit, nested):
    """As if the others had never been offered; with error terms, a choice that is still offered stays."""
    way = choices.with_error_terms if explicit else choices.by_probabilities
    how = {"alternatives": ALTS, "nests": definition().nest_tree()} if nested else {}
    utils = utilities(len(ALTS), unavailable=0.0)
    first = way(Engine(), StepRandom(STEP), utils, "households", IDS, **how)
    fewer = np.random.default_rng(1).random(utils.shape) < 0.5
    fewer[:, 0] = True
    offered = np.where(fewer, utils, -999.0)
    some = np.array([1, 4, 7, 8])
    again = way(Engine(), None, offered[some], "households", IDS[some], drawn=first.drawn[some], **how).positions
    anew = way(Engine(), StepRandom(STEP), offered, "households", IDS, **how).positions
    np.testing.assert_array_equal(again, anew[some])
    if explicit:
        kept = fewer[np.arange(len(IDS)), first.positions]
        assert kept.any() and not kept.all()
        np.testing.assert_array_equal(anew[kept], first.positions[kept])


def test_a_root_nest_with_a_coefficient_of_its_own_is_refused_as_1x():
    tree = definition(nests=dict(NESTS, coefficient=0.8)).nest_tree()
    with pytest.raises(ValueError, match="root"):
        choose(utilities(len(ALTS)), alternatives=ALTS, nests=tree)


# --- the random numbers -------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [StepRandom, VectorizedRandom])
def test_draws_by_number_are_those_of_the_whole_row(make, monkeypatch):
    monkeypatch.setattr(StepRandom, "DRAWS_AT_ONCE", 700)  # a few rows at a time
    for n in (40, 200):  # and past the first 113, drawn row by row
        whole, some = make(STEP), make(STEP)
        rng = np.random.default_rng(n)
        rows, numbers = np.nonzero(rng.random((len(IDS), n)) < 0.1)
        for _ in range(2):  # the streams go on by the whole row
            ref = whole.uniform("households", IDS, n)
            np.testing.assert_array_equal(some.uniform_at("households", IDS, n, rows, numbers), ref[rows, numbers])


def test_streams_can_start_again():
    """1.x's reset_offsets_for_df, for some of a channel's rows."""
    random = StepRandom(STEP)
    first, second = random.uniform("persons", IDS), random.uniform("persons", IDS)
    random.restart("persons", IDS[:4])
    again = random.uniform("persons", IDS)
    np.testing.assert_array_equal(again[:4], first[:4])
    assert not (again[4:] == second[4:]).any() and not (again[4:] == first[4:]).any()


# --- sampling destinations ----------------------------------------------------------------------------


ZONES = np.array([2, 5, 6, 9, 14, 15, 30, 31, 32, 40])  # the ones that can be chosen
ALL_ZONES = np.arange(1, 46)


def sample(method, by_zone, utils, probs, size=6, zones=ZONES):
    ctx = context(by_zone)
    sampler = sampling.Sampler(ctx, sampling.SamplePlan(size, method, by_zone), zones, "households",
                               all_zones=ALL_ZONES)
    sampler.add(np.arange(len(IDS)), IDS, utils, probs)
    return sampler.result()


def asim1_sample(method, by_zone, utils, probs, size=6):
    interaction_sample = pytest.importorskip("activitysim.core.interaction_sample")
    state = asim1_state()
    alternatives = pd.DataFrame(index=pd.Index(ZONES, name="zone"))
    stable = {}
    if by_zone:
        stable = {"stable_alt_positions": np.searchsorted(ALL_ZONES, ZONES), "n_total_alts": len(ALL_ZONES)}
    p = table(probs, ZONES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "poisson":
            df = interaction_sample.make_sample_choices_poisson(NoChunks(), p, alternatives, size, "zone", state,
                                                                "test", **stable)
        elif method == "eet":
            df = interaction_sample.make_sample_choices_eet(state, p, table(utils, ZONES), p, alternatives, size,
                                                            "zone", "test", NoChunks(), **stable)
        else:
            df = interaction_sample.make_sample_choices(state, p, p, alternatives, size, len(ZONES), "zone", False,
                                                        "test", NoChunks())
    df["tour"] = pd.Index(IDS).get_indexer(df["household_id"])
    out = df.groupby(["tour", "zone"]).agg(prob=("prob", "first"), pick_count=("prob", "size")).reset_index()
    return {c: out[c].to_numpy() for c in ("tour", "zone", "prob", "pick_count")}


@pytest.mark.parametrize("by_zone", [False, True])
@pytest.mark.parametrize("method", sampling.METHODS)
@pytest.mark.parametrize("scale", [1.0, 12.0])  # 12: a few zones have nearly all the probability
def test_samples_are_1x(method, by_zone, scale):
    rng = np.random.default_rng(8)
    utils = rng.normal(scale=scale, size=(len(IDS), len(ZONES)))
    utils[0, 3:] = -999.0  # fewer zones than draws
    values = choices.available(utils)[0]
    probs = Engine().probabilities(utils)[0]
    ours = sample(method, by_zone, utils, probs)
    ref = asim1_sample(method, by_zone, values, probs)
    np.testing.assert_array_equal(ours["tour"], ref["tour"])
    np.testing.assert_array_equal(ours["zone"], ref["zone"])
    np.testing.assert_array_equal(ours["pick_count"], ref["pick_count"])
    np.testing.assert_array_equal(ours["prob"], ref["prob"].astype(np.float32))
    assert ours["prob"].dtype == np.float32 and ours["pick_count"].dtype == np.uint32


def test_poisson_choosers_who_draw_nothing_get_their_likeliest_zones_as_1x():
    """A size of 1 leaves many samples empty: 1.x then takes the most likely zones, never one that can't be chosen."""
    probs = np.full((len(IDS), len(ZONES)), 0.1)
    probs[1] = np.r_[0.0, 0.0, 0.5, 0.5, np.zeros(6)]
    probs[2] = np.r_[np.zeros(9), 1.0]
    for size in (1, 2):
        ours, ref = sample("poisson", False, None, probs, size), asim1_sample("poisson", False, None, probs, size)
        for k in ("tour", "zone", "pick_count"):
            np.testing.assert_array_equal(ours[k], ref[k])
        np.testing.assert_array_equal(ours["prob"], ref["prob"].astype(np.float32))
        assert set(ours["tour"]) == set(range(len(IDS)))


def test_every_zone_when_sampling_is_off():
    sampler = sampling.Sampler(context(False), sampling.SamplePlan(0), ZONES, "households")
    out = sampler.everything(np.array([4, 9]))
    assert out["tour"].tolist() == [4] * 10 + [9] * 10 and out["zone"].tolist() == ZONES.tolist() * 2
    assert (out["prob"] == 1).all() and (out["pick_count"] == 1).all()


def test_the_sampling_method_is_1x_choice_of_it():
    """1.x's resolve_sample_method: the model's own, then settings.yaml's, then by the kind of choice."""
    interaction_sample = pytest.importorskip("activitysim.core.interaction_sample")
    for explicit in (False, True):
        for top_method in (None, "eet", "poisson"):
            for own in (None, "inverse_cdf", "poisson"):
                top = {"use_explicit_error_terms": explicit, "sample_method": top_method}
                plan = sampling.sample_plan(top, {"SAMPLE_SIZE": 30, "compute_settings": {"sample_method": own}}, "x")
                state = SimpleNamespace(settings=SimpleNamespace(**top))
                ref = interaction_sample.resolve_sample_method(state, SimpleNamespace(sample_method=own))
                assert (plan.method, plan.by_zone, plan.size) == (ref, explicit, 30)
    with pytest.raises(ValueError, match="school_location.yaml: sample_method 'cdf'"):
        sampling.sample_plan({"sample_method": "cdf"}, {"SAMPLE_SIZE": 30}, "school_location.yaml")
    assert sampling.sample_plan({"disable_destination_sampling": True}, {"SAMPLE_SIZE": 30}, "x").size == 0


def test_logsums_of_poisson_samples_are_raised_when_asked_for():
    top = {"sample_method": "poisson", "bias_location_choice_logsums_for_poisson_sampling": True}
    values, said = np.array([1.0, 2.0]), []
    ctx = SimpleNamespace(warn=said.append)
    for change, raised, words in [({}, np.log(30), "added"),
                                  ({"bias_location_choice_logsums_for_poisson_sampling": False}, 0.0, "lower"),
                                  ({"sample_method": "eet"}, 0.0, None),
                                  ({"disable_destination_sampling": True}, 0.0, None)]:
        plan = sampling.sample_plan({**top, **change}, {"SAMPLE_SIZE": 30}, "x")
        np.testing.assert_array_equal(plan.logsums(values), values + raised)
        said.clear()
        plan.warn(ctx)
        assert (words in said[0]) if words else not said
