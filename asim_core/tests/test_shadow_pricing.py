"""
Shadow pricing (components/shadow_pricing.py): the settings, the arithmetic
of each method on small tables, and school and workplace location with each
method against saved ActivitySim 1.x runs of the MTC example (skipped unless
they exist; docs/location_choice.md has the commands).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from asim_core.components.shadow_pricing import (
    CLOSED,
    DEFAULTS,
    ShadowPlan,
    ShadowPricer,
    full_model_run,
    shadow_plan,
    shadow_settings,
)

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "asim_core/work/shadow"
MTC = REPO / "activitysim/examples/prototype_mtc/configs"
SCHOOL = {"MODEL_SELECTOR": "school", "SEGMENT_IDS": {"university": 3, "highschool": 2, "gradeschool": 1},
          "SHADOW_PRICE_TABLE": "school_shadow_prices"}


def _configs(tmp_path, **settings):
    d = tmp_path / "configs"
    d.mkdir(exist_ok=True)
    lines = ["shadow_pricing_models:", "  school: school_location", "  workplace: workplace_location"]
    for k, v in settings.items():
        if isinstance(v, dict):
            lines.append(f"{k}:")
            lines += [f"  {a}: {b}" for a, b in v.items()]
        else:
            lines.append(f"{k}: {v}")
    (d / "shadow_pricing.yaml").write_text("\n".join(lines) + "\n")
    return [d]


def test_settings_take_1x_defaults_and_refuse_unknown_ones(tmp_path):
    s = shadow_settings(_configs(tmp_path, MAX_ITERATIONS=3))
    assert s["MAX_ITERATIONS"] == 3 and s["SHADOW_PRICE_METHOD"] == DEFAULTS["SHADOW_PRICE_METHOD"] == "ctramp"
    with pytest.raises(ValueError, match="MAX_ITERATION"):
        shadow_settings(_configs(tmp_path, MAX_ITERATION=3))


def test_full_run_is_a_sample_size_of_zero_as_1x():
    assert full_model_run({"households_sample_size": 0}, None)
    assert not full_model_run({}, None)  # not set: 1.x reads every household but doesn't call it full
    assert not full_model_run({"households_sample_size": 100}, None)
    assert full_model_run({"households_sample_size": 100}, 0)  # the command line's wins


def test_when_1x_runs_without_shadow_pricing(tmp_path):
    configs = _configs(tmp_path, SHADOW_PRICE_METHOD="ctramp")
    on = {"use_shadow_pricing": True}
    assert shadow_plan(configs, [], SCHOOL, {}, "school_location", 0) is None  # off in settings.yaml
    assert shadow_plan(configs, [], SCHOOL, on, "school_location", 100) is None  # ctramp on a sample
    plan = shadow_plan(configs, [], SCHOOL, on, "school_location", 0)
    assert plan.method == "ctramp" and plan.size_table == "school_destination_size"
    assert plan.price_table == "school_shadow_prices"
    targets = {"university": "COLLFTE", "highschool": "HSENROLL", "gradeschool": "AGE0519"}
    configs = _configs(tmp_path, SHADOW_PRICE_METHOD="simulation", school_segmentation_targets=targets)
    plan = shadow_plan(configs, [], SCHOOL, on, "school_location", 100)  # simulation: samples too
    assert plan.method == "simulation" and plan.targets == targets
    other = {**SCHOOL, "MODEL_SELECTOR": "external_workplace"}
    assert shadow_plan(configs, [], other, on, "external_workplace_location", 0) is None
    configs = _configs(tmp_path, SHADOW_PRICE_METHOD="simulation",
                       school_segmentation_targets={"university": "COLLFTE"})
    with pytest.raises(ValueError, match="highschool"):  # every segment needs a target
        shadow_plan(configs, [], SCHOOL, on, "school_location", 0)


def _pricer(method, desired, targets=None, land_use=None, **settings):
    s = {**DEFAULTS, "SHADOW_PRICE_METHOD": method, **settings}
    plan = ShadowPlan(selector="school", settings=s, size_table="school_destination_size", targets=targets or {})
    return ShadowPricer(plan, {"a": 1, "b": 2}, desired, land_use)


def test_ctramp_multiplies_by_desired_over_modeled():
    desired = pd.DataFrame({"a": [10.0, 20.0, 30.0], "b": [5.0, 5.0, 5.0]}, index=pd.Index([1, 2, 3], name="zone_id"))
    p = _pricer("ctramp", desired, DAMPING_FACTOR=0.5)
    assert p.adjustments("a")[1] == 0 and (p.adjustments("a")[0] == 1.0).all()
    # persons 1-4 segment a, 5-6 segment b
    choices = pd.Series([1, 1, 2, 2, 1, 1], index=pd.Index([1, 2, 3, 4, 5, 6], name="person_id"))
    segments = pd.Series([1, 1, 1, 1, 2, 2], index=choices.index)
    p.set_choices(choices, segments)
    assert p.modeled_size["a"].tolist() == [2, 2, 0] and p.modeled_size["b"].tolist() == [2, 0, 0]
    p.update(segments, None)
    # 1 + (desired / modeled - 1) * 0.5; zones nobody chose keep their price
    assert p.shadow_prices["a"].tolist() == [3.0, 5.5, 1.0]
    assert p.shadow_prices["b"].tolist() == [1.0 + (5 / 2 - 1) * 0.5, 1.0, 1.0]


def test_daysim_moves_prices_by_the_log_within_tolerances():
    desired = pd.DataFrame({"a": [100.0, 100.0], "b": [10.0, 10.0]}, index=pd.Index([1, 2], name="zone_id"))
    p = _pricer("daysim", desired)
    assert p.adjustments("a")[0] == 1 and (p.adjustments("a")[1] == 0.0).all()
    p.modeled_size = pd.DataFrame({"a": [200, 50], "b": [10, 0]}, index=desired.index)
    p.update(None, None)
    # over: down to at most desired * 1.1 (and desired + 50); under: up to at least desired * 0.9
    assert np.allclose(p.shadow_prices["a"], [np.log(110 / 200), np.log(90 / 50)])
    assert np.allclose(p.shadow_prices["b"], [0.0, np.log(9 / 1)])


def test_simulation_closes_zones_and_draws_who_chooses_again():
    zones = pd.Index([1, 2, 3, 4], name="zone_id")
    desired = pd.DataFrame({"a": 1.0, "b": 1.0}, index=zones)
    land_use = pd.DataFrame({"T": [100.0, 100.0, 100.0, 10.0]}, index=zones)
    p = _pricer("simulation", desired, targets={"a": "T", "b": "T"}, land_use=land_use)
    # segment a: 6 persons in zone 1, 1 in zone 2, 1 in zone 4; segment b: 2 in zone 3
    choices = pd.Series([1] * 6 + [2, 4, 3, 3], index=pd.Index(range(1, 11), name="person_id"))
    segments = pd.Series([1] * 8 + [2, 2], index=choices.index)
    p.set_choices(choices, segments)
    assert not p.check_fit(1)
    drawn = {}

    def choose(ids, probs):  # the second column is the chance of choosing again
        drawn[tuple(ids)] = probs[:, 1]
        return np.where(np.asarray(ids) % 2 == 0, 1, 0)

    p.update(segments, choose)
    # a and b share their target, so both count: shares 6/10, 1/10, 2/10, 1/10 against 100/310 ...
    share = np.array([100, 100, 100, 10]) / 310
    sprice = share / (np.array([6, 1, 2, 1]) / 10)
    expected = np.where(sprice <= 1.05, CLOSED, 0)
    assert p.shadow_prices["a"].tolist() == expected.tolist() == p.shadow_prices["b"].tolist()
    # zone 1 (over, and its rate 1 - sprice above 5%) is the only one whose persons are drawn
    assert list(drawn) == [(1, 2, 3, 4, 5, 6)]
    assert np.allclose(drawn[(1, 2, 3, 4, 5, 6)], 1 - sprice[0])
    assert p.sampled_persons.index.tolist() == [2, 4, 6]
    p.update(segments, choose)  # zones closed stay closed
    assert (p.shadow_prices["a"] == CLOSED).sum() >= (expected == CLOSED).sum()


def _asim1_run(method):
    return WORK / f"asim1_mtc_{method}"


@pytest.mark.parametrize("method", ["ctramp", "daysim", "simulation"])
@pytest.mark.parametrize("step", ["school_location", "workplace_location"])
def test_location_choice_with_shadow_pricing_matches_1x_exactly(method, step, tmp_path):
    """Every person's choice and logsums, the modeled size and price tables, and each
    iteration's modeled sizes and prices (1.x's trace files), from 1.x's state before the step."""
    run = _asim1_run(method)
    if not (run / "pipeline.parquetpipeline").exists():
        pytest.skip(f"no 1.x run {run.name}")
    pytest.importorskip("tables")
    from asim_core.asim1 import Asim1State
    from asim_core.compare import compare_column
    from asim_core.components import school_location, workplace_location
    from asim_core.runner import Runner
    from asim_core.skims import import_omx

    configs = [run / "_overlay_configs", REPO / "asim_core/configs/shadow_pricing" / f"mtc_{method}", MTC]
    skims = import_omx(REPO / "activitysim/examples/prototype_mtc/data/skims.omx", tmp_path / "skims")
    st = Asim1State(run / "pipeline.parquetpipeline")
    make = school_location if step == "school_location" else workplace_location
    comp = make(configs, households_sample_size=0, max_rows=3_000)
    assert comp.provides.get(f"{step.split('_')[0]}_shadow_prices")
    store = st.load_store(st.previous_step(step))
    Runner([comp], tmp_path / "run", skims=skims).run([step], store)
    for table, cols in comp.provides.items():
        ref = st.read(table, step)
        for col in cols:
            result = compare_column(step, store[table], col, ref[col])
            assert result.status == "exact", result
    selector = step.split("_")[0]
    theirs = {re.sub(r"-[0-9a-f]{6}\.csv$", ".csv", p.name): p for p in (run / "trace").glob(f"shadow_price_{selector}_*")}
    ours = {p.name: p for p in (tmp_path / "run" / "output" / "trace").glob(f"shadow_price_{selector}_*")}
    assert set(ours) == set(theirs) and len(ours) > 3
    for name, path in theirs.items():
        pd.testing.assert_frame_equal(pd.read_csv(ours[name], index_col=0), pd.read_csv(path, index_col=0),
                                      check_exact=True)

