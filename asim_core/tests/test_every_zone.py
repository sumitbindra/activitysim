"""
Destination choice over every zone with destination_kernel (src/asim_core/every_zone): the formulas split into
travellers' numbers and zone tables against the same formulas in NumPy, and whole runs against asim_core's own
every-zone choice.
"""

import re
import subprocess
import sys
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from asim_core.every_zone import split
from asim_core.every_zone.split import PAIR, CantSplit, Split, Table, intern
from asim_core.every_zone.steps import LOGSUMS, Step, take_logsums
from asim_core.every_zone.tables import Skims

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
EXAMPLES = HERE.parents[1] / "activitysim" / "examples"
AS_1X = HERE / "as_1x" / "day_state.yaml"
OVER_EVERY_ZONE = {"disable_destination_sampling": True}
COMPILED = {**OVER_EVERY_ZONE, "destination_kernel": True}
EET = {"use_explicit_error_terms": True}

RNG = np.random.default_rng(3)
N, ZONES = 300, 40
DIST = RNG.uniform(0.2, 30, (ZONES, ZONES)).astype(np.float32)
FROM, TO = RNG.integers(0, ZONES, N), RNG.integers(0, ZONES, N)
WHO = {
    "outbound": RNG.random(N) < 0.5,
    "trip_num": RNG.integers(1, 5, N),
    "age": RNG.integers(5, 80, N),
    "income": np.where(RNG.random(N) < 0.1, np.nan, RNG.uniform(1, 5, N)),
}
AREA = RNG.integers(0, 6, ZONES)
IN_FULL = {
    **{k: v[:, None] for k, v in WHO.items()},
    "od": DIST[FROM],
    "dp": DIST[:, TO].T,
    "op": DIST[FROM, TO][:, None],
    "area": AREA[None, :],
}


SKIMS = Skims(lambda name, period: DIST, ZONES)


def _splits():
    step = Step.__new__(Step)
    step.two_zone = None
    return {
        **{k: Split.column(intern("test", k), v) for k, v in WHO.items()},
        "od": step.skim_table("DIST", False, "o", False),
        "dp": step.skim_table("DIST", False, "p", True),
        "op": Split.table(Table(intern("test", "op"), lambda env: env.between("DIST", None, "o", "p"), row=PAIR)),
        "area": Split.table(Table(intern("test", "area"), lambda env: AREA)),
    }


def _values(value):
    """A Split's numbers for every traveller and zone, as the compiled loops add them up."""
    env, total = split.Env(SKIMS, None, {"o": FROM, "p": TO}, ZONES), np.zeros((N, ZONES))
    for t in value.terms:
        who = np.broadcast_to(split._product(t.who) if t.who else 1.0, (N,))[:, None]
        table = t.table.values(env) if t.table is not None else 1.0
        total += np.where(who == 0, 0.0, np.where(who == 0, 0.0, who) * t.w * table)
    return total


@pytest.mark.parametrize(
    "formula",
    [
        "np.log(od + dp) * ~outbound",  # the way there and onwards together: a row for each traveller
        "(trip_num == 2) * (od + dp) ** 3",
        "np.where(np.minimum(od + dp - op, 10) > 0, np.minimum(od + dp - op, 10) ** 2, 0)",
        "np.where(np.minimum(od + dp - op, 50) > 0, np.log1p(np.minimum(od + dp - op, 50)), 0)",  # log of < 0
        "np.where(~outbound & (trip_num == 1) & (od < 3), 1, 0)",
        "np.where(outbound, od, dp)",
        "np.where(od > 5, age * 0.1, area)",
        "np.where(np.isnan(income), od, income)",
        "np.where(np.isnan(income) & (od > 2), 1, od)",
        "np.where(outbound & (od < dp), op, np.log(op))",
        "np.where((age > 40) | (od > 20), od * age, -1)",
        "np.clip(od, 2, 9) * age",
        "np.isin(trip_num, [1, 2]) & np.isin(area, [1, 4])",
        "np.where((od > 25) | (od < 2) | (area == 3) | (area == 5) | ((od > 9) & (od < 11)), age, 1)",
        # agencies' discounts, each on the fare after the one before (SEMCOG's): twice the pieces with every one
        " * ".join(["od", *(f"np.where((area == {i}) & (trip_num != {i}), age * 0.0{i + 1}, 1)" for i in range(6))]),
    ],
)
def test_a_formula_split_gives_the_same_numbers(formula):
    with np.errstate(all="ignore"):
        want = np.broadcast_to(eval(formula, {"np": np, **IN_FULL}), (N, ZONES))
        got = _values(eval(formula, {"np": np, **_splits()}))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "formula",
    [
        "age * od",
        "0.3 * age * (od > 10)",
        "outbound * (od > 2 & od < 9)",
        "od * (area > 1 | od < 3)",
        "outbound * (2 < od < 7)",
        "log(od + 1) * age",
        "-od / 4 + 1",
        "age * 0.1 + trip_num",
    ],
)
def test_a_plain_formula_split_gives_what_pandas_gives(formula):
    from asim_core.spec.translate import _pandas_eval

    names = [k for k in IN_FULL if re.search(rf"\b{k}\b", formula)]
    columns = {k: np.broadcast_to(IN_FULL[k], (N, ZONES)).ravel() for k in names}
    want = np.asarray(_pandas_eval(formula, columns), dtype=np.float64).reshape(N, ZONES)
    got = _values(split.plain_formula(_pandas_eval, formula, {k: v for k, v in _splits().items() if k in names}))
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_a_condition_no_traveller_here_meets_stays_true_or_false():
    """In a small group nobody may have the zones' side of a condition: it is a column of travellers then."""
    nobody = Split.column(intern("test", "nobody"), np.zeros(N, dtype=bool))
    condition = (nobody * _splits()["od"]) > 5
    assert not _values(condition & Split.column(intern("test", "outbound"), WHO["outbound"])).any()


def test_a_number_compared_with_a_text_is_different_from_it():
    """As arrays compare: MTC extended's `parent_tour_mode == 'BIKE'` for persons who have none."""
    none = Split.single(0.0)
    assert not np.any((none == "BIKE").number()) and np.all((none != "BIKE").number())


def test_a_lookup_that_depends_on_the_zone_being_chosen_stops_the_run():
    from asim_core.every_zone.steps import LandUse

    class Tables:
        def count(self, table, column, keys):
            return np.asarray(keys) * 2

    lookup = LandUse.__new__(LandUse)
    lookup.tables, lookup.zones = Tables(), np.arange(ZONES)
    trip_num = Split.column(intern("test", "trip_num"), WHO["trip_num"])
    np.testing.assert_array_equal(lookup.count("tours", "x", trip_num).number(), WHO["trip_num"] * 2)
    with pytest.raises(CantSplit, match="depends on the zone being chosen"):
        lookup.count("tours", "x", _splits()["od"])


def test_a_utility_that_is_no_number_stops_the_run():
    """The compiled loops would take the zone as impossible, without a word."""
    recipe = split.form(N, [(1.0, np.log(_splits()["od"] - 10))]).slots[0][1]
    with pytest.raises(CantSplit, match="NaN"):
        split.cook(recipe, split.Env(SKIMS, None, np.arange(4), ZONES))


def test_rules_with_many_kinds_of_travellers_together_are_taken_one_by_one():
    """65 kinds of travellers or more, by the rules they share; each rule on its own has two."""
    s, od = _splits(), IN_FULL["od"]
    ages = [Split.column(intern("test", "age", k), WHO["age"] // 2**k % 2 == 1) for k in range(7)]
    rules = [(-999.0, a & (s["od"] > 20 + k)) for k, a in enumerate(ages)] + [(-999.0, s["trip_num"] == 2)]
    out = split.form(N, [(1.0, s["od"]), *rules])
    env, got = split.Env(SKIMS, None, {"o": FROM, "p": TO}, ZONES), np.repeat(out.const[:, None], ZONES, axis=1)
    for x, recipe in out.slots:
        table = np.broadcast_to(split.cook(recipe, env)[0], (N, ZONES))
        got += np.where(x[:, None] == 0, 0.0, x[:, None] * table)
    away = (WHO["trip_num"] == 2)[:, None] | np.any(
        [(WHO["age"] // 2**k % 2 == 1)[:, None] & (od > 20 + k) for k in range(7)], axis=0
    )
    np.testing.assert_array_equal(got < -1e6, away)
    np.testing.assert_allclose(got[~away], od[~away], rtol=1e-5)


def test_a_small_zone_is_drawn_in_each_big_one_by_size():
    pytest.importorskip("numba")
    from asim_core.every_zone import kernel
    from asim_core.every_zone.tables import Picks

    big_of = np.array([2, 0, 0, 2, 2, 1, 3])  # big zone 1's only small one has no size, nor has any in 4
    sizes = np.array([[1.0, 0], [3, 0], [1, 5], [0, 5], [3, 5], [0, 5], [2, 0]])
    picks = Picks(big_of, 5, sizes, np.repeat([0, 1], 4000))
    draws = np.random.default_rng(1).random((8000, 5))
    picks.which = lambda who: draws[who]
    picked = picks.draw(kernel, np.arange(8000))
    for kind, mine in enumerate((picked[:4000], picked[4000:])):
        for d in range(5):
            total = sizes[big_of == d, kind].sum()
            if total == 0:
                assert (mine[:, d] == -1).all()
                continue
            share = np.bincount(mine[:, d], minlength=7) / 4000
            np.testing.assert_allclose(share, np.where(big_of == d, sizes[:, kind] / total, 0), atol=0.03)
            np.testing.assert_allclose(picks.shares[big_of == d, kind], sizes[big_of == d, kind] / total)
    assert picks.has.tolist() == [[True, True], [False, True], [True, True], [True, False], [False, False]]


def test_zones_are_ruled_out_by_logsum_only_where_the_spec_says_so():
    od, dp = (Split.table(t) for t in LOGSUMS)
    weight, least, rest = take_logsums([(0.7, od), (0.7, dp), (-999.0, od < -100)], N, 2)
    assert weight.tolist() == [[0.7, 0.7]] * N
    assert least.tolist() == [-100.0, -np.inf]
    assert all(t.table is None and t.w == 0 for _, value in rest for t in value.terms)


RUNS = {  # the examples whose configs it takes, settings, day_state.yaml, households
    "MTC, shadow prices": (["prototype_mtc"], {"use_shadow_pricing": True}, AS_1X, 0),  # (these need everyone)
    # both ends of the way in the stops' formulas
    "ARC, day settings": (["prototype_arc"], {}, DOCS / "day_state_arc.yaml", 2000),
    "ARC, explicit error terms": (["prototype_arc"], EET, DOCS / "day_state_arc.yaml", 2000),
    # disaggregate accessibility, and formulas that pandas evaluates
    "MTC extended": (["prototype_mtc_extended", "prototype_mtc"], {}, AS_1X, 500),
    # two zones: a small one drawn in each big one, or every small one
    "PSRC": (["placeholder_psrc"], {}, AS_1X, 2000),
    "PSRC, explicit error terms": (["placeholder_psrc"], EET, AS_1X, 2000),
    "PSRC, every small zone": (["placeholder_psrc"], {"want_dest_choice_presampling": False}, AS_1X, 1000),
    # the later rounds close small zones that are full, in some big zones all of them
    "PSRC, shadow prices by simulation": (["placeholder_psrc"], {"use_shadow_pricing": True}, AS_1X, 2000),
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Each of RUNS over every zone, by asim_core's own code and by the compiled loops."""
    folder = tmp_path_factory.mktemp("every_zone")

    def run(name, examples, settings, day, sample):
        w = folder / name.replace(", ", "_").replace(" ", "_")
        w.mkdir()
        configs = [EXAMPLES / e / "configs" for e in examples]
        models = yaml.safe_load((configs[0] / "settings.yaml").read_text(encoding="utf-8"))["models"]
        models = models[: models.index("trip_destination") + 1] + ["write_tables"]
        settings = {
            "inherit_settings": True,
            "households_sample_size": sample,
            "multiprocess": False,
            "models": models,
            **settings,
        }
        (w / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        given = yaml.safe_load(day.read_text(encoding="utf-8"))
        given.pop("VEHICLES", None)  # (the car steps come after these)
        (w / "day_state.yaml").write_text(yaml.safe_dump(given, sort_keys=False), encoding="utf-8")
        if "by simulation" in name:
            prices = yaml.safe_load((configs[0] / "shadow_pricing.yaml").read_text(encoding="utf-8"))
            jobs = ["work_low", "work_med", "work_high", "work_veryhigh"]
            prices.update(
                SHADOW_PRICE_METHOD="simulation",
                MAX_ITERATIONS=4,
                LOAD_SAVED_SHADOW_PRICES=False,
                workplace_segmentation_targets=dict.fromkeys(jobs, "TOTEMP"),
                school_segmentation_targets={
                    "university": "COLLFTE",
                    "highschool": "HSENROLL",
                    "gradeschool": "AGE0519",
                },
            )
            (w / "shadow_pricing.yaml").write_text(yaml.safe_dump(prices, sort_keys=False), encoding="utf-8")
        folders = [x for c in (w, *configs) for x in ("-c", str(c))] + ["-d", str(EXAMPLES / examples[-1] / "data")]
        done = subprocess.run(
            [sys.executable, "-m", "asim_core", "run", "-w", str(w), *folders, "-o", str(w / "out")],
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        return {t: pd.read_csv(w / "out" / f"final_{t}.csv", low_memory=False) for t in ("persons", "tours", "trips")}

    pytest.importorskip("numba")
    with ThreadPoolExecutor(2) as pool:
        jobs = {
            (name, how): pool.submit(run, f"{name}_{how}", examples, {**settings, **extra}, day, sample)
            for name, (examples, extra, day, sample) in RUNS.items()
            for how, settings in (("own", OVER_EVERY_ZONE), ("compiled", COMPILED))
        }
        return {name: job.result() for name, job in jobs.items()}


@pytest.mark.parametrize("name", RUNS)
def test_a_run_chooses_the_same_zones_as_asim_cores_own_code(runs, name):
    own, compiled = runs[name, "own"], runs[name, "compiled"]
    for table in own:
        logsums = [c for c in own[table] if c.endswith("logsum")]
        pd.testing.assert_frame_equal(compiled[table].drop(columns=logsums), own[table].drop(columns=logsums))
        for c in logsums:
            np.testing.assert_allclose(compiled[table][c], own[table][c], rtol=1e-5, atol=1e-5)
    assert own["trips"].destination_logsum.notna().sum() > 500


def test_high_zone_numbers_take_no_more_memory():
    """Explicit error terms draw a number for every zone number there could be, however few zones there are."""
    from asim_core.random import StepRandom

    step, ids = Step.__new__(Step), np.arange(1, 1001)
    step.zones = np.array([3, 500, 29_999])
    rand = step.random(SimpleNamespace(explicit_error_terms=True, random=StepRandom("test")), "persons", ids)
    tracemalloc.start()
    drawn = rand(np.arange(1000))
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert most < 80e6  # (all at once: 240 MB)
    np.testing.assert_array_equal(drawn, StepRandom("test").uniform("persons", ids, 30_000)[:, step.zones])


def test_it_needs_every_zone_to_be_on_offer():
    from asim_core.sampling import sample_plan

    with pytest.raises(ValueError, match="disable_destination_sampling"):
        sample_plan({"destination_kernel": True}, {"SAMPLE_SIZE": 30}, "trip_destination.yaml")
    assert sample_plan({**COMPILED, **EET}, {"SAMPLE_SIZE": 30}, "trip_destination.yaml").kernel
