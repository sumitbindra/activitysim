"""
Destination choice over every zone with destination_kernel (src/asim_core/every_zone): the formulas split into
travellers' numbers and zone tables against the same formulas in NumPy, and whole runs against asim_core's own
every-zone choice.
"""

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from asim_core.every_zone import split
from asim_core.every_zone.split import PAIR, CantSplit, Split, Table, intern
from asim_core.every_zone.steps import LOGSUMS, skim_table, take_logsums

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
EXAMPLES = HERE.parents[1] / "activitysim" / "examples"
OVER_EVERY_ZONE = {"disable_destination_sampling": True}
COMPILED = {**OVER_EVERY_ZONE, "destination_kernel": True}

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


def _splits():
    return {
        **{k: Split.column(intern("test", k), v) for k, v in WHO.items()},
        "od": skim_table("DIST", False, "o", False),
        "dp": skim_table("DIST", False, "p", True),
        "op": Split.table(Table(intern("test", "op"), lambda env: env.between("DIST", None, "o", "p"), row=PAIR)),
        "area": Split.table(Table(intern("test", "area"), lambda env: AREA)),
    }


def _values(value):
    """A Split's numbers for every traveller and zone, as the compiled loops add them up."""
    env, total = split.Env(lambda name, period: DIST, None, {"o": FROM, "p": TO}, ZONES), np.zeros((N, ZONES))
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
        split.cook(recipe, split.Env(lambda name, period: DIST, None, np.arange(4), ZONES))


def test_zones_are_ruled_out_by_logsum_only_where_the_spec_says_so():
    od, dp = (Split.table(t) for t in LOGSUMS)
    weight, least, rest = take_logsums([(0.7, od), (0.7, dp), (-999.0, od < -100)], N, 2)
    assert weight.tolist() == [[0.7, 0.7]] * N
    assert least.tolist() == [-100.0, -np.inf]
    assert all(t.table is None and t.w == 0 for _, value in rest for t in value.terms)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Examples over every zone, by asim_core's own code and by the compiled loops: MTC's with shadow prices, ARC's with
    its day_state.yaml, whose stop formulas need both ends of the way, and MTC extended, with disaggregate accessibility
    and formulas that pandas evaluates."""
    folder = tmp_path_factory.mktemp("every_zone")

    def run(name, examples, settings, day, sample):
        w = folder / name
        w.mkdir()
        models = yaml.safe_load((EXAMPLES / examples[0] / "configs" / "settings.yaml").read_text(encoding="utf-8"))[
            "models"
        ]
        models = models[: models.index("trip_destination") + 1] + ["write_tables"]
        (w / "settings.yaml").write_text(
            yaml.safe_dump(
                {
                    "inherit_settings": True,
                    "households_sample_size": sample,
                    "multiprocess": False,
                    "models": models,
                    **settings,
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        given = yaml.safe_load(day.read_text(encoding="utf-8"))
        given.pop("VEHICLES", None)  # (the car steps come after these)
        (w / "day_state.yaml").write_text(yaml.safe_dump(given, sort_keys=False), encoding="utf-8")
        folders = [x for e in examples for x in ("-c", str(EXAMPLES / e / "configs"))]
        folders += ["-d", str(EXAMPLES / examples[-1] / "data")]
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "asim_core",
                "run",
                "-w",
                str(w),
                "-c",
                str(w),
                *folders,
                "-o",
                str(w / "out"),
            ],
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        return {t: pd.read_csv(w / "out" / f"final_{t}.csv", low_memory=False) for t in ("persons", "tours", "trips")}

    pytest.importorskip("numba")
    prices, as_1x = {"use_shadow_pricing": True}, HERE / "as_1x" / "day_state.yaml"
    with ThreadPoolExecutor(2) as pool:
        jobs = {
            (examples[0], how): pool.submit(run, f"{examples[0]}_{how}", examples, {**settings, **extra}, day, sample)
            for examples, extra, day, sample in (
                (["prototype_mtc"], prices, as_1x, 0),  # (shadow prices need everyone)
                (["prototype_arc"], {}, DOCS / "day_state_arc.yaml", 2000),
                (["prototype_mtc_extended", "prototype_mtc"], {}, as_1x, 500),
            )
            for how, settings in (("own", OVER_EVERY_ZONE), ("compiled", COMPILED))
        }
        return {name: job.result() for name, job in jobs.items()}


@pytest.mark.parametrize("example", ["prototype_mtc", "prototype_arc", "prototype_mtc_extended"])
def test_a_run_chooses_the_same_zones_as_asim_cores_own_code(runs, example):
    own, compiled = runs[example, "own"], runs[example, "compiled"]
    for table in own:
        logsums = [c for c in own[table] if c.endswith("logsum")]
        pd.testing.assert_frame_equal(compiled[table].drop(columns=logsums), own[table].drop(columns=logsums))
        for c in logsums:
            np.testing.assert_allclose(compiled[table][c], own[table][c], rtol=1e-5, atol=1e-5)
    assert own["trips"].destination_logsum.notna().sum() > 500


def test_what_it_cant_do_stops_with_a_message():
    from asim_core.sampling import sample_plan

    with pytest.raises(ValueError, match="disable_destination_sampling"):
        sample_plan({"destination_kernel": True}, {"SAMPLE_SIZE": 30}, "trip_destination.yaml")
    with pytest.raises(ValueError, match="use_explicit_error_terms"):
        sample_plan({**COMPILED, "use_explicit_error_terms": True}, {"SAMPLE_SIZE": 30}, "trip_destination.yaml")
