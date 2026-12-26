"""The search for coefficients (search/): rules it out, or finds it, on a model small enough to know the answer."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from asim_core import cli
from asim_core.search import read_search_settings
from asim_core.search import orchestrator as search
from asim_core.search.combinations import _Resets, limits, try_out
from asim_core.search.narrowing import Narrowing
from asim_core.search.settings import SearchConfig
from asim_core.sensitivity.inputs import Model, set_defaults

MTC = Path(__file__).resolve().parents[2] / "activitysim" / "examples" / "prototype_mtc"
TIME, COST = 0.6, 1.8  # the answer: what the model's coefficients have to be multiplied by


def _raw(**more) -> dict:
    """Two modes and a walk: which times and costs matter how much, from how people respond."""
    return {
        "enable": True,
        "runs": {"rounds": 3, "combinations": 12, "at_once": 2},
        "coefficients": {n: {"min": 0.3, "max": 3, "address": {"file": "c.csv", "row": n}} for n in ("time", "cost")},
        "constants": {"bus": {"moves": "bus trips", "address": {"file": "c.csv", "row": "bus_*"}}},
        "changes": {"fare": {"address": {"file": "m.yaml", "setting": "CONSTANTS.fare"}},
                    "bus time": {"address": {"file": "m.yaml", "setting": "CONSTANTS.bus_time"}}},
        "outputs": {"bus trips": {"address": "trips.bus.mean()"}, "bus trips, long": {"address": "trips.long.mean()"}},
        "today": {"bus trips": {"value": 0.2, "within": 0.002}},
        "expect": [], **more}


class Small:
    """In place of the runs: a logit model of 4,000 trips, bus or car."""

    def __init__(self, config: SearchConfig, model: Model):
        self.config = config.as_inputs(model)
        set_defaults(model, self.config)
        rng = np.random.default_rng(1)
        self.minutes, self.fares, self.taste = rng.uniform(5, 60, 4000), rng.uniform(0.5, 1.5, 4000), rng.logistic(
            size=4000)
        self.count = 0

    def bus(self, v: dict) -> np.ndarray:
        utility = -0.05 * v["time"] * v["bus time"] * self.minutes - 0.5 * v["cost"] * v["fare"] * self.fares
        return 1 / (1 + np.exp(-(1 + v["bus"] + utility)))

    def measure(self, v: dict) -> dict:
        self.count += 1
        p = self.bus(v)
        return {"values": {"bus trips": p.mean(), "bus trips, long": p[self.minutes > 40].mean()},
                "folder": f"{self.count}", "problem": ""}


@pytest.fixture
def files(tmp_path):
    (tmp_path / "settings.yaml").write_text("models: [a, b]\n")
    (tmp_path / "m.yaml").write_text("CONSTANTS:\n  fare: 1.0\n  bus_time: 1.0\n")
    (tmp_path / "c.csv").write_text("coefficient_name,value\ntime,-0.05\ncost,-0.5\nbus_a,1\nbus_b,0.5\n# bus_c,2\n")
    return Model([tmp_path], [tmp_path])


def _truth(files) -> dict:
    """What the right coefficients give, with the constant that matches today."""
    small = Small(SearchConfig.model_validate(_raw(expect=[_expect("fare", -0.5, 0.1)])), files)
    v = {"time": TIME, "cost": COST, "fare": 1.0, "bus time": 1.0}
    low, high = -10.0, 10.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if small.bus({**v, "bus": middle}).mean() < 0.2 else (low, middle)
    v["bus"] = middle

    def size(name):
        return np.log(small.bus({**v, name: 1.1}).mean() / small.bus(v).mean()) / np.log(1.1)

    return {"fare": size("fare"), "bus time": size("bus time"), "long": small.measure(v)["values"]["bus trips, long"]}


def _expect(when: str, size: float, wide: float) -> dict:
    return {"when": when, "then": "bus trips", "goes": "down", "elasticity": [size - wide, size + wide]}


def _search(config: SearchConfig, files, folder) -> tuple[list, pd.DataFrame | None]:
    tried = search._rounds(config, Small(config, files), folder)
    left = folder / "left.csv"
    return tried, pd.read_csv(left).set_index("coefficient") if left.exists() else None


def test_two_rules_find_two_coefficients(files, tmp_path):
    t = _truth(files)
    config = SearchConfig.model_validate(_raw(expect=[_expect("fare", t["fare"], 0.03),
                                                      _expect("bus time", t["bus time"], 0.03)]))
    tried, left = _search(config, files, tmp_path)
    for name, answer in (("time", TIME), ("cost", COST)):
        assert left["from"][name] < answer < left["to"][name]
        assert left["to"][name] / left["from"][name] < 1.4  # it began as a factor of 10
    versions = pd.read_csv(tmp_path / "versions.csv")
    assert len(versions) >= 5 and versions.distance_from_the_models.is_monotonic_increasing
    assert sum(c.matches for c in tried) == len(tried) == 36
    # later rounds know where the constants go
    assert np.mean([c.resets for c in tried[24:]]) < np.mean([c.resets for c in tried[:12]])


def test_a_rule_that_doesnt_say_enough_leaves_a_range(files, tmp_path):
    """Only what a fare does: that is the cost coefficient's, so the time coefficient's range stays wide."""
    t = _truth(files)
    config = SearchConfig.model_validate(_raw(expect=[_expect("fare", t["fare"], 0.03)]))
    _, left = _search(config, files, tmp_path)
    assert left["from"]["cost"] < COST < left["to"]["cost"] and left["from"]["time"] < TIME < left["to"]["time"]
    assert left["to"]["time"] / left["from"]["time"] > 5


def test_what_the_model_gives_today_can_say_it_too(files, tmp_path):
    t = _truth(files)
    raw = _raw(expect=[_expect("fare", t["fare"], 0.03)])
    raw["today"]["bus trips, long"] = {"value": float(t["long"]), "within": 0.004}
    _, left = _search(SearchConfig.model_validate(raw), files, tmp_path)
    assert left["from"]["time"] < TIME < left["to"]["time"] and left["to"]["time"] / left["from"]["time"] < 2


def test_nothing_fits(files, tmp_path, caplog):
    config = SearchConfig.model_validate(_raw(expect=[_expect("fare", -5, 0.1)]))
    with caplog.at_level("INFO", logger="asim_core"):
        tried, _ = _search(config, files, tmp_path)
    assert len(tried) == 12  # no second round
    assert "nothing is left" in caplog.text and "and 0 of 12 met it" in caplog.text
    assert pd.read_csv(tmp_path / "versions.csv").empty


def test_a_direction_without_a_size(files):
    config = SearchConfig.model_validate(_raw(expect=[{"when": "fare", "then": "bus trips", "goes": "up"}]))
    (limit,) = limits(config)
    c = try_out(config, Small(config, files), {"time": 1.0, "cost": 1.0}, {"bus": 0.0})
    assert c.matches and c.today["bus trips"] == pytest.approx(0.2, abs=0.002)
    assert not limit.holds(c.measured["bus trips with fare"]) and str(limit) == "above 0"


def test_a_coefficient_can_change_sign(files, tmp_path):
    """The model has a bus time that draws people in, so the rule can only be met below 0."""
    (tmp_path / "c.csv").write_text("coefficient_name,value\ntime,0.5\ncost,-0.5\nbus_a,1\nbus_b,0.5\n")
    raw = _raw(expect=[{"when": "bus time", "then": "bus trips", "goes": "down"}])
    raw["coefficients"] = {"time": {"min": -2, "max": 2, "address": {"file": "c.csv", "row": "time", "change": "set"}},
                           "cost": {**raw["coefficients"]["cost"], "min": 0.9, "max": 1.1}}
    raw["changes"]["bus time"]["times"] = 2
    # in Small, a time coefficient below 0 is one that draws people in
    tried, left = _search(SearchConfig.model_validate(raw), files, tmp_path)
    assert left["start_from"]["time"] == -2 and left["from"]["time"] == pytest.approx(0, abs=0.1)
    assert left["to"]["time"] > 1.9 and "time x cost" not in left.index
    fits = [c.coefficients["time"] > 0 for c in tried if c.measured["bus trips with bus time"] < 0]
    assert fits and all(fits)
    first = pd.read_csv(tmp_path / "versions.csv").iloc[0]  # how far from the model's, as shares of the ranges
    assert first.distance_from_the_models == pytest.approx(np.hypot((first.time - 0.5) / 4,
                                                                    np.log(first.cost) / np.log(1.1 / 0.9)))


def test_the_size_of_a_response_is_between_today_and_the_change(files):
    raw = _raw(expect=[_expect("fare", -0.5, 0.1)])
    raw["changes"]["fare"]["times"] = 3
    config = SearchConfig.model_validate(raw)
    small = Small(config, files)
    c = try_out(config, small, {"time": 1.0, "cost": 1.0}, {"bus": 0.0})
    v = {"time": 1.0, "cost": 1.0, "fare": 1.0, "bus time": 1.0, **c.constants}
    ratio = small.bus({**v, "fare": 3.0}).mean() / small.bus(v).mean()
    assert c.measured["bus trips with fare"] == pytest.approx(np.log(ratio) / np.log(3))


def test_a_rule_at_several_sizes_of_change(files):
    """A response that turns around halfway fails, though from today to the largest change it is right."""
    raw = _raw(expect=[_expect("fare", -0.5, 10)])
    raw["changes"]["fare"]["times"] = [4, 1.5, 2]
    config = SearchConfig.model_validate(raw)

    class TurnsAround(Small):
        def bus(self, v):
            return super().bus({**v, "fare": {4.0: 1.8}.get(v["fare"], v["fare"])})

    asked = limits(config)
    assert [limit.name.removeprefix("bus trips with fare ") for limit in asked] == [
        "x1.5", "x2", "x4", "x1.5 to x2", "x2 to x4"]
    assert [str(limit) for limit in asked[-2:]] == ["below 0", "below 0"]
    at = {"time": 1.0, "cost": 1.0}, {"bus": 0.0}
    c, turns = try_out(config, Small(config, files), *at), try_out(config, TurnsAround(config, files), *at)
    assert all(limit.holds(c.measured[limit.name]) for limit in asked)
    assert [limit.name for limit in asked if not limit.holds(turns.measured[limit.name])] == [
        "bus trips with fare x2 to x4"]
    assert search.number_of_runs(config) == 3 * 12 * (1 + 5 + 3)


def test_the_limits_can_leave_out_what_the_model_has(files, tmp_path):
    """Today's coefficient has the wrong sign: only what is below 0 is searched."""
    (tmp_path / "c.csv").write_text("coefficient_name,value\ntime,-0.05\ncost,0.5\nbus_a,1\nbus_b,0.5\n")
    raw = _raw(expect=[_expect("fare", -0.5, 0.1)])
    raw["coefficients"]["cost"] = {"min": -3, "max": -0.1,
                                   "address": {"file": "c.csv", "row": "cost", "change": "set"}}
    config = SearchConfig.model_validate(raw)
    inputs = config.as_inputs(files)
    set_defaults(files, inputs)
    assert inputs.inputs["cost"].default == 0.5
    assert Narrowing(config, limits(config)).ranges.low[1] == -3


def test_shares_of_different_wholes_are_reset_in_groups():
    """Two groups of people, each with its own three modes: the shares add up to more than 1."""
    wanted = {"work bus": 0.3, "work walk": 0.2, "school bus": 0.5, "school walk": 0.4}
    raw = _raw(expect=[_expect("fare", -0.5, 0.1)], outputs={n: {"address": "x"} for n in [*wanted, "bus trips"]},
               today={n: {"value": v, "within": 0.001} for n, v in wanted.items()})
    raw["constants"] = {f"{n} constant": {"moves": n, "group": n.split()[0], "address": {"file": "c.csv", "row": n}}
                        for n in wanted}
    config = SearchConfig.model_validate(raw)
    constants, resets = {n: 0.0 for n in config.constants}, _Resets(config)
    values = {}
    for group in ("work", "school"):  # all shares the same to begin with
        values |= {f"{group} bus": 1 / 3, f"{group} walk": 1 / 3}
    constants = resets.next(constants, values)
    for group in ("work", "school"):  # a logit model of people who are alike needs one step
        u = {m: np.exp(constants[f"{group} {m} constant"]) for m in ("bus", "walk")}
        for m in u:
            assert u[m] / (1 + sum(u.values())) == pytest.approx(wanted[f"{group} {m}"], abs=1e-3)
    for c in raw["constants"].values():
        del c["group"]
    with pytest.raises(ValueError, match="add up to 1 or more"):
        SearchConfig.model_validate(raw)


def test_no_combination_is_ruled_out_without_a_meta_model(files):
    config = SearchConfig.model_validate(_raw(expect=[_expect("fare", -0.5, 0.1)]))
    n = Narrowing(config, limits(config))
    n.learn([])
    assert n.left().share == 1
    assert n.constants([], [{"time": 1.0, "cost": 1.0}]) == [{"bus": 0.0}]


class _Straight:
    """In place of a meta-model: the share of the way along one coefficient's range."""

    def __init__(self, k: int):
        self.k = k

    def with_error(self, points):
        return points[:, self.k], np.full(len(points), 0.001)


def test_what_is_left_is_found_however_little_it_is():
    """Eight coefficients, each right in a twentieth of its range: no point drawn at random is right in all."""
    names = [f"c{k}" for k in range(8)]
    config = SearchConfig.model_validate(_raw(
        coefficients={n: {"min": 0.5, "max": 2, "address": {"file": "c.csv", "row": n}} for n in names}, constants={},
        outputs={f"o{n}": {"address": n} for n in names},
        today={f"o{n}": {"value": 0.4, "within": 0.025} for n in names}))
    n = Narrowing(config, limits(config))
    n.formulas = {f"o{name}": _Straight(k) for k, name in enumerate(names)}
    left = n.left()
    assert len(left.points) >= 1000 and (np.abs(left.points - 0.4) <= 0.028 + 1e-9).all()
    assert np.log10(left.share) == pytest.approx(8 * np.log10(0.056), abs=0.5)
    assert (left.points.std(axis=0) > 0.01).all()  # all of it, not one corner

    n.formulas["oc1"] = n.formulas["oc0"]  # one coefficient, asked for two things that can't both be
    n.limits[1].low, n.limits[1].high = 0.6, 0.65
    assert not len(n.left().points)


def test_the_start_is_checked_with_everything_moved(files):
    """Each coefficient as far as the search can take it."""
    raw = _raw(expect=[_expect("fare", -0.5, 0.1)])
    raw["coefficients"]["time"]["min"] = 0.1
    raw["coefficients"]["cost"] = {"min": -0.6, "max": 0.1,
                                   "address": {"file": "c.csv", "row": "cost", "change": "set"}}
    config = SearchConfig.model_validate(raw)
    inputs = config.as_inputs(files)
    set_defaults(files, inputs)
    assert search._moved(config, inputs) == {"time": 0.1, "cost": 0.1, "bus": 1, "fare": 1, "bus time": 1}


def test_a_pattern_stands_for_several_rows(files):
    config = SearchConfig.model_validate(_raw(expect=[_expect("fare", -0.5, 0.1)])).as_inputs(files)
    assert [a.row for a in config.inputs["bus"].address] == ["bus_a", "bus_b"]
    assert {a.change for a in config.inputs["bus"].address} == {"add"}
    assert config.inputs["time"].address[0].change == "multiply" and config.inputs["fare"].address[0].change == "set"


@pytest.mark.parametrize(("change", "says"), [
    ({}, "nothing to judge the coefficients by"),
    ({"coefficients": {}}, "at least one of coefficients"),
    ({"coefficients": {"time": {"min": 2, "max": 3, "address": {"file": "c.csv", "row": "time"}}}}, "include 1"),
    ({"coefficients": {"time": {"min": -2, "max": 3, "address": {"file": "c.csv", "row": "time"}}}}, "change: set"),
    ({"changes": {"fare": {"times": 1, "address": {"file": "m.yaml", "setting": "x"}}}}, "1 changes nothing"),
    ({"changes": {"fare": {"times": [0.5, 2], "address": {"file": "m.yaml", "setting": "x"}}}}, "away from today"),
    ({"expect": [_expect("fares", -0.5, 0.1)]}, "there is no fares in changes"),
    ({"expect": [_expect("fare", -0.5, 0.1)], "today": {}}, "bus moves bus trips, which has no value in today"),
    ({"expect": [_expect("fare", -0.5, 0.1)], "today": {"bus trips": {"value": 12, "within": 1}}}, "has to be a share"),
    ({"expect": [_expect("fare", -0.5, 0.1)], "today": {"trams": {"value": 0.1, "within": 0.1}}}, "no output trams"),
])
def test_a_mistake_in_search_yaml_is_named(tmp_path, change, says):
    (tmp_path / "search.yaml").write_text(yaml.safe_dump(_raw(**change)))
    with pytest.raises(RuntimeError, match=says):
        read_search_settings([tmp_path])


def test_it_is_off_without_its_file(tmp_path):
    assert read_search_settings([tmp_path]) is None
    (tmp_path / "search.yaml").write_text("enable: False\n")
    assert read_search_settings([tmp_path]) is None


def test_check_and_verify_know_of_it(files, tmp_path, capsys):
    spec = _raw(expect=[_expect("fare", -0.5, 0.1)])
    (tmp_path / "search.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    line = ["-c", str(tmp_path), "-d", str(tmp_path)]
    assert cli.main(["check", *line]) == 1
    assert "The search (search.yaml) can't run" in capsys.readouterr().out  # it has no final tables
    (tmp_path / "settings.yaml").write_text("models: [a, b]\noutput_tables: {h5_store: False, tables: [trips]}\n")
    cli.main(["check", *line])
    assert "The search (search.yaml) is on: up to 252 runs of the model, to find time, cost" in capsys.readouterr().out
    assert cli.main(["verify", *line, "-o", str(tmp_path / "out")]) == 2
    assert "search.yaml is on" in capsys.readouterr().err
    (tmp_path / "sensitivity.yaml").write_text("enable: True\n")
    with pytest.raises(SystemExit, match="sensitivity.yaml is on too: do one at a time"):
        cli.main(["run", *line, "-o", str(tmp_path / "out")])


def test_the_run_command_searches(tmp_path, monkeypatch):
    """The MTC example, 100 households: two combinations at once, from a checkpoint, and again from what is there."""
    configs = tmp_path / "configs"
    configs.mkdir()
    tour = "tour_mode_choice_coefficients.csv"
    spec = {
        "enable": True, "settings": {"households_sample_size": 100},
        "runs": {"rounds": 1, "combinations": 4, "resets": 1, "at_once": 2, "start_after": "compute_accessibility"},
        "coefficients": {"time": {"min": 0.5, "max": 2, "address": {"file": tour, "row": "coef_ivt_*"}}},
        "constants": {"walk": {"moves": "walk tours", "address": {"file": tour, "row": "walk_ASC_*"}}},
        "changes": {"cost of driving": {"address": [
            {"file": f"{m}_mode_choice.yaml", "setting": "CONSTANTS.costPerMile"} for m in ("tour", "trip")]},
                    "jobs": {"times": 2, "address": {"file": "land_use.csv", "column": "TOTEMP"}}},
        "outputs": {"all jobs": {"address": "land_use.TOTEMP.sum()"},
                    "walk tours": {"address": 'tours.tour_mode.eq("WALK").mean()'},
                    "car": {"address": 'trips.trip_mode.str.contains("DRIVEALONE|SHARED").mean()'}},
        "today": {"walk tours": {"value": 0.2, "within": 0.2}},
        "expect": [{"when": w, "then": "car", "goes": "not up"} for w in ("cost of driving", "jobs")]}
    (configs / "search.yaml").write_text(yaml.safe_dump(spec))
    line = ["run", "-c", str(configs), "-c", str(MTC / "configs"), "-d", str(MTC / "data"), "-o", str(tmp_path / "out")]
    monkeypatch.setattr("sys.argv", ["asim_core", *line])
    monkeypatch.setattr("sys.orig_argv", [sys.executable, "-m", "asim_core", *line])
    assert cli.main(line) == 0
    found = tmp_path / "out" / "search"
    table = pd.read_csv(found / "combinations.csv")
    assert len(table) == 4 and table.problem.isna().all() and table["car with cost of driving"].notna().all()
    first = table.iloc[0]
    with open(found / "runs" / first.folder / "configs" / tour, newline="") as f:
        written = {r[0]: r[1] for r in csv.reader(f)}
    assert float(written["coef_ivt_work"]) == pytest.approx(-0.0134 * first.time)
    log = (found / "runs" / first.folder / "run.log").read_text()
    assert "resuming after compute_accessibility" in log and "school_location: done" in log
    # the first step reads the jobs, and it comes before the one that the runs start after
    jobs = [json.loads(p.read_text())["values"]["all jobs"] for p in (found / "runs").rglob("outputs.json")]
    assert set(np.array(jobs) / min(jobs)) == {1, 2}
    assert {p.name for p in (found / "start").iterdir()} == {"0", "1", "2", "check"}
    checked = (found / "start" / "check" / "run.log").stat().st_mtime_ns
    before = {p: p.stat().st_mtime_ns for p in (found / "runs").rglob("outputs.json")}
    assert cli.main(line) == 0  # nothing left to do
    assert before == {p: p.stat().st_mtime_ns for p in (found / "runs").rglob("outputs.json")}
    assert checked == (found / "start" / "check" / "run.log").stat().st_mtime_ns
    # people choose a school by how they would travel there, so these coefficients matter before tours have a mode
    spec["runs"]["start_after"] = "workplace_location"
    (configs / "search.yaml").write_text(yaml.safe_dump(spec))
    with pytest.raises(SystemExit, match="workplace_location is too late.* in school_location already .on persons.sch"):
        cli.main(line)
    assert before == {p: p.stat().st_mtime_ns for p in (found / "runs").rglob("outputs.json")}  # it ran none
