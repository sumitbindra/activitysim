"""what_if (asim_core/what_if): many runs of a model with different inputs, and the report.

The model here is a small stand-in script with ActivitySim's command line, so these take seconds.
"""

import contextlib
import dataclasses
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

FOLDER = Path(__file__).parents[1] / "what_if"
sys.path.insert(0, str(FOLDER / "src"))

from what_if import changes, check, entries, explore, measures, report  # noqa: E402
from what_if import scope as scopes  # noqa: E402
from what_if.__main__ import main  # noqa: E402

tables = pytest.importorskip("tables")
needs_emat = pytest.mark.skipif(not explore.installed(), reason="needs TMIP-EMAT")

# cars rise with jobs, fall with the cost, and depend on the skims and one coefficient; more than 14 stops it
MODEL = """
import argparse, pathlib, sys
import pandas as pd, tables, yaml
p = argparse.ArgumentParser(); p.add_argument("do")
for k in "cd": p.add_argument("-" + k, action="append")
p.add_argument("-o"); a = p.parse_args()
def first(folders, name): return next(pathlib.Path(f) / name for f in folders if (pathlib.Path(f) / name).exists())
settings = {}
for c in reversed([pathlib.Path(c) for c in a.c]):
    if (c / "settings.yaml").exists(): settings |= yaml.safe_load((c / "settings.yaml").read_text())
cost = yaml.safe_load(first(a.c, "mode.yaml").read_text())["CONSTANTS"]["cost"]
b = pd.read_csv(first(a.c, "cars_coefficients.csv"), comment="#").set_index("coefficient_name").value["b"]
jobs = pd.read_csv(first(a.d, "land_use.csv")).jobs
with tables.open_file(str(first(a.d, "skims.omx"))) as f: wait = f.root.data.WAIT__AM[:].mean()
cars = jobs.mean() / 10 - cost / 10 + b + wait
if cars > 14: sys.exit("too many cars")
n = settings["households_sample_size"]
out = pathlib.Path(a.o)
pd.DataFrame({"household_id": range(n), "cars": cars, "kind": ["a"] * (n - 1) + ["b" if cost < 20 else "a"]}).to_csv(out / "final_households.csv", index=False)
pd.DataFrame({"tour_id": range(3), "cost": cost, "wait": wait}).to_csv(out / "final_tours.csv", index=False)
pd.DataFrame({"trip_id": [1, 2], "origin": [10, 20], "destination": [20, 30], "period": ["AM", "PM"]}).to_csv(out / "final_trips.csv", index=False)
"""


def write_omx(path, zones=(10, 20, 30), more=()):
    with tables.open_file(str(path), "w") as f:
        data, lookup = f.create_group("/", "data"), f.create_group("/", "lookup")
        for n, k in (("WAIT__AM", 1.0), ("WAIT__PM", 2.0), ("FARE__AM", 5.0), *((m, 1.0) for m in more)):
            f.create_carray(data, n, obj=np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], "f4") * k)
        f.create_array(lookup, "TAZ", obj=np.array(zones))


@pytest.fixture
def model(tmp_path):
    """A model's folder: two config folders (the first inherits), data, and the stand-in script."""
    for d in ("over", "configs", "data"):
        (tmp_path / d).mkdir()
    (tmp_path / "model.py").write_text(MODEL)
    (tmp_path / "over/settings.yaml").write_text("inherit_settings: True\nhouseholds_sample_size: 10\n")
    (tmp_path / "configs/settings.yaml").write_text(
        "households_sample_size: 4\ninput_table_list:\n  - {tablename: land_use, filename: land_use.csv}\ntaz_skims: skims*.omx\nseed: 1\n"
    )
    (tmp_path / "configs/mode.yaml").write_text("CONSTANTS:\n  cost: 18.5   # cents\n  name: x\n  toll: True\n")
    (tmp_path / "configs/cars_coefficients.csv").write_text(
        'coefficient_name,value,constrain\n# a note, with commas,,,\nb,0.5,F\n"c, d",1,F\n'
    )
    (tmp_path / "configs/mode.csv").write_text(
        "Label,Description,Expression,car\n#,cost section,,\nutil_fuel,Fuel price,@cost * odt_skims['WAIT'],b\n"
        "util_old,Empty offices,@df.jobs + df.zone_id,b\n"
    )
    (tmp_path / "data/land_use.csv").write_text("TAZ,jobs,code\n10,100,007\n20,50,008\n30,,009\n")
    (tmp_path / "data/spare.csv").write_text("TAZ,jobs\n10,1\n")
    write_omx(tmp_path / "data/skims.omx")
    return tmp_path


def scope_text(**more):
    text = {
        "scope": {"name": "Test <model>", "desc": "a test"},
        "model": {"command": f"{sys.executable} model.py run -c over -c configs -d data"},
        "runs": {"one_at_a_time": 3, "together": 0, "at_once": 2},
        "inputs": {
            "cost": {
                "ptype": "uncertainty",
                "dtype": "float",
                "min": 10,
                "max": 30,
                "address": {"file": "mode.yaml", "setting": "CONSTANTS.cost"},
            },
            "jobs": {"ptype": "lever", "min": 0.5, "max": 2, "address": {"file": "land_use.csv", "column": "jobs"}},
            "seed": {
                "ptype": "uncertainty",
                "dtype": "int",
                "min": 1,
                "max": 5,
                "address": {"file": "settings.yaml", "setting": "seed"},
            },
        },
        "outputs": {
            "cars": {"kind": "info", "address": "households.cars.mean()"},
            "sort": {"kind": "info", "address": "households.kind.value_counts(normalize=True)"},
        },
    }
    return {**text, **more, "runs": {**text["runs"], **more.get("runs", {})}}


def save(model, text, name="s.yaml"):
    path = model / name
    path.write_text(yaml.safe_dump(text, sort_keys=False))
    return path


def loaded(model, text):
    s = scopes.read(save(model, text))
    changes.set_defaults(s)
    return s


def digests(model):
    return {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for d in ("over", "configs", "data")
        for p in (model / d).iterdir()
        if p.is_file()
    }


def what_if(*args, stdin=""):
    """The command line, in this process: starting EMAT anew each time would take most of the time."""
    out, err, before = io.StringIO(), io.StringIO(), sys.stdin
    sys.stdin = io.StringIO(stdin)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([str(a) for a in args])
    finally:
        sys.stdin = before
    return subprocess.CompletedProcess(args, code, out.getvalue(), err.getvalue())


# --- the scope file ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change, says",
    [
        ({"inputs": None}, "has no inputs yet"),
        ({"outputs": {}}, "'outputs' is missing or empty"),
        ({"extra": 1}, "unknown extra"),
        ({"model": {"command": "x run -c nowhere"}}, "no folder"),
        ({"model": {"settings": {}, "command": ""}}, "needs command"),
        ({"runs": {"together": 0, "one_at_a_time": 0}}, "nothing to run"),
        ({"runs": {"one_at_a_time": 1}}, "2 or more"),
        ({"runs": {"together": "many"}}, "whole number"),
        ({"outputs": {"cars": {"kind": "info"}}}, "needs an address"),
        ({"outputs": {"cost": {"address": "1"}}}, "an input and an output"),
        ({"outputs": {"kind": {"address": "1"}}}, "give it another"),
        ({"what_leads_to": ["cars"]}, "an output, < or >, and a number"),
        ({"what_leads_to": ["cars > many"]}, "an output, < or >, and a number"),
        ({"what_leads_to": ["car > 3"]}, "no output car .there are: cars, sort"),
    ],
)
def test_mistakes_in_the_file(model, change, says):
    with pytest.raises(scopes.ScopeError, match=says):
        scopes.read(save(model, scope_text(**change)))


@pytest.mark.parametrize(
    "given, says",
    [
        ({"ptype": "x"}, "ptype must be"),
        ({"min": 30, "max": 10}, "min below max"),
        ({"corr": {"jobs": 2}}, "from -1 to 1"),
        ({"corr": {"rain": 0.5}}, "no other input rain"),
        ({"dtype": "cat"}, "needs values"),
        ({"default": 7}, "default is 7, but the model has 18.5"),
        ({"address": {"setting": "CONSTANTS.cost"}}, "starts with file"),
        ({"address": {"file": "mode.yaml"}}, "one of setting, row, column or matrix"),
        ({"address": {"file": "mode.yaml", "setting": "CONSTANTS.price"}}, "has no setting CONSTANTS.price"),
        ({"address": {"file": "none.yaml", "setting": "a"}}, "no file none.yaml"),
        ({"address": {"file": "mode.yaml", "setting": "CONSTANTS.name"}}, "not a number"),
        ({"address": {"file": "mode.yaml", "setting": "CONSTANTS.cost", "where": "x"}}, "has no where"),
        ({"address": {"file": "mode.yaml", "setting": "CONSTANTS.cost", "change": "double"}}, "change must be one of"),
        ({"address": {"file": "cars_coefficients.csv", "row": "z"}}, "0 rows that start with z"),
        ({"address": {"file": "land_use.csv", "column": "homes"}}, "no column homes"),
        ({"address": {"file": "land_use.csv", "column": "jobs", "where": "TAZ > 99"}}, "no row"),
        ({"address": {"file": "land_use.csv", "column": "jobs", "change": "set"}}, "not set"),
        ({"address": {"file": "spare.csv", "column": "jobs"}}, "doesn't read it"),
        ({"address": {"file": "settings.yaml", "setting": "households_sample_size"}}, "under model: settings too"),
        (
            {"address": {"file": "skims.omx", "matrix": "WAITS__*"}},
            "no matrix fits WAITS__. .there are 3, such as WAIT__",
        ),
        ({"min": 19}, "today's value, 18.5, is outside 19 to 30"),
        ({"address": {"file": "skims.omx", "matrix": "WAIT__*", "change": "add"}}, "multiplied or divided"),
        (
            {
                "address": [
                    {"file": "mode.yaml", "setting": "CONSTANTS.cost"},
                    {"file": "settings.yaml", "setting": "seed"},
                ]
            },
            "different values today",
        ),
    ],
)
def test_mistakes_in_an_input(model, given, says):
    text = scope_text()
    text["model"]["settings"] = {"households_sample_size": 5}
    text["inputs"]["cost"] |= given
    with pytest.raises(scopes.ScopeError, match=says):
        loaded(model, text)


def test_a_file_that_is_not_yaml(model):
    """The scope file: say where. One in the model's folder that the model never reads: leave it out."""
    (model / "configs/template.yaml").write_text("filename: %hh_file%\n")
    path = save(model, {**scope_text(), "inputs": {}})
    assert what_if("add", path, "fuel", "--pick", "1").returncode == 0
    assert check.warnings(scopes.read(path)) == []
    path.write_text("scope:\n    name: x\n\toops: 1\n")
    for did in (what_if("check", path), what_if("add", path, "fuel", "--pick", "1")):
        assert did.returncode == 2 and "s.yaml, line 3: not valid YAML" in did.stderr


def test_a_result_to_explain(model):
    asked = ["cars > 3", "cars<=1.5e1", {"sort": "a > 0.5"}, "sort: b >= -1"]
    s = scopes.read(save(model, scope_text(what_leads_to=asked)))
    assert list(map(str, s.questions)) == ["cars > 3", "cars <= 15", "sort: a > 0.5", "sort: b >= -1"]
    assert s.questions[1].yes(pd.Series([14, 15, 16])).tolist() == [True, True, False]


def test_a_sample_given_twice(model):
    text = scope_text()
    text["model"] |= {"settings": {"households_sample_size": 5}}
    text["model"]["command"] += " --households_sample_size 9"
    with pytest.raises(scopes.ScopeError, match="give it once"):
        loaded(model, text)


def test_command_folders(model):
    c = scopes.Command.parse(
        "activitysim run -w sub -c ../over --config=../configs -m 2 -e ext -o old", _made(model / "sub", model).parent
    )
    assert (c.start, c.folder) == (["activitysim", "run", "-m", "2", "-e", "ext"], (model / "sub").resolve())
    assert c.line(c.configs, c.data, Path("/o"))[-8:] == [
        "-c",
        str(model / "over"),
        "-c",
        str(model / "configs"),
        "-d",
        str(model / "sub/data"),
        "-o",
        "/o",
    ]


def _made(folder, model):
    (folder / "data").mkdir(parents=True)
    return folder


# --- the plan ------------------------------------------------------------------------------------


def test_plan(model):
    s = loaded(model, scope_text())
    assert [i.default for i in s.inputs] == [18.5, 1, 1]
    p = scopes.plan(s, pd.DataFrame({"cost": [11.0, 12.0], "jobs": [1.0, 1.0], "seed": [1, 1]}))
    assert p.iloc[0].tolist() == ["today", "", 18.5, 1, 1]
    one = p[p.kind == "one"]
    assert one[one.input == "cost"].cost.tolist() == [10, 20, 30] and set(one[one.input == "cost"].jobs) == {1}
    assert one[one.input == "seed"].seed.tolist() == [3, 5]  # 1 is today's
    assert p[p.kind == "together"].cost.tolist() == [11, 12]


def test_categories_and_yes_no(model):
    text = scope_text(runs={"one_at_a_time": 4})
    text["inputs"] = {
        "toll": {"ptype": "lever", "dtype": "bool", "address": {"file": "mode.yaml", "setting": "CONSTANTS.toll"}},
        "name": {
            "ptype": "lever",
            "dtype": "cat",
            "values": ["x", "y", "z"],
            "address": {"file": "mode.yaml", "setting": "CONSTANTS.name"},
        },
    }
    p = scopes.plan(loaded(model, text))
    assert p[p.kind == "one"][["toll", "name"]].values.tolist() == [[False, "x"], [True, "y"], [True, "z"]]


# --- changing the inputs -------------------------------------------------------------------------


@pytest.mark.parametrize("links", ["symbolic", "hard", "none"])  # Windows often has only the other two
def test_each_kind_of_change(model, tmp_path, monkeypatch, links):
    def refuse(*a, **k):
        raise OSError

    for name in {"symbolic": [], "hard": ["symlink"], "none": ["symlink", "link"]}[links]:
        monkeypatch.setattr(changes.os, name, refuse)
    (model / "data/sub").mkdir()
    before = digests(model)
    text = scope_text()
    text["inputs"] = {
        "cost": {
            "ptype": "lever",
            "min": 1,
            "max": 2,
            "address": {"file": "mode.yaml", "setting": "CONSTANTS.cost", "change": "multiply"},
        },
        "b": {"ptype": "lever", "min": 0, "max": 2, "address": {"file": "cars_coefficients.csv", "row": "b"}},
        "jobs": {
            "ptype": "lever",
            "min": 1,
            "max": 9,
            "address": {"file": "land_use.csv", "column": "jobs", "where": "TAZ <= 10", "change": "divide"},
        },
        "more jobs": {
            "ptype": "lever",
            "min": 0,
            "max": 9,
            "address": {"file": "land_use.csv", "column": "jobs", "change": "add"},
        },
        "wait": {"ptype": "lever", "min": 0, "max": 2, "address": {"file": "skims.omx", "matrix": "WAIT__*"}},
        "seed": {
            "ptype": "lever",
            "dtype": "int",
            "min": 0,
            "max": 9,
            "address": {"file": "settings.yaml", "setting": "seed"},
        },
    }
    s = loaded(model, text)
    files = changes.RunFiles(s.command, tmp_path / "run")
    for i, v in zip(s.inputs, (2, 1.25, 4, 1, 0.5, 7)):
        files.apply(i, v)
    files.settings({"households_sample_size": 3})
    settings, over, configs = files.configs
    assert over == model / "over"  # nothing in it changed
    assert yaml.safe_load((settings / "settings.yaml").read_text()) == {
        "inherit_settings": True,
        "households_sample_size": 3,
    }
    assert yaml.safe_load((configs / "mode.yaml").read_text())["CONSTANTS"] == {"cost": 37.0, "name": "x", "toll": True}
    assert yaml.safe_load((configs / "settings.yaml").read_text())["seed"] == 7
    assert (configs / "cars_coefficients.csv").read_text().splitlines() == [
        "coefficient_name,value,constrain",
        "# a note, with commas,,,",
        "b,1.25,F",
        '"c, d",1,F',
    ]
    assert (files.data[0] / "land_use.csv").read_text().splitlines() == [
        "TAZ,jobs,code",
        "10,26.0,007",
        "20,51.0,008",
        "30,,009",
    ]
    with (
        tables.open_file(str(files.data[0] / "skims.omx")) as f,
        tables.open_file(str(model / "data/skims.omx")) as old,
    ):
        for n, k in (("WAIT__AM", 0.5), ("WAIT__PM", 0.5), ("FARE__AM", 1)):
            assert np.array_equal(f.root.data._v_children[n][:], old.root.data._v_children[n][:] * k)
    assert digests(model) == before


# --- the outputs ---------------------------------------------------------------------------------


def test_outputs_from_tables(model, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        {
            "trip_id": [1, 2, 3],
            "origin": [10, 20, 99],
            "destination": [20, 30, 10],
            "period": ["AM", "PM", "AM"],
            "mode": ["w", "w", "c"],
            "unused": 1,
        }
    ).to_csv(out / "final_trips.csv", index=False)
    pd.DataFrame({"person_id": range(6), "age": 30}).to_parquet(out / "final_persons.parquet")
    outputs = {
        "trips each": "len(trips) / len(persons)",
        "mode": "trips['mode'].value_counts(normalize=True)",
        "wait": 'np.nansum(skim("WAIT__AM", trips.origin, trips.destination))',
        "wait then": 'np.nansum(skim("WAIT__" + trips.period, trips.origin, trips.destination))',
    }
    files = changes.Files([model / "configs"], [model / "data"])
    got = measures.measure({k: {"address": v} for k, v in outputs.items()}, out, files)
    assert got == pytest.approx(
        {"trips each": 0.5, "mode: w": 2 / 3, "mode: c": 1 / 3, "wait": 1 + 5, "wait then": 1 + 10}
    )
    for bad, says in (
        ("trips.speed.mean()", "(?s)speed.*trips has: trip_id, origin"),
        ("cars.x", "the model's tables: persons, trips"),
        ("trips.", "invalid syntax"),
        ("trips", "not a number"),
    ):
        with pytest.raises(scopes.ScopeError, match=says):
            measures.measure({"x": {"address": bad}}, out, files)


def test_a_group_nobody_is_in():
    outputs = {
        "share": {"address": "t.a.value_counts(normalize=True)"},
        "age": {"address": "t.groupby('a').age.mean()"},
    }
    t = measures.table(
        outputs,
        [{"share: x": 1.0, "age: x": 30.0}, {"share: x": 0.5, "share: y": 0.5, "age: x": 30.0, "age: y": 40.0}, {}],
    )
    assert list(t) == ["share: x", "share: y", "age: x", "age: y"]
    assert t["share: y"].fillna(-1).tolist() == [0, 0.5, -1]  # a failed run has no value
    assert t["age: y"].fillna(-1).tolist() == [-1, 40, -1]


@pytest.mark.parametrize(
    "y, says",
    [
        ([1, 2, 3], "rises"),
        ([3, 2, 1], "falls"),
        ([5, 5, 5], "no change"),
        ([0, 0, 0], "no change"),
        ([1000, 1000.5, 1000], "no change"),
        ([1, 5, 4.9, 9], "rises"),
        ([1, 9, 2], "rises, then falls"),
        ([5, 1, 6, 2], "falls, then rises, then falls"),
        ([0, 0.05, 0.1, 0.15, 0.2, 1], "rises"),
        ([10, 9.5, 9, 8.5, 8, 0], "falls"),
    ],
)
def test_movement(y, says):
    assert report.movement(np.array(y, float)) == says


def test_what_stands_out():
    def one(name, lo, hi, now):
        return scopes.Input(name, "lever", "float", [], min=lo, max=hi, default=now)

    s = scopes.Scope(
        "x",
        "",
        None,
        {},
        {"one_at_a_time": 3, "together": 0},
        1,
        [one("a", 1, 3, 1), one("b", 1, 3, 1), one("c", 1, 3, 1)],
        {},
    )
    plan = scopes.plan(s)  # today, then a, b and c at 2 and 3
    results = pd.DataFrame(
        {
            "problem": ["", "", "", "", "", "", "it broke"],
            "share": [0.6, 0.8, 0.97, 0.6, 0.61, 0.6, np.nan],
            "miles": [10, 12, 14, 30, 11, 10, np.nan],
            "cars: 0": [0.5, 0.44, 0.48, 0.5, 0.5, 0.5, np.nan],
            "cars: 9": [0.001, 0.004, 0.001, 0.001, 0.001, 0.001, np.nan],
        }
    ).rename_axis("run")
    assert report._facts(s, plan, results, list(results)[1:]) == [
        "<b>1 of 7 runs failed.</b> They are left out here, and listed at the end with the reason.",
        "<b>a</b> at 3 (today 1) takes share from 0.6 to 0.97.",  # not cars: 9, which is under 1%
        "As <b>a</b> goes up, cars: 0 falls, then rises (between 0.44 and 0.5).",
        "<b>b</b> at 2 (today 1) takes miles from 10 to 30.",
        "As <b>b</b> goes up, miles rises, then falls (between 10 and 30).",
        "<b>c</b> made no difference to any output.",
        "A small rise and fall can be chance, more so with a small sample of households.",
    ]
    assert "it broke" in report.html(dataclasses.replace(s, inputs=[]), plan, results)


def test_outputs_with_no_value_in_some_runs():
    i = scopes.Input("a", "lever", "float", [], min=1, max=3, default=1)
    s = scopes.Scope("x", "", None, {}, {"one_at_a_time": 3}, 1, [i], {})
    plan = scopes.plan(s, pd.DataFrame({"a": np.linspace(1, 3, 6)}))
    a = plan.a.astype(float)
    results = pd.DataFrame(
        {"problem": "", "up": a, "some": a.where(a.index % 2 == 0), "not today": a.where(a.index > 0), "never": np.nan}
    )
    page = report.html(s, plan, results)
    assert (
        "nan" not in page
        and page.count('class="nowline"') == 2
        and "at least 10 good runs with every input varied, and there are 6" in page
    )


# --- all of it, from the command line --------------------------------------------------------------


def test_run_and_run_again(model):
    before = digests(model)
    path = save(model, scope_text())
    ran = what_if("run", path)
    assert ran.returncode == 1, ran.stderr  # the runs with too many cars failed
    out = model / "s_runs"
    r = pd.read_csv(out / "results.csv", index_col="run").fillna({"problem": ""})
    jobs, cost = r.jobs.astype(float), r.cost.astype(float)
    cars = 75 * jobs / 10 - cost / 10 + 0.5 + 4
    failed = cars > 14
    assert failed.any() and not failed.all() and not failed[0]
    assert r.cars[~failed].to_numpy() == pytest.approx(cars[~failed].to_numpy())
    assert r.problem[failed].str.contains("too many cars").all() and (r.problem[~failed] == "").all()
    assert r["sort: b"][~failed].tolist() == [
        0.1 if c < 20 else 0 for c in cost[~failed]
    ]  # 10 households: the first settings.yaml
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "Test &lt;model&gt;" in page and f"{failed.sum()} of {len(r)} runs failed" in page
    assert "<b>seed</b> made no difference to any output" in page and "Each run had 10 households." in page
    assert digests(model) == before
    assert not (out / "runs" / r.folder[0] / "out").exists()

    # again: only the failed runs. With more values, only the new ones: 15 and 25 for cost, 0.875 and 1.625 for jobs, 2 and 4 for seed
    assert what_if("run", path).stderr.count("done earlier") == (~failed).sum()
    more = what_if("run", save(model, scope_text(runs={"one_at_a_time": 5})))
    assert more.stderr.count("done earlier") == 1 + 3 + 2 + 2 and more.stderr.count("\nrun ") == 14, more.stderr


def test_same_run_twice_and_a_changed_file(model):
    text = scope_text(runs={"one_at_a_time": 2, "at_once": 4})
    toll = {"ptype": "lever", "dtype": "bool", "address": {"file": "mode.yaml", "setting": "CONSTANTS.toll"}}
    text["inputs"] = {"toll": toll, "the same toll": toll}
    path = save(model, text)
    ran = what_if("run", path)
    r = pd.read_csv(model / "s_runs/results.csv")
    assert ran.returncode == 0 and len(r) == 3 and r.folder.nunique() == 2  # today is True, then False twice
    assert ran.stderr.count("done earlier") == 1 and r.cars.nunique() == 1
    assert {p.name for p in (model / "s_runs/runs" / r.folder[1]).iterdir()} == {
        "inputs.json",
        "outputs.json",
        "run.log",
        "configs_2",
    }
    mode = model / "configs/mode.yaml"
    mode.write_text(mode.read_text().replace("18.5", "28.5"))
    assert what_if("run", path).stderr.count("done earlier") == 1
    assert pd.read_csv(model / "s_runs/results.csv").cars.tolist() == pytest.approx([r.cars[0] - 1] * 3)


def test_new_outputs_from_kept_tables(model):
    text = scope_text(runs={"one_at_a_time": 2, "keep_outputs": True})
    text["inputs"] = {
        "wait": {"ptype": "lever", "min": 0.5, "max": 1.5, "address": {"file": "skims.omx", "matrix": "WAIT__*"}}
    }
    assert what_if("run", save(model, text)).returncode == 0
    (model / "model.py").write_text("raise SystemExit('must not run')")
    text["outputs"] |= {
        "most cars": {"address": "households.cars.max()"},
        "minutes": {"address": 'skim("WAIT__AM", [10], [30])[0]'},
    }
    ran = what_if("run", save(model, text))
    assert ran.returncode == 0, ran.stderr
    r = pd.read_csv(model / "s_runs/results.csv")
    assert r["most cars"].tolist() == pytest.approx(r.cars.tolist())
    assert r.minutes.tolist() == [2, 1, 3]  # in each run's own skims


def test_how_many_households(model):
    assert report.households([9, 10, 9], 40) == "Each run had 9 to 10 of the model's 40 households."
    assert report.households([40, 40], 40) == "Each run had all the model's 40 households."
    assert "isn't known" in report.households([None, None], 40)

    settings = model / "configs/settings.yaml"
    table = "input_table_list:\n  - {tablename: households, filename: homes.csv}\n"
    settings.write_text(settings.read_text().replace("input_table_list:\n", table))
    (model / "data/homes.csv").write_text("id\n" + "\n".join(map(str, range(40))))
    text = scope_text(runs={"one_at_a_time": 2, "keep_outputs": True})
    text["inputs"] = {"cost": text["inputs"]["cost"]}
    path, page = save(model, text), model / "s_runs/report.html"
    assert what_if("run", path).returncode == 0
    assert "Each run had 10 of the model's 40 households." in page.read_text(encoding="utf-8")

    # runs from before this was noted: from the tables they kept, without the model
    (model / "model.py").write_text("raise SystemExit('must not run')")
    for f in (model / "s_runs/runs").glob("*/outputs.json"):
        f.write_text(json.dumps({k: v for k, v in json.loads(f.read_text()).items() if k != "households"}))
    page.unlink()
    assert what_if("run", path).returncode == 0
    assert "Each run had 10 of the model's 40 households." in page.read_text(encoding="utf-8")


def test_model_that_does_not_run(model):
    text = scope_text(
        model={
            "command": f"{sys.executable} model.py run -c configs -d data",
            "settings": {"households_sample_size": "x"},
        }
    )
    ran = what_if("run", save(model, text))
    assert ran.returncode == 2 and "didn't run as it is today" in ran.stderr
    text["model"]["command"] = "no-such-program run -c configs -d data"
    assert "no-such-program: No such file" in what_if("run", save(model, text)).stderr


# --- finding inputs, and writing the file ----------------------------------------------------------


def found(model, words):
    m = entries.Model(scopes.read(save(model, scope_text())).command)
    return [(x.address, x.now, x.why) for x in m.find(words)]


def test_find(model):
    cost = {"file": "mode.yaml", "setting": "CONSTANTS.cost"}
    jobs = {"file": "land_use.csv", "column": "jobs"}
    wait = {"file": "skims.omx", "matrix": "WAIT__*"}
    assert found(model, "cost") == [(cost, "18.5", "")]
    assert found(model, "JOBS") == [(jobs, "average 75, from 50 to 100", "")]  # not spare.csv's
    assert found(model, "wait") == [(wait, "2 matrices", "")]
    assert found(model, "note") == []  # a comment in the file
    assert ({"file": "cars_coefficients.csv", "row": "b"}, "0.5", "") in found(model, "b")
    # by what a formula is for: its constants, columns and matrices, but not a zone's number
    assert found(model, "fuel price") == [(cost, "18.5", "Fuel price"), (wait, "2 matrices", "Fuel price")]
    assert found(model, "empty offices") == [(jobs, "average 75, from 50 to 100", "Empty offices")]


def test_find_what_several_files_have(model):
    (model / "configs/trip.yaml").write_text("CONSTANTS:\n  cost: 18.5\n")
    write_omx(model / "data/skims.omx", more=["LONG_WAIT__AM"])
    m = entries.Model(scopes.read(save(model, scope_text())).command)
    assert [(x.address["file"], x.files) for x in m.find("cost")] == [("mode.yaml", "mode.yaml, trip.yaml")]
    assert [x.name for x in m.find("wait")] == ["*WAIT*", "LONG_WAIT__*", "WAIT__*"]


@pytest.mark.parametrize(
    "said, gives",
    [("1 3", [1, 3]), ("2-4,1", [2, 3, 4, 1]), ("", []), ("0", []), ("3 3", [3]), ("cost1", None), ("9", None)],
)
def test_picking_from_a_list(said, gives):
    assert entries.picks(said, 5) == gives


def test_init_add_check_run(model):
    """All four commands, with answers typed, on a file with the person's own comments."""
    line = [sys.executable, "model.py", "run", "-c", "over", "-c", "configs", "-d", "data"]
    path = model / "new.yaml"
    assert what_if("init", path, "x", "run", "-c", "nowhere").returncode == 2 and not path.exists()
    env = {**os.environ, "PYTHONPATH": str(FOLDER / "src")}
    assert subprocess.run([sys.executable, "-m", "what_if", "init", str(path), *line], env=env).returncode == 0
    assert what_if("init", path, *line).returncode == 2  # never over an existing file
    assert "what_if add" in what_if("check", path).stderr  # no inputs yet
    path.write_text(path.read_text() + "# my own note\n")
    (model / "configs/trip.yaml").write_text("CONSTANTS:\n  cost: 18.5\n")

    added = what_if("add", path, "fuel", stdin="cost1\n9\n1\nx\n10\n5\n10\n30\nfuel price\n")
    assert added.returncode == 2 and "below the highest" in added.stderr  # 10 to 5
    added = what_if("add", path, "fuel", stdin="cost1\n9\n1\nx\n10\n30\nfuel price\n")
    assert added.returncode == 0, added.stderr + added.stdout
    assert what_if("add", path, "jobs", "--pick", "1", "--max", "2.5").returncode == 0
    assert "already" in what_if("add", path, "jobs", "--pick", "1").stderr
    assert "include today's, 18.5" in what_if("add", path, "fuel", "--pick", "1", "--min", "20").stderr
    assert what_if("add", path, "toll", "--pick", "1").returncode == 0
    assert what_if("add", path, "nothing like it").returncode == 1
    assert "Added the input WAIT:" in what_if("add", path, "wait", "--pick", "1").stdout
    assert what_if("add", path, "cars number", "--pick", "1").returncode == 0  # an output

    text = yaml.safe_load(path.read_text())
    assert text["inputs"] == {
        "fuel price": {
            "ptype": "lever",
            "min": 10,
            "max": 30,
            "address": [
                {"file": "mode.yaml", "setting": "CONSTANTS.cost"},
                {"file": "trip.yaml", "setting": "CONSTANTS.cost"},
            ],
        },
        "jobs": {"ptype": "lever", "min": 0.5, "max": 2.5, "address": {"file": "land_use.csv", "column": "jobs"}},
        "toll": {"ptype": "lever", "dtype": "bool", "address": {"file": "mode.yaml", "setting": "CONSTANTS.toll"}},
        "WAIT": {"ptype": "lever", "min": 0.5, "max": 2, "address": {"file": "skims.omx", "matrix": "WAIT__*"}},
    }
    del text["inputs"]["WAIT"]
    assert list(text["outputs"]) == [*entries.START, "households by number of cars"]
    assert "# my own note" in path.read_text() and "# something policy sets" in path.read_text().replace("#   ", "# ")

    text["outputs"] = {"cars": {"address": "households.cars.mean()"}}
    text["runs"] = {"one_at_a_time": 2, "together": 0, "at_once": 2}
    path.write_text(yaml.safe_dump(text))
    checked = what_if("check", path)
    assert checked.returncode == 1 and "failed: jobs = 2.5: it stopped with an error: too many cars" in checked.stdout
    text["inputs"]["jobs"]["max"] = 1.5
    path.write_text(yaml.safe_dump(text))
    checked = what_if("check", path)
    assert checked.returncode == 0, checked.stderr
    assert "6 runs: 1 as it is today, 5 with one input changed" in checked.stdout
    assert "toll: its lowest and highest gave the same tours and trips as today" in checked.stdout
    assert what_if("run", path).stderr.count("\nrun ") == 6


def test_adding_never_harms_the_file(model):
    path = model / "f.yaml"
    path.write_text(
        "inputs:\n  a:\n    min: 1   # one\n  # b: later\n\n# outputs come next\noutputs:\n  o: {address: x}"
    )
    entries.insert(path, "inputs", entries._entry("c: d", {"min": 2, "address": [{"file": "f"}, {"file": "g"}]}))
    assert path.read_text() == (
        "inputs:\n  a:\n    min: 1   # one\n  'c: d':\n    min: 2\n    address:\n      - {file: f}\n      - {file: g}\n"
        "  # b: later\n\n# outputs come next\noutputs:\n  o: {address: x}\n"
    )
    path.write_text("inputs: {a: {min: 1}}\n")
    with pytest.raises(scopes.ScopeError, match="no line 'inputs:'"):
        entries.insert(path, "inputs", entries._entry("c", {"min": 2}))
    assert path.read_text() == "inputs: {a: {min: 1}}\n"


# --- mistakes that check looks for --------------------------------------------------------------------


def test_check_warns(model, monkeypatch):
    (model / "configs/trip.yaml").write_text("CONSTANTS:\n  cost: 20\n  spare: 1\n")
    (model / "configs/settings_mp.yaml").write_text(
        "include_settings: settings.yaml\nmultiprocess: True\nmultiprocess_steps: [{name: a, num_processes: 9}]\n"
    )
    monkeypatch.setattr(check.os, "cpu_count", lambda: 4)
    text = scope_text()
    text["model"]["command"] += " -s settings_mp.yaml"
    text["inputs"]["spare"] = {
        "ptype": "lever",
        "min": 0,
        "max": 2,
        "address": {"file": "trip.yaml", "setting": "CONSTANTS.spare"},
    }
    text["inputs"]["jobs"]["max"] = 5000
    said = check.warnings(loaded(model, text))
    assert len(said) == 4 and [w.split(":")[0] for w in said[:3]] == ["cost", "jobs", "spare"]
    assert "CONSTANTS.cost is in trip.yaml too (today 20)" in said[0] and "5000 times today's value" in said[1]
    assert "no formula in the model's files uses CONSTANTS.spare" in said[2]
    assert "2 runs at once with 9 processes each is 18, and this machine has 4 cores" in said[3]
    text["runs"]["at_once"] = 1
    text["inputs"] = {"jobs": {**text["inputs"]["jobs"], "max": 2}}
    assert check.warnings(loaded(model, text)) == []


def test_an_input_that_is_0_everywhere(model):
    land = model / "data/land_use.csv"
    land.write_text("TAZ,jobs,code,fee\n10,100,007,0\n20,50,008,0\n30,,009,\n")
    text = scope_text()
    text["inputs"] = {
        "fee": {"ptype": "lever", "min": 0, "max": 2, "address": {"file": "land_use.csv", "column": "fee"}}
    }
    assert "is 0 everywhere today, so multiplying it does nothing" in check.warnings(loaded(model, text))[0]
    path = save(model, {**text, "inputs": None})
    assert what_if("add", path, "fee", "--pick", "1", "--max", "5").returncode == 0
    made = yaml.safe_load(path.read_text())["inputs"]["fee"]
    assert made["address"]["change"] == "add" and (made["min"], made["max"]) == (0, 5)
    s = scopes.read(path)
    changes.set_defaults(s)
    assert s.inputs[0].default == 0 and not any("0 everywhere" in w for w in check.warnings(s))


def test_a_constant_that_coefficients_replace(model):
    """A coefficient with a value for each purpose is used in place of the constant with its name."""
    mode, trip = model / "configs/mode.yaml", model / "configs/trip.yaml"
    trip.write_text(mode.read_text())
    mode.write_text(mode.read_text() + "COEFFICIENTS: mode_coeffs.csv\nCOEFFICIENT_TEMPLATE: mode_template.csv\n")
    (model / "configs/mode_coeffs.csv").write_text("coefficient_name,value\ncost_work,18.5\ncost_play,18.5\n")
    (model / "configs/mode_template.csv").write_text(
        "coefficient_name,work,play,eat\ncost,cost_work,cost_play,cost_play\n"
    )
    path = save(model, scope_text())
    said = check.warnings(loaded(model, scope_text()))
    assert len(said) == 2 and "don't use CONSTANTS.cost of mode.yaml" in said[0] and "cost_work, cost_play." in said[0]
    assert "CONSTANTS.cost is in trip.yaml too" in said[1]
    path = save(model, {**scope_text(), "inputs": {}})
    assert what_if("add", path, "fuel", "--pick", "1", "--name", "cost").returncode == 0
    text = yaml.safe_load(path.read_text())
    places = [{"file": "mode_coeffs.csv", "row": "cost_work"}, {"file": "mode_coeffs.csv", "row": "cost_play"}]
    assert text["inputs"]["cost"]["address"] == [*places, {"file": "trip.yaml", "setting": "CONSTANTS.cost"}]
    assert check.warnings(loaded(model, text)) == []
    text["inputs"]["cost"]["address"] = places[:1]
    assert (
        "cost_play" in (said := " ".join(check.warnings(loaded(model, text))))
        and "CONSTANTS.cost is in trip.yaml" in said
    )


def test_trial_says_what_an_input_moves(model):
    text = scope_text()
    text["model"]["command"] += " --households_sample_size 9"
    text["model"]["settings"] = {}
    text["outputs"] = {"homes": {"address": "len(households)"}}
    script = (model / "model.py").read_text()
    (model / "model.py").write_text(
        script.replace('p.add_argument("-o")', 'p.add_argument("-o"); p.add_argument("--households_sample_size")')
    )
    failed, said = check.trial(loaded(model, text), model / "trial", 7)
    assert [f.split(":")[0] for f in failed] == ["jobs = 2.0"]
    assert [w.split(":")[0] for w in said] == ["cost", "jobs", "seed"]
    assert "none of your outputs" in said[0] and "may not use it" in said[2]
    kept = next((model / "trial/runs").glob("*/outputs.json")).read_text()
    assert json.loads(kept)["values"] == {"homes": 7}  # the trial's sample, not the command's


def test_zones_by_position_and_small_zones(model, tmp_path):
    """Skims are looked up by real zone numbers, however the model numbers its zones in its tables."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "final_land_use.csv").write_text("zone_id,jobs,_original_zone_id\n0,1,10\n1,2,20\n2,3,30\n")
    (out / "final_persons.csv").write_text("person_id,home_zone_id,workplace_zone_id\n1,0,2\n2,1,1\n3,2,-1\n")
    (out / "final_trips.csv").write_text("trip_id,origin,destination\n1,10,30\n2,20,20\n")
    settings = model / "configs/settings.yaml"
    plain = settings.read_text()
    table = "{tablename: land_use, filename: land_use.csv"
    real = "output_tables: {tables: [land_use, {tablename: trips, decode_columns: {origin: x, destination: x}}]}\n"
    settings.write_text(
        plain.replace(table, table + ", recode_columns: {zone_id: zero-based}")
        + "recode_pipeline_columns: True\n"
        + real
    )
    trips = 'skim("WAIT__AM", trips.origin, trips.destination).sum()'
    work = 'skim("WAIT__AM", persons.home_zone_id, persons.workplace_zone_id)[persons.workplace_zone_id > 0].sum()'
    wanted = {"trips": {"address": trips}, "work": {"address": work}}
    files = changes.Files([model / "configs"], [model / "data"])
    assert measures.measure(wanted, out, files) == {"trips": 6, "work": 6}  # 10 to 30 is 2, 20 to 20 is 4

    # nothing says what the real numbers are
    (out / "final_land_use.csv").write_text("zone_id,jobs\n10,1\n20,2\n30,3\n")
    with pytest.raises(scopes.ScopeError, match="persons has zones by position in home_zone_id, workplace_zone_id"):
        measures.measure(wanted, out, files)

    # small zones 1 to 5, in the larger zones 10, 20 and 30
    settings.write_text(plain)
    (model / "configs/network_los.yaml").write_text("zone_system: 2\nmaz: maz.csv\n")
    (model / "data/maz.csv").write_text("MAZ,TAZ\n1,10\n2,10\n3,20\n4,30\n5,30\n")
    (out / "final_trips.csv").write_text("trip_id,origin,destination\n1,2,5\n2,3,3\n")
    files = changes.Files([model / "configs"], [model / "data"])
    assert measures.measure({"trips": {"address": trips}}, out, files) == {"trips": 6}


def test_an_output_without_a_number(model, capsys):
    text = scope_text()
    text["outputs"]["far"] = {"kind": "info", "address": "households.cars[households.cars > 99].mean()"}
    del text["inputs"]["jobs"]  # its highest stops the model
    path = save(model, text)
    assert main(["check", str(path)]) == 0
    assert "look at: far: it has no number as the model is today" in capsys.readouterr()[0]
    main(["run", str(path)])
    assert "look at: far: it has no number as the model is today" in capsys.readouterr().err
    page = (model / "s_runs/report.html").read_text()
    assert "<b>far</b> has no number in every run" in page and "no number</td>" in page and "nan" not in page


def test_travel_times_kept_for_the_next_run(model, tmp_path):
    """A run with other travel times never sees the shared folder that a model keeps them in."""
    (model / "configs/network_los.yaml").write_text("read_skim_cache: True\nnetwork_cache_dir: shared\n")
    (model / "over/settings.yaml").write_text("inherit_settings: True\nhouseholds_sample_size: 10\ncache_dir: shared\n")
    text = scope_text()
    text["inputs"] = {
        "wait": {"ptype": "lever", "min": 1, "max": 2, "address": {"file": "skims.omx", "matrix": "WAIT__*"}}
    }
    s = loaded(model, text)
    before = digests(model)
    files = changes.RunFiles(s.command, tmp_path / "run")
    files.apply(s.inputs[0], 2)
    over, configs = files.configs
    assert yaml.safe_load((configs / "network_los.yaml").read_text()) == {"read_skim_cache": True}
    assert yaml.safe_load((over / "settings.yaml").read_text()) == {
        "inherit_settings": True,
        "households_sample_size": 10,
    }
    assert digests(model) == before


def test_a_model_being_calibrated_is_refused(model):
    """Every run would calibrate it again, and change its coefficients under the other runs."""
    (model / "over/calibration.yaml").write_text("enable: False\nrun: {calibrate_models: [cars]}\n")
    loaded(model, scope_text())
    (model / "over/calibration.yaml").write_text("enable: True\nrun: {calibrate_models: [cars]}\n")
    with pytest.raises(scopes.ScopeError, match="calibration.yaml is switched on"):
        loaded(model, scope_text())


def test_settings_files_that_name_another(model, tmp_path):
    """settings_mp.yaml, as regions run: it holds a few settings, and takes the rest from settings.yaml by name."""
    (model / "configs/settings_mp.yaml").write_text(
        "inherit_settings: settings.yaml\nmultiprocess: True\nnum_processes: 3\nuse_shadow_pricing: False\n"
    )
    settings = model / "configs/settings.yaml"
    settings.write_text(
        settings.read_text() + "cache_dir: shared\nuse_shadow_pricing: False\nincome_value: {1: 6, 2: 9}\n"
        "input_table_list: [{filename: land_use.csv, rename_columns: {TAZ: zone_id}}]\n"
    )
    (model / "configs/joint.yaml").write_text("include_settings: school.yaml\n")
    (model / "configs/school.yaml").write_text("IN: {escort: 14, 1: 5}\nOUT: {escort: 9, 1: 5}\n")
    text = scope_text()
    plain = text["model"]["command"]
    shadow = {"ptype": "lever", "dtype": "bool", "address": {"file": "settings.yaml", "setting": "use_shadow_pricing"}}
    text["inputs"] = {"shadow": shadow}

    # run with settings.yaml, the other file is not read
    m = entries.Model(loaded(model, text).command)
    assert m.not_read == {"settings_mp.yaml"} and [f.files for f in m.find("shadow")] == ["settings.yaml"]
    assert check.warnings(loaded(model, text)) == []
    text["inputs"]["shadow"] = {**shadow, "address": {"file": "settings_mp.yaml", "setting": "use_shadow_pricing"}}
    said = check.warnings(loaded(model, text))
    assert "this command doesn't read settings_mp.yaml. It reads settings.yaml." in said[0]

    # run with settings_mp.yaml, both are, and the renamed columns, processes and cache are found in either
    text["model"]["command"] = plain + " -s settings_mp"
    text["inputs"]["shadow"] = shadow
    s = loaded(model, text)
    m = entries.Model(s.command)
    assert m.chain == ["settings_mp.yaml", "settings.yaml"] and not m.not_read and m.processes() == 3
    assert m.renamed == {("land_use.csv", "TAZ"): "zone_id"}
    assert [f.files for f in m.find("shadow")] == ["settings.yaml, settings_mp.yaml"]
    assert "use_shadow_pricing is in settings_mp.yaml too (today False)" in check.warnings(s)[0]
    (model / "over/settings_mp.yaml").write_text("inherit_settings: True\nnum_processes: 2\n")
    where = {"file": "settings_mp.yaml", "setting": "use_shadow_pricing"}
    assert s.command.configs[0].name == "over" and m.files.find(where, "").parent.name == "configs"
    assert entries.Model(s.command).processes() == 2 and m.files.today(where, "") is False
    files = changes.RunFiles(s.command, tmp_path / "run")
    files._own_cache()
    assert not any(
        "cache_dir" in (c / "settings.yaml").read_text() for c in files.configs if (c / "settings.yaml").exists()
    )

    # an included file has the settings, and names that only end alike are different ones
    assert {f.files for f in m.find("escort")} == {"school.yaml"} and len(m.find("escort")) == 2
    for name in ("IN.escort", "IN.1", "income_value.1"):
        file = "settings.yaml" if "income" in name else "school.yaml"
        assert [x.address["setting"] for x in m.copies({"file": file, "setting": name})] == [name]
    assert not m.uses({"file": "settings.yaml", "setting": "income_value.1"})


def test_the_very_name_comes_first(model):
    (model / "configs/more_coefficients.csv").write_text(
        "coefficient_name,value\ncoef_asc_county,1\ncoef_asc_b,2\ncoef_asc,3\n"
    )
    found = entries.Model(loaded(model, scope_text()).command).find("coef_asc")
    assert [f.name for f in found] == ["coef_asc", "coef_asc_county", "coef_asc_b"]


# --- TMIP-EMAT ---------------------------------------------------------------------------------------


def test_without_emat(model, monkeypatch):
    monkeypatch.setattr(explore, "installed", lambda: False)
    s = scopes.read(save(model, scope_text(runs={"together": None})))
    assert explore.runs_together(s) == 0  # not asked for
    s = scopes.read(save(model, scope_text(runs={"together": 6})))
    with pytest.raises(scopes.ScopeError, match="To install it: uv pip install"):
        explore.runs_together(s)


def some_inputs(**links):
    def one(name, **more):
        return scopes.Input(name, "lever", "float", [], min=0, max=2, default=1, **more)

    return [
        one("a"),
        one("b", corr=links),
        one("c", dist={"name": "pert", "peak": 0.2}),
        scopes.Input("n", "lever", "int", [], min=1, max=5, default=1),
        scopes.Input("toll", "lever", "bool", [], values=[False, True], default=True),
        scopes.Input("type", "uncertainty", "cat", [], values=["x", 2, "z"], default="x"),
    ]


def scope_of(inputs, *questions, together=30, one=3):
    outputs = {o: {"address": o} for o in ("up", "far", "flat")}
    asked = [scopes._question(q, outputs) for q in questions]
    return scopes.Scope("x", "", None, {}, {"one_at_a_time": one, "together": together}, 1, inputs, outputs, asked)


@needs_emat
def test_draw(capsys):
    s = scope_of(some_inputs(a=0.7))
    d = explore.draw(s, 30)
    assert list(d) == list("abcn") + ["toll", "type"] and d.equals(explore.draw(s, 30))
    # a Latin hypercube: one run in each thirtieth of a range, though its ends are whole numbers
    assert sorted((d.a / 2 * 30).astype(int)) == list(range(30))
    assert set(d.n) == {1, 2, 3, 4, 5} and set(d.toll) == {True, False} and set(d.type) == {"x", 2, "z"}
    assert d.c.median() < 0.75 < 1 < d.c.max()  # most near 0.2
    links = explore._numbers(s, d).corr("spearman").to_numpy() - np.eye(6)
    assert 0.5 < links[0, 1] < 0.9
    links[0, 1] = links[1, 0] = 0
    assert abs(links).max() < 0.25 and capsys.readouterr().err == ""
    explore.draw(s, 4)
    assert "more runs together would fix it" in capsys.readouterr().err
    clash = some_inputs(a=0.9)
    clash[2] = dataclasses.replace(clash[2], dist=None, corr={"a": 0.9, "b": -0.9})
    with pytest.raises(scopes.ScopeError, match="can't all hold at once"):
        explore.draw(scope_of(clash), 10)
    odd = [dataclasses.replace(some_inputs()[0], dist="odd"), some_inputs()[1]]
    with pytest.raises(scopes.ScopeError, match="TMIP-EMAT"):
        explore.draw(scope_of(odd), 10)


def made_up(plan):
    """What a model would give: up rises with a, and more when type is 2; c, n and toll do nothing."""
    x = plan.a.astype(float)
    up = x + (plan.type == 2) * 0.5
    results = pd.DataFrame({"folder": "", "problem": "", "up": up, "far": x**2 + plan.b.astype(float) / 5, "flat": 3.0})
    return results.rename_axis("run")


@needs_emat
def test_findings():
    s = scope_of(some_inputs(), "up > 1.8", "up > 9", "flat > 1", "far < 100", together=40)
    plan = scopes.plan(s, explore.draw(s, 40))
    results = made_up(plan)
    results.loc[plan.index[-1], ["problem", "up", "far", "flat"]] = ["it broke", np.nan, np.nan, np.nan]
    meta_model = explore.MetaModel(s, plan, results)
    assert meta_model.usable and meta_model.outputs == ["up", "far"] and len(meta_model.runs) == 39
    assert meta_model.estimate(a=2, type=2).up[0] == pytest.approx(2.5, abs=0.05)
    checks = meta_model.checks(8)
    assert len(checks) == 8 == len(checks.drop_duplicates()) and checks.equals(meta_model.checks(8))
    assert (made_up(checks).up > 1.8).sum() == 4  # half where it says yes

    found = explore.findings(meta_model, plan, results)
    assert (
        found.scores.loc["up"].nlargest(2).index.tolist() == ["a", "type"] and found.scores.loc["far"].idxmax() == "a"
    )
    assert not found.accuracy.weak.any() and found.accuracy.typical.max() < 0.05
    up, never, same, always = found.answers
    lows = {len(c.limits): c.limits[0] for c in up.causes}  # a alone, or less of it when type is 2
    assert lows == {1: ("a", pytest.approx(1.8, abs=0.05), None), 2: ("a", pytest.approx(1.3, abs=0.05), None)}
    assert "type is 2" in " ".join(map(str, up.causes))
    assert (
        up.covers > 0.95
        and all(c.sure >= 0.9 for c in up.causes)
        and {up.grid.index.name, up.grid.columns.name} == {"a", "type"}
    )
    assert all(ok == n for ok, n in up.right.values())
    assert "never happens" in never.note and "nothing to explain" in same.note and "always happens" in always.note
    page = report.html(s, plan, results, found)
    assert "from the 39 runs with all inputs varied" in page and page.count("the model against the meta-model") == 2
    assert "up above 1.8" in page and "and type is 2" in page and "nan" not in page


@needs_emat
def test_a_weak_meta_model_says_so():
    """An output that jumps about has no pattern for 12 runs to show."""
    s = scope_of(some_inputs()[:3], "up > 0.5", together=12, one=5)
    plan = scopes.plan(s, explore.draw(s, 12))
    results = made_up(plan.assign(type="x"))
    results["up"] = np.random.default_rng(1).random(len(plan))
    meta_model = explore.MetaModel(s, plan, results)
    found = explore.findings(meta_model, plan, results)
    assert found.accuracy.weak["up"] and not found.accuracy.weak["far"] and found.answers[0].weak
    page = report.html(s, plan, results, found)
    assert page.count("(weak)") == 1 and "take what follows as a hint only" in page
    assert "It is weak for 1 of 2 outputs" in page and "tried on 13 real runs" in page
    few = plan[plan.kind != "together"]
    assert not explore.MetaModel(s, few, results.loc[few.index]).usable


@needs_emat
def test_an_input_that_stops_the_model(model):
    """The runs with every input varied wait until the model runs at every input's lowest and highest."""
    path = save(model, scope_text(runs={"one_at_a_time": 2, "together": 12, "at_once": 4}))
    ran = what_if("run", path)
    assert ran.returncode == 1 and "stopped before the 12 runs" in ran.stderr
    assert "run 4 of 17: jobs = 2.0: it stopped" in ran.stderr and "doesn't run with jobs = 2.0. Give" in ran.stderr
    assert len(pd.read_csv(model / "s_runs/results.csv")) == 6
    assert "1 of 6 runs failed" in (model / "s_runs/report.html").read_text(encoding="utf-8")


@needs_emat
def test_run_with_emat(model, monkeypatch):
    text = scope_text(runs={"one_at_a_time": 3, "together": 12, "checks": 4, "at_once": 4}, what_leads_to=["cars > 11"])
    text["inputs"]["jobs"]["max"] = 1.2
    path = save(model, text)
    ran = what_if("run", path)
    assert ran.returncode == 0, ran.stderr
    out = model / "s_runs"
    r = pd.read_csv(out / "results.csv", index_col="run")
    assert r.kind.value_counts().to_dict() == {"together": 12, "one": 8, "check": 4, "today": 1}
    assert (r.cars[r.kind == "check"] > 11).sum() == 2
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "cars above 11" in page and "jobs is above" in page and "4 to check what those say" in page
    assert what_if("run", path).stderr.count("done earlier") == len(r)  # the same draw and the same checks
    cells = json.loads((out / "explore.ipynb").read_text())["cells"]
    lines = "\n".join(c["source"] for c in cells if c["cell_type"] == "code" and "Visualizer(" not in c["source"])
    monkeypatch.chdir(out)
    exec(lines, there := {})
    assert len(there["runs"]) == 12 and len(there["meta_model"].estimates) == explore.SPREAD


def test_the_examples_fit_the_model_and_emat(tmp_path):
    """Each example's inputs are in its region's files, and its sections have only TMIP-EMAT's names:
    those of emat.make_parameter and emat.Measure, which stop at any other."""
    parameter = {
        "ptype",
        "desc",
        "min",
        "max",
        "dist",
        "default",
        "corr",
        "address",
        "dtype",
        "values",
        "resolution",
        "shortname",
        "abbrev",
        "meta",
    }
    measure = {
        "kind",
        "min",
        "max",
        "address",
        "dtype",
        "function",
        "transform",
        "variable_name",
        "metamodeltype",
        "shortname",
        "desc",
        "formula",
        "tags",
        "parser",
    }
    assert scopes.INPUT_KEYS <= parameter and scopes.OUTPUT_KEYS <= measure
    for path in sorted((FOLDER / "examples").glob("*.yaml")):
        s = scopes.read(path)
        changes.set_defaults(s)
        assert len(scopes.plan(s)) > len(s.inputs)
