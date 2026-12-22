"""what_if (asim_core/what_if): many runs of a model with different inputs, and the report.

The model here is a small stand-in script with ActivitySim's command line, so these take seconds.
"""

import dataclasses
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

FOLDER = Path(__file__).parents[1] / "what_if"
sys.path.insert(0, str(FOLDER))

import ask  # noqa: E402
import changes  # noqa: E402
import measures  # noqa: E402
import report  # noqa: E402
import scope as scopes  # noqa: E402

tables = pytest.importorskip("tables")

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
pd.DataFrame({"trip_id": [1, 2], "origin": [10, 20], "destination": [20, 30], "period": ["AM", "PM"]}).to_csv(out / "final_trips.csv", index=False)
"""


def write_omx(path, zones=(10, 20, 30)):
    with tables.open_file(str(path), "w") as f:
        data, lookup = f.create_group("/", "data"), f.create_group("/", "lookup")
        for n, k in (("WAIT__AM", 1.0), ("WAIT__PM", 2.0), ("FARE__AM", 5.0)):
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
    (tmp_path / "data/land_use.csv").write_text("TAZ,jobs,code\n10,100,007\n20,50,008\n30,,009\n")
    (tmp_path / "data/spare.csv").write_text("TAZ,jobs\n10,1\n")
    write_omx(tmp_path / "data/skims.omx")
    return tmp_path


def scope_text(**more):
    text = {
        "scope": {"name": "Test <model>", "desc": "a test"},
        "model": {"command": f"{sys.executable} model.py run -c over -c configs -d data"},
        "runs": {"one_at_a_time": 3, "together": 6, "at_once": 2},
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
            "kind": {"kind": "info", "address": "households.kind.value_counts(normalize=True)"},
        },
    }
    return {**text, **more}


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


def what_if(*args, stdin=None):
    return subprocess.run([sys.executable, str(FOLDER), *map(str, args)], capture_output=True, text=True, input=stdin)


# --- the scope file ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change, says",
    [
        ({"inputs": {}}, "'inputs' is missing or empty"),
        ({"extra": 1}, "unknown extra"),
        ({"model": {"command": "x run -c nowhere"}}, "no folder"),
        ({"model": {"settings": {}, "command": ""}}, "needs command"),
        ({"runs": {"together": 0, "one_at_a_time": 0}}, "nothing to run"),
        ({"runs": {"one_at_a_time": 1}}, "2 or more"),
        ({"runs": {"together": "many"}}, "whole number"),
        ({"outputs": {"cars": {"kind": "info"}}}, "needs an address"),
        ({"outputs": {"cost": {"address": "1"}}}, "an input and an output"),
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
        ({"dist": "pert"}, "unknown dist"),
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
        ({"address": {"file": "skims.omx", "matrix": "TIME__*"}}, "no matrix fits TIME"),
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
    p = scopes.plan(s)
    assert p.iloc[0].tolist() == ["today", "", 18.5, 1, 1]
    one = p[p.kind == "one"]
    assert one[one.input == "cost"].cost.tolist() == [10, 20, 30] and set(one[one.input == "cost"].jobs) == {1}
    assert one[one.input == "seed"].seed.tolist() == [3, 5]  # 1 is today's
    both = p[p.kind == "together"]
    # Latin hypercube: one run in each sixth of the range
    assert sorted(((both.cost.astype(float) - 10) / 20 * 6).astype(int)) == list(range(6))
    assert p.equals(scopes.plan(s))


@pytest.mark.parametrize(
    "n, inputs, most", [(25, 5, 0.1), (40, 10, 0.1), (10, 3, 0.2), (3, 2, 1), (4, 2, 1), (5, 8, 1), (1, 1, 1)]
)
def test_inputs_vary_apart(n, inputs, most):
    """In the runs with everything varied, no two inputs go up and down together, or one's effect would look like the other's."""
    for seed in range(20):
        shares = scopes._hypercube(n, inputs, np.random.default_rng(seed))
        assert (
            np.sort((shares * n).astype(int), axis=0) == np.arange(n)[:, None]
        ).all()  # each step of each range once
        if most < 1:
            assert np.abs(np.corrcoef(shares, rowvar=False) - np.eye(inputs)).max() < most


def test_categories_and_yes_no(model):
    text = scope_text(runs={"one_at_a_time": 4, "together": 4})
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
    assert p[p.kind == "together"].toll.value_counts().to_dict() == {True: 2, False: 2}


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
        "b": {"ptype": "lever", "min": 1, "max": 2, "address": {"file": "cars_coefficients.csv", "row": "b"}},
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
        ("trips.speed.mean()", "speed"),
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
    ]
    assert "it broke" in report.html(dataclasses.replace(s, inputs=[]), plan, results)


def test_outputs_with_no_value_in_some_runs():
    i = scopes.Input("a", "lever", "float", [], min=1, max=3, default=1)
    s = scopes.Scope("x", "", None, {}, {"one_at_a_time": 3, "together": 6}, 1, [i], {})
    plan = scopes.plan(s)
    a = plan.a.astype(float)
    results = pd.DataFrame(
        {"problem": "", "up": a, "some": a.where(a.index % 2 == 0), "not today": a.where(a.index > 0), "never": np.nan}
    )
    page = report.html(s, plan, results)
    assert "nan" not in page and page.count('class="nowline"') == 2 and page.count("+1.00") == 3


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
    assert r["kind: b"][~failed].tolist() == [
        0.1 if c < 20 else 0 for c in cost[~failed]
    ]  # 10 households: the first settings.yaml
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "Test &lt;model&gt;" in page and f"{failed.sum()} of {len(r)} runs failed" in page
    assert "<b>seed</b> made no difference to any output" in page
    assert digests(model) == before
    assert not (out / "runs" / r.folder[0] / "out").exists()

    # again: only the failed runs. With more values, only the new ones: 15 and 25 for cost, 0.875 and 1.625 for jobs, 2 and 4 for seed
    assert what_if("run", path).stderr.count("done earlier") == (~failed).sum()
    more = what_if("run", save(model, scope_text(runs={"one_at_a_time": 5})))
    assert more.stderr.count("done earlier") == 1 + 3 + 2 + 2 and more.stderr.count("\nrun ") == 14


def test_same_run_twice_and_a_changed_file(model):
    text = scope_text(runs={"one_at_a_time": 2, "together": 6, "at_once": 4})
    text["inputs"] = {
        "toll": {"ptype": "lever", "dtype": "bool", "address": {"file": "mode.yaml", "setting": "CONSTANTS.toll"}}
    }
    path = save(model, text)
    ran = what_if("run", path)
    r = pd.read_csv(model / "s_runs/results.csv")
    assert ran.returncode == 0 and len(r) == 8 and r.folder.nunique() == 2  # today is True; the rest repeat
    assert ran.stderr.count("done earlier") == 6 and r.cars.nunique() == 1
    assert {p.name for p in (model / "s_runs/runs" / r.folder[1]).iterdir()} == {
        "inputs.json",
        "outputs.json",
        "run.log",
        "configs_2",
    }
    mode = model / "configs/mode.yaml"
    mode.write_text(mode.read_text().replace("18.5", "28.5"))
    assert what_if("run", path).stderr.count("done earlier") == 6
    assert pd.read_csv(model / "s_runs/results.csv").cars.tolist() == pytest.approx([r.cars[0] - 1] * 8)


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


def test_find(model):
    c = scopes.read(save(model, scope_text())).command
    assert ask.find(c, "cost") == [({"file": "mode.yaml", "setting": "CONSTANTS.cost"}, "18.5")]
    assert ask.find(c, "JOBS") == [
        ({"file": "land_use.csv", "column": "jobs"}, "average 75, from 50 to 100")
    ]  # not spare.csv's
    assert ask.find(c, "wait") == [({"file": "skims.omx", "matrix": "WAIT__*"}, "2 matrices")]
    kinds = [changes.kind_of(a, "") for a, _ in ask.find(c, "a")]  # data first
    assert kinds == ["column"] + ["matrix"] * 2 + ["setting"] * (len(kinds) - 3) and len(kinds) > 3
    assert ask.find(c, "note") == []  # a comment in the file
    assert ({"file": "cars_coefficients.csv", "row": "b"}, "0.5") in ask.find(c, "b")


@pytest.mark.parametrize(
    "said, gives", [("1 3", [1, 3]), ("2-4,1", [2, 3, 4, 1]), ("", []), ("0", []), ("3 3", [3]), ("cost1\n9\n2", [2])]
)
def test_picking_from_a_list(monkeypatch, said, gives):
    answers = iter(said.split("\n"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert ask._picks("Which", 5) == gives


def test_new_asks_and_writes_a_file_that_runs(model):
    said = (
        "\n".join(
            [
                "x run -c nowhere",
                f"{sys.executable} model.py run -c over -c configs -d data",  # the first has no such folder
                "nothing like it",
                "cost",
                "cost1",
                "2",
                "1",
                "fuel price",
                "10",
                "5",
                "30",
                "n",
                "jobs",
                "1",
                "",
                "",
                "",
                "y",
                "",
                "0",
                "cars",
                "households.cars.mean()",
                "",
                "2",
                "0",
                "2",
                "My test",
            ]
        )
        + "\n"
    )
    made = what_if("new", model / "new.yaml", stdin=said)
    assert made.returncode == 0, made.stderr + made.stdout
    text = yaml.safe_load((model / "new.yaml").read_text())
    assert text["inputs"] == {
        "fuel price": {
            "ptype": "uncertainty",
            "dtype": "float",
            "min": 10,
            "max": 30,
            "address": {"file": "mode.yaml", "setting": "CONSTANTS.cost"},
        },
        "jobs": {
            "ptype": "lever",
            "dtype": "float",
            "min": 0.5,
            "max": 2,
            "address": {"file": "land_use.csv", "column": "jobs"},
        },
    }
    assert text["outputs"] == {"cars": {"kind": "info", "address": "households.cars.mean()"}}
    assert what_if("run", model / "new.yaml").stderr.count("\nrun ") == 4
    assert what_if("new", model / "new.yaml").returncode == 2  # never over an existing file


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
