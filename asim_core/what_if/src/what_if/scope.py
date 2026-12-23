"""The scope file: which inputs to vary, over which ranges, and which outputs to report.

Its ``scope``, ``inputs`` and ``outputs`` sections are TMIP-EMAT's scope file (YAML). EMAT
leaves ``address`` to each model; here it says where in the ActivitySim model an input is
(changes.py) or how an output is worked out (measures.py). ``model``, ``runs`` and
``what_leads_to`` are this tool's own, and EMAT ignores them.
"""

import operator
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SECTIONS = {"scope", "model", "runs", "random_seed", "inputs", "outputs", "what_leads_to"}
INPUT_KEYS = {"ptype", "desc", "dtype", "default", "min", "max", "dist", "corr", "values", "address", "shortname"}
OUTPUT_KEYS = {"kind", "desc", "address", "shortname"}
# together: None is 10 for each input, EMAT's usual number
RUNS = {"one_at_a_time": 4, "together": None, "checks": 6, "at_once": 1, "keep_outputs": False}
OWN = {"run", "kind", "input", "folder", "problem"}  # columns of results.csv that aren't an input or output
SIDES = {"<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}


class ScopeError(Exception):
    """A mistake in the scope file, in words for the person who wrote it."""


@dataclass
class Input:
    name: str
    ptype: str  # EMAT's: uncertainty, or lever (a policy)
    dtype: str
    address: list[dict]
    desc: str = ""
    min: float | None = None
    max: float | None = None
    values: list = field(default_factory=list)  # for dtype cat and bool
    default: object = None  # today's value: read from the model (changes.py)
    dist: object = None  # EMAT's: which values are more likely
    corr: dict = field(default_factory=dict)  # EMAT's: other inputs this one goes up (or down) with

    def levels(self, n: int) -> list:
        """n values from lowest to highest, or every value of a cat or bool."""
        if self.values:
            return list(self.values)
        return self._round(np.linspace(self.min, self.max, n))

    def _round(self, v) -> list:
        return [int(x) for x in np.rint(v)] if self.dtype == "int" else [float(f"{x:.6g}") for x in v]


@dataclass
class Question:
    """A result to find the causes of, such as ``transit tours < 0.25``."""

    output: str
    side: str
    limit: float

    def __str__(self) -> str:
        return f"{self.output} {self.side} {self.limit:g}"

    def yes(self, values) -> pd.Series:
        return SIDES[self.side](values, self.limit)


@dataclass
class Scope:
    name: str
    desc: str
    command: "Command"
    settings: dict
    runs: dict
    seed: int
    inputs: list[Input]
    outputs: dict[str, dict]  # name: {address, desc}
    questions: list[Question] = field(default_factory=list)


@dataclass
class Command:
    """The command that runs the model, with its folders pulled out so each run can have its own."""

    start: list[str]  # the program and anything else on the line, as given
    configs: list[Path]
    data: list[Path]
    folder: Path  # where it runs
    settings_file: str = "settings.yaml"

    @classmethod
    def parse(cls, line: str, folder: Path) -> "Command":
        start, found, words = (
            [],
            {"-w": [], "-c": [], "-d": [], "-o": []},
            iter(shlex.split(line.replace("\\", "/") if os.name == "nt" else line)),
        )
        long = {"--working_dir": "-w", "--config": "-c", "--data": "-d", "--output": "-o"}
        for w in words:
            name, _, value = w.partition("=")
            key = long.get(name, name)
            if key in found:
                value = value or next(words, None)
                if value is None:
                    raise ScopeError(f"model: command: {w} needs a folder after it")
                found[key].append(value)
            else:
                start.append(w)
        folder = (folder / (found["-w"] or ["."])[-1]).resolve()
        # as ActivitySim without -c or -d
        c, d = (
            [(folder / p).resolve() for p in found[k] or [default]]
            for k, default in (("-c", "configs"), ("-d", "data"))
        )
        for p in c + d:
            if not p.is_dir():
                raise ScopeError(f"model: command: there is no folder {p}")
        settings = _option(start, "-s", "--settings_file") or "settings.yaml"
        return cls(start, c, d, folder, settings if settings.lower().endswith(".yaml") else f"{settings}.yaml")

    def line(self, configs: list[Path], data: list[Path], output: Path) -> list[str]:
        folders = [w for k, ps in (("-c", configs), ("-d", data)) for p in ps for w in (k, str(p))]
        return [*self.start, *folders, "-o", str(output)]


def _option(words: list[str], *names: str) -> str | None:
    """The value of an option on the command line, or None without it."""
    for w, after in zip(words, [*words[1:], ""]):
        name, _, value = w.partition("=")
        if name in names:
            return value or after
    return None


def _known(where: str, given, allowed: set) -> dict:
    if not isinstance(given, dict):
        raise ScopeError(f"{where}: expected 'name: value' lines")
    if extra := sorted(set(given) - allowed):
        raise ScopeError(f"{where}: unknown {', '.join(extra)} (known: {', '.join(sorted(allowed))})")
    return given


def _input(name: str, given) -> Input:
    where = f"inputs: {name}"
    g = _known(where, given, INPUT_KEYS)
    ptype = {
        "uncertainty": "uncertainty",
        "exogenous uncertainty": "uncertainty",
        "lever": "lever",
        "policy lever": "lever",
    }.get(g.get("ptype"))
    if ptype is None:
        raise ScopeError(f"{where}: ptype must be lever (something policy sets) or uncertainty")
    dtype = {"real": "float", "integer": "int", "categorical": "cat"}.get(g.get("dtype"), g.get("dtype", "float"))
    if dtype not in ("float", "int", "bool", "cat"):
        raise ScopeError(f"{where}: dtype must be float, int, bool or cat, not {dtype}")
    if "address" not in g:
        raise ScopeError(f"{where}: needs an address, which says where it is in the model")
    address = g["address"] if isinstance(g["address"], list) else [g["address"]]
    values = [False, True] if dtype == "bool" else list(g.get("values") or [])
    if dtype == "cat" and not values:
        raise ScopeError(f"{where}: dtype cat needs values, a list")
    if not values:
        numbers = [g.get("min"), g.get("max")]
        if (
            not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in numbers)
            or not numbers[0] < numbers[1]
        ):
            raise ScopeError(f"{where}: needs min and max, two numbers with min below max")
    corr = g.get("corr") or {}
    if not isinstance(corr, dict) or not all(isinstance(r, (int, float)) and -1 <= r <= 1 for r in corr.values()):
        raise ScopeError(f"{where}: corr is other inputs' names, each with a number from -1 to 1")
    return Input(
        name,
        ptype,
        dtype,
        address,
        str(g.get("desc") or ""),
        g.get("min"),
        g.get("max"),
        values,
        g.get("default"),
        g.get("dist"),
        corr,
    )


def _question(given, outputs: dict) -> Question:
    if isinstance(given, dict) and len(given) == 1:  # "tours by mode: WALK > 0.5" without quotes, as YAML reads it
        given = ": ".join(map(str, *given.items()))
    parts = re.fullmatch(r"(.+?)\s*(<=|>=|<|>)\s*([-+.\deE]+)", str(given).strip())
    try:
        q = Question(parts[1], parts[2], float(parts[3]))
    except (TypeError, ValueError):
        raise ScopeError(f"what_leads_to: {given}: expected an output, < or >, and a number") from None
    if not any(q.output == o or q.output.startswith(f"{o}: ") for o in outputs):
        raise ScopeError(f"what_leads_to: {given}: there is no output {q.output} (there are: {', '.join(outputs)})")
    return q


def load_yaml(path: Path) -> dict:
    """What a YAML file has, or in one line what is wrong with it and where."""
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        at = getattr(e, "problem_mark", None)
        raise ScopeError(
            f"{path}{f', line {at.line + 1}' if at else ''}: not valid YAML: {getattr(e, 'problem', None) or e}"
        ) from None


def read(path: Path) -> Scope:
    text = load_yaml(path)
    text = _known(str(path), text, SECTIONS)
    if "inputs" in text and not text["inputs"]:
        raise ScopeError(f"{path} has no inputs yet. To find one by a word: what_if add {path} parking")
    for k in ("scope", "model", "inputs", "outputs"):
        if not text.get(k):
            raise ScopeError(f"{path}: the section '{k}' is missing or empty")
    head, model = (
        _known("scope", text["scope"], {"name", "desc"}),
        _known("model", text["model"], {"command", "settings"}),
    )
    if not model.get("command"):
        raise ScopeError("model: needs command, the line you run the model with")
    runs = {**RUNS, **_known("runs", text.get("runs") or {}, set(RUNS))}
    for k in ("one_at_a_time", "together", "checks", "at_once"):
        if runs[k] is None and k == "together":
            continue
        if not isinstance(runs[k], int) or runs[k] < (1 if k == "at_once" else 0):
            raise ScopeError(f"runs: {k} must be a whole number")
    if runs["one_at_a_time"] == 1:
        raise ScopeError("runs: one_at_a_time must be 0 (none), or 2 or more, so that it covers min and max")
    if runs["one_at_a_time"] == runs["together"] == 0:
        raise ScopeError("runs: one_at_a_time and together are both 0, so there is nothing to run")
    outputs = {}
    for name, given in text["outputs"].items():
        given = _known(f"outputs: {name}", given, OUTPUT_KEYS)
        if not isinstance(given.get("address"), str):
            raise ScopeError(f"outputs: {name}: needs an address, how to work it out from the model's tables")
        outputs[str(name)] = given
    inputs = [_input(str(n), g) for n, g in text["inputs"].items()]
    if both := {i.name for i in inputs} & set(outputs):
        raise ScopeError(f"the same name is an input and an output: {', '.join(sorted(both))}")
    if taken := OWN & ({i.name for i in inputs} | set(outputs)):
        raise ScopeError(f"{', '.join(sorted(taken))}: results.csv has a column with that name, so give it another")
    for i in inputs:
        if unknown := set(i.corr) - {j.name for j in inputs if j is not i}:
            raise ScopeError(f"inputs: {i.name}: corr: there is no other input {', '.join(map(str, sorted(unknown)))}")
    return Scope(
        str(head.get("name") or Path(path).stem),
        str(head.get("desc") or ""),
        Command.parse(model["command"], Path(path).resolve().parent),
        model.get("settings") or {},
        runs,
        int(text.get("random_seed", 1234)),
        inputs,
        outputs,
        [_question(q, outputs) for q in text.get("what_leads_to") or []],
    )


def plan(scope: Scope, together: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every run's inputs. Run 0 is the model as it is today; then each input at values from its
    lowest to its highest with the others as today; then the runs with every input varied (explore.py)."""
    today = {i.name: i.default for i in scope.inputs}
    rows = [{"kind": "today", "input": "", **today}]
    for i in scope.inputs:
        values = i.levels(scope.runs["one_at_a_time"]) if scope.runs["one_at_a_time"] else []
        # an int's levels can repeat
        rows += [{"kind": "one", "input": i.name, **today, i.name: v} for v in dict.fromkeys(values) if v != i.default]
    if together is not None:
        rows += [{"kind": "together", "input": "", **r} for r in together.to_dict("records")]
    return pd.DataFrame(rows, columns=["kind", "input", *today]).astype(object).rename_axis("run")
