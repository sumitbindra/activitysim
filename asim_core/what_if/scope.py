"""The scope file: which inputs to vary, over which ranges, and which outputs to report.

Its ``scope``, ``inputs`` and ``outputs`` sections are TMIP-EMAT's scope file (YAML). EMAT
leaves ``address`` to each model; here it says where in the ActivitySim model an input is
(changes.py) or how an output is worked out (measures.py). ``model`` and ``runs`` are this
tool's own, and EMAT ignores them.
"""

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SECTIONS = {"scope", "model", "runs", "random_seed", "inputs", "outputs"}
INPUT_KEYS = {"ptype", "desc", "dtype", "default", "min", "max", "values", "address", "shortname"}
OUTPUT_KEYS = {"kind", "desc", "address", "shortname"}
RUNS = {"one_at_a_time": 4, "together": 0, "at_once": 1, "keep_outputs": False}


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

    def levels(self, n: int) -> list:
        """n values from lowest to highest, or every value of a cat or bool."""
        if self.values:
            return list(self.values)
        return self._round(np.linspace(self.min, self.max, n))

    def sample(self, share: np.ndarray) -> list:
        """The value at each share (0 to 1) of the way through the range."""
        if self.values:
            return [self.values[min(int(s * len(self.values)), len(self.values) - 1)] for s in share]
        return self._round(self.min + share * (self.max - self.min))

    def _round(self, v) -> list:
        return [int(x) for x in np.rint(v)] if self.dtype == "int" else [float(f"{x:.6g}") for x in v]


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


@dataclass
class Command:
    """The command that runs the model, with its folders pulled out so each run can have its own."""

    start: list[str]  # the program and anything else on the line, as given
    configs: list[Path]
    data: list[Path]
    folder: Path  # where it runs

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
        return cls(start, c, d, folder)

    def line(self, configs: list[Path], data: list[Path], output: Path) -> list[str]:
        folders = [w for k, ps in (("-c", configs), ("-d", data)) for p in ps for w in (k, str(p))]
        return [*self.start, *folders, "-o", str(output)]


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
    return Input(
        name, ptype, dtype, address, str(g.get("desc") or ""), g.get("min"), g.get("max"), values, g.get("default")
    )


def read(path: Path) -> Scope:
    text = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    text = _known(str(path), text, SECTIONS)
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
    for k in ("one_at_a_time", "together", "at_once"):
        if not isinstance(runs[k], int) or runs[k] < (1 if k == "at_once" else 0):
            raise ScopeError(f"runs: {k} must be a whole number")
    if runs["one_at_a_time"] == 1:
        raise ScopeError("runs: one_at_a_time must be 0 (none), or 2 or more, so that it covers min and max")
    if not runs["one_at_a_time"] and not runs["together"]:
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
    return Scope(
        str(head.get("name") or Path(path).stem),
        str(head.get("desc") or ""),
        Command.parse(model["command"], Path(path).resolve().parent),
        model.get("settings") or {},
        runs,
        int(text.get("random_seed", 1234)),
        inputs,
        outputs,
    )


def _hypercube(n: int, inputs: int, rng: np.random.Generator) -> np.ndarray:
    """n runs' shares (0 to 1) of the way through each input's range: a Latin hypercube, in an order
    that keeps the inputs apart (Iman and Conover, 1982). In a plain one, two inputs can happen to be
    high in the same runs, and what one does then looks like the other's doing."""

    def together(o: np.ndarray) -> float:
        return np.abs(np.corrcoef(o, rowvar=False) - np.eye(inputs)).max()

    order = best = np.column_stack([rng.permutation(n) for _ in range(inputs)])
    if 1 < inputs < n - 1:
        for _ in range(20):
            links = np.corrcoef(order, rowvar=False) + 1e-6 * np.eye(inputs)  # not quite singular
            apart = order @ np.linalg.inv(np.linalg.cholesky(links)).T
            order = apart.argsort(axis=0).argsort(axis=0)
            best = min(best, order, key=together)
    return (best + rng.random((n, inputs))) / n


def plan(scope: Scope) -> pd.DataFrame:
    """Every run's inputs. Run 0 is the model as it is today; then each input at values from its
    lowest to its highest with the others as today; then all of them varied at once, by Latin
    hypercube (EMAT's default): n runs split each range into n equal steps and use each step once,
    so few runs still cover every range."""
    today = {i.name: i.default for i in scope.inputs}
    rows = [{"kind": "today", "input": "", **today}]
    for i in scope.inputs:
        rows += [
            {"kind": "one", "input": i.name, **today, i.name: v}
            for v in (i.levels(scope.runs["one_at_a_time"]) if scope.runs["one_at_a_time"] else [])
            if v != i.default
        ]
    if n := scope.runs["together"]:
        shares = _hypercube(n, len(scope.inputs), np.random.default_rng(scope.seed))
        columns = {i.name: i.sample(shares[:, k]) for k, i in enumerate(scope.inputs)}
        rows += [{"kind": "together", "input": "", **{k: v[j] for k, v in columns.items()}} for j in range(n)]
    seen, kept = set(), []
    for r in rows:  # an int's levels can repeat
        key = (r["kind"], r["input"], *(repr(r[i.name]) for i in scope.inputs))
        if r["kind"] == "together" or key not in seen:
            kept.append(r)
        seen.add(key)
    return pd.DataFrame(kept, columns=["kind", "input", *today]).astype(object).rename_axis("run")
