"""Finds inputs in the model's files, and asks for a new scope file's contents."""

import csv
import re
import shlex
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import yaml

import changes
from scope import Command, ScopeError

MOST = 30  # matches to list


def _settings(part, path: str = "") -> Iterator[tuple[str, object]]:
    for k, v in part.items() if isinstance(part, dict) else []:
        if isinstance(v, dict):
            yield from _settings(v, f"{path}{k}.")
        elif isinstance(v, (int, float, bool)):
            yield f"{path}{k}", v


def find(command: Command, word: str) -> list[tuple[dict, str]]:
    """(address, today's value) of every setting, coefficient, table column and matrix whose name has the word."""
    has, found, seen = (lambda s: word.lower() in str(s).lower()), [], set()
    files = changes.Files(command.configs, command.data)
    for folder in command.configs:
        for p in sorted(folder.iterdir()):
            if p.name in seen or p.suffix not in (".yaml", ".csv"):
                continue
            seen.add(p.name)
            if p.suffix == ".yaml":
                found += [
                    ({"file": p.name, "setting": k}, str(v))
                    for k, v in _settings(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
                    if has(k)
                ]
            else:
                with open(p, newline="", encoding="utf-8-sig") as f:
                    rows = [r for r in csv.reader(f) if r]
                if rows and rows[0][:2] == ["coefficient_name", "value"]:
                    found += [
                        ({"file": p.name, "row": r[0]}, r[1])
                        for r in rows[1:]
                        if has(r[0]) and len(r) > 1 and not r[0].startswith("#")
                    ]
    for folder in command.data:
        for p in sorted(folder.iterdir()):
            if p.name in seen or not files.reads(p):
                continue
            seen.add(p.name)
            if p.suffix == ".csv":
                columns = [c for c in pd.read_csv(p, nrows=0) if has(c)]
                table = pd.read_csv(p, usecols=columns) if columns else pd.DataFrame()
                found += [
                    (
                        {"file": p.name, "column": c},
                        f"average {table[c].mean():.4g}, from {table[c].min():.4g} to {table[c].max():.4g}",
                    )
                    for c in table.select_dtypes("number")
                ]
            elif p.suffix == ".omx":
                with changes._tables().open_file(str(p)) as f:
                    names = [n for n in f.root.data._v_children if has(n)]
                groups: dict[str, int] = {}
                for n in names:  # SOV_TIME__AM, SOV_TIME__MD...: one line for all periods
                    g = re.sub(r"__.*", "__*", n)
                    groups[g] = groups.get(g, 0) + 1
                found += [
                    ({"file": p.name, "matrix": g}, f"{n} matri{'x' if n == 1 else 'ces'}") for g, n in groups.items()
                ]
    # data and settings first: they are what a policy or a forecast changes, and coefficients can be hundreds
    return sorted(found, key=lambda f: ["column", "matrix", "setting", "row"].index(changes.kind_of(f[0], "")))


def _line(address: dict) -> str:
    return yaml.safe_dump(address, default_flow_style=True, sort_keys=False, width=10**6).strip()


def show(found: list[tuple[dict, str]]) -> int:
    for n, (address, now) in enumerate(found[:MOST], 1):
        print(f"{n:3}  {_line(address)}   today: {now}")
    if len(found) > MOST:
        print(f"     and {len(found) - MOST} more: try a longer word")
    if not found:
        print("     nothing in the model's files has that in its name")
    return 0 if found else 1


def _ask(question: str, default: str = "") -> str:
    return input(f"{question}{f' [{default}]' if default else ''}: ").strip() or default


def _number(question: str, default: str = "") -> float:
    while True:
        try:
            v = float(_ask(question, default))
            return int(v) if v == int(v) else v
        except ValueError:
            print("  a number, please")


def _picks(question: str, most: int, default: str = "") -> list[int]:
    """Numbers from a list: "1 3", or "1-4" for all from 1 to 4. None for 0 or an empty answer."""
    while True:
        said = re.findall(r"(\d+)\s*-\s*(\d+)|(\d+)|([^\s,])", _ask(question, default))
        found = [n for a, b, one, _ in said for n in (range(int(a), int(b) + 1) if a else [int(one or 0)])]
        if not any(other for *_, other in said) and max(found, default=0) <= most:
            return [n for n in dict.fromkeys(found) if n]
        print(f"  numbers from 1 to {most}, please")


def _inputs(command: Command) -> dict:
    inputs: dict = {}
    print("\nInputs. Give a word from an input's name, such as cost, parking or fare.")
    while word := _ask("\nInput to vary (Enter when done)" if inputs else "Input to vary"):
        found = find(command, word)[:MOST]
        if show(found):
            continue
        picked = [
            found[n - 1][0]
            for n in _picks("Which number (1 3 or 1-4 for several that change together; Enter for none)", len(found))
        ]
        if not picked:
            continue
        name = _ask(
            "Name for the report",
            str(next(picked[0][k] for k in ("setting", "row", "matrix", "column") if k in picked[0])).split(".")[-1],
        )
        times = changes.change_of(picked[0]) == "multiply"
        if times:
            print("  Its values are multiplied: 1 is today, 0.5 half, 2 double.")
        low = _number("Lowest", "0.5" if times else "")
        while (high := _number("Highest", "2" if times else "")) <= low:
            print("  above the lowest, please")
        policy = _ask("Is it something policy sets (y), or just uncertain (n)", "y").lower().startswith("y")
        inputs[name] = {
            "ptype": "lever" if policy else "uncertainty",
            "dtype": "float",
            "min": low,
            "max": high,
            "address": picked if len(picked) > 1 else picked[0],
        }
    return inputs


USUAL = {  # offered as outputs: every ActivitySim model has these tables
    "cars per household": "households.auto_ownership.mean()",
    "households by number of cars": "households.auto_ownership.value_counts(normalize=True)",
    "tours per person": "len(tours) / len(persons)",
    "tours by mode": "tours.tour_mode.value_counts(normalize=True)",
    "trips by mode": "trips.trip_mode.value_counts(normalize=True)",
    "trips per person": "len(trips) / len(persons)",
}


def new(path: Path) -> int:
    """Ask for the model, the inputs, the outputs and the number of runs, and write the scope file."""
    if path.exists():
        raise ScopeError(f"{path} exists already: give another name")
    print("The line you run the model with, such as: asim_core run -c configs -d data")
    while True:
        line = _ask("Command")
        try:
            command = Command.parse(line, path.resolve().parent)
            break
        except (ScopeError, ValueError) as e:
            print(f"  {e}")
    inputs = _inputs(command)
    if not inputs:
        raise ScopeError("no inputs, so there is nothing to run")
    print("\nOutputs:")
    for n, k in enumerate(USUAL, 1):
        print(f"{n:3}  {k}")
    picked = _picks("Which numbers (0 for none)", len(USUAL), " ".join(map(str, range(1, len(USUAL) + 1))))
    outputs = {k: {"kind": "info", "address": v} for n, (k, v) in enumerate(USUAL.items(), 1) if n in picked}
    while name := _ask("Another output's name (Enter when done)"):
        outputs[name] = {"kind": "info", "address": _ask("  how to work it out, such as persons.age.mean()")}
    one = int(_number("\nValues to try for each input on its own", "4"))
    together = int(_number("Runs with all inputs varied at once", str(5 * len(inputs))))
    at_once = int(_number("Runs at the same time", "1"))
    text = {
        "scope": {"name": _ask("Title for the report", path.stem), "desc": ""},
        "model": {"command": line},
        "runs": {"one_at_a_time": one, "together": together, "at_once": at_once},
        "inputs": inputs,
        "outputs": outputs,
    }
    path.write_text(yaml.safe_dump(text, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
    print(
        f"\nWrote {path}. To see the runs: what_if plan {shlex.quote(str(path))}. To do them: what_if run {shlex.quote(str(path))}"
    )
    return 0
