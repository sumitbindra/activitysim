"""``asim_core find``: lists what the model's files have for a word, with the exact names
that sensitivity.yaml needs, and writes the one chosen into it.

An input is found by its name in the files, or by what a formula says it is for:
"parking" finds the column PRKCST, because a formula described as a parking cost uses it.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import yaml
from pydantic import ValidationError

from .inputs import Model, set_defaults, today
from .mistakes import warnings
from .names import Match, Names, Place, as_address
from .settings import SensitivityAddress, SensitivityConfig, SensitivityInput

MOST = 30  # how many to list
OUTPUTS = {  # every ActivitySim model has these tables and columns
    "cars per household": "households.auto_ownership.mean()",
    "households by number of cars": "households.auto_ownership.value_counts(normalize=True)",
    "tours per person": "len(tours) / len(persons)",
    "tours by mode": "tours.tour_mode.value_counts(normalize=True)",
    "tours by purpose": "tours.primary_purpose.value_counts() / len(persons)",
    "trips per person": "len(trips) / len(persons)",
    "trips by mode": "trips.trip_mode.value_counts(normalize=True)",
}
LEVER = "something that policy sets. If nobody controls it: uncertainty"
NEW_FILE = """\
# What each part means: asim_core/docs/calibrate_and_test.md
enable: False  # asim_core run --sensitivity makes these tests. With True, every run with this folder is these tests
"""


def find(model: Model, words: str) -> tuple[list[str], list[Match], int]:
    """The outputs and the inputs that fit the words, and how many more inputs there are."""
    outputs = [o for o in OUTPUTS if all(w in o for w in words.lower().split())]
    inputs = Names(model).find(words)
    most = MOST - len(outputs)
    return outputs, inputs[:most], max(len(inputs) - most, 0)


def listing(outputs: list[str], inputs: list[Match], more: int) -> list[str]:
    """What was found, with a number for each."""
    said = ["Outputs"] if outputs else []
    said += [f"{n:3}  {name}: {OUTPUTS[name]}" for n, name in enumerate(outputs, 1)]
    said += ["Inputs"] if inputs else []
    for n, m in enumerate(inputs, len(outputs) + 1):
        why = f"  (used for: {m.why})" if m.why else ""
        said.append(f"{n:3}  {_flow(as_address(m.places[0]))}  today: {m.now}{why}")
        by_file: dict[str, list[str]] = {}
        for file, _, name in m.places[1:]:
            by_file.setdefault(file, []).append(name)
        same: dict[str, list[str]] = {}  # the files that have the same ones, on one line
        for file, names in by_file.items():
            same.setdefault(", ".join(names), []).append(file)
        said += [f"     and in {', '.join(files)}: {names}" for names, files in same.items()]
    if more:
        said.append(f"     and {more} more: add a word")
    return said


def add(model: Model, path: Path, words: str, chosen: list, name=None, low=None, high=None) -> list[str]:
    """Write what was chosen (outputs by name, inputs as Match) into ``path``, and say what was
    written. Several inputs become one, which changes them all."""
    said, inputs = [], [m for m in chosen if isinstance(m, Match)]
    for o in (o for o in chosen if not isinstance(o, Match)):
        said.append(insert(path, "outputs", {o: {"address": OUTPUTS[o]}}))
    if inputs:
        entry, means = _input(model, name or words, [p for m in inputs for p in m.places], low, high)
        config = SensitivityConfig(inputs={name or words: SensitivityInput.model_validate(entry)})
        said.append(insert(path, "inputs", {name or words: entry}, {"ptype": LEVER, "min": means}))
        said += [f"Look at this: {w}" for w in warnings(model, config, 1)]
    return said


def _input(model: Model, name: str, places: list[Place], low: float | None, high: float | None) -> tuple[dict, str]:
    """The input that changes these places, checked as a run checks it, and what its values are."""
    addresses: list[dict] = []
    for p in dict.fromkeys(places):
        same_file = next((a for a in addresses if "matrix" in a and p[:2] == (a["file"], "matrix")), None)
        if same_file:  # one address can have several matrices
            before = same_file["matrix"]
            same_file["matrix"] = [*(before if isinstance(before, list) else [before]), p[2]]
        else:
            addresses.append(as_address(p))
    now = [today(model, SensitivityAddress(**a)) for a in addresses]
    data = [a for a in addresses if "column" in a or "matrix" in a]
    if all("column" in a and not np.any(v) for a, v in zip(addresses, now, strict=True)):
        addresses, is_now, means = [{**a, "change": "add"} for a in addresses], 0, "added to today's, which is 0"
    elif data or any(v != now[0] for v in now):
        addresses = [a if a in data else {**a, "change": "multiply"} for a in addresses]
        is_now, means = 1, "times today's"
    else:
        is_now, means = now[0], f"today it is {now[0]}"
    entry: dict = {"ptype": "lever"}
    if isinstance(is_now, bool):
        entry["dtype"] = "bool"
    elif low is None or high is None:
        raise RuntimeError(f"give its range too, --min and --max ({means}). It has to include {is_now:g}")
    else:
        entry |= {"min": low, "max": high}
    entry["address"] = addresses if len(addresses) > 1 else addresses[0]
    try:
        config = SensitivityConfig(inputs={name: SensitivityInput.model_validate(entry)})
    except ValidationError as err:
        raise RuntimeError(err.errors()[0]["msg"].removeprefix("Value error, ")) from None
    set_defaults(model, config)
    return entry, means


# --- writing into the file --------------------------------------------------------


def _flow(address: dict) -> str:
    return yaml.safe_dump(address, default_flow_style=True, sort_keys=False, width=10**6, allow_unicode=True).strip()


def _lines(entry: dict, pad: str, notes: dict[str, str]) -> str:
    """One input or output as the file has it, with each address on one line. ``notes``: comments."""
    ((name, given),) = entry.items()
    lines = [pad + yaml.safe_dump({name: 0}, width=10**6, allow_unicode=True).rsplit(":", 1)[0] + ":"]
    for k, v in given.items():
        if k == "address" and isinstance(v, list):
            lines += [f"{pad * 2}address:", *(f"{pad * 3}- {_flow(a)}" for a in v)]
        elif isinstance(v, dict):
            lines.append(f"{pad * 2}{k}: {_flow(v)}")
        else:
            note = f"  # {notes[k]}" if k in notes else ""
            lines.append(pad * 2 + yaml.safe_dump({k: v}, width=10**6, allow_unicode=True).strip() + note)
    return "\n".join(lines) + "\n"


def insert(path: Path, section: str, entry: dict, notes: dict[str, str] | None = None) -> str:
    """Put an input or output at the end of its section, and leave the rest of the file as it is,
    comments too. Returns what was written."""
    old = path.read_text(encoding="utf-8") if path.exists() else NEW_FILE
    before = yaml.safe_load(old) or {}
    if name := set(entry) & {*(before.get("inputs") or {}), *(before.get("outputs") or {})}:
        raise RuntimeError(f"{path} has {name.pop()} already: give another name (--name)")
    lines = old.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    if section not in before:
        lines += ["\n", f"{section}:\n"]
    # its line, with nothing after it: the entries are on the lines below
    start = next((n for n, x in enumerate(lines) if re.match(rf"{section}:\s*(null|~|\{{\}})?\s*(#.*)?$", x)), None)
    if start is None:
        raise RuntimeError(f"{path} has {section} on one line. Add this to it:\n{_lines(entry, '  ', {})}")
    lines[start] = re.sub(r":\s*(null|~|\{\})", ":", lines[start])
    end = last = start + 1
    while end < len(lines) and not re.match(r"[^\s#]", lines[end]):
        end += 1
        if re.match(r"\s+[^\s#]", lines[end - 1]):
            last = end  # after the last entry, before the blank lines and comments that follow it
    pad = next((m[1] for x in lines[start + 1 : end] if (m := re.match(r"(\s+)[^\s#]", x))), "  ")
    text = _lines(entry, pad, notes or {})
    new = "".join([*lines[:last], text, *lines[last:]])
    if yaml.safe_load(new) != {**before, section: {**(before.get(section) or {}), **entry}}:
        raise RuntimeError(f"{path} isn't laid out in a way that this can add to. Add this to its {section}:\n{text}")
    path.write_text(new, encoding="utf-8")
    return f"Added to {section} in {path}:\n{text.rstrip()}"
