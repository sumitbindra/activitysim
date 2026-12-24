"""Which coefficients stand between an input and an output: where to look when the model
doesn't respond as it should.

It follows names through the model's own files. The input changes a name, such as a land
use column; the annotate files work out others from it; and the step that makes the output
has utilities with those names, each with its coefficients. What a step works out in code,
and what an earlier step chose, is not followed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..spec.legacy import find_config_file, read_coefficient_template, read_coefficients
from .inputs import Model, matrix_names
from .settings import SensitivityInput

NOT_UTILITIES = {"label", "description", "expression"}


@dataclass
class Look:
    """A step that makes the output, and its coefficients that go with the input."""

    step: str
    file: str = ""
    coefficients: dict[str, tuple[float, list[str]]] = field(default_factory=dict)
    """By name: the value, and what each row that uses it is for."""


def _words(text) -> set[str]:
    return set(re.findall(r"[A-Za-z_]\w*", str(text)))


def names_changed(model: Model, i: SensitivityInput) -> set[str]:
    """What the input changes, by the names that the model's formulas have for it, and all
    that the annotate files work out from those."""
    names = set()
    for a in i.address:
        if a.kind == "setting":
            names.add(a.setting.split(".")[-1])
        elif a.kind == "row":
            names.add(str(a.row))
        elif a.kind == "matrix":
            names |= {m.split("__")[0] for m in matrix_names(model, a)}
        else:
            renamed = {a.column}
            for t in model.top.get("input_table_list") or []:
                if Path(str(t.get("filename") or "")).stem == Path(a.file).stem:
                    renamed = {(t.get("rename_columns") or {}).get(a.column, a.column)}
            names |= renamed
    made = []
    for path in _csv_files(model):
        t = _read(path)
        if t is not None and {"Target", "Expression"} <= set(t):
            made += [(str(k), _words(e)) for k, e in zip(t.Target, t.Expression, strict=True)]
    while more := {target for target, used in made if used & names} - names:
        names |= more
    return names


def _csv_files(model: Model) -> list[Path]:
    """Each file as the model finds it: from the first configs folder that has it."""
    first: dict[str, Path] = {}
    for folder in model.configs:
        for p in sorted(folder.glob("*.csv")):
            first.setdefault(p.name, p)
    return list(first.values())


def _read(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path, comment="#", dtype=str)
    except (ValueError, OSError):  # not a table of formulas
        return None


def _settings(part, key: str = "") -> Iterator[tuple[str, str]]:
    """Every setting with a text, however deep it is."""
    if isinstance(part, dict):
        for k, v in part.items():
            yield from _settings(v, str(k))
    elif isinstance(part, list):
        for v in part:
            yield from _settings(v, key)
    elif isinstance(part, str):
        yield key, part


def look_at(model: Model, address: str, i: SensitivityInput, provides: Iterable[tuple[str, dict]]) -> list[Look]:
    """The steps that make what the output's ``address`` reads, with the coefficients that go
    with the input. ``provides``: each step's name, and the tables and columns it writes. A
    step without such a coefficient is there too: its choices don't depend on the input."""
    used, names, found = _words(address), names_changed(model, i), []
    for step, tables in provides:
        if not any(t in used and used & set(columns) for t, columns in tables.items()):
            continue
        try:
            settings = model.settings(f"{step.removesuffix('_simulate')}.yaml")
        except FileNotFoundError:
            continue
        if look := _step(model, step, settings, names):
            found.append(look)
    return found


def _step(model: Model, step: str, settings: dict, names: set[str]) -> Look | None:
    values, template, specs = {}, {}, []
    for key, file in dict.fromkeys(_settings(settings)):
        if not (key in ("COEFFICIENTS", "COEFFICIENT_TEMPLATE") or key.upper().endswith("SPEC")):
            continue
        try:
            path = find_config_file(model.configs, file if file.endswith(".csv") else f"{file}.csv")
        except FileNotFoundError:
            continue
        if key == "COEFFICIENTS":
            values |= {name: c.value for name, c in read_coefficients(path).items()}
        elif key == "COEFFICIENT_TEMPLATE":
            template |= read_coefficient_template(path)
        else:
            t = _read(path)
            if t is not None and "Expression" in t and "Target" not in t:
                specs.append((path.name, t))
    if not specs or not values:
        return None
    look = Look(step, ", ".join(name for name, _ in specs))
    for _, t in specs:
        says = next((c for c in ("Description", "Label") if c in t), "Expression")
        for _, row in t[t.Expression.map(lambda e: bool(_words(e) & names))].iterrows():
            texts = [row[c] for c in t if c.lower() not in NOT_UTILITIES and isinstance(row[c], str)]
            for generic in sorted(set().union(*map(_words, texts)) if texts else ()):
                for name in dict.fromkeys(template.get(generic, {generic: generic}).values()):
                    if name in values:
                        rows = look.coefficients.setdefault(name, (values[name], []))[1]
                        rows += [str(row[says])] if str(row[says]) not in rows else []
    return look
