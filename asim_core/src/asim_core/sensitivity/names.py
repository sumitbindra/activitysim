"""The numbers in the model's files that an input can change, by the names they have
there, and what the model's formulas do with those names.

Two things can make an input do less than it seems to. The model can have the same
constant or coefficient in several files, and an input changes only those it lists. And
a constant can be there without being used: a coefficient file that has the same name
with a value for each purpose (``COEFFICIENT_TEMPLATE``) is used in its place.
"""

from __future__ import annotations

import csv
import fnmatch
import functools
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ..spec.legacy import read_coefficient_template, read_yaml
from .inputs import Model, open_omx
from .settings import SensitivityAddress

CONSTANTS = "CONSTANTS."
GLOBAL = "constants.yaml"  # its settings are constants for every step
TABLES = (".csv", ".gz", ".parquet")
KEPT = ("keep_columns", "drop_columns", "rename_columns", "recode_columns")  # these name columns without using them
WORD = re.compile(r"[A-Za-z_]\w*")
QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")

Place = tuple[str, str, str]  # a file, what kind of address it is, and the name there


def place(a: SensitivityAddress) -> Place:
    return a.file, a.kind, a.target


def as_address(p: Place) -> dict:
    """The place as sensitivity.yaml has it."""
    file, kind, name = p
    return {"file": file, kind: name}


def _numbers(part, path: str = "") -> Iterator[tuple[str, object]]:
    """Every setting that is a number, or yes or no, with the groups that lead to it."""
    for k, v in part.items() if isinstance(part, dict) else ():
        if isinstance(v, dict):
            yield from _numbers(v, f"{path}{k}.")
        elif isinstance(v, (int, float)):
            yield f"{path}{k}", v


def _texts(part) -> Iterator[str]:
    """Every text among the settings, but not the settings' own names."""
    if isinstance(part, dict):
        for k, v in part.items():
            yield from () if k in KEPT else _texts(v)
    elif isinstance(part, list):
        for v in part:
            yield from _texts(v)
    elif isinstance(part, str):
        yield part


def _rows(path: Path) -> list[list[str]]:
    """A CSV file's rows, without those commented out."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        return [r for r in csv.reader(f) if r and not r[0].lstrip().startswith("#")]


@dataclass
class Match:
    """Something that an input can change."""

    places: list[Place]
    """Where the model has it. More than one if several files have it with the same value."""

    now: str
    """Today's value, in words."""

    why: str = ""
    """The formula that it was found by, if it wasn't by its name."""

    constant: str = ""
    """Its name, if it is a constant. Its places can be the coefficients in its place."""


class Names:
    """The names in a model's files. It is made once, as it reads them all."""

    def __init__(self, model: Model):
        self.model = model
        self.settings: dict[str, dict] = {}  # each file's own, without those of a file that it inherits from by name
        next_file = {}
        for file in self._in_configs("*.yaml"):
            try:
                self.settings[file], next_file[file] = self._own(file)
            except Exception:  # a folder can hold files that the model never reads
                continue
        self.chain = [model.settings_file]  # the run's settings file, and those it includes or inherits from
        while (more := next_file.get(self.chain[-1])) and more not in self.chain:
            self.chain.append(more)
        # settings for another way to run the model: they build on the same files, and this run doesn't read them
        self.not_read = {f for f, n in next_file.items() if f not in self.chain and n in self.chain}
        for file in self.not_read:
            del self.settings[file]
        self.sheets = {file: _rows(model.find(_file(file))) for file in self._in_configs("*.csv")}
        self.said = "\n".join(t for s in self.settings.values() for t in _texts(s))

        self.value: dict[Place, object] = {}  # of every setting and coefficient
        for file, settings in self.settings.items():
            self.value |= {(file, "setting", name): v for name, v in _numbers(settings)}
        for file, rows in self.sheets.items():
            if rows and rows[0][0] == "coefficient_name" and "value" in rows[0] and self.names_file(file):
                at = rows[0].index("value")
                self.value |= {(file, "row", r[0].strip()): r[at] for r in rows[1:] if len(r) > at}

        # by a constant's name: where each file that has it gets its value, which can be a coefficient for each purpose
        self.constants: dict[str, dict[str, list[Place]]] = {}
        for p in [p for p in self.value if p[1] == "setting"]:
            if name := constant_name(p):
                self.constants.setdefault(name, {})[p[0]] = [p]
        for file in self.settings:
            for name, rows in self._by_purpose(file).items():
                if name in self.constants:
                    self.constants[name][file] = rows

    def _in_configs(self, pattern: str) -> list[str]:
        """The files of the configs folders, by their place there."""
        return sorted({p.relative_to(c).as_posix() for c in self.model.configs for p in c.rglob(pattern)})

    def _own(self, file: str) -> tuple[dict, str]:
        """The settings in the files of this name, the first folder first, and the file of another name that they
        include or inherit from."""
        whole: dict = {}
        for path in (c / file for c in self.model.configs):
            if path.is_file():
                part = dict(read_yaml(path) or {})
                more = part.pop("include_settings", None) or part.pop("inherit_settings", None)
                whole = {**part, **whole}
                if more is not True:
                    return whole, str(more or "")
        return whole, ""

    def _by_purpose(self, file: str) -> dict[str, list[Place]]:
        """The coefficients of a step that has one for each purpose, by the name that its formulas use."""
        settings = self.model.settings(file)
        template, coefficients = (settings.get(k) for k in ("COEFFICIENT_TEMPLATE", "COEFFICIENTS"))
        if not isinstance(template, str) or not isinstance(coefficients, str):
            return {}
        template, coefficients = (f if f.endswith(".csv") else f"{f}.csv" for f in (template, coefficients))
        try:
            names = read_coefficient_template(self.model.find(_file(template)))
        except (FileNotFoundError, ValueError):
            return {}
        return {
            generic: [(coefficients, "row", name) for name in dict.fromkeys(purposes.values())]
            for generic, purposes in names.items()
        }

    def names_file(self, file: str) -> bool:
        """Whether the settings name a file, by its name or by a pattern such as *.omx."""
        name = Path(file).name
        # (a run also finds x.csv.gz and x.parquet by the name x.csv)
        if name in self.said or (Path(file).suffix in TABLES and f"{name.split('.')[0]}.csv" in self.said):
            return True
        patterns = re.findall(r"[\w./-]*\*[\w.*/-]*", self.said)
        return any(fnmatch.fnmatch(name, Path(p).name) for p in patterns)

    # --- what the formulas do with a name ---------------------------------------

    def in_its_place(self, p: Place) -> list[Place]:
        """The coefficients that the formulas use in the place of this constant, if they do."""
        used = self.constants.get(constant_name(p), {}).get(p[0], [p])
        return used if used != [p] else []

    def elsewhere(self, p: Place) -> list[Place]:
        """Where else the model has the same constant, or the same coefficient with the same value."""
        if p[1] == "row":
            for files in self.constants.values():
                if any(p in places for places in files.values()):
                    return [q for places in files.values() for q in places if q != p]
            return [q for q in self.value if q != p and q[1:] == p[1:] and self.value[q] == self.value.get(p)]
        files = self.constants.get(constant_name(p), {})
        return [q for file, places in files.items() if file != p[0] for q in places]

    def used(self, a: SensitivityAddress) -> bool:
        """Whether anything in the model's formulas and settings has the name, or asim_core's code. 1.x's code can
        too, in a step that it runs, so no is a hint."""
        if a.kind == "setting":
            if not constant_name(place(a)):
                return True  # one of the model's own settings, which its code reads
            names = [k for k in a.setting.split(".") if k != CONSTANTS[:-1] and not k.isdigit()]
        elif a.kind == "row":
            names = [str(a.row)] if a.column is None else []
        elif a.kind == "column":
            names = [self.renamed(a.file).get(a.column, a.column)]
            if f'"{names[0]}"' in _code():
                return True
        else:
            asked = [a.matrix] if isinstance(a.matrix, str) else a.matrix
            names = [
                group.removesuffix("__*")
                for _, group, _ in self.matrices()
                if any(fnmatch.fnmatchcase(group, w) or fnmatch.fnmatchcase(w, group) for w in asked)
            ]
        return not names or any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", self._formulas_text()) for n in names)

    def _formulas_text(self) -> str:
        """All that the model's files say, but for where a coefficient gets its value."""
        if not hasattr(self, "_text"):
            parts = [self.said]
            for rows in filter(None, self.sheets.values()):
                skip = int(rows[0][0] == "coefficient_name")
                parts += [" ".join(r[skip:]) for r in rows]
            for path in (p for e in self.model.ext for p in Path(e).rglob("*.py")):  # a region's own steps
                parts.append(path.read_text(encoding="utf-8", errors="replace"))
            self._text = "\n".join(parts)
        return self._text

    # --- what is there to change ------------------------------------------------

    def renamed(self, file: str) -> dict[str, str]:
        """The names in the model for the columns of a data file, where they differ from the file's."""
        for t in self.model.top.get("input_table_list") or []:
            if Path(str(t.get("filename") or "")).name == Path(file).name:
                return t.get("rename_columns") or {}
        return {}

    def tables(self) -> dict[str, Path]:
        """The data tables that the settings name."""
        found: dict[str, Path] = {}
        for p in (p for d in self.model.data for p in sorted(d.iterdir()) if p.suffix in TABLES):
            if self.names_file(p.name):
                found.setdefault(p.name, p)
        return found

    def matrices(self) -> list[tuple[str, str, int]]:
        """SOV_TIME__AM, SOV_TIME__MD and so on, as SOV_TIME__*, with the file and how many there are."""
        if not hasattr(self, "_matrices"):
            groups: dict[tuple[str, str], int] = {}
            for file, path in self.model.skims().items():
                with open_omx(path) as f:
                    for name in f.root.data._v_children:
                        group = re.sub(r"__.*", "__*", name)
                        groups[file, group] = groups.get((file, group), 0) + 1
            self._matrices = [(file, group, n) for (file, group), n in sorted(groups.items())]
        return self._matrices

    def _formulas(self) -> Iterator[tuple[str, str]]:
        """What each formula says it is for, and the formula."""
        for rows in filter(None, self.sheets.values()):
            head = [h.strip().lower() for h in rows[0]]
            if "expression" in head:
                at = head.index("expression")
                said = [head.index(h) for h in ("description", "target", "label") if h in head]
                for r in (r for r in rows[1:] if len(r) > at):
                    yield "; ".join(r[k].strip() for k in said if k < len(r) and r[k].strip()), r[at]

    def find(self, words: str) -> list[Match]:
        """Every number whose name has all the words, or that a formula with them in its description uses."""
        wanted = words.lower().split()

        def has(text) -> bool:
            return all(w in str(text).lower() for w in wanted)

        # a name in a formula: what the formula is for. Matrices are named in quotes, and the rest are not
        used: dict[str, str] = {}
        skims: dict[str, str] = {}
        for said, formula in filter(lambda f: has(f[0]), self._formulas()):
            for w in WORD.findall(QUOTED.sub("", formula)):
                used.setdefault(w, said.split("; ")[0])
            for w in WORD.findall(" ".join(QUOTED.findall(formula))):
                skims.setdefault(w, said.split("; ")[0])

        found = list(self._columns_found(has, used))
        groups: dict[str, list[tuple[Place, int]]] = {}  # (a model can have a file for each time of day)
        for file, group, n in self.matrices():
            name = group.removesuffix("__*")
            if has(name) or name in skims:
                groups.setdefault(group, []).append(((file, "matrix", group), n))
        for group, some in groups.items():
            n, name = sum(n for _, n in some), group.removesuffix("__*")
            now = f"{n} matri{'x' if n == 1 else 'ces'}"
            found.append(Match([p for p, _ in some], now, "" if has(name) else skims[name]))
        same: dict[tuple, Match] = {}  # one line for a constant or coefficient that several files have
        for name, files in self.constants.items():
            why = "" if has(name) else next((used[k] for k in name.split(".") if k in used), None)
            if why is not None:
                for places in files.values():
                    now = ", ".join(dict.fromkeys(str(self.value.get(p, "")) for p in places))
                    same.setdefault((name, now), Match([], now, why, name)).places += places
        listed = {p for m in same.values() for p in m.places}
        for p, now in self.value.items():
            if p not in listed and has(p[2]) and not constant_name(p):
                same.setdefault((p[1:], str(now)), Match([], str(now))).places.append(p)
        # the very name first. Then data and settings, which a policy or a forecast changes. Coefficients can be many
        order = ["column", "matrix", "setting", "column why", "setting why", "matrix why", "row"]

        def rank(m: Match) -> tuple:
            _, kind, name = ("", "setting", m.constant) if m.constant else m.places[0]
            names = {name.lower(), name.lower().split(".")[-1]}
            return words.lower() not in names, order.index(kind + (" why" if m.why else ""))

        return sorted([*found, *same.values()], key=rank)

    def _columns_found(self, has, used: dict[str, str]) -> Iterator[Match]:
        for file, path in self.tables().items():
            names, renamed = _columns(path), self.renamed(file)
            some = {c: "" if has(c) or has(renamed.get(c, c)) else used.get(renamed.get(c, c)) for c in names}
            # (a zone's or a person's own number is in many formulas, and nothing to change)
            some = {c: why for c, why in some.items() if why is not None}
            some = {c: why for c, why in some.items() if not (why and renamed.get(c, c).lower().endswith("_id"))}
            if some:
                read = pd.read_parquet if path.suffix == ".parquet" else pd.read_csv
                table = read(path, **{"columns" if path.suffix == ".parquet" else "usecols": list(some)})
                for c in table.select_dtypes("number"):
                    average, low, high = (
                        f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}" for v in table[c].agg(["mean", "min", "max"])
                    )
                    yield Match([(file, "column", c)], f"average {average}, from {low} to {high}", some[c])


def _file(name: str) -> SensitivityAddress:
    """An address in a CSV file of the configs folders, to look the file up."""
    return SensitivityAddress(file=name, row="any")


@functools.cache
def _code() -> str:
    """asim_core's own code: it uses some columns by name, such as PNUM."""
    return "\n".join(p.read_text(encoding="utf-8") for p in Path(__file__).parents[1].rglob("*.py"))


def _columns(path: Path) -> list[str]:
    return pq.read_schema(path).names if path.suffix == ".parquet" else list(pd.read_csv(path, nrows=0))


def constant_name(p: Place) -> str:
    """The name of a constant for the model's formulas: a setting under CONSTANTS, or in constants.yaml."""
    file, kind, name = p
    if kind != "setting":
        return ""
    if name.startswith(CONSTANTS):
        return name.removeprefix(CONSTANTS)
    return name if Path(file).name == GLOBAL else ""
