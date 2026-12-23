"""Where an input is in the model's files (its address), and one run's own copy with it changed.

An address is one of these, or a list of them that change together:

- a setting:          {file: constants.yaml, setting: costPerMile}   (a.b.c for one inside another)
- a coefficient:      {file: auto_ownership_coefficients.csv, row: coef_cars2_asc}   (column: value)
- a column of a table: {file: land_use.csv, column: PRKCST}   (where: "TAZ < 50" for some rows)
- travel times or costs: {file: skims.omx, matrix: "WLK_TRN_WLK_IWAIT__*"}   (* for any text)

``change`` says what the input's value does: set, multiply, divide or add. Without it, a setting
or coefficient is set, and a column or matrix is multiplied. The model's own files never change:
a run gets its own folders, with links to the files that stay the same.
"""

import csv
import difflib
import fnmatch
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .scope import Command, Input, Scope, ScopeError, load_yaml

KINDS = {
    "setting": {"file", "setting", "change"},
    "row": {"file", "row", "column", "change"},
    "matrix": {"file", "matrix", "change"},
    "column": {"file", "column", "where", "change"},
}
CHANGES = {
    "set": lambda old, v: v,
    "multiply": lambda old, v: old * v,
    "divide": lambda old, v: old / v,
    "add": lambda old, v: old + v,
}
SAMPLE = "households_sample_size"
CACHES = ("network_cache_dir", "cache_dir")  # where a model can keep travel times for its next run
NOTHING = {"multiply": 1, "divide": 1, "add": 0}  # the value that leaves the model as it is


def kind_of(address: dict, where: str) -> str:
    if not isinstance(address, dict) or "file" not in address:
        raise ScopeError(f"{where}: an address starts with file, the name of a file in the model's folders")
    kind = next((k for k in KINDS if k in address), None)
    if kind is None:
        raise ScopeError(f"{where}: with file, an address needs one of setting, row, column or matrix")
    if extra := set(address) - KINDS[kind]:
        raise ScopeError(f"{where}: an address with {kind} has no {', '.join(sorted(extra))}")
    if address.get("change", "set") not in CHANGES:
        raise ScopeError(f"{where}: change must be one of {', '.join(CHANGES)}")
    return kind


def change_of(address: dict) -> str:
    return address.get(
        "change", "multiply" if "matrix" in address or ("column" in address and "row" not in address) else "set"
    )


# --- reading and changing each kind of file ---------------------------------------------------


def _setting(path: Path, dotted: str):
    """(the file's content, the part that holds the setting, its key), or None if it isn't there."""
    content = part = load_yaml(path)
    *outer, last = str(dotted).split(".")
    for k in outer:
        part = part.get(k) if isinstance(part, dict) else None
    if not isinstance(part, dict):
        return None
    last = last if last in part else next((k for k in part if str(k) == last), None)  # a number as a key
    return None if last is None else (content, part, last)


def _texts(part) -> list[str]:
    """Every text in a settings file's content."""
    if isinstance(part, dict | list):
        return [s for v in (part.values() if isinstance(part, dict) else part) for s in _texts(v)]
    return [part] if isinstance(part, str) else []


def _cell(path: Path, row: str, column: str, where: str):
    """(the file's rows, the row's list, the column's place). Read as text, so the rest stays as it is."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if column not in rows[0]:
        raise ScopeError(f"{where}: {path.name} has no column {column} (it has {', '.join(rows[0][:12])})")
    found = [r for r in rows[1:] if r and r[0].strip() == str(row)]
    if len(found) != 1:
        raise ScopeError(f"{where}: {path.name} has {len(found)} rows that start with {row}, and one is needed")
    at = rows[0].index(column)
    found[0] += [""] * (at + 1 - len(found[0]))
    return rows, found[0], at


def _table_column(path: Path, column: str, some: str | None, where: str):
    """(the table as text, which rows change, the column's numbers)."""
    text = pd.read_csv(path, dtype=str, keep_default_na=False)
    if column not in text:
        raise ScopeError(f"{where}: {path.name} has no column {column} (it has {', '.join(text.columns[:40])})")
    rows = np.ones(len(text), bool)
    if some:
        table = pd.read_csv(path)
        try:
            rows = table.index.isin(table.query(some).index)
        except Exception as e:
            raise ScopeError(f"{where}: where: {some}: {e}") from None
        if not rows.any():
            raise ScopeError(f"{where}: where: {some}: no row of {path.name} fits")
    try:
        return text, rows, pd.to_numeric(text[column].replace("", np.nan))
    except ValueError:
        raise ScopeError(f"{where}: {path.name}: {column} isn't a column of numbers") from None


def _matrices(f, wanted, where: str) -> list[str]:
    names, wanted = list(f.root.data._v_children), [wanted] if isinstance(wanted, str) else list(wanted)
    found = [[n for n in names if fnmatch.fnmatchcase(n, w)] for w in wanted]
    if missing := [w for w, n in zip(wanted, found) if not n]:
        near = difflib.get_close_matches(missing[0].strip("*_"), names, 4, 0) or names[:4]
        raise ScopeError(
            f"{where}: no matrix fits {', '.join(missing)} (there are {len(names)}, such as {', '.join(near)})"
        )
    return sorted({n for some in found for n in some})


def readable(path: Path) -> bool:
    """Whether a settings file is valid YAML: a folder can hold one that isn't, and that the model never reads."""
    try:
        return isinstance(load_yaml(path), dict)
    except ScopeError:
        return False


def _tables():
    import tables  # only for skims; both asim_core's and ActivitySim's OMX files need it

    return tables


# --- the model's files, and a run's own ---------------------------------------------------------


class Files:
    """The model's folders, in the order the model looks in them."""

    def __init__(self, configs: list[Path], data: list[Path], settings_file: str = "settings.yaml"):
        self.configs, self.data, self.settings_file = list(configs), list(data), settings_file
        self._named: set[str] | None = None

    def find(self, address: dict, where: str) -> Path:
        name = address["file"]
        for folder in self.configs:
            path = folder / name
            if path.is_file():
                if "setting" not in address or _setting(path, address["setting"]):
                    return path
                if load_yaml(path).get("inherit_settings") is not True:
                    break  # the model reads this file, and no more of this name
        else:
            if path := next((d / name for d in self.data if (d / name).is_file()), None):
                return path
        if "setting" in address and any((c / name).is_file() for c in self.configs):
            raise ScopeError(f"{where}: {name} has no setting {address['setting']}")
        raise ScopeError(f"{where}: no file {name} in {', '.join(map(str, [*self.configs, *self.data]))}")

    def next_file(self, name: str) -> str:
        """The settings file of another name that this one includes or inherits from, as settings_mp.yaml does
        from settings.yaml."""
        for path in (c / name for c in self.configs):
            if path.is_file():
                part = load_yaml(path)
                more = part.get("include_settings") or part.get("inherit_settings")
                if more is not True:
                    return str(more or "")
        return ""

    def chain(self, name: str) -> list[str]:
        """This settings file and those it inherits from by name, the one that wins first."""
        names = [name]
        while (more := self.next_file(names[-1])) and more not in names:
            names.append(more)
        return names

    def settings_of(self, name: str) -> dict:
        """A settings file as the model puts it together: the first folder that has a setting wins, then the files
        it includes or inherits from by name."""
        whole: dict = {}
        for n in reversed(self.chain(name)):
            whole.update(self.own_settings(n))
        return whole

    def own_settings(self, name: str) -> dict:
        """The settings in the files of this name."""
        whole: dict = {}
        for path in (c / name for c in self.configs):
            if path.is_file():
                part = load_yaml(path)
                whole = {**part, **whole}
                if part.get("inherit_settings") is not True:
                    break
        return whole

    def reads(self, path: Path) -> bool:
        """Whether the model's settings name this data file: a folder can hold files it never reads."""
        if self._named is None:
            self._named = set()
            for p in filter(readable, (p for c in self.configs for p in sorted(c.glob("*.yaml")))):
                self._named |= {Path(s).name for s in _texts(load_yaml(p))}
        return any(fnmatch.fnmatchcase(path.name, s) for s in self._named)

    def today(self, address: dict, where: str):
        """The setting's or coefficient's value as the model has it, or for the rest what is there."""
        kind, path = kind_of(address, where), self.find(address, where)
        if path.parent in self.data and not self.reads(path):
            raise ScopeError(f"{where}: the model's settings don't name {path.name}, so the model doesn't read it")
        if kind == "setting":
            _, part, key = _setting(path, address["setting"])
            return part[key]
        if kind == "row":
            _, row, at = _cell(path, address["row"], address.get("column", "value"), where)
            try:
                return float(row[at] or 0)
            except ValueError:
                raise ScopeError(f"{where}: {address['row']} is {row[at]} in {path.name}, not a number") from None
        if kind == "column":
            if change_of(address) == "set":
                raise ScopeError(f"{where}: a column can be multiplied, divided or added to, not set")
            _, rows, numbers = _table_column(path, address["column"], address.get("where"), where)
            return numbers[rows]
        if change_of(address) not in ("multiply", "divide"):
            raise ScopeError(f"{where}: a matrix can only be multiplied or divided: 0 in it means no route")
        with _tables().open_file(str(path)) as f:
            return _matrices(f, address["matrix"], where)


def stuck_at_zero(address: dict, now) -> bool:
    """Whether the input multiplies something that is 0 everywhere today, which leaves it 0."""
    zero = (now.fillna(0) == 0).all() if isinstance(now, pd.Series) else isinstance(now, (int, float)) and now == 0
    return bool(zero) and change_of(address) in ("multiply", "divide")


def set_defaults(scope: Scope) -> None:
    """Check every address, and set each input's default to what the model has today."""
    files = Files(scope.command.configs, scope.command.data)
    if SAMPLE in scope.settings and any(w.split("=")[0] == f"--{SAMPLE}" for w in scope.command.start):
        raise ScopeError(f"model: {SAMPLE} is in the command and under settings: give it once")
    if files.settings_of("calibration.yaml").get("enable"):
        raise ScopeError(
            "model: calibration.yaml is switched on (enable: True), so every run would calibrate the model again and "
            "change its files: leave its folder out of the command, or set enable: False"
        )
    for i in scope.inputs:
        where, defaults = f"inputs: {i.name}", []
        for a in i.address:
            now = files.today(a, where)
            if a["file"] == scope.command.settings_file and str(a.get("setting")).split(".")[0] in scope.settings:
                raise ScopeError(f"{where}: {a['setting']} is given under model: settings too, which would win")
            if change_of(a) == "set":
                if not i.values and (isinstance(now, bool) or not isinstance(now, (int, float))):
                    raise ScopeError(f"{where}: it is {now!r} in the model, not a number: give dtype cat and values")
                defaults.append(now)
            else:
                defaults.append(NOTHING[change_of(a)])
        if any(d != defaults[0] for d in defaults):
            raise ScopeError(
                f"{where}: its addresses have different values today ({', '.join(map(str, defaults))}), "
                "so one value can't stand for them: use change: multiply"
            )
        same = i.default == defaults[0] or (
            not i.values and i.default is not None and np.isclose(i.default, defaults[0])
        )
        if i.default is not None and not same:
            raise ScopeError(
                f"{where}: default is {i.default}, but the model has {defaults[0]} (default can be left out)"
            )
        i.default = defaults[0]
        if not i.values and (i.max < i.default or i.min > i.default):
            raise ScopeError(
                f"{where}: today's value, {i.default:g}, is outside {i.min:g} to {i.max:g}. The range has to include it, "
                "as every run is compared with today"
            )


def _link(source: Path, target: Path) -> None:
    try:
        os.symlink(source, target, target_is_directory=source.is_dir())
    except OSError:  # Windows lets few people make symbolic links, but anyone hard links on the same drive
        if source.is_dir():
            shutil.copytree(source, target)
            return
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)


class RunFiles(Files):
    """One run's folders: the model's own, except that a folder with a changed file is a new
    folder of links, in which the changed file is a copy."""

    def __init__(self, command: Command, folder: Path):
        super().__init__(command.configs, command.data, command.settings_file)
        self.folder, self.linked = folder, {}  # a link in this run's folders: the model's file

    def own(self, path: Path) -> Path:
        """This run's copy of one of the model's files."""
        for kind, folders in (("configs", self.configs), ("data", self.data)):
            for n, old in enumerate(folders):
                if path.parent == old:
                    if self.folder not in old.parents:
                        new = self.folder / f"{kind}_{n + 1}"
                        new.mkdir(parents=True)
                        for p in old.iterdir():
                            self.linked[new / p.name] = p.resolve()
                            _link(p.resolve(), new / p.name)
                        folders[n] = new
                    mine = folders[n] / path.name
                    if source := self.linked.pop(mine, None):
                        mine.unlink()
                        shutil.copy2(source, mine)
                        mine.chmod(0o644)
                    return mine
        raise AssertionError(path)

    def apply(self, i: Input, value) -> None:
        for a in i.address:
            where, kind, change = f"inputs: {i.name}", kind_of(a, ""), CHANGES[change_of(a)]
            path = self.own(self.find(a, where))
            if kind == "setting":
                content, part, key = _setting(path, a["setting"])
                part[key] = change(part[key], value)
                path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8")
            elif kind == "row":
                rows, row, at = _cell(path, a["row"], a.get("column", "value"), where)
                row[at] = repr(change(float(row[at] or 0), value))
                with open(path, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows(rows)
            elif kind == "column":
                text, some, numbers = _table_column(path, a["column"], a.get("where"), where)
                changed = change(numbers[some], value)
                text.loc[some, a["column"]] = ["" if np.isnan(v) else repr(float(v)) for v in changed]
                text.to_csv(path, index=False)
            else:
                with _tables().open_file(str(path), "a") as f:
                    for n in _matrices(f, a["matrix"], where):
                        m = f.root.data._v_children[n]
                        m[:] = change(m[:].astype(np.float64), value).astype(m.dtype)
                self._own_cache()

    def _own_cache(self) -> None:
        """Without a shared cache folder, the model keeps travel times in the run's own output folder.
        In a shared one it would find those of the run before, and use them in place of this run's."""
        for name in ("network_los.yaml", *self.chain(self.settings_file)):
            for path in [c / name for c in self.configs if (c / name).is_file()]:
                if any(k in load_yaml(path) for k in CACHES):
                    path = self.own(path)
                    kept = {k: v for k, v in load_yaml(path).items() if k not in CACHES}
                    path.write_text(yaml.safe_dump(kept, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def settings(self, extra: dict) -> None:
        """Settings for these runs only, on top of the model's own."""
        if extra:
            new = self.folder / "settings"
            new.mkdir(parents=True)
            (new / self.settings_file).write_text(
                yaml.safe_dump({"inherit_settings": True, **extra}, sort_keys=False), encoding="utf-8"
            )
            self.configs.insert(0, new)
