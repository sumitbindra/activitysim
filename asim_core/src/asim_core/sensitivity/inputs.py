"""Reads an input's value in the model today, and writes the files of one run in which
it is changed.

The model's own files are never changed. A run gets a configs and a data folder that
hold only the files that differ, and that come before the model's own folders, so
that asim_core finds them first.
"""

from __future__ import annotations

import csv
import fnmatch
import re
import shutil
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..calibration.settings import FILE_NAME as CALIBRATION_SETTINGS_FILE_NAME
from ..cpus import available
from ..day_state_settings import last_to_change
from ..inputs.reader import find_data_file
from ..skims import omx_files_from_settings
from ..spec.legacy import find_config_file, read_settings
from .settings import SENSITIVITY_SETTINGS_FILE_NAME, SensitivityAddress, SensitivityConfig, SensitivityInput

CHANGES = {
    "set": lambda old, v: v,
    "multiply": lambda old, v: old * v,
    "divide": lambda old, v: old / v,
    "add": lambda old, v: old + v,
}
# the value that leaves the model as it is today
NOTHING = {"multiply": 1.0, "divide": 1.0, "add": 0.0}
LOS = "network_los.yaml"
WRITE = "write_tables"


# --- finding and reading ----------------------------------------------------------


class Model:
    """The model's folders, and what is in them as a run finds it. ``extra``: settings
    for every test, on top of the model's own."""

    def __init__(
        self,
        configs: Sequence[str | Path],
        data: Sequence[str | Path],
        settings_file: str = "settings.yaml",
        extra: dict | None = None,
    ):
        self.configs = [Path(c).resolve() for c in configs]
        self.data = [Path(d).resolve() for d in data]
        self.settings_file = settings_file if settings_file.lower().endswith(".yaml") else f"{settings_file}.yaml"
        self.top = {**self.settings(self.settings_file), **(extra or {})}
        self.calibrates = bool(
            read_settings(self.configs, CALIBRATION_SETTINGS_FILE_NAME, mandatory=False).get("enable")
        )

    def settings(self, file: str) -> dict:
        """A settings file, with all that it inherits."""
        return read_settings(self.configs, file)

    def find(self, a: SensitivityAddress) -> Path:
        """The file of an address, looked for as the model does."""
        if a.kind != "matrix":
            try:
                return find_config_file(self.configs, a.file)
            except FileNotFoundError:
                if a.kind != "column":
                    raise
        return find_data_file(a.file, self.data)

    def skims(self) -> dict[str, Path]:
        """The OMX files, by their place in the data folder that has them."""
        files = omx_files_from_settings(self.configs, self.data)
        return {next(p.relative_to(d) for d in self.data if d in p.parents).as_posix(): p for p in files}


def open_omx(path: Path, mode: str = "r"):
    try:
        import tables
    except ImportError:
        raise RuntimeError("OMX files need PyTables: uv pip install 'asim_core[omx]'") from None
    return tables.open_file(str(path), mode)


def _part(content: dict, dotted: str) -> tuple[dict, object]:
    """The group that holds a setting, and its key there."""
    part, keys = content, str(dotted).split(".")
    for n, key in enumerate(keys):
        # a key can be a number in the file
        key = next((k for k in part if str(k) == key), None)
        if key is None:
            raise ValueError(f"there is no setting {dotted}")
        if n + 1 == len(keys):
            return part, key
        part = part[key]
        if not isinstance(part, dict):
            raise ValueError(f"there is no setting {dotted}")


def _cell(path: Path, a: SensitivityAddress) -> tuple[list[list[str]], list[str], int]:
    """A CSV file's rows, the row asked for, and the place of the value in it. All as
    text, so that the rest of the file stays as it is."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    column = a.column or "value"
    if column not in rows[0]:
        raise ValueError(f"no column {column} (there are {', '.join(rows[0][:12])})")
    found = [r for r in rows[1:] if r and r[0].strip() == str(a.row)]
    if len(found) != 1:
        raise ValueError(f"{len(found)} rows start with {a.row}, and one is needed")
    at = rows[0].index(column)
    found[0].extend([""] * (at + 1 - len(found[0])))
    return rows, found[0], at


def _table(path: Path, a: SensitivityAddress) -> tuple[pd.DataFrame, pd.Series]:
    """A data table, and the numbers of its column that change. A CSV file's table is
    text, so that the rest of the file stays as it is."""
    parquet = path.suffix == ".parquet"
    if parquet:
        table = pd.read_parquet(path)
    else:
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if a.column not in table:
        some = ", ".join(map(str, table.columns[:40]))
        raise ValueError(f"no column {a.column} (there are {some})")
    numbers = pd.to_numeric(table[a.column].replace("", np.nan))
    if a.where:
        numbers = numbers.loc[(table if parquet else pd.read_csv(path)).query(a.where).index]
    if numbers.empty:
        raise ValueError(f"no row fits where: {a.where}")
    return table, numbers


def matrix_names(model: Model, a: SensitivityAddress) -> list[str]:
    """The names of the matrices that an address stands for."""
    with open_omx(model.find(a)) as f:
        return _matrices(f, a)


def _matrices(f, a: SensitivityAddress) -> list[str]:
    """The names of the matrices that the address asks for, in an open OMX file."""
    names, found = sorted(f.root.data._v_children), set()
    for wanted in [a.matrix] if isinstance(a.matrix, str) else a.matrix:
        fits = fnmatch.filter(names, wanted)
        if not fits:
            some = ", ".join(names[:6])
            raise ValueError(f"no matrix {wanted} (there are {len(names)}: {some}...)")
        found.update(fits)
    return sorted(found)


def _today(model: Model, a: SensitivityAddress):
    """A setting's or row's value, or the numbers of a column, or matrix names."""
    if a.kind == "setting":
        part, key = _part(model.settings(a.file), a.setting)
        return part[key]
    path = model.find(a)
    if a.kind == "row":
        _, row, at = _cell(path, a)
        return float(row[at] or 0)
    if a.kind == "column":
        return _table(path, a)[1]
    return matrix_names(model, a)


def set_defaults(model: Model, config: SensitivityConfig) -> None:
    """Check every address, and set each input's default to what the model has today."""
    for name, i in config.inputs.items():
        defaults = []
        for a in i.address:
            try:
                now = _today(model, a)
            except Exception as err:
                raise RuntimeError(f"input {name}: {a.file}: {err}") from err
            if a.file == model.settings_file and a.setting.split(".")[0] in config.settings:
                raise RuntimeError(f"input {name}: {a.setting} is under settings too")
            if a.change != "set":
                defaults.append(NOTHING[a.change])
                continue
            number = isinstance(now, (int, float)) and not isinstance(now, bool)
            if not i.values and not number:
                raise RuntimeError(
                    f"input {name}: it is {now!r} today, not a number: give dtype cat (or bool) and values"
                )
            defaults.append(now)
        if any(d != defaults[0] for d in defaults):
            raise RuntimeError(
                f"input {name}: its addresses have different values today: {defaults}. "
                "One value can't stand for them, so use change: multiply"
            )
        if i.default is not None and i.default != defaults[0]:
            raise RuntimeError(f"input {name}: default is {i.default}, but the model has {defaults[0]}")
        i.default = defaults[0]
        if i.values and i.default not in i.values:
            raise RuntimeError(
                f"input {name}: today's value, {i.default}, is not one of its values, "
                f"{i.values}. Every run is compared with today, so include it"
            )
        if not i.values and not i.min <= i.default <= i.max:
            raise RuntimeError(
                f"input {name}: today's value, {i.default:g}, is outside {i.min:g} to "
                f"{i.max:g}. Every run is compared with today, so include it"
            )
    for e in config.expect:
        if e.elasticity and config.inputs[e.when].near_today() is None:
            raise RuntimeError(
                f"expect: the elasticity of {e.then} is measured with {e.when} 10% above or below today's "
                f"value, {config.inputs[e.when].default:g}, and neither is in its range"
            )


def end_after_the_last_step(model: Model, config: SensitivityConfig) -> None:
    """If every output says which step it comes from, end the runs after the last of those steps, and the car step
    that follows it (``day_state.yaml``)."""
    models = list(model.top.get("models") or [])
    for name, o in config.outputs.items():
        if o.step is not None and o.step not in models:
            raise RuntimeError(f"output {name}: the model's settings have no step {o.step} in models")
    steps = [o.step for o in config.outputs.values()]
    if None in steps or "models" in config.settings or WRITE not in models:
        return
    last = max(last_to_change(step, models) for step in steps)
    if last > models.index(WRITE):
        return
    shorter = {"models": [*models[: last + 1], WRITE]}
    if groups := model.top.get("multiprocess_steps"):
        groups = [g for g in groups if g["begin"] in shorter["models"]]
        if groups[-1]["begin"] != WRITE:  # the tables of every process together
            groups.append({"name": f"mp_{WRITE}", "begin": WRITE})
        shorter["multiprocess_steps"] = groups
    config.settings.update(shorter)
    model.top.update(shorter)


# --- what looks wrong, but could be meant -----------------------------------------


def warnings(model: Model, config: SensitivityConfig, processes: int) -> list[str]:
    """What to look at before the runs start. ``processes``: how many each run uses."""
    said, everywhere = [], {}
    for file in sorted({p.relative_to(c).as_posix() for c in model.configs for p in c.rglob("*.yaml")}):
        try:
            everywhere[file] = model.settings(file)
        except Exception:  # a folder can hold files that the model never reads
            continue
    text = "\n".join(map(str, everywhere.values()))
    for name, i in config.inputs.items():
        mine = {(a.file, a.setting) for a in i.address}
        for a in i.address:
            if a.kind in ("column", "matrix") and not _is_named(a.file, text):
                said.append(f"{name}: the model's settings don't name {a.file}")
            now = 1 if a.kind == "matrix" else _today(model, a)
            if a.change in ("multiply", "divide") and not np.any(now):
                said.append(f"{name}: {a.target} is 0 today, so multiplying does nothing")
            if a.kind == "setting" and "." in a.setting:
                for file, content in everywhere.items():
                    try:
                        part, key = _part(content, a.setting)
                    except ValueError:
                        continue
                    if (file, a.setting) not in mine and part[key] == now:
                        said.append(
                            f"{name}: {file} has {a.setting} too, with the same value, "
                            "and it stays as it is. To change both, list both addresses"
                        )
                        mine.add((file, a.setting))
    at_once = config.runs.at_once
    if at_once > 1 and at_once * processes > available():
        said.append(
            f"{at_once} runs at once with {processes} process(es) each is more than this machine's {available()} cores"
        )
    return said


def _is_named(file: str, text: str) -> bool:
    """Whether settings name a data file, by its name or by a pattern such as *.omx."""
    if Path(file).name in text:
        return True
    patterns = re.findall(r"[\w./-]*\*[\w.*/-]*", text)
    return any(fnmatch.fnmatch(Path(file).name, Path(p).name) for p in patterns)


# --- writing one run's files ------------------------------------------------------


class RunFiles:
    """The configs and data of one run that differ from the model's own. ``shared``: the
    folder with the converted travel times of the runs that don't change them."""

    def __init__(self, model: Model, folder: Path, shared: Path):
        self.model, self.folder, self.shared = model, folder, shared
        self.configs, self.data = folder / "configs", folder / "data"
        self.output = folder / "output"
        self.yaml: dict[str, dict] = {}  # by file: the settings that differ
        self.skims_changed = False

    def write(self, config: SensitivityConfig, values: dict) -> None:
        """Write the files for a run with these values of the inputs."""
        for folder in (self.configs, self.data, self.output):
            folder.mkdir(parents=True)
        for name, i in config.inputs.items():
            if values[name] != i.default:
                self._apply(i, values[name])
        # each run is a whole one, so there is nothing to keep its tables after every step for
        whole = {"resume_after": None} if self.model.top.get("resume_after") else {}  # (that is for a calibration)
        self._differ(self.model.settings_file, {"checkpoints": False, **whole, **config.settings})
        self._travel_times()
        # the run itself is a normal one, of the model as it is: calibrated already, if it is to be
        self.yaml[SENSITIVITY_SETTINGS_FILE_NAME] = {"enable": False}
        if self.model.calibrates:
            self.yaml[CALIBRATION_SETTINGS_FILE_NAME] = {"enable": False}
        for file, content in self.yaml.items():
            path = self.configs / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def _differ(self, file: str, settings: dict) -> None:
        """Settings of this run, on top of those in the model's own file."""
        self.yaml.setdefault(file, {"inherit_settings": True}).update(settings)

    def _travel_times(self) -> None:
        """Say where this run's converted travel times are: with the other runs' if they are
        the same, and else in its own folder, where they go when it is done."""
        if not self.skims_changed:
            self._differ(LOS, {"read_skim_cache": True, "network_cache_dir": str(self.shared)})
            return
        own = {"read_skim_cache": False, "write_skim_cache": False, "network_cache_dir": str(self.output / "cache")}
        # by name: a pattern would find only the changed files, which come first
        self._differ(LOS, {**own, "taz_skims": list(self.model.skims())})

    def _own(self, a: SensitivityAddress) -> tuple[Path, Path]:
        """The file to read, and where this run's own goes. They are the same when an
        earlier input changed the file already."""
        path = self.model.find(a)
        in_configs = any(c in path.parents for c in self.model.configs)
        mine = (self.configs if in_configs else self.data) / Path(a.file).parent
        mine.mkdir(parents=True, exist_ok=True)
        mine = mine / path.name
        return (mine if mine.exists() else path), mine

    def _apply(self, i: SensitivityInput, value) -> None:
        for a in i.address:
            change = CHANGES[a.change]
            if a.kind == "setting":
                content = self.model.settings(a.file)
                content.update(self.yaml.get(a.file, {}))
                top = str(a.setting).split(".")[0]
                content = {k: deepcopy(v) for k, v in content.items() if str(k) == top}
                part, key = _part(content, a.setting)
                part[key] = change(part[key], value)
                self._differ(a.file, content)
                continue
            path, mine = self._own(a)
            if a.kind == "row":
                rows, row, at = _cell(path, a)
                row[at] = repr(change(float(row[at] or 0), value))
                with open(mine, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows(rows)
            elif a.kind == "column":
                table, numbers = _table(path, a)
                changed = change(numbers, value)
                if mine.suffix == ".parquet":
                    table[a.column] = table[a.column].astype(float)
                    table.loc[changed.index, a.column] = changed
                    table.to_parquet(mine)
                else:
                    table.loc[changed.index, a.column] = ["" if np.isnan(v) else repr(float(v)) for v in changed]
                    table.to_csv(mine, index=False)
            else:
                if path != mine:
                    shutil.copyfile(path, mine)
                with open_omx(mine, "a") as f:
                    for name in _matrices(f, a):
                        m = f.root.data._v_children[name]
                        m[:] = change(m[:].astype(float), value).astype(m.dtype)
                self.skims_changed = True
