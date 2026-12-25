# ActivitySim
# See full license in LICENSE.txt.
"""Reads an input's value in the model today, and writes the files of one run in which
it is changed.

The model's own files are never changed. A run gets a configs and a data folder that
hold only the files that differ, and that come before the model's own folders, so
that ActivitySim finds them first.
"""
from __future__ import annotations

import csv
import fnmatch
import glob
import logging
import os
import re
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import openmatrix as omx
import pandas as pd
import yaml

from activitysim.core import workflow
from activitysim.core.los import LOS_SETTINGS_FILE_NAME

from .finished_run import FinishedRun
from .settings import (
    SENSITIVITY_SETTINGS_FILE_NAME,
    SensitivityAddress,
    SensitivityConfig,
    SensitivityInput,
)

logger = logging.getLogger(__name__)

CHANGES = {
    "set": lambda old, v: v,
    "multiply": lambda old, v: old * v,
    "divide": lambda old, v: old / v,
    "add": lambda old, v: old + v,
}
# the steps that work out more columns when the model has read a table
WORKS_OUT = {
    "land_use": "initialize_landuse",
    "households": "initialize_households",
    "persons": "initialize_households",
}
# the value that leaves the model as it is today
NOTHING = {"multiply": 1.0, "divide": 1.0, "add": 0.0}


# --- finding and reading ----------------------------------------------------------


def _settings(state: workflow.State, file: str) -> dict:
    """A settings file as the model reads it, with all that it inherits."""
    content = state.filesystem.read_settings_file(file)
    content.pop("source_file_paths", None)
    return content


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
        numbers = numbers.loc[
            (table if parquet else pd.read_csv(path)).query(a.where).index
        ]
    if numbers.empty:
        raise ValueError(f"no row fits where: {a.where}")
    return table, numbers


def _matrices(f, a: SensitivityAddress) -> list[str]:
    """The names of the matrices that the address asks for, in an open OMX file."""
    names, found = f.list_matrices(), set()
    for wanted in [a.matrix] if isinstance(a.matrix, str) else a.matrix:
        fits = fnmatch.filter(names, wanted)
        if not fits:
            some = ", ".join(names[:6])
            raise ValueError(f"no matrix {wanted} (there are {len(names)}: {some}...)")
        found.update(fits)
    return sorted(found)


def _find(state: workflow.State, a: SensitivityAddress) -> Path:
    """The model's own file, looked for as the model does."""
    if a.kind != "matrix":
        found = state.filesystem.get_config_file_path(a.file, mandatory=False)
        if found or a.kind != "column":
            return found or state.filesystem.get_config_file_path(a.file)
    return state.filesystem.get_data_file_path(
        a.file, alternative_suffixes=(".csv.gz", ".parquet")
    )


def _today(state: workflow.State, a: SensitivityAddress):
    """A setting's or row's value, or the numbers of a column, or matrix names."""
    if a.kind == "setting":
        part, key = _part(_settings(state, a.file), a.setting)
        return part[key]
    path = _find(state, a)
    if a.kind == "row":
        _, row, at = _cell(path, a)
        return float(row[at] or 0)
    if a.kind == "column":
        return _table(path, a)[1]
    with omx.open_file(str(path)) as f:
        return _matrices(f, a)


def set_defaults(state: workflow.State, config: SensitivityConfig) -> None:
    """Check every address, and set each input's default to what the model has today."""
    settings_file = state.filesystem.settings_file_name
    for name, i in config.inputs.items():
        defaults = []
        for a in i.address:
            try:
                now = _today(state, a)
            except Exception as err:
                raise RuntimeError(f"input {name}: {a.file}: {err}") from err
            if a.file == settings_file and a.setting.split(".")[0] in config.settings:
                raise RuntimeError(f"input {name}: {a.setting} is under settings too")
            if a.change != "set":
                defaults.append(NOTHING[a.change])
                continue
            number = isinstance(now, (int, float)) and not isinstance(now, bool)
            if not i.values and not number:
                raise RuntimeError(
                    f"input {name}: it is {now!r} today, not a number: give dtype cat "
                    "(or bool) and values"
                )
            defaults.append(now)
        if any(d != defaults[0] for d in defaults):
            raise RuntimeError(
                f"input {name}: its addresses have different values today: {defaults}. "
                "One value can't stand for them, so use change: multiply"
            )
        if i.default is not None and i.default != defaults[0]:
            raise RuntimeError(
                f"input {name}: default is {i.default}, but the model has {defaults[0]}"
            )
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
                f"expect: the elasticity of {e.then} is measured with {e.when} 10% "
                f"above or below today's value, {config.inputs[e.when].default:g}, "
                "and neither is in its range"
            )


# --- what looks wrong, but could be meant -----------------------------------------


def _config_files(state: workflow.State, suffix: str) -> list[str]:
    """Names of the config files that the model could read."""
    return sorted(
        {
            p.relative_to(c).as_posix()
            for c in state.filesystem.get_configs_dir()
            for p in c.rglob(f"*{suffix}")
        }
    )


def _expression_words(state: workflow.State) -> set[str]:
    """Every word in the expressions of the model's spec files."""
    words: set[str] = set()
    for file in _config_files(state, ".csv"):
        with open(
            state.filesystem.get_config_file_path(file),
            newline="",
            encoding="utf-8-sig",
        ) as f:
            rows = [r for r in csv.reader(f) if r]
        head = [h.strip().lower() for h in rows[0]] if rows else []
        if "expression" in head:
            at = head.index("expression")
            words.update(*(re.findall(r"\w+", r[at]) for r in rows[1:] if len(r) > at))
    return words


def warnings(state: workflow.State, config: SensitivityConfig) -> list[str]:
    """What to look at before the runs start."""
    said, everywhere = [], {}
    for file in _config_files(state, ".yaml"):
        try:
            everywhere[file] = _settings(state, file)
        except Exception:  # a folder can hold files that the model never reads
            continue
    text = "\n".join(map(str, everywhere.values()))
    words = _expression_words(state) if state.settings.sharrow else set()
    compiled = []
    for name, i in config.inputs.items():
        mine = {(a.file, a.setting) for a in i.address}
        for a in i.address:
            if a.kind in ("column", "matrix") and not _is_named(a.file, text):
                said.append(f"{name}: the model's settings don't name {a.file}")
            now = _today(state, a) if a.kind in ("column", "row", "setting") else 1
            if a.change in ("multiply", "divide") and not np.any(now):
                said.append(
                    f"{name}: {a.target} is 0 today, so multiplying does nothing"
                )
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
        last = {
            a.target.split(".")[-1] for a in i.address if a.kind in ("setting", "row")
        }
        if last & words:
            compiled.append(name)
    if compiled:
        said.append(
            f"sharrow compiles again for every new value of {', '.join(compiled)}, "
            "because expressions name it. For small tests, sharrow: False is faster"
        )
    said += _steps_left_out(state, config)
    each = 1
    if state.settings.multiprocess:
        each = state.settings.num_processes or os.cpu_count()
    if config.runs.at_once > 1 and config.runs.at_once * each > os.cpu_count():
        said.append(
            f"{config.runs.at_once} runs at once with {each} process(es) each is more "
            f"than this machine's {os.cpu_count()} cores"
        )
    return said


def _steps_left_out(state: workflow.State, config: SensitivityConfig) -> list[str]:
    """With only_steps, columns that go with a changed one can stay as they were."""
    steps, said = config.runs.only_steps, []
    tables = {t.tablename: t.filename for t in state.settings.input_table_list or []}
    for name, i in config.inputs.items() if steps else ():
        files = {Path(a.file).name for a in i.address if a.kind == "column"}
        for table, step in WORKS_OUT.items():
            read = tables.get(table)
            if read and Path(read).name in files and step not in steps:
                said.append(
                    f"{name}: {step} isn't in only_steps, so the columns that it works "
                    f"out from {table} stay as they are"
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
    """The configs and data of one run that differ from the model's own."""

    def __init__(
        self,
        state: workflow.State,
        folder: Path,
        finished: FinishedRun | None = None,
    ):
        self.state, self.folder, self.finished = state, folder, finished
        self.configs, self.data = folder / "configs", folder / "data"
        self.output = folder / "output"
        self.yaml: dict[str, dict] = {}  # by file: the settings that differ
        self.skims_changed = False
        # by the model's file and the column: this run's file
        self.columns: dict[tuple[Path, str], Path] = {}

    def write(self, config: SensitivityConfig, values: dict, multiprocess=None) -> None:
        """Write the files for a run with these values of the inputs."""
        for folder in (self.configs, self.data, self.output):
            folder.mkdir(parents=True)
        for name, i in config.inputs.items():
            if values[name] != i.default:
                self._apply(i, values[name])
        self._differ(
            self.state.filesystem.settings_file_name,
            {**config.settings, **(multiprocess or {})},
        )
        self._own_travel_times()
        # the run itself is a normal one
        self.yaml[SENSITIVITY_SETTINGS_FILE_NAME] = {"enable": False}
        if self.finished:
            self._differ(
                self.state.filesystem.settings_file_name, self.finished.settings()
            )
            self.yaml |= self.finished.other_files()
            self.finished.write(self.output, self.columns)
        for file, content in self.yaml.items():
            path = self.configs / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                yaml.safe_dump(content, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

    def _differ(self, file: str, settings: dict) -> None:
        """Settings of this run, on top of those in the model's own file."""
        file = file if file.lower().endswith(".yaml") else f"{file}.yaml"
        self.yaml.setdefault(file, {"inherit_settings": True}).update(settings)

    def _own_travel_times(self) -> None:
        """Keep this run's travel times apart from those of other runs.

        With sharrow, runs on one machine share travel times in memory under the
        network's name, and nothing checks whose they are. A cache folder that all
        runs use would mix them up in the same way.
        """
        cache = str(self.output / "cache")
        self._differ(
            self.state.filesystem.settings_file_name,
            {"cache_dir": cache, "disable_zarr": True},
        )
        # the cache folder can hold a record that chunking needs
        chunks = self.state.filesystem.get_cache_dir() / "chunk_cache.csv"
        if chunks.is_file():
            Path(cache).mkdir()
            shutil.copy2(chunks, cache)
        los = _settings(self.state, LOS_SETTINGS_FILE_NAME)
        own = {
            "name": f"{los.get('name') or 'network'}_{self.folder.name}",
            "read_skim_cache": False,
            "write_skim_cache": False,
            "network_cache_dir": cache,
        }
        if self.skims_changed:
            skims = los.get("taz_skims")
            files = skims.get("omx") if isinstance(skims, dict) else skims
            files = [files] if isinstance(files, str) else files
            if any(map(glob.has_magic, files)):
                # a pattern would find only the changed files, which come first
                own["taz_skims"] = [
                    str(Path(pattern).parent / path.name)
                    for pattern in files
                    for path in self.state.filesystem.expand_input_file_list(pattern)
                ]
        self._differ(LOS_SETTINGS_FILE_NAME, own)

    def _own(self, a: SensitivityAddress) -> tuple[Path, Path]:
        """The file to read, and where this run's own goes. They are the same when an
        earlier input changed the file already."""
        path = _find(self.state, a)
        in_configs = any(
            c in path.parents for c in self.state.filesystem.get_configs_dir()
        )
        mine = (self.configs if in_configs else self.data) / Path(a.file).parent
        mine.mkdir(parents=True, exist_ok=True)
        mine = mine / path.name
        return (mine if mine.exists() else path), mine

    def _apply(self, i: SensitivityInput, value) -> None:
        for a in i.address:
            change = CHANGES[a.change]
            if a.kind == "setting":
                content = _settings(self.state, a.file)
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
                self.columns[_find(self.state, a), a.column] = mine
                if mine.suffix == ".parquet":
                    table[a.column] = table[a.column].astype(float)
                    table.loc[changed.index, a.column] = changed
                    table.to_parquet(mine)
                else:
                    table.loc[changed.index, a.column] = [
                        "" if np.isnan(v) else repr(float(v)) for v in changed
                    ]
                    table.to_csv(mine, index=False)
            else:
                if path != mine:
                    shutil.copyfile(path, mine)
                with omx.open_file(str(mine), "a") as f:
                    for name in _matrices(f, a):
                        m = f[name]
                        m[:] = change(m[:].astype(float), value).astype(m.dtype)
                self.skims_changed = True
