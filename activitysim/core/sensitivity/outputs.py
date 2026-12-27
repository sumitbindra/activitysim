# ActivitySim
# See full license in LICENSE.txt.
"""Works out the outputs of a run from its final tables.

An output's address is a pandas expression with the tables that write_tables writes,
by name: ``households.auto_ownership.mean()``. One that gives several numbers, such as
``tours.tour_mode.value_counts(normalize=True)``, becomes one output for each.
``skim(matrix, from, to)`` looks up trips in the run's own OMX files, for distances.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import openmatrix as omx
import pandas as pd
import pyarrow.parquet as pq

from activitysim.core import workflow
from activitysim.core.los import LOS_SETTINGS_FILE_NAME

from .settings import SensitivityOutput

# a group that a run doesn't have counts as 0 for these: nobody chose the mode
COUNTS = {"value_counts", "size", "count", "sum", "nunique"}


class Tables:
    """The final tables of one run. Only the columns that an output names are read."""

    def __init__(self, state: workflow.State, output: Path, words: set[str]):
        settings = state.settings.output_tables
        self.words, self.read = words, {}
        self.files = {
            p.stem.removeprefix(settings.prefix): p
            for p in sorted(output.glob(f"{settings.prefix}*"))
            if p.suffix in (".csv", ".parquet")
        }
        if not self.files:
            raise RuntimeError(
                "the model wrote no final tables: it needs the step write_tables, and "
                "output_tables with file_type csv or parquet and h5_store: False"
            )
        # with zones by position (0, 1, 2...), these columns get the real numbers back
        self.positions = state.settings.recode_pipeline_columns
        self.decoded = {
            t.tablename: t.decode_columns or {}
            for t in settings.tables or []
            if not isinstance(t, str)
        }

    def columns(self, name: str) -> list[str]:
        path = self.files[name]
        if path.suffix == ".parquet":
            return pq.read_schema(path).names
        return list(pd.read_csv(path, nrows=0))

    def __getitem__(self, name: str) -> pd.DataFrame:
        if name not in self.read:
            path, columns = self.files[name], self.columns(name)
            columns = [c for c in columns if c in self.words] or columns[:1]
            if path.suffix == ".parquet":
                self.read[name] = pd.read_parquet(path, columns=columns)
            else:
                self.read[name] = pd.read_csv(path, usecols=columns, low_memory=False)
            for c in {"origin", "destination", "zone_id"} & set(columns):
                if self.positions and c not in self.decoded.get(name, {}):
                    raise RuntimeError(
                        f"{name}.{c} has zones by position, not by number: add it to "
                        "decode_columns of output_tables in the model's settings"
                    )
        return self.read[name]


class Skims:
    """Travel times and distances from the OMX files of one run."""

    def __init__(self, state: workflow.State, data: list[Path]):
        los = state.filesystem.read_settings_file(LOS_SETTINGS_FILE_NAME)
        skims = los.get("taz_skims")
        names = skims.get("omx") if isinstance(skims, dict) else skims
        names = [names] if isinstance(names, str) else names
        # a changed file is in the first folder, and hides the model's own
        files = {p.name: p for d in reversed(data) for n in names for p in d.glob(n)}
        self.files, self.found = list(files.values()), {}
        self.taz = None  # the matrices are for TAZs, and trips can be between MAZs
        if los.get("zone_system", 1) > 1:
            maz = pd.read_csv(state.filesystem.get_data_file_path(los["maz"]))
            self.taz = maz.set_index("MAZ").TAZ

    def __call__(self, matrix, start, end) -> np.ndarray:
        """The matrix's value from each start zone to each end zone. ``matrix`` can also
        be a name for each trip, such as "SOV_DIST__" + its period."""
        start, end = np.asarray(start), np.asarray(end)
        if self.taz is not None:
            start, end = (self.taz.reindex(z).to_numpy() for z in (start, end))
        names = np.full(len(start), matrix) if isinstance(matrix, str) else matrix
        names, out = np.asarray(names), np.full(len(start), np.nan)
        for name in pd.unique(names):
            values, zones = self._load(name)
            mine = names == name
            row, column = (zones.get_indexer(z[mine]) for z in (start, end))
            known = (row >= 0) & (column >= 0)
            out[mine] = np.where(known, values[row, column], np.nan)
        return out

    def _load(self, name: str) -> tuple[np.ndarray, pd.Index]:
        if name not in self.found:
            for path in self.files:
                with omx.open_file(str(path)) as f:
                    if name in f.list_matrices():
                        values, maps = f[name][:], f.list_mappings()
                        zones = range(1, len(values) + 1)
                        if maps:
                            zones = f.map_entries(maps[0])
                        self.found[name] = values, pd.Index(zones)
                        break
            else:
                raise KeyError(f"no matrix {name} in the model's OMX files")
        return self.found[name]


def measure(
    state: workflow.State,
    outputs: dict[str, SensitivityOutput],
    output: Path,
    data: list[Path],
) -> tuple[dict[str, float], int | None]:
    """Every output's value for one run, and how many households the run had."""
    words = set(re.findall(r"\w+", " ".join(o.address for o in outputs.values())))
    tables, skim, values = Tables(state, output, words), Skims(state, data), {}
    for name, o in outputs.items():
        expression, used = o.address.strip(), set()
        try:
            tree = ast.walk(ast.parse(expression, mode="eval"))
            used = {n.id for n in tree if isinstance(n, ast.Name)} & set(tables.files)
            context = {"np": np, "pd": pd, "skim": skim, **{t: tables[t] for t in used}}
            v = eval(expression, context)
            if isinstance(v, pd.Series):
                values |= {f"{name}: {k}": float(x) for k, x in v.items()}
            else:
                values[name] = float(v)
        except Exception as err:
            has = [f"{t} has {', '.join(tables.columns(t))}" for t in sorted(used)]
            has = has or [f"the final tables are {', '.join(tables.files)}"]
            raise RuntimeError(
                f"output {name}: {type(err).__name__}: {err}, in: {expression}\n  "
                + "\n  ".join(has)
            ) from err
    households = len(tables["households"]) if "households" in tables.files else None
    return values, households


def all_households(state: workflow.State) -> int | None:
    """How many households the model has before it takes a sample."""
    for t in state.settings.input_table_list or []:
        if t.tablename == "households" and t.filename:
            path = state.filesystem.get_data_file_path(
                t.filename,
                mandatory=False,
                alternative_suffixes=(".csv.gz", ".parquet"),
            )
            if path and path.suffix == ".parquet":
                return pq.read_metadata(path).num_rows
            if path and path.suffix in (".csv", ".gz"):
                return len(pd.read_csv(path, usecols=[0]))
    return None


def as_table(
    outputs: dict[str, SensitivityOutput], runs: list[dict[str, float]]
) -> pd.DataFrame:
    """One row for each run, and a column for each output, in the settings' order."""
    t = pd.DataFrame(runs)
    order = {
        name: [c for c in t if c == name or c.startswith(f"{name}: ")]
        for name in outputs
    }
    ran = t.notna().any(axis=1)
    for name, columns in order.items():
        used = set(re.findall(r"\.(\w+)\(", outputs[name].address))
        if used & COUNTS and not used & {"mean", "median"} and columns != [name]:
            t.loc[ran, columns] = t.loc[ran, columns].fillna(0.0)
    return t[[c for columns in order.values() for c in columns]]
