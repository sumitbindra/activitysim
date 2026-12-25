# ActivitySim
# See full license in LICENSE.txt.
"""Runs a few steps again on the homes and people of a finished run.

A whole run takes long, and most of it has nothing to do with the step that was just
estimated or calibrated. With ``only_steps``, each test starts from the tables that the
finished run had just before those steps, runs them with the model's own code and the
same random numbers, and stops. The finished run itself is never changed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from activitysim.core import workflow
from activitysim.core.estimation import ESTIMATION_SETTINGS_FILE_NAME
from activitysim.core.input import canonical_table_index_name
from activitysim.core.workflow.checkpoint import (
    CHECKPOINT_NAME,
    CHECKPOINT_TABLE_NAME,
    NON_TABLE_COLUMNS,
    TIMESTAMP,
    HdfStore,
    ParquetStore,
)

WRITE = "write_tables"


def _same(a: pd.Series, b: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        a, b = a.to_numpy(float), b.to_numpy(float)
        return len(a) == len(b) and np.allclose(a, b, rtol=1e-6, equal_nan=True)
    return a.astype(str).tolist() == b.astype(str).tolist()


class FinishedRun:
    """The tables of the run in the output folder, as they were before the steps."""

    def __init__(self, state: workflow.State, steps: list[str]):
        self.state, self.steps = state, steps
        path = state.filesystem.get_pipeline_filepath()
        hdf = state.settings.checkpoint_format == "hdf"
        try:
            store = (HdfStore if hdf else ParquetStore)(path, mode="r")
            history = store.get_dataframe(CHECKPOINT_TABLE_NAME)
        except OSError:
            raise RuntimeError(
                "only_steps needs a finished run to start from, and there is none in "
                f"{path.parent}. Run the model once without sensitivity.yaml, with "
                "the same output folder"
            ) from None
        ran = history[CHECKPOINT_NAME].tolist()
        if missing := [s for s in steps if s not in ran]:
            raise RuntimeError(
                f"only_steps: the finished run has no checkpoint of {missing} (it has "
                f"{', '.join(ran)}). It needs checkpoints: True, and one process"
            )
        at = [ran.index(s) for s in steps]
        if at != sorted(at):
            raise RuntimeError(
                f"only_steps: the model's order is {_ordered(steps, at)}"
            )
        # The tables have to be those before the last steps in a row. An earlier step,
        # such as initialize_landuse, works out its columns again in the same tables.
        first = at[-1]
        while first - 1 in at:
            first -= 1
        before = history[history[CHECKPOINT_NAME] != "init"].index
        if not (before < history.index[first]).any():
            raise RuntimeError(
                "only_steps starts with the model's first step, so there is no earlier "
                "point to start from. Leave only_steps out"
            )
        self.start = ran[first - 1]
        self.again = [s for s, n in zip(steps, at) if n < first]
        row = history.iloc[first - 1]
        self.when = pd.Timestamp(row[TIMESTAMP])
        self.tables = {
            t: store.get_dataframe(t, row[t])
            for t in history.columns
            if t not in NON_TABLE_COLUMNS and row[t]
        }
        store.close()
        self.files = {}  # the tables that the model reads from each file
        for info in state.settings.input_table_list or []:
            if info.filename and info.tablename in self.tables:
                found = state.filesystem.get_data_file_path(
                    info.filename,
                    mandatory=False,
                    alternative_suffixes=(".csv.gz", ".parquet"),
                )
                if found:
                    self.files.setdefault(Path(found).resolve(), []).append(info)

    def settings(self) -> dict:
        """What a run's settings.yaml needs, to run only the steps."""
        steps = self.steps if WRITE in self.steps else [*self.steps, WRITE]
        return {
            "models": steps,
            "resume_after": self.start,
            "checkpoint_format": "parquet",
            "multiprocess": False,
        }

    def other_files(self) -> dict[str, dict]:
        """In estimation mode, the survey's answers would take the model's place."""
        if self.state.filesystem.get_config_file_path(
            ESTIMATION_SETTINGS_FILE_NAME, mandatory=False
        ):
            return {ESTIMATION_SETTINGS_FILE_NAME: {"enable": False}}
        return {}

    def write(self, output: Path, changed: dict[tuple[Path, str], Path]) -> None:
        """Write the tables that a run starts from into its output folder. ``changed``
        has the columns that its inputs change: the model's file and the column, and
        the run's own file."""
        tables = dict(self.tables)
        for (path, column), mine in changed.items():
            for info in self.files.get(path.resolve(), []):
                t = info.tablename
                tables[t] = _with_column(tables[t], info, column, mine)
        path = output / self.state.filesystem.pipeline_file_name
        store = ParquetStore(path.with_suffix(""), mode="a")
        for t, table in tables.items():
            store.put(t, table, checkpoint_name=self.start)
        history = {t: self.start for t in tables}
        history |= {CHECKPOINT_NAME: self.start, TIMESTAMP: self.when}
        store.put(CHECKPOINT_TABLE_NAME, pd.DataFrame([history]))

    def check(self, output: Path) -> None:
        """Stop if an earlier step doesn't give the same columns a second time, with
        nothing changed: then every test would start from another model."""
        path = output / self.state.filesystem.pipeline_file_name
        store = ParquetStore(path.with_suffix(""), mode="r")
        for step in self.again:
            history = store.get_dataframe(CHECKPOINT_TABLE_NAME)
            row = history[history[CHECKPOINT_NAME] == step].iloc[0]
            for t in self.tables:
                if row.get(t) != step:
                    continue
                now, before = store.get_dataframe(t, step), self.tables[t]
                other = [c for c in before if c in now and not _same(now[c], before[c])]
                if other:
                    raise RuntimeError(
                        f"only_steps: a second time, {step} gives other values of "
                        f"{t}: {', '.join(other[:8])}. Leave it out of only_steps"
                    )


def _ordered(steps: list[str], at: list[int]) -> str:
    return ", ".join(s for _, s in sorted(zip(at, steps)))


def _with_column(table: pd.DataFrame, info, column: str, mine: Path) -> pd.DataFrame:
    """The table with one column as it is in the run's own file."""
    renamed = info.rename_columns or {}
    name = renamed.get(column, column)
    if name not in table:
        raise RuntimeError(
            f"the finished run's table {info.tablename} has no column {name}: the "
            "model leaves it out when it reads the file"
        )
    index = canonical_table_index_name(info.tablename) or info.index_col
    # a name that is changed can also be the final one in the file already
    names = [index, *(old for old, new in renamed.items() if new == index)]
    if mine.suffix == ".parquet":
        new = pd.read_parquet(mine)
    else:
        new = pd.read_csv(mine, usecols=lambda c: c in (*names, column))
    raw = next(n for n in names if n in new)
    # with zones by position, the numbers that the file has are in a column of their own
    rows = table.get(f"_original_{index}", table.index.to_series())
    new = new.set_index(raw)[column].reindex(rows).to_numpy()
    return table.assign(**{name: new})
