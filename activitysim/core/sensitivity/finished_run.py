# ActivitySim
# See full license in LICENSE.txt.
"""Runs a few steps again on the homes and people of a finished run.

A whole run takes long, and most of it has nothing to do with the step that was just
estimated or calibrated. With ``only_steps``, each test starts from the tables that the
finished run had just before those steps, runs them with the model's own code and the
same random numbers, and stops. The finished run itself is never changed.

Some of the steps can come much earlier, such as the one that works out densities from
the land use file. Those run first, from the model's own files, and only the columns
that an input changes there go into the tables that the test starts from.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from activitysim.core import workflow
from activitysim.core.calibration.settings import CALIBRATION_SETTINGS_FILE_NAME
from activitysim.core.estimation import ESTIMATION_SETTINGS_FILE_NAME
from activitysim.core.workflow.checkpoint import (
    CHECKPOINT_NAME,
    CHECKPOINT_TABLE_NAME,
    INITIAL_CHECKPOINT_NAME,
    NON_TABLE_COLUMNS,
    TIMESTAMP,
    HdfStore,
    ParquetStore,
)

from .settings import SensitivityConfig

WRITE = "write_tables"
# the steps that read these tables, and work out more columns
READS = {
    "land_use": "initialize_landuse",
    "households": "initialize_households",
    "persons": "initialize_households",
}


def _same(a: pd.Series, b: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        return np.array_equal(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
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
        ran = [_step(name, steps) for name in history[CHECKPOINT_NAME]]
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
        # the tables have to be those before the last steps in a row
        first = at[-1]
        while first and ran[first - 1] in steps:
            first -= 1
        if not first or ran[first - 1] == INITIAL_CHECKPOINT_NAME:
            raise RuntimeError(
                "only_steps starts with the model's first step, so there is no earlier "
                "point to start from. Leave only_steps out"
            )
        self.earlier = [s for s, n in zip(steps, at) if n < first]
        self.last = steps[len(self.earlier) :]
        row = history.iloc[first - 1]
        self.start = row[CHECKPOINT_NAME]
        self.when = pd.Timestamp(row[TIMESTAMP])

        def tables(row: pd.Series) -> dict[str, pd.DataFrame]:
            return {
                t: store.get_dataframe(t, row[t])
                for t in history.columns
                if t not in NON_TABLE_COLUMNS and row[t]
            }

        self.tables = tables(row)
        self.after_earlier = {}
        if self.earlier:  # calibration can add a checkpoint before the step runs too
            rows = [n for n in range(first) if ran[n] == self.earlier[-1]]
            self.after_earlier = tables(history.iloc[rows[-1]])
        store.close()
        self.reads = {}  # the tables that the model reads from each file
        for info in state.settings.input_table_list or []:
            if info.filename and info.tablename in self.tables:
                name = Path(info.filename).name
                self.reads.setdefault(name, []).append(info.tablename)

    def check_inputs(self, config: SensitivityConfig) -> None:
        """Stop if an input changes a table that none of the steps reads: it would look
        as if the model didn't respond."""
        for name, i in config.inputs.items():
            for file in {Path(a.file).name for a in i.address if a.kind == "column"}:
                for t in self.reads.get(file, []):
                    step = READS.get(t, "the step that reads it")
                    if step not in self.earlier and (t in READS or not self.earlier):
                        raise RuntimeError(
                            f"input {name} changes {t}: add {step} to only_steps. "
                            "Without it, nothing would change"
                        )

    def settings(self, steps: list[str]) -> dict:
        """What a run's settings.yaml needs, to run only the earlier or last steps."""
        first = steps == self.earlier
        return {
            "models": steps if first or WRITE in steps else [*steps, WRITE],
            "resume_after": None if first else self.start,
            "checkpoints": True,
            "checkpoint_format": "parquet",
            "multiprocess": False,
        }

    def other_files(self) -> dict[str, dict]:
        """What the finished run could do that a test shouldn't: calibrate the model, or
        take the survey's answers in the model's place, as estimation does."""
        return {
            file: {"inherit_settings": True, "enable": False}
            for file in (CALIBRATION_SETTINGS_FILE_NAME, ESTIMATION_SETTINGS_FILE_NAME)
            if self.state.filesystem.get_config_file_path(file, mandatory=False)
        }

    def _store(self, output: Path, mode: str) -> ParquetStore:
        path = output / self.state.filesystem.pipeline_file_name
        return ParquetStore(path.with_suffix(""), mode=mode)

    def changed(self, output: Path, files: list[str]) -> dict[str, pd.DataFrame]:
        """By table, the columns that a run's earlier steps give other values than in
        the finished run. ``files`` are the data files that the run's inputs change."""
        store, found = self._store(output, "r"), {}
        row = store.get_dataframe(CHECKPOINT_TABLE_NAME).iloc[-1]
        for t, before in self.after_earlier.items():
            if not row.get(t):
                continue
            now = store.get_dataframe(t, row[t])
            if not now.index.equals(before.index):
                raise RuntimeError(
                    f"only_steps: {t} has other rows than in the finished run. The "
                    "settings, such as the sample size, and the data must be the same"
                )
            other = [c for c in now if c in before and not _same(now[c], before[c])]
            if other:
                found[t] = now[other]
        shutil.rmtree(store.filename)
        for file in files:
            tables = self.reads.get(file, [])
            if tables and not found.keys() & tables:
                raise RuntimeError(
                    f"only_steps: {file} changes, but no column of {tables[0]} does. "
                    "Does the model use the column?"
                )
        return found

    def write(self, output: Path, changed: dict[str, pd.DataFrame]) -> None:
        """Write the tables that a run's last steps start from in its output folder."""
        store, history = self._store(output, "a"), {}
        for t, table in self.tables.items():
            for c, column in changed.get(t, {}).items():
                if c in table:
                    table = table.assign(**{c: column.reindex(table.index)})
            store.put(t, table, checkpoint_name=self.start)
            history[t] = self.start
        history |= {CHECKPOINT_NAME: self.start, TIMESTAMP: self.when}
        store.put(CHECKPOINT_TABLE_NAME, pd.DataFrame([history]))


def _step(name: str, steps: list[str]) -> str:
    """The step that a checkpoint is of. Calibration adds the number of the try."""
    return name if name in steps else name.split(".")[0]


def _ordered(steps: list[str], at: list[int]) -> str:
    return ", ".join(s for _, s in sorted(zip(at, steps)))
