"""
The tables as they were after each step, kept in files, so that a later run can
start there: 1.x's ``checkpoints`` and ``resume_after`` (``run --resume``).

``<output>/asim_core/checkpoints`` has ``index.json``, the checkpoints in run
order, and a folder per checkpoint with only what its step changed: a table
whose rows changed whole, and of the others the new and replaced columns. A
checkpoint names, for each of its tables, the files that have its columns. So
a column is written once, however many steps keep it, and a table is put
together from a few files. Steps never change a stored column in place
(``model_run.py``), so a column is a new one when its array is.

A run that starts from its input files starts these over. One that resumes
keeps the checkpoints up to where it starts and forgets the later ones, as 1.x
does. The index is written last, so a run that is stopped while it saves
leaves the checkpoints before that one as they were.

A resumed run gives the same results as the whole run, value for value. So a
column Parquet would change (text with several kinds of missing value, numbers
kept as objects) is pickled, and a checkpoint notes whether pandas uses
numexpr: a package that a step loads can switch it off for the rest of the run
(input_checker's pandera loads dask, which does), and 8-bit formulas then
overflow, as in 1.x (1.x findings, 14).
"""

from __future__ import annotations

import json
import shutil
import weakref
from collections.abc import Collection
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from .component import StepRecord
from .skipped import SkippedHouseholds
from .store import Store, Table, read_frame, release_arrow_memory, write_frame

INDEX = "index.json"
LAST = "_"  # 1.x's name for the last checkpoint there is
OBJECTS = ".objects.pickle"
NUMEXPR = "compute.use_numexpr"


class Checkpoints:
    """The checkpoints of one output folder. ``steps``: which to keep (True: every step's)."""

    def __init__(self, folder: str | Path, steps: bool | Collection[str] = True):
        self.folder = Path(folder)
        self.steps = steps
        self._list: list[dict] = []
        self._saved: dict[str, dict] = {}  # by table, where what was last saved is: its index and columns

    def wanted(self, step: str) -> bool:
        return self.steps is True or bool(self.steps) and step in self.steps

    def names(self) -> list[str]:
        """The steps there are checkpoints of, in run order."""
        return [c["step"] for c in self._read()]

    def start_over(self) -> None:
        """Forget what an earlier run left."""
        self._list, self._saved = [], {}
        if (self.folder / INDEX).exists():
            shutil.rmtree(self.folder)

    # --- saving -----------------------------------------------------------------------

    def save(self, step: str, store: Store, history: list[StepRecord], skipped: SkippedHouseholds | None) -> None:
        """Keep the tables as they are after ``step``, if its checkpoint is wanted."""
        if not self.wanted(step):
            return
        folder = f"{len(self._list) + 1:02d}_{step}"
        path = self.folder / folder
        if path.exists():  # from a run that was stopped here
            shutil.rmtree(path)
        path.mkdir(parents=True)
        tables = {name: self._save_table(table, folder) for name, table in store.tables.items()}
        self._saved = {name: self._saved[name] for name in tables}
        release_arrow_memory()
        self._list.append({
            "step": step, "folder": folder, "tables": tables, "numexpr": bool(pd.get_option(NUMEXPR)),
            "history": [{**asdict(r), "finished": r.finished.isoformat()} for r in history],
            "skipped": None if skipped is None else {
                "by_step": {s: [int(h) for h in ids] for s, ids in skipped.by_step.items()},
                "dropped": skipped.dropped},
        })
        self._write()

    def _save_table(self, table: Table, folder: str) -> dict:
        before = self._saved.get(table.name)
        if before is None or before["index"]() is not table.index:
            before = {"index": _reference(table.index), "folder": folder, "columns": {}}
        columns = {}  # by column: its array and the folder with its file
        for c in table.column_names:
            old = before["columns"].get(c)
            columns[c] = old if old and old[0]() is table[c] else (_reference(table[c]), folder)
        new = [c for c, (_, where) in columns.items() if where == folder]
        if new or before["folder"] == folder:
            objects = [c for c in new if _changes_in_parquet(table[c])]
            write_frame(table.to_pandas([c for c in new if c not in objects], copy=False), self.folder / folder,
                        table.name)
            if objects:
                table.to_pandas(objects, copy=False).to_pickle(self.folder / folder / f"{table.name}{OBJECTS}")
        self._saved[table.name] = {**before, "columns": columns}
        return {"index_name": table.index_name, "folder": before["folder"],
                "columns": {c: where for c, (_, where) in columns.items()}}

    # --- loading ----------------------------------------------------------------------

    def load(self, step: str, skipped: SkippedHouseholds) -> tuple[str, Store, list[StepRecord], SkippedHouseholds]:
        """
        The step (``_``: the last there is), its tables, the records of the steps up to it, and the
        households set aside so far (added to ``skipped``, which has the settings). The later
        checkpoints are forgotten.
        """
        found = self._read()
        if not found:
            raise ValueError(f"can't resume after {step}: there are no checkpoints in {self.folder}. A run with "
                             "this output folder leaves them, unless its settings have checkpoints: False")
        names = [c["step"] for c in found]
        step = names[-1] if step == LAST else step
        if step not in names:
            raise ValueError(f"can't resume after {step}: there is no checkpoint of it in {self.folder}. There are "
                             f"checkpoints of {', '.join(names)}")
        at = len(names) - 1 - names[::-1].index(step)  # the last one of that name, as 1.x
        self._list, self._saved = found[:at + 1], {}
        checkpoint = found[at]
        store = Store()
        for name, t in checkpoint["tables"].items():
            store.add(self._load_table(name, t))
        release_arrow_memory()
        pd.set_option(NUMEXPR, checkpoint["numexpr"])
        for later in found[at + 1:]:
            shutil.rmtree(self.folder / later["folder"], ignore_errors=True)
        self._write()
        if checkpoint["skipped"]:
            for s, ids in checkpoint["skipped"]["by_step"].items():
                skipped.record(ids, s)
            skipped.dropped = checkpoint["skipped"]["dropped"]
        history = [StepRecord(**{**r, "finished": datetime.fromisoformat(r["finished"]), "skims": tuple(r["skims"])})
                   for r in checkpoint["history"]]
        return step, store, history, skipped

    def _load_table(self, name: str, saved: dict) -> Table:
        parts = {}
        for f in dict.fromkeys([saved["folder"], *saved["columns"].values()]):
            parts[f] = Table.from_pandas(name, read_frame(self.folder / f, name))
            objects = self.folder / f / f"{name}{OBJECTS}"
            if objects.exists():
                for c, values in pd.read_pickle(objects).items():
                    parts[f].set_column(c, values.to_numpy())
        table = Table(name, parts[saved["folder"]].index, saved["index_name"],
                      {c: parts[f][c] for c, f in saved["columns"].items()})
        self._saved[name] = {"index": _reference(table.index), "folder": saved["folder"],
                             "columns": {c: (_reference(table[c]), f) for c, f in saved["columns"].items()}}
        return table

    # --- the index --------------------------------------------------------------------

    def _read(self) -> list[dict]:
        path = self.folder / INDEX
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def _write(self) -> None:
        new = self.folder / f"{INDEX}.new"
        new.write_text(json.dumps(self._list), encoding="utf-8")
        new.replace(self.folder / INDEX)


def changed(one: str | Path, other: str | Path, step: str) -> dict[str, str]:
    """
    What isn't the same in the checkpoints of ``step`` that two runs left in these folders: each
    ``table.column``, or the table if its rows aren't the same, with the step that wrote it first.
    """
    kept = [Checkpoints(folder) for folder in (one, other)]
    ours, theirs = (next(c for c in k._read() if c["step"] == step) for k in kept)
    found = []
    for name in dict.fromkeys([*ours["tables"], *theirs["tables"]]):  # one at a time, as they can be large
        a, b = (k._load_table(name, c["tables"][name]).to_pandas(copy=False) if name in c["tables"] else None
                for k, c in zip(kept, (ours, theirs), strict=True))
        if a is None or b is None or not a.index.equals(b.index):
            found.append((name, None))
        else:
            found += [(name, c) for c in dict.fromkeys([*a, *b]) if c not in a or c not in b or not a[c].equals(b[c])]
    first = {}
    for r in ours["history"]:
        for name, columns in r["tables"].items():
            for c in (None, *columns):
                first.setdefault((name, c), r["step"])
    return {name if c is None else f"{name}.{c}": first.get((name, c), step) for name, c in found}


def _reference(values):
    """A weak reference where the type has them, so a replaced column's memory is given back."""
    try:
        return weakref.ref(values)
    except TypeError:
        return lambda: values


def _changes_in_parquet(values) -> bool:
    """Whether a column comes back from Parquet as something else: objects that aren't all text."""
    return pd.api.types.is_object_dtype(values) and pd.api.types.infer_dtype(values, skipna=False) != "string"
