"""
The data store: tables held as plain columns.

A ``Table`` is an ID index plus named columns. Columns are NumPy arrays, or a
pandas ``Categorical`` for category-coded data. There is exactly one copy of
each table; steps add columns rather than rewriting tables, and joins are done
with index lookups (``Table.positions``) instead of building merged copies.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd


class Table:
    def __init__(
        self,
        name: str,
        index: np.ndarray,
        index_name: str,
        columns: Mapping[str, object] | None = None,
    ):
        self.name = name
        self.index = np.asarray(index)
        self.index_name = index_name
        self._columns: dict[str, object] = {}
        self._lookup: pd.Index | None = None
        for k, v in (columns or {}).items():
            self.set_column(k, v)

    # --- basic access -------------------------------------------------------

    def __len__(self) -> int:
        return len(self.index)

    def __contains__(self, column: str) -> bool:
        return column in self._columns

    def __getitem__(self, column: str):
        try:
            return self._columns[column]
        except KeyError:
            raise KeyError(f"table '{self.name}' has no column '{column}'") from None

    @property
    def column_names(self) -> list[str]:
        return list(self._columns)

    def set_column(self, column: str, values) -> None:
        if not isinstance(values, pd.Categorical):
            values = np.asarray(values)
        if len(values) != len(self.index):
            raise ValueError(
                f"column '{column}' has {len(values)} values, "
                f"table '{self.name}' has {len(self.index)} rows"
            )
        self._columns[column] = values

    def drop_column(self, column: str) -> None:
        del self._columns[column]

    def nbytes(self) -> int:
        total = self.index.nbytes
        for v in self._columns.values():
            total += v.nbytes
        return total

    # --- lookups ------------------------------------------------------------

    def positions(self, ids) -> np.ndarray:
        """Row positions for the given IDs. Raises if any ID is missing."""
        if self._lookup is None:
            self._lookup = pd.Index(self.index)
        pos = self._lookup.get_indexer(np.asarray(ids))
        if (pos < 0).any():
            missing = np.asarray(ids)[pos < 0][:5]
            raise KeyError(f"IDs not found in table '{self.name}': {missing.tolist()} ...")
        return pos

    # --- conversion ---------------------------------------------------------

    @classmethod
    def from_pandas(cls, name: str, df: pd.DataFrame) -> Table:
        index_name = df.index.name or "index"
        cols = {}
        for c in df.columns:
            s = df[c]
            if isinstance(s.dtype, pd.CategoricalDtype):
                cols[str(c)] = s.array  # pandas Categorical
            else:
                cols[str(c)] = s.to_numpy()
        return cls(name, df.index.to_numpy(), index_name, cols)

    def to_pandas(self, columns: Iterable[str] | None = None, copy: bool = True) -> pd.DataFrame:
        """The table as a pandas DataFrame. ``copy=False``: the frame's columns are the table's own
        arrays, not merged by type into new blocks (for writing a file: no copy of the table)."""
        names = self.column_names if columns is None else list(columns)
        df = pd.DataFrame(
            {c: self._columns[c] for c in names},
            index=pd.Index(self.index, name=self.index_name), copy=copy,
        )
        return df

    def __repr__(self) -> str:
        return f"Table({self.name!r}, rows={len(self)}, columns={len(self._columns)})"


_ARROW_ALLOCATOR_CHOSEN = False


def use_system_arrow_allocator() -> None:
    """
    For the main process of a run in several processes. Parquet files are
    read and written through pyarrow, which by default allocates with an
    allocator of its own (mimalloc, on Windows too). In the main process,
    which reads back and merges the workers' tables, that allocator kept
    about as much again as the tables it had read, to the end of the run;
    pyarrow's system allocator gives it back (on Linux once
    ``release_arrow_memory`` is called): SANDAG at full scale, 100,000
    households, 4 processes, Windows: the main process going into the
    output steps 6.8 GB with pyarrow's allocator, 3.8 GB with the system's.
    Not in the workers, which read their tables once, at the start: there,
    on Windows, the system allocator kept 0.5 GB more per worker. Only where
    memory comes from changes, not the values. Left alone if
    ``ARROW_DEFAULT_MEMORY_POOL`` chooses pyarrow's allocator.
    """
    global _ARROW_ALLOCATOR_CHOSEN
    if _ARROW_ALLOCATOR_CHOSEN:
        return
    _ARROW_ALLOCATOR_CHOSEN = True
    if os.environ.get("ARROW_DEFAULT_MEMORY_POOL"):
        return
    import pyarrow as pa

    pa.set_memory_pool(pa.system_memory_pool())


def release_arrow_memory() -> None:
    """Give back to the operating system the memory pyarrow's allocator has freed but kept."""
    import pyarrow as pa

    pa.default_memory_pool().release_unused()


def write_frame(df: pd.DataFrame, folder: Path, name: str) -> Path:
    """
    A table saved as ``<name>.parquet``; one Parquet can't hold (a column of
    mixed types or of lists, e.g. 1.x's school escort trips) as
    ``<name>.pickle.gz`` instead, as 1.x saves such tables.
    """
    import pyarrow as pa

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.parquet"
    try:
        categories = _empty_categories(df)
        if categories is None:
            df.to_parquet(path)
        else:
            import pyarrow.parquet as pq

            table = pa.Table.from_pandas(df)
            meta = {**(table.schema.metadata or {}), CATEGORIES_KEY: categories}
            pq.write_table(table.replace_schema_metadata(meta), path)
        return path
    except (pa.ArrowException, ValueError, TypeError):
        if path.exists():
            path.unlink()
    path = folder / f"{name}.pickle.gz"
    df.to_pickle(path)
    return path


def read_frame(folder: Path, name: str) -> pd.DataFrame:
    """A table saved by ``write_frame``."""
    path = Path(folder) / f"{name}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        if len(df) == 0:  # an empty table's categories, kept beside it (write_frame)
            import pyarrow.parquet as pq

            kept = (pq.read_schema(path).metadata or {}).get(CATEGORIES_KEY)
            for c, (cats, ordered) in (json.loads(kept) if kept else {}).items():
                if c in df.columns:
                    df[c] = df[c].astype(pd.CategoricalDtype(cats, ordered=ordered))
        return df
    return pd.read_pickle(Path(folder) / f"{name}.pickle.gz")


CATEGORIES_KEY = b"asim_core_categories"


def _empty_categories(df: pd.DataFrame) -> bytes | None:
    """
    An empty table's category columns and their categories (JSON), or None. Parquet keeps a category
    column's categories with its values, so an empty table's come back with none; put together with
    other processes' rows (multiprocess coalescing), the column would then become plain values, not
    categories. 1.x's Parquet pipeline loses them the same way.
    """
    if len(df):
        return None
    cats = {str(c): [df[c].cat.categories.tolist(), bool(df[c].cat.ordered)] for c in df.columns
            if isinstance(df[c].dtype, pd.CategoricalDtype)}
    return json.dumps(cats).encode() if cats else None


class Store:
    """All tables of a model run, by name."""

    def __init__(self, tables: Iterable[Table] = ()):
        self.tables: dict[str, Table] = {}
        for t in tables:
            self.add(t)

    def add(self, table: Table) -> None:
        self.tables[table.name] = table

    def __getitem__(self, name: str) -> Table:
        try:
            return self.tables[name]
        except KeyError:
            raise KeyError(f"no table named '{name}' in the store") from None

    def __contains__(self, name: str) -> bool:
        return name in self.tables

    def has_column(self, table: str, column: str) -> bool:
        return table in self.tables and column in self.tables[table]

    def copy(self) -> Store:
        """The same tables with the same columns (not copied): what is added to, replaced in or dropped
        from either store or its tables leaves the other as it is."""
        return Store(Table(t.name, t.index, t.index_name, {c: t[c] for c in t.column_names})
                     for t in self.tables.values())

    def columns(self) -> dict[str, set[str]]:
        return {name: set(t.column_names) for name, t in self.tables.items()}

    def nbytes(self) -> int:
        return sum(t.nbytes() for t in self.tables.values())

    def __repr__(self) -> str:
        return f"Store({', '.join(repr(t) for t in self.tables.values())})"
