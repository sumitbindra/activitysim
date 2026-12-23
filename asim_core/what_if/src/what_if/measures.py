"""Works out the outputs from a run's final tables.

An output's address is a pandas expression over the model's output tables by name, as in
ActivitySim's calibration files: ``households.auto_ownership.mean()``. One that gives several
numbers, such as ``tours.tour_mode.value_counts(normalize=True)``, becomes one output for each.
``skim(matrix, from, to)`` looks up trips in the run's own skims, for distances and times.
"""

import ast
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .changes import Files, _tables
from .scope import ScopeError

ZERO_IF_MISSING = ("value_counts", "size", "count", "sum", "nunique")  # else a missing group has no value


class Skims:
    def __init__(self, files: Files):
        self.files, self.found = files, {}

    def __call__(self, matrix: str, start, end) -> np.ndarray:
        """The matrix's value from each start zone to each end zone. ``matrix`` can also name one
        for each trip (a column of names), such as "SOV_DIST__" + a trip's period."""
        if not isinstance(matrix, str):
            names, start, end = np.asarray(matrix), np.asarray(start), np.asarray(end)
            out = np.full(len(names), np.nan)
            for n in pd.unique(names):
                out[names == n] = self(n, start[names == n], end[names == n])
            return out
        values, zones = self._load(matrix)
        at = [zones.get_indexer(np.asarray(z)) for z in (start, end)]
        return np.where((at[0] < 0) | (at[1] < 0), np.nan, values[at[0], at[1]])

    def _load(self, matrix: str):
        if matrix not in self.found:
            for path in (p for d in self.files.data for p in sorted(d.glob("*.omx")) if self.files.reads(p)):
                with _tables().open_file(str(path)) as f:
                    if matrix in f.root.data._v_children:
                        values = f.root.data._v_children[matrix][:]
                        zones = [m[:] for m in f.root.lookup._f_iter_nodes()] if "/lookup" in f else []
                        self.found[matrix] = values, pd.Index(zones[0] if zones else np.arange(1, len(values) + 1))
                        break
            else:
                raise KeyError(f"no matrix {matrix} in the model's .omx files")
        return self.found[matrix]


def _table_files(output: Path) -> dict[str, Path]:
    """The final tables a run wrote, by table name (final_households.csv: households)."""
    files = {}
    for p in sorted([*output.glob("*.csv"), *output.glob("*.parquet")]):
        files[p.stem] = p
        if p.stem.startswith("final_"):
            files[p.stem.removeprefix("final_")] = p
    return files


def _words(expression: str) -> set[str]:
    return set(re.findall(r"\w+", expression))


def _columns(path: Path) -> list[str]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_schema(path).names
    return list(pd.read_csv(path, nrows=0))


def _read(path: Path, words: set[str]) -> pd.DataFrame:
    """The table's columns that an output names, or its first."""
    names = _columns(path)
    names = [c for c in names if c in words] or names[:1]
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=names)
    return pd.read_csv(path, usecols=names, low_memory=False)


def choices(output: Path) -> str:
    """A fingerprint of the tours and trips a run made: the same in two runs that made the same ones."""
    files = _table_files(output)
    parts = [files[t].read_bytes() for t in ("tours", "trips") if t in files]
    return hashlib.sha256(b"".join(parts)).hexdigest() if parts else ""


def measure(outputs: dict[str, dict], output: Path, files: Files) -> dict[str, float]:
    """Every output's value for one run."""
    found, tables, skim, values = _table_files(output), {}, Skims(files), {}
    words = set().union(*(_words(o["address"]) for o in outputs.values()))
    for name, o in outputs.items():
        expression = o["address"]
        try:
            used = {n.id for n in ast.walk(ast.parse(expression.strip(), mode="eval")) if isinstance(n, ast.Name)}
        except SyntaxError as e:
            raise ScopeError(f"outputs: {name}: {e.msg}: {expression}") from None
        for t in used & set(found) - set(tables):
            tables[t] = _read(found[t], words)
        try:
            v = eval(expression.strip(), {"np": np, "pd": pd, "skim": skim, **tables})  # the scope's author wrote it
        except Exception as e:
            short = sorted(k for k, p in found.items() if p.stem.startswith("final_") and not k.startswith("final_"))
            has = [f"{t} has: {', '.join(_columns(found[t]))}" for t in sorted(used & set(found))]
            raise ScopeError(
                f"outputs: {name}: {type(e).__name__}: {e}\n  in: {expression}\n  "
                + "\n  ".join(has or [f"the model's tables: {', '.join(short or found)}"])
            ) from None
        if isinstance(v, pd.Series):
            values |= {f"{name}: {k}": float(x) for k, x in v.items()}
        elif np.ndim(v) == 0 and not isinstance(v, str):
            values[name] = float(v)
        else:
            raise ScopeError(f"outputs: {name}: gives a {type(v).__name__}, not a number: {expression}")
    return values


def table(outputs: dict[str, dict], runs: list[dict[str, float]]) -> pd.DataFrame:
    """One row for each run and a column for each output, in the scope file's order; a group that
    a run doesn't have (nobody chose the mode) counts as 0 where the output counts or adds up."""
    t = pd.DataFrame(runs)
    order = [c for name in outputs for c in t.columns if c == name or c.startswith(f"{name}: ")]
    for name, o in outputs.items():
        last = re.findall(r"\.(\w+)\(", o["address"])
        if any(f in ZERO_IF_MISSING for f in last) and not {"mean", "median"} & set(last):
            mine = [c for c in order if c.startswith(f"{name}: ")]
            ran = t[order].notna().any(axis=1)
            t.loc[ran, mine] = t.loc[ran, mine].fillna(0.0)
    return t[order]
