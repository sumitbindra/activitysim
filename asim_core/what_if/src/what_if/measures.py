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


ZONES = ("zone_id", "home_zone_id", "school_zone_id", "workplace_zone_id", "origin", "destination")


class Zones:
    """Zones by their real numbers. A model can number them by position (0, 1, 2...) while it runs, and its
    settings say which columns of its tables get the real ones back: here, the others get them too."""

    def __init__(self, files: Files, found: dict[str, Path]):
        top, self.found = files.settings_of(files.settings_file), found
        land_use = next((t for t in top.get("input_table_list") or [] if t.get("tablename") == "land_use"), {})
        self.by_position = (
            bool(top.get("recode_pipeline_columns"))
            and (land_use.get("recode_columns") or {}).get("zone_id") == "zero-based"
        )
        tables = (top.get("output_tables") or {}).get("tables") or []
        self.real = {t["tablename"]: set(t.get("decode_columns") or {}) for t in tables if isinstance(t, dict)}

    def __call__(self, name: str, table: pd.DataFrame) -> pd.DataFrame:
        name = name.removeprefix("final_")
        columns = [c for c in ZONES if c in table and c not in self.real.get(name, ())]
        if not self.by_position or not columns:
            return table
        if "land_use" not in self.found or "_original_zone_id" not in _columns(self.found["land_use"]):
            raise ValueError(
                f"{name} has zones by position in {', '.join(columns)}, and no table has their real numbers: "
                "write the land_use table too, or give decode_columns for these in the model's output_tables"
            )
        land_use = _read(self.found["land_use"], {"zone_id", "_original_zone_id"})
        number = land_use.set_index("zone_id")._original_zone_id
        # below 0 is no zone: someone who doesn't work has no workplace
        return table.assign(**{c: np.where(table[c] < 0, table[c], table[c].map(number)) for c in columns})


class Skims:
    def __init__(self, files: Files):
        self.files, self.found = files, {}
        los = files.settings_of("network_los.yaml")
        self.taz = None  # with small zones (MAZ), the matrices are for the larger ones (TAZ) they are in
        if int(los.get("zone_system") or 1) > 1:
            maz = pd.read_csv(files.find({"file": str(los.get("maz"))}, "network_los.yaml: maz"))
            self.taz = maz.set_index("MAZ").TAZ

    def __call__(self, matrix: str, start, end) -> np.ndarray:
        """The matrix's value from each start zone to each end zone. ``matrix`` can also name one
        for each trip (a column of names), such as "SOV_DIST__" + a trip's period."""
        start, end = np.asarray(start), np.asarray(end)
        if self.taz is not None:
            start, end = self.taz.reindex(start).to_numpy(), self.taz.reindex(end).to_numpy()
        if isinstance(matrix, str):
            return self._values(matrix, start, end)
        names = np.asarray(matrix)
        out = np.full(len(names), np.nan)
        for n in pd.unique(names):
            out[names == n] = self._values(n, start[names == n], end[names == n])
        return out

    def _values(self, matrix: str, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        values, zones = self._load(matrix)
        at = [zones.get_indexer(z) for z in (start, end)]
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


def households(output: Path) -> int | None:
    """How many households a run had, if it wrote its table of them."""
    path = _table_files(output).get("households")
    return len(_read(path, set())) if path else None


def all_households(files: Files) -> int | None:
    """How many households the model has before it takes a sample, if its settings name a file of them."""
    tables = files.settings_of(files.settings_file).get("input_table_list") or []
    name = next((t.get("filename") for t in tables if t.get("tablename") == "households"), None)
    path = next((d / name for d in files.data if (d / name).is_file()), None) if name else None
    return len(_read(path, set())) if path else None


def measure(outputs: dict[str, dict], output: Path, files: Files) -> dict[str, float]:
    """Every output's value for one run."""
    found, tables, skim, values = _table_files(output), {}, Skims(files), {}
    zones = Zones(files, found)
    words = set().union(*(_words(o["address"]) for o in outputs.values()))
    for name, o in outputs.items():
        expression = o["address"]
        try:
            used = {n.id for n in ast.walk(ast.parse(expression.strip(), mode="eval")) if isinstance(n, ast.Name)}
        except SyntaxError as e:
            raise ScopeError(f"outputs: {name}: {e.msg}: {expression}") from None
        try:
            for t in used & set(found) - set(tables):
                tables[t] = zones(t, _read(found[t], words))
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
