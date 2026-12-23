"""
Comparing two runs' output files (asim_core's with 1.x's, or two asim_core
runs):

* OMX trip matrices: every matrix (name, dtype, every cell), the zone
  mappings and the file's shape and version;
* CSV tables and the data dictionary: byte for byte, except the checkpoint
  table's timestamps (each run's own; in its parquet file too);
* parquet tables (``file_type: parquet``): the same columns, types and
  values (each file's own metadata, e.g. the writer's version, aside);
* skim_usage.txt: the same lines (1.x writes them in Python set order,
  which changes from run to run);
* summarize/*.csv: byte for byte.

``compare_output_files(ours, theirs)`` returns rows of (file, status, note),
status exact / different / missing (the reference has it, this run doesn't)
/ extra. ``harness/compare_outputs.py`` is the command-line version.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

OUTPUT_PATTERNS = ("*.omx", "final_*.csv", "final_*.parquet", "data_dict.csv", "data_dict.txt", "skim_usage.txt", "summarize/*.csv")


# the files each output step writes
STEP_PATTERNS = {"write_trip_matrices": ["*.omx"], "write_tables": ["final_*.csv", "final_*.parquet"],
                 "write_data_dictionary": ["data_dict.csv", "data_dict.txt"], "track_skim_usage": ["skim_usage.txt"],
                 "summarize": ["summarize/*.csv"]}
# files that depend on the steps run before (when each column first appeared, which skims were read):
# only comparable in a run of the whole model, not for one step from 1.x's saved state
HISTORY_FILES = {"final_checkpoints.csv", "final_checkpoints.parquet", "data_dict.csv", "data_dict.txt",
                 "skim_usage.txt"}


def _files(folder: Path, patterns=OUTPUT_PATTERNS) -> dict[str, Path]:
    folder = Path(folder)
    return {str(p.relative_to(folder)): p for pattern in patterns for p in folder.glob(pattern)}


def compare_output_files(ours: Path, theirs: Path, steps=None, skip=()) -> list[tuple[str, str, str]]:
    """``steps``: only these output steps' files (default: every output file); ``skip``: file names left out."""
    patterns = OUTPUT_PATTERNS if steps is None else [p for s in steps for p in STEP_PATTERNS.get(s, [])]
    mine, ref = _files(ours, patterns), _files(theirs, patterns)
    rows = []
    for name in sorted(set(mine) | set(ref)):
        if name in skip:
            continue
        if name not in mine:
            rows.append((name, "missing", "1.x wrote it; this run didn't"))
        elif name not in ref:
            rows.append((name, "extra", "not in 1.x's run"))
        else:
            rows.append((name, *_compare(mine[name], ref[name])))
    return rows


def _compare(a: Path, b: Path) -> tuple[str, str]:
    if a.suffix == ".omx":
        return _compare_omx(a, b)
    if a.suffix == ".parquet":
        return _compare_parquet(a, b)
    if a.name == "skim_usage.txt":
        la = a.read_text(encoding="utf-8", errors="replace").splitlines()  # 1.x writes text files in the system encoding
        lb = b.read_text(encoding="utf-8", errors="replace").splitlines()
        if sorted(la) == sorted(lb):
            return "exact", f"{len(la) - 2} skims, the same lines (1.x's order varies by run)"
        return "different", f"lines only here: {sorted(set(la) - set(lb))[:4]}; only in 1.x: {sorted(set(lb) - set(la))[:4]}"
    if a.name == "final_checkpoints.csv":
        ra, rb = _without(a, "timestamp"), _without(b, "timestamp")
        if ra == rb:
            return "exact", f"{len(ra) - 1} steps (timestamps aside)"
        return "different", _first_difference([",".join(r) for r in ra], [",".join(r) for r in rb])
    da, db = a.read_bytes(), b.read_bytes()
    if da == db:
        return "exact", f"byte for byte ({len(da):,} bytes)"
    if a.name.startswith("final_") and a.suffix == ".csv":
        columns = _csv_columns_that_differ(a, b)
        if columns:
            return "different", columns
    return "different", _first_difference(da.decode().splitlines(), db.decode().splitlines())


def _csv_columns_that_differ(a: Path, b: Path) -> str | None:
    """A table's columns whose values differ (as written, row by row), or None if it can't say."""
    import pandas as pd

    try:
        ta = pd.read_csv(a, dtype=str, keep_default_na=False)
        tb = pd.read_csv(b, dtype=str, keep_default_na=False)
    except Exception:  # noqa: BLE001  (not a table pandas reads: the line comparison says it)
        return None
    if list(ta.columns) != list(tb.columns):
        only_a = [c for c in ta.columns if c not in tb.columns]
        only_b = [c for c in tb.columns if c not in ta.columns]
        return (f"columns differ: only here {only_a[:6]}, only in the reference {only_b[:6]}"
                if only_a or only_b else "the same columns in another order")
    if len(ta) != len(tb):
        return f"{len(ta):,} vs {len(tb):,} rows"
    notes = []
    for c in ta.columns:
        diff = (ta[c] != tb[c]).to_numpy()
        if diff.any():
            i = int(diff.argmax())
            notes.append(f"{c}: {int(diff.sum()):,} values, first at row {i}: {ta[c].iloc[i]!r} vs {tb[c].iloc[i]!r}")
    if not notes:
        return None
    return "; ".join(notes[:4]) + (f"; and {len(notes) - 4} more columns" if len(notes) > 4 else "")


def _compare_parquet(a: Path, b: Path) -> tuple[str, str]:
    """Two parquet tables: the same columns in the same order, types and values (NaN equal to NaN),
    the pandas index included; the files' own metadata aside."""
    import pyarrow.parquet as pq

    ta, tb = pq.read_table(a), pq.read_table(b)
    aside = ""
    if a.name == "final_checkpoints.parquet" and "timestamp" in ta.column_names and "timestamp" in tb.column_names:
        # each run's own times, as in final_checkpoints.csv
        ta, tb = ta.drop(["timestamp"]), tb.drop(["timestamp"])
        aside = " (timestamps aside)"
    if ta.equals(tb, check_metadata=False):
        return "exact", f"{ta.num_rows:,} rows, {ta.num_columns} columns, every value{aside}"
    if ta.column_names != tb.column_names:
        only_a = [c for c in ta.column_names if c not in tb.column_names]
        only_b = [c for c in tb.column_names if c not in ta.column_names]
        return "different", (f"columns differ: only here {only_a[:6]}, only in 1.x {only_b[:6]}"
                             if only_a or only_b else "the same columns in another order")
    if ta.num_rows != tb.num_rows:
        return "different", f"{ta.num_rows:,} vs {tb.num_rows:,} rows"
    notes = []
    for name in ta.column_names:
        ca, cb = ta.column(name), tb.column(name)
        if ca.type != cb.type:
            notes.append(f"{name}: type {ca.type} vs {cb.type}")
        elif not ca.equals(cb):
            va, vb = ca.to_pandas(), cb.to_pandas()
            diff = ~((va == vb) | (va.isna() & vb.isna()))
            if diff.any():
                i = int(diff.to_numpy().argmax())
                notes.append(f"{name}: {int(diff.sum()):,} values, first at row {i}: {va.iloc[i]!r} vs {vb.iloc[i]!r}")
            else:
                notes.append(f"{name}: the same values, stored differently (chunks or dictionary)")
    if notes and all("stored differently" in n for n in notes):
        return "exact", f"{ta.num_rows:,} rows, {ta.num_columns} columns, every value (stored differently)"
    return "different", "; ".join(notes[:4]) + (f"; and {len(notes) - 4} more columns" if len(notes) > 4 else "")


def _without(path: Path, column: str) -> list[list[str]]:
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8", errors="replace"))))
    if not rows or column not in rows[0]:
        return rows
    i = rows[0].index(column)
    return [r[:i] + r[i + 1:] for r in rows]


def _first_difference(la: list[str], lb: list[str]) -> str:
    first = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), min(len(la), len(lb)))
    ours = la[first][:160] if first < len(la) else "<end>"
    theirs = lb[first][:160] if first < len(lb) else "<end>"
    return f"{len(la)} vs {len(lb)} lines; first difference at line {first + 1}: ours {ours!r}, 1.x {theirs!r}"


def _compare_omx(a: Path, b: Path) -> tuple[str, str]:
    from .omx import read_omx

    ma, pa, aa = read_omx(a)
    mb, pb, ab = read_omx(b)
    problems = []
    if sorted(ma) != sorted(mb):
        problems.append(f"matrices only here {sorted(set(ma) - set(mb))[:3]}, only in 1.x {sorted(set(mb) - set(ma))[:3]}")
    differ = [k for k in set(ma) & set(mb) if ma[k].dtype != mb[k].dtype or not np.array_equal(ma[k], mb[k])]
    if differ:
        k = sorted(differ)[0]
        cells = int((ma[k] != mb[k]).sum()) if ma[k].shape == mb[k].shape else "shape"
        problems.append(f"{len(differ)} matrices differ (e.g. {k}: {cells} cells)")
    # the zone numbers by value: which integer type holds them depends on the openmatrix version 1.x runs with
    if sorted(pa) != sorted(pb) or any(not np.array_equal(pa[k], pb[k]) for k in set(pa) & set(pb)):
        problems.append(f"zone mappings differ ({sorted(pa)} vs {sorted(pb)})")
    if not np.array_equal(aa.get("SHAPE"), ab.get("SHAPE")) or aa.get("OMX_VERSION") != ab.get("OMX_VERSION"):
        problems.append("shape or OMX version differ")
    if problems:
        return "different", "; ".join(problems)
    total = sum(float(m.sum()) for m in mb.values())
    return "exact", f"{len(mb)} matrices, every cell (total {total:,.2f}), mapping {sorted(pb)}"
