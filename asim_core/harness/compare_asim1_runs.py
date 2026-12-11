#!/usr/bin/env python
"""
Compare two ActivitySim 1.x runs table by table, column by column, at their
last saved step (or ``--step``). Used to check that a change to 1.x (see
asim1_patches.py) leaves results identical.

    python asim_core/harness/compare_asim1_runs.py RUN_A RUN_B

Prints one line per table and exits with 0 only if every table has the same
rows and every column is identical.

A multiprocess run joins its processes' tables back together, so its rows can
be in another order: rows are matched by their index, and the last line says
how many tables had them in another order. A table without an index of its own
(its rows numbered, which each process starts again) is compared as a set of
rows.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "asim_core" / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from asim_core.asim1 import Asim1State  # noqa: E402


def _is_sequence(v) -> bool:
    return isinstance(v, (np.ndarray, list, tuple))


def _cell_equal(x, y) -> bool:
    if _is_sequence(x) or _is_sequence(y):  # e.g. school escorting's outbound_order: an array in each cell
        return _is_sequence(x) and _is_sequence(y) and np.array_equal(np.asarray(x), np.asarray(y))
    return bool(x == y) or bool(pd.isna(x) and pd.isna(y))


def _equal(a: pd.Series, b: pd.Series) -> np.ndarray:
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        x, y = a.to_numpy(), b.to_numpy()
        return (x == y) | (np.isnan(x) & np.isnan(y))
    x, y = a.astype(object).to_numpy(), b.astype(object).to_numpy()
    if any(_is_sequence(v) for v in x) or any(_is_sequence(v) for v in y):
        return np.array([_cell_equal(u, v) for u, v in zip(x, y, strict=True)], dtype=bool)
    return (x == y) | (a.isna().to_numpy() & b.isna().to_numpy())


def _sorted_rows(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The rows (index dropped) in an order that depends only on their values in ``cols``."""
    df = df.reset_index(drop=True)
    keys = [tuple(str(v) for v in row) for row in df[cols].itertuples(index=False, name=None)]
    return df.iloc[sorted(range(len(df)), key=keys.__getitem__)].reset_index(drop=True)


REORDERED, AS_SET = "rows in another order", "no index: rows compared as a set"


def compare_runs(run_a, run_b, step: str | None = None) -> pd.DataFrame:
    a, b = Asim1State(run_a), Asim1State(run_b)
    step_a = step or a.steps[-1]
    step_b = step or b.steps[-1]
    rows = []
    tables = sorted(set(a.tables_at(step_a)) | set(b.tables_at(step_b)))
    for t in tables:
        if t not in a.tables_at(step_a) or t not in b.tables_at(step_b):
            rows.append({"table": t, "rows_a": None, "rows_b": None, "columns": None,
                         "columns_different": None, "note": "only in one run"})
            continue
        da, db = a.read(t, step_a), b.read(t, step_b)
        note = ""
        cols = sorted(set(da.columns) | set(db.columns))
        unique = da.index.is_unique and db.index.is_unique
        if len(da) == len(db) and da.index.equals(db.index):
            pass
        elif unique and len(da) == len(db) and da.index.sort_values().equals(db.index.sort_values()):
            db, note = db.loc[da.index], REORDERED
        elif da.index.name is None and db.index.name is None and len(da) == len(db):
            common_cols = sorted(set(da.columns) & set(db.columns))
            da, db, note = _sorted_rows(da, common_cols), _sorted_rows(db, common_cols), AS_SET
        else:
            note = "different rows"
            if unique:
                common = da.index.intersection(db.index)
                da, db = da.loc[common], db.loc[common]
            else:  # rows that can't be matched
                da, db = da.iloc[:0], db.iloc[:0]
        different = []
        for c in cols:
            if c not in da or c not in db:
                different.append(f"{c} (missing)")
            elif not _equal(da[c], db[c]).all():
                different.append(f"{c} ({int((~_equal(da[c], db[c])).sum())} rows)")
        rows.append({"table": t, "rows_a": len(a.read(t, step_a)), "rows_b": len(b.read(t, step_b)),
                     "columns": len(cols), "columns_different": ", ".join(different), "note": note})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--step", default=None)
    args = p.parse_args(argv)
    df = compare_runs(args.run_a, args.run_b, args.step)
    print(df.to_string(index=False))
    identical = (df["columns_different"].fillna("x") == "").all() and df["note"].isin(["", REORDERED, AS_SET]).all()
    order = [f"rows in another order in {n} tables" for n in [(df["note"] == REORDERED).sum()] if n] + \
        [f"{n} tables without an index compared as sets of rows" for n in [(df["note"] == AS_SET).sum()] if n]
    if identical:
        print("IDENTICAL" + (f" ({'; '.join(order)})" if order else ""))
    else:  # the tables and columns that differ, on the last line (the scripts that call this report it)
        bad = df[(df["columns_different"].fillna("x") != "") | ~df["note"].isin(["", REORDERED, AS_SET])]
        parts = []
        for _, r in bad.iterrows():
            cols = [c.split(" (")[0] for c in (r["columns_different"] or "").split(", ") if c]
            what = ", ".join(cols[:3]) + (f" and {len(cols) - 3} more" if len(cols) > 3 else "")
            parts.append(f"{r['table']} ({what or r['note'] or 'only in one run'})")
        print(f"DIFFERENT in {len(bad)} tables: " + "; ".join(parts))
    return 0 if identical else 1


if __name__ == "__main__":
    sys.exit(main())
