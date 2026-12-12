"""
Comparing the files the output steps write with 1.x's, file by file (see
``asim_core.output_compare``, where the comparison lives):

    python asim_core/harness/compare_outputs.py <asim_core's output folder> <1.x's output folder>
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asim_core.output_compare import (  # noqa: E402,F401  (this script's names, as before)
    HISTORY_FILES,
    OUTPUT_PATTERNS,
    STEP_PATTERNS,
    compare_output_files,
)


def as_comparisons(rows, step: str):
    """The rows as the harness's column comparisons (table '(file)', the file name as the column)."""
    from asim_core.compare import ColumnComparison

    return [ColumnComparison(step=step, table="(file)", column=name, rows=1, mismatched=int(status != "exact"),
                             max_abs_diff=None, status=status, dtype="", reference_dtype="", note=note)
            for name, status, note in rows]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python compare_outputs.py <asim_core's output folder> <1.x's output folder>")
    rows = compare_output_files(Path(sys.argv[1]), Path(sys.argv[2]))
    width = max((len(name) for name, _, _ in rows), default=0)
    for name, status, note in rows:
        print(f"{name:<{width}}  {status:<9}  {note}")
    exact = sum(status == "exact" for _, status, _ in rows)
    print(f"\n{exact} of {len(rows)} files exact")
    sys.exit(0 if rows and exact == len(rows) else 1)
