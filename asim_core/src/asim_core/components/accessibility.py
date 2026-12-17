"""
Accessibility: for every zone, how many jobs can be reached, by mode and time
of day. Later models (auto ownership, ...) use the results.

Reads 1.x's accessibility.yaml and accessibility.csv unchanged. For each
origin zone it evaluates the formulas for every destination zone, adds the
results up over destinations (in destination order) and takes log(1 + total),
as ActivitySim 1.x does (activitysim/abm/models/accessibility.py).

Origins are processed in batches, by default as many as make about
``MAX_ROWS`` origin-destination pairs (``origins_per_batch`` to choose);
results don't depend on the batch size (each origin's total is its own row).
All origins at once would hold every array of the formulas for every pair:
for SANDAG at full scale, 24,333 x 24,333 MAZs (592 million pairs), 2 to 5
GB an array.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, StepContext
from ..spec.definition import AssignmentSpec
from ..spec.legacy import find_config_file, load_assignment_spec, load_global_constants, read_yaml


def log1p_c(x: float) -> float:
    """
    C's log1p, as 1.x's Numba code calls it: Python's math.log1p (the same C
    function, digit for digit) for every total above -1, and what C gives
    where Python raises: -inf at -1, NaN below (e.g. sums of skims where a
    path is unavailable, coded -999).
    """
    if x > -1 or x != x:  # (x != x: NaN)
        return math.log1p(x)
    return float("-inf") if x == -1 else float("nan")


STEP = "compute_accessibility"  # 1.x step name
SKIM_ACCESSORS = {"skim_od": "od", "skim_do": "do"}  # skim_do looks up destination -> origin


MAX_ROWS = 1_000_000  # origin-destination pairs evaluated at once, unless origins_per_batch is given


ORIG_PREFIX = "landuse_orig_"  # 1.x's name for an origin's land use column


def _load(configs_dirs, settings_file) -> tuple[AssignmentSpec, list[str]]:
    """The spec, and the land use columns given for the origins (1.x's land_use_columns_orig:
    df.landuse_orig_<column>)."""
    path = find_config_file(configs_dirs, settings_file)
    settings = read_yaml(path)
    orig_columns = list(settings.get("land_use_columns_orig") or [])
    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    spec = load_assignment_spec(
        configs_dirs, settings.get("SPEC", "accessibility.csv"), constants,
        skim_accessors=list(SKIM_ACCESSORS), name=STEP,
    )
    land_use_columns = list(settings.get("land_use_columns") or [])
    given = set(land_use_columns) | {ORIG_PREFIX + c for c in orig_columns}
    not_listed = sorted(spec.columns_used() - given)
    if not_listed:
        raise ValueError(
            f"{settings_file}: formulas use df.{not_listed}, which are not in land_use_columns "
            f"(or land_use_columns_orig, as {ORIG_PREFIX}<column>)"
        )
    return spec, orig_columns


def compute_accessibility(
    configs_dirs: Sequence[str | Path],
    settings_file: str = "accessibility.yaml",
    origins_per_batch: int | None = None,
) -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    spec, orig_columns = _load(configs_dirs, settings_file)
    used = spec.columns_used()
    columns = sorted(c for c in used if not (c.startswith(ORIG_PREFIX) and c[len(ORIG_PREFIX):] in orig_columns))
    orig_used = sorted(c[len(ORIG_PREFIX):] for c in used if c not in columns)
    assign, source = spec.function()
    targets = spec.targets

    def run(ctx: StepContext):
        origins = ctx.ids("accessibility")
        dests = ctx.ids("land_use")
        o_pos_all = ctx.skim_positions(origins)
        d_pos = ctx.skim_positions(dests)
        land_use = {c: ctx.column("land_use", c) for c in columns}
        # the origins' own land use columns (1.x: land_use_columns_orig, repeated for each destination)
        at_origin = pd.Index(dests).get_indexer(origins)
        if orig_used and (at_origin < 0).any():
            raise ValueError(f"{STEP}: origins not in land use: {origins[at_origin < 0][:5].tolist()}")
        orig_land_use = {c: np.asarray(ctx.column("land_use", c))[at_origin] for c in orig_used}
        n_dest = len(dests)
        batch = origins_per_batch or max(1, MAX_ROWS // max(1, n_dest))
        out: dict[str, np.ndarray] = {}
        traced = ctx.tracer.targets("accessibility", origins)

        for start in range(0, len(origins), batch):
            o_pos = o_pos_all[start:start + batch]
            n_orig = len(o_pos)
            orig = np.repeat(o_pos, n_dest)
            dest = np.tile(d_pos, n_orig)
            c = {col: np.tile(vals, n_orig) for col, vals in land_use.items()}
            for col, vals in orig_land_use.items():
                c[ORIG_PREFIX + col] = np.repeat(vals[start:start + n_orig], n_dest)

            pairs = ctx.zone_pairs(orig, dest)  # shared by every skim of the batch

            def s(accessor, name, pairs=pairs):
                if accessor == "skim_od":
                    return ctx.skim(name, pairs)
                return ctx.skim(name, pairs.reversed())

            with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
                v = assign(c, s, n_orig * n_dest)
            for t in targets:
                values = np.broadcast_to(np.asarray(v[t]), (n_orig * n_dest,))
                per_origin = values.reshape(n_orig, n_dest)
                # add up in destination order, in 64-bit, like 1.x's loop
                totals = np.cumsum(per_origin, axis=1, dtype=np.float64)[:, -1]
                # log1p from the C library, as 1.x's Numba code uses. NumPy's
                # vectorized log1p can differ in the last digit on some CPUs
                # (seen with AVX-512). One call per zone, so the cost is small.
                result = np.fromiter((log1p_c(x) for x in totals), np.float64, len(totals))
                result = result.astype(values.dtype, copy=False)
                if t not in out:
                    out[t] = np.empty(len(origins), dtype=result.dtype)
                out[t][start:start + n_orig] = result

            rows = traced[(traced >= start) & (traced < start + n_orig)]
            if len(rows):
                _trace(ctx, origins, dests, rows - start, start, v, targets, out, n_dest, land_use)
        return {"accessibility": out}

    return Component(
        name=STEP,
        run=run,
        needs={"land_use": sorted(set(columns) | set(orig_used)), "accessibility": [],
               SKIMS: sorted(spec.skims_used())},
        provides={"accessibility": targets},
        description="accessibility to jobs by mode and time of day, per zone",
        info={"definition": spec, "generated_source": source, "trace_table": "accessibility"},
    )


def _trace(ctx, origins, dests, local_rows, start, v, targets, out, n_dest, land_use):
    """One CSV per traced origin zone: every destination's inputs and assigned values."""
    names = [k for k in v if k != "_"]
    for r in local_rows:
        sl = slice(r * n_dest, (r + 1) * n_dest)
        cols = {k: (np.asarray(v[k])[sl] if np.ndim(v[k]) else np.full(n_dest, v[k])) for k in names}
        rows = []
        for j, d in enumerate(dests):
            row = [origins[start + r], d]
            row += [land_use[c][j] for c in land_use]
            row += [cols[k][j] for k in names]
            rows.append(row)
        header = ["origin", "destination"] + list(land_use) + names
        ctx.tracer.write(ctx.step, f"origin_{origins[start + r]}", header, rows)
        summary = [[t, out[t][start + r]] for t in targets]
        ctx.tracer.write(ctx.step, f"origin_{origins[start + r]}.result", ["column", "log1p_total"], summary)
