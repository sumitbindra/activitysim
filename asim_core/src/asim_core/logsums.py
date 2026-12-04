"""
Two pieces of computing mode choice logsums.

``logsum_order``: the order trip destination evaluates its logsum rows in
(below). ``logsum_keys``: which rows of a scheduling round get their own
mode choice logsum.

Tour scheduling needs a mode choice logsum for every (tour, departure-return
option) row. Many rows share a logsum: it depends on the option only through
the option columns the mode choice formulas read. An implementation returns
the option columns to group rows by (within each tour); one logsum is
computed per group and copied to its rows.

``read`` is the set of option columns the mode choice model reads
(``out_period``, ``in_period``, ``duration``, ``start``, ``end``);
``has_segments`` is True when tour_departure_and_duration_segments.csv gives
representative start and end times per period (they then depend on the
periods only).
"""

from __future__ import annotations

import numpy as np

from .seams import register


@register("logsum_keys", "asim1", reference=True,
          description="as 1.x's dedupe_alt_tdd: one logsum per tour and (departure period, "
                      "return period), plus duration when there is no segments file")
def logsum_keys(read: set[str], has_segments: bool) -> list[str]:
    if has_segments:
        return ["out_period", "in_period"]
    return ["out_period", "in_period", "duration"]


@register("logsum_keys", "distinct_inputs", agreement="exact",
          description="one logsum per tour and distinct value of the option columns the mode "
                      "choice formulas actually read")
def logsum_keys_distinct(read: set[str], has_segments: bool) -> list[str]:
    if has_segments:
        # representative start, end and duration depend on both periods
        if read & {"start", "end", "duration"}:
            return ["out_period", "in_period"]
        return [c for c in ("out_period", "in_period") if c in read]
    return [c for c in ("out_period", "in_period", "duration") if c in read]


# --- the order trip destination's logsum rows are evaluated in ---------------------------


@register("logsum_order", "trips", reference=True,
          description="the trips' order, in pieces that never split a trip's rows, as 1.x's chunks")
def logsum_order_trips(ctx, orig_ids, dest_ids, periods):
    return None


@register("logsum_order", "skim_file", agreement="exact",
          description="sorted by time period, then by zone pair as the skim files hold them, so each "
                      "piece reads one stretch of one period's skims (the same logsums)")
def logsum_order_skim_file(ctx, orig_ids, dest_ids, periods):
    """
    Rows sorted by their time period (``periods``: a list of the columns the
    skims' periods come from; empty if none), then by zone pair: origin
    position times zones plus destination position, the order of the skim
    files (by TAZ in a two-zone model). A piece of rows then reads one
    stretch of one period's skims, front to back, instead of scattered places
    in every period's. Each row's logsum doesn't depend on which rows it is
    evaluated with, so the logsums are the same.
    """
    orig_ids, dest_ids = np.asarray(orig_ids), np.asarray(dest_ids)
    if ctx.two_zone:
        flat = ctx.taz_pairs(ctx.taz_of(orig_ids), ctx.taz_of(dest_ids)).flat
    else:
        flat = ctx.zone_pairs(ctx.skim_positions(orig_ids), ctx.skim_positions(dest_ids)).flat
    keys = [flat]
    for values in reversed(periods):  # lexsort: the last key is the primary one
        keys.append(np.unique(np.asarray(values), return_inverse=True)[1].reshape(-1))
    return np.lexsort(keys)
