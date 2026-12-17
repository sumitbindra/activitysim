"""What SEMCOG's steps share: choices from probabilities with 1.x's random numbers, and whole tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from asim_core.component import SKIMS
from asim_core.logit import choose


def make_choices(ctx, channel: str, probs: pd.DataFrame) -> pd.Series:
    """1.x's logit.make_choices: a column position per row, from each row's random number in ``channel``
    (the stream 1.x draws from for that table in this step)."""
    rands = ctx.random.uniform(channel, probs.index.to_numpy()).ravel()
    return pd.Series(choose(probs.to_numpy(dtype=np.float64), rands), index=probs.index)


def whole_tables(*tables: str):
    """``resolve_needs`` for a step that reads these tables whole (as 1.x's step gets them)."""

    def needs(available):
        return {t: sorted(available[t]) for t in tables if t in available}

    return needs


def adding(columns: dict[str, list[str]], skims: list[str] | None = None):
    """``resolve_provides``: each table's columns now, and those the step adds."""

    def provides(available):
        out = {t: sorted(set(available.get(t, ())) | set(cols)) for t, cols in columns.items()}
        return out

    return provides


__all__ = ["SKIMS", "adding", "make_choices", "whole_tables"]
