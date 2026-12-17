"""
The ``skim_reuse`` seam: whether a model's formulas share the skim values
they read.

A model's formulas read skims through ``s(accessor, key, how)``, one call
per place a formula names a skim. The reference, ``as_written``, makes every
lookup as the formulas are written.
"""

from __future__ import annotations

from collections.abc import Iterable

from .seams import register


@register("skim_reuse", "as_written", reference=True,
          description="every skim lookup made as the formulas are written")
def as_written(s, sources: Iterable[str]):
    return s


