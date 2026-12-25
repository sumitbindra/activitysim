"""
The ``skim_access`` seam: how a step holds the skims it reads while it runs.

asim_core keeps skims in one memory-mapped file per region, built once from
the region's OMX files and shared by every process. The reference,
``memory_map``, reads straight from it: the operating system brings a page
into the process the first time a lookup touches it, and keeps one copy of
each page for all processes.

The time this takes is part of the step's time.
"""

from __future__ import annotations

from collections.abc import Iterable

from .seams import register


@register("skim_access", "memory_map", reference=True,
          description="read from the memory-mapped skims; pages come in on first use")
def memory_map(store, names: Iterable[str]):
    return store
