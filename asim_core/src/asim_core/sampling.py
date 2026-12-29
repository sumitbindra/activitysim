"""
The destinations a chooser looks at closely: a sample of the zones, by the
sample model's probabilities (activitysim/core/interaction_sample.py). Three
ways, 1.x's ``sample_method`` (settings.yaml, or a model's own
``compute_settings``):

- ``inverse_cdf``: SAMPLE_SIZE draws with replacement, a random number each;
  the default without explicit error terms;
- ``eet``: SAMPLE_SIZE draws with replacement, each the zone with the largest
  utility once every zone has a new error term;
- ``poisson``: every zone is in the sample or not by its own random number,
  with the probability that SAMPLE_SIZE draws would include it; the default
  with explicit error terms, and much quicker than ``eet``.

With explicit error terms each zone's random numbers stay its own whichever
other zones can be chosen (``all_zones``), so samples change as little as
possible between two scenarios. A sample size of 0
(``disable_destination_sampling``) takes every zone; with ``destination_kernel``
too, by the quicker way in ``every_zone``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .choices import available

METHODS = ("inverse_cdf", "eet", "poisson")
EMPTY_TOLERANCE = 1e-12  # 1.x's POISSON_EMPTY_SAMPLE_TOLERANCE
DRAWS_AT_ONCE = 1 << 22  # 32 MB


@dataclass(frozen=True)
class SamplePlan:
    """How one model samples its destinations."""

    size: int  # 0: every zone
    method: str = "inverse_cdf"
    by_zone: bool = False  # explicit error terms: a zone's random numbers are its own
    raise_logsums: bool = False  # 1.x's bias_location_choice_logsums_for_poisson_sampling
    kernel: bool = False  # every zone by the compiled loops of ``every_zone`` (destination_kernel)
    kernel_threads: int = 1
    kernel_gigabytes: float = 4.0  # room for zone tables, per process; worked out again when it runs out

    @property
    def zone_draws(self) -> bool:
        """Whether each TAZ sampled has its own random number for the MAZ drawn in it (1.x: only then)."""
        return self.by_zone and self.method == "poisson"

    def logsums(self, values: np.ndarray) -> np.ndarray:
        """The choice's logsums as 1.x saves them (its maybe_bias_logsums)."""
        return values + np.log(self.size) if self.shifts_logsums and self.raise_logsums else values

    @property
    def shifts_logsums(self) -> bool:
        return self.method == "poisson" and self.size > 0

    def warn(self, ctx, model: str = "") -> None:
        """1.x's warning, for a model that saves its logsums (``model``: which of the step's)."""
        if not self.shifts_logsums:
            return
        if self.raise_logsums:
            ctx.warn(f"{model}log({self.size}) added to the destination logsums, to match those of inverse_cdf and "
                     "eet sampling (bias_location_choice_logsums_for_poisson_sampling)")
        else:
            ctx.warn(f"{model}poisson sampling's destination logsums are lower than those of inverse_cdf and eet "
                     f"sampling by a constant, log({self.size}), where the specs correct for the sample with "
                     "log(pick_count / prob). They match the logsums of every zone; the others don't")


def sample_plan(top: Mapping, settings: Mapping, file: str) -> SamplePlan:
    """1.x's resolve_sample_method, and the settings that go with it."""
    explicit = bool(top.get("use_explicit_error_terms"))
    method = ((settings.get("compute_settings") or {}).get("sample_method") or top.get("sample_method")
              or ("poisson" if explicit else "inverse_cdf"))
    if method not in METHODS:
        raise ValueError(f"{file}: sample_method '{method}'; it can be {', '.join(METHODS)}")
    size = 0 if top.get("disable_destination_sampling") else int(settings["SAMPLE_SIZE"])
    kernel = bool(top.get("destination_kernel"))
    if kernel and size:
        raise ValueError("destination_kernel needs disable_destination_sampling: True")
    if kernel and explicit:
        raise ValueError("destination_kernel doesn't work with use_explicit_error_terms")
    return SamplePlan(size, method, explicit, bool(top.get("bias_location_choice_logsums_for_poisson_sampling")),
                      kernel, int(top.get("destination_kernel_threads", 1)),
                      float(top.get("destination_kernel_gigabytes", 4)))


class Sampler:
    """
    One call's samples, a batch of choosers at a time: rows (chooser, zone,
    prob, pick_count), by chooser and then zone, as 1.x's interaction_sample
    returns them. ``zones``: the zones that can be chosen; ``all_zones``: the
    whole model's (default: the same).
    """

    def __init__(self, ctx, plan: SamplePlan, zones: np.ndarray, channel: str, all_zones=None):
        self.ctx, self.plan, self.zones, self.channel = ctx, plan, np.asarray(zones), channel
        # 1.x caps the draws at the number of zones; for poisson the size isn't a number of draws
        self.size = plan.size if plan.method == "poisson" else min(plan.size, len(self.zones))
        self.numbers, self.n = None, len(self.zones)  # each zone's place among the random numbers, and how many
        if plan.by_zone and all_zones is not None:
            numbers = pd.Index(all_zones).get_indexer(self.zones)
            if len(all_zones) != len(numbers) or (numbers != np.arange(len(numbers))).any():
                self.numbers, self.n = numbers, len(all_zones)
        self.parts: list[dict] = []
        self.empty = self.choosers = 0

    def add(self, batch: np.ndarray, ids: np.ndarray, utils: np.ndarray, probs: np.ndarray) -> None:
        """Sample for some choosers: ``batch`` is what their rows are called, ``ids`` have their random streams."""
        if self.plan.method == "poisson":
            rows, cols, prob = self._poisson(ids, probs)
            counts = np.ones(len(rows))
        else:
            if self.plan.method == "eet":
                picks = self._largest(ids, utils)
                picked = np.take_along_axis(probs, picks, axis=1)
            else:
                picks, picked = self.ctx.engine.sample(probs, self.ctx.random.uniform(self.channel, ids, self.size))
            # one row per zone drawn; np.unique sorts by chooser, then by place among the zones (in ID order)
            key = (np.arange(len(ids))[:, None] * len(self.zones) + picks).ravel()
            _, first, counts = np.unique(key, return_index=True, return_counts=True)
            rows, cols, prob = first // self.size, picks.ravel()[first], picked.ravel()[first]
        self.parts.append(self._rows(batch[rows], self.zones[cols], prob, counts))

    def everything(self, choosers: np.ndarray) -> dict[str, np.ndarray]:
        """Every zone for every chooser (a sample size of 0)."""
        n = len(choosers) * len(self.zones)
        return self._rows(np.repeat(choosers, len(self.zones)), np.tile(self.zones, len(choosers)), np.ones(n),
                          np.ones(n))

    def result(self) -> dict[str, np.ndarray]:
        if self.empty:
            self.ctx.warn(f"poisson sampling drew no zone for {self.empty:,} of {self.choosers:,} "
                          f"choosers: they get their {self.size} most likely zones, as in ActivitySim 1.x")
        if not self.parts:  # no chooser with a usable zone
            return self._rows(np.zeros(0, dtype=np.int64), self.zones[:0], np.zeros(0), np.zeros(0))
        return {k: np.concatenate([p[k] for p in self.parts]) for k in self.parts[0]}

    @staticmethod
    def _rows(choosers, zones, prob, counts) -> dict[str, np.ndarray]:
        return {"tour": choosers, "zone": zones, "prob": np.asarray(prob).astype(np.float32),
                "pick_count": np.asarray(counts).astype(np.uint32)}

    def _largest(self, ids, utils) -> np.ndarray:
        """1.x's gumbel_max_positions_for_df: each draw's zone, the largest utility with its error term."""
        values = available(utils)[0]
        picks = np.empty((len(ids), self.size), dtype=np.int64)
        block = max(1, DRAWS_AT_ONCE // (self.n * self.size))
        for start in range(0, len(ids), block):
            r = slice(start, start + block)
            draws = self.ctx.random.uniform(self.channel, ids[r], self.n * self.size).reshape(-1, self.size, self.n)
            if self.numbers is not None:
                draws = draws[:, :, self.numbers]
            with np.errstate(divide="ignore"):
                picks[r] = np.argmax(-np.log(-np.log(draws)) + values[r][:, None, :], axis=2)
        return picks

    def _poisson(self, ids, probs):
        """1.x's make_sample_choices_poisson: (chooser rows, zone columns, probabilities of being in the sample)."""
        n, k = probs.shape
        if self.numbers is None:
            draws = self.ctx.random.uniform(self.channel, ids, self.n)
        else:
            draws = self.ctx.random.uniform_at(self.channel, ids, self.n, np.repeat(np.arange(n), k),
                                               np.tile(self.numbers, n)).reshape(n, k)
        included = 1.0 - np.power(1.0 - probs, self.size)
        nothing = np.prod(1.0 - included, axis=1)  # how likely a chooser is to draw no zone at all
        sampled = draws < included
        empty = ~sampled.any(axis=1)
        self.empty += int(empty.sum())
        self.choosers += n
        # those get their most likely zones instead, which makes these more likely to be in the sample
        unsure = np.flatnonzero(empty | (nothing > EMPTY_TOLERANCE))
        if len(unsure):
            likely = np.argsort(-probs[unsure], axis=1, kind="stable")[:, :min(self.size, k)]
            rows, cols = np.repeat(unsure, likely.shape[1]), likely.reshape(-1)
            can = probs[rows, cols] > 0.0
            rows, cols = rows[can], cols[can]
            included[rows, cols] += nothing[rows]
            sampled[rows[empty[rows]], cols[empty[rows]]] = True
        rows, cols = np.nonzero(sampled)
        return rows, cols, included[rows, cols]
