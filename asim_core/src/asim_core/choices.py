"""
One choice per chooser from its alternatives' utilities, in either of 1.x's
two ways (``StepContext.choose``, which every step that chooses calls):

- **by probabilities**, 1.x's default: the utilities give each alternative's
  probability, and one random number per chooser picks among them;
- **with explicit error terms** (settings.yaml's ``use_explicit_error_terms``):
  every alternative's utility gets its own random term, and the alternative
  with the largest sum is chosen. The shares are the same. But a chooser's
  terms stay with the alternatives from one run to the next, so between two
  scenarios a choice changes only where the utilities make it, and to an
  alternative that got better (or away from one that got worse).

Follows activitysim/core/logit.py (``make_choices_utility_based`` and
``sample_nested_logit_exact_leaf_error_terms``) and random.py: the same draws
in the same order, and the same arithmetic, so the choices are 1.x's.

Where a chooser sees only some of the alternatives (the zones sampled for it,
the times that fit its day), each alternative keeps its own draw by its
number: ``numbered``. Everything else is by position, as in 1.x.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .logit import EXP_UTIL_MIN, _sum_columns, walk_nests

UTIL_MIN = np.log(EXP_UTIL_MIN)  # an alternative with this utility or less can't be chosen
UNAVAILABLE = 1000.0 * (UTIL_MIN - 1.0)  # what 1.x sets it to: far below what an error term can make up for
FORCED = 3.0  # 1.x's UTIL_LARGE_ENOUGH: the utility of a choice that is made for the chooser


@dataclass
class Numbered:
    """The cells of a padded (choosers, places) table that hold an alternative, chooser by chooser, and each
    one's number (a zone's ID, an option's row), below ``n``."""

    rows: np.ndarray
    places: np.ndarray
    numbers: np.ndarray
    n: int

    @classmethod
    def alike(cls, choosers: int, numbers: np.ndarray, n: int) -> Numbered:
        """The same alternatives for every chooser."""
        k = len(numbers)
        return cls(np.repeat(np.arange(choosers), k), np.tile(np.arange(k), choosers), np.tile(numbers, choosers), n)

    @classmethod
    def zones(cls, rows, places, zones: np.ndarray, all_zones: np.ndarray | None = None) -> Numbered:
        """Zones, by their IDs (``all_zones``: the whole model's)."""
        return cls(rows, places, zones, int(np.max(zones if all_zones is None else all_zones)) + 1)


class Choice:
    """
    ``positions``: the chosen column per chooser (0 where none could be
    chosen: ``bad``); ``logsums``, where asked for. ``probs`` and ``rands``
    are for trace files: with explicit error terms the probabilities are
    worked out when asked for, and the draws are 0, as 1.x writes them.
    ``drawn``: the random numbers it was made with, a row per chooser.
    """

    def __init__(self, positions, bad, logsums=None, probs=None, rands=None, work_out=None, drawn=None):
        self.positions, self.bad, self.logsums, self.drawn = positions, bad, logsums, drawn
        self._probs, self._rands, self._work_out = probs, rands, work_out

    @property
    def probs(self) -> np.ndarray:
        if self._probs is None:
            self._probs = self._work_out()
        return self._probs

    @property
    def rands(self) -> np.ndarray:
        return np.zeros((len(self.positions), 1)) if self._rands is None else self._rands


def by_probabilities(engine, random, utils, channel, ids, shift=False, alternatives=None, nests=None,
                     logsums=False, draw=True, drawn=None) -> Choice:
    """1.x's utils_to_probs and make_choices: each chooser's next random number picks by the probabilities."""
    sums = None
    if nests is not None:  # 1.x uses no overflow protection for nested logit
        probs, bad, sums = engine.nested_probabilities(utils, alternatives, nests)
    elif logsums:
        probs, bad, sums = engine.probabilities(utils, shift=shift, with_logsums=True)
    else:
        probs, bad = engine.probabilities(utils, shift=shift)
    if not draw:
        return Choice(None, bad, sums)
    rands = random.uniform(channel, ids) if drawn is None else drawn
    return Choice(np.where(bad, 0, engine.choose(probs, rands)), bad, sums, probs, rands, drawn=rands)


def with_error_terms(engine, random, utils, channel, ids, alternatives=None, nests=None, logsums=False,
                     numbered: Numbered | None = None, draw=True, drawn=None) -> Choice:
    """1.x's make_choices_utility_based: the largest utility once each has its error term."""
    values, bad = available(utils)
    sums = None
    if logsums:
        sums = logsum(values) if nests is None else nested_logsum(values, alternatives, nests)
    if not draw:
        return Choice(None, bad, sums)
    with np.errstate(divide="ignore", invalid="ignore"):
        if nests is not None:
            draws = random.uniform(channel, ids, 2 * len(_nests(nests)) + values.shape[1]) if drawn is None else drawn
            totals = nested_error_terms(draws, alternatives, nests)
            totals += values
        elif numbered is not None:
            at = (numbered.rows, numbered.places)
            draws = random.uniform_at(channel, ids, numbered.n, numbered.rows, numbered.numbers)
            totals = np.full(values.shape, -np.inf)
            totals[at] = values[at] - np.log(-np.log(draws))
        else:
            draws = random.uniform(channel, ids, values.shape[1]) if drawn is None else drawn
            totals = values - np.log(-np.log(draws))
        positions = np.where(bad, 0, np.argmax(totals, axis=1))

    def probabilities():
        if nests is None:
            return engine.probabilities(utils)[0]
        return engine.nested_probabilities(utils, alternatives, nests)[0]

    return Choice(positions, bad, sums, work_out=probabilities, drawn=draws)


def available(utils) -> tuple[np.ndarray, np.ndarray]:
    """1.x's validate_utils: a copy with the alternatives that can't be chosen far below the rest, and the
    choosers with none left (or with a missing utility, which 1.x would choose)."""
    values = np.array(utils, dtype=np.float64)
    np.putmask(values, values <= UTIL_MIN, UNAVAILABLE)
    return values, ~(values > UTIL_MIN).any(axis=1) | np.isnan(values).any(axis=1)


def logsum(utils: np.ndarray) -> np.ndarray:
    """1.x's utils_to_logsums: the log of each row's summed exponentiated utilities (no overflow protection)."""
    e = np.exp(utils)
    np.putmask(e, e <= EXP_UTIL_MIN, 0)
    with np.errstate(divide="ignore"):
        return np.log(e.sum(axis=1))


# --- nested logit -------------------------------------------------------------------------


def _nests(nests) -> list:
    """The nests below the root that have error terms of their own, in 1.x's order (from the root down)."""
    root, *rest = walk_nests(nests)
    if not np.isclose(root.coefficient, 1.0):
        raise ValueError(f"explicit error terms need the nest '{root.name}', the root, to have coefficient 1 "
                         f"(it has {root.coefficient}), as in ActivitySim 1.x")
    return [node for node in rest if not node.is_leaf]


def nested_error_terms(draws: np.ndarray, alternatives: Sequence[str], nests) -> np.ndarray:
    """
    The error terms of a nested logit's alternatives (1.x's
    sample_nested_logit_exact_leaf_error_terms): one shared by each nest's
    alternatives, from two draws per nest, and each alternative's own.
    ``draws``: two columns per nest, then one per alternative.
    """
    col = {a: j for j, a in enumerate(alternatives)}
    leaves = [node for node in walk_nests(nests) if node.is_leaf]
    terms = np.zeros((len(draws), len(alternatives)))
    inner = _nests(nests)
    for k, node in enumerate(inner):
        shared = node.product * _log_positive_stable(draws[:, 2 * k], draws[:, 2 * k + 1], node.coefficient)
        terms[:, [col[leaf.name] for leaf in leaves if node.name in leaf.ancestors]] += shared[:, None]
    products = np.empty(len(alternatives))
    for leaf in leaves:
        products[col[leaf.name]] = leaf.product
    with np.errstate(divide="ignore"):
        terms += -np.log(-np.log(draws[:, 2 * len(inner):])) * products
    return terms


def _log_positive_stable(angle: np.ndarray, exponential: np.ndarray, alpha: float) -> np.ndarray:
    """1.x's _log_positive_stable_for_df: the log of a positive stable variate from two uniform draws."""
    if np.isclose(alpha, 1.0):  # a nest that doesn't nest
        return np.zeros(len(angle))
    alpha = np.float64(alpha)
    eps = np.finfo(np.float64).eps
    u = eps + (np.pi - 2.0 * eps) * np.clip(angle, eps, 1.0 - eps)
    w = -np.log(np.clip(exponential, eps, 1.0 - eps))
    return (np.log(np.sin(alpha * u)) - np.log(np.sin(u)) / alpha
            + ((1.0 - alpha) / alpha) * (np.log(np.sin((1.0 - alpha) * u)) - np.log(w)))


def nested_logsum(utils: np.ndarray, alternatives: Sequence[str], nests) -> np.ndarray:
    """The root's utility, as 1.x's compute_nested_utilities adds it up (its last digits can differ from the
    logsum that comes with the probabilities)."""
    col = {a: j for j, a in enumerate(alternatives)}
    value: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for node in walk_nests(nests, post_order=True):
            if node.is_leaf:
                value[node.name] = utils[:, col[node.name]] / node.product
            else:
                parts = [np.exp(value[a]) for a in node.alternatives]
                value[node.name] = node.coefficient * np.log(
                    _sum_columns([np.where(np.isnan(p), 0.0, p) for p in parts]))
    return value[nests.name]
