"""The meta-model: a formula that gives nearly the model's outputs at once.

It is made from the runs with every input varied. A few dozen runs are too few to say
which inputs matter, as one can seem to by chance. Thousands of the meta-model's
estimates can say it, and what leads to a result. The meta-model can be wrong too, so
real runs that it wasn't made from show how close it is.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from .design import spread
from .settings import Question, SensitivityConfig

ESTIMATES = 3000  # spread evenly over the ranges
SURE = 0.9  # a cause holds when this share of the estimates it covers have the result
ENOUGH = 0.8  # below this share, it isn't called a cause
SMALLEST = 0.05  # the smallest part of the estimates that a cause can be about
NEW = 0.1  # a second cause covers at least this share that the first one doesn't
WEAK = 0.1  # weak: it usually misses by more than this share of an output's range
FEW = 5  # weak too: tried on fewer real runs than this


def least(inputs: int) -> int:
    """The fewest runs that a meta-model is made from."""
    return max(10, 2 * inputs)


def number(v) -> str:
    """Three figures, enough to compare and short enough for a table."""
    if isinstance(v, (bool, str)) or v is None:
        return str(v)
    if v != v:
        return "–"
    if v == 0:
        return "0"
    digits = min(max(0, 2 - int(np.floor(np.log10(abs(v))))), 6)
    text = f"{v:,.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


class _Formula:
    """One output: a Gaussian process, a smooth surface through the runs. It works out
    how fast the output changes with each input, and how much of it is only noise."""

    def __init__(self, x: np.ndarray, y: np.ndarray, seed: int):
        self.mean, self.size = y.mean(), y.std()
        kernel = ConstantKernel(1.0, (1e-4, 1e3)) * RBF(np.ones(x.shape[1]), (0.05, 100)) + WhiteKernel(1e-3, (1e-8, 1))
        self.surface = GaussianProcessRegressor(kernel, n_restarts_optimizer=2, random_state=seed)
        with warnings.catch_warnings():  # its search can end at a limit of the kernel
            warnings.simplefilter("ignore")
            self.surface.fit(x, (y - self.mean) / self.size)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.surface.predict(x) * self.size + self.mean

    def with_error(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The estimates, and how far off each could be, as one standard deviation: of what the
        model gives there without the part that is chance (``noise``)."""
        y, error = self.surface.predict(x, return_std=True)
        error = np.sqrt(np.maximum(error**2 - self.surface.kernel_.k2.noise_level, 0))
        return y * self.size + self.mean, error * self.size

    @property
    def noise(self) -> float:
        """How much one run's output is off by chance: one standard deviation."""
        return float(np.sqrt(self.surface.kernel_.k2.noise_level)) * self.size


class MetaModel:
    def __init__(self, config: SensitivityConfig, plan: pd.DataFrame, results: pd.DataFrame):
        self.config, self.names = config, list(config.inputs)
        mine = plan.index[(plan.kind == "together") & (results.problem == "")]
        values = results.loc[mine].drop(columns=["folder", "problem"]).astype(float)
        self.runs = len(mine)
        self.outputs = [
            o for o in values if values[o].notna().all() and np.ptp(values[o]) > 1e-9 * abs(values[o]).max()
        ]
        self.usable = self.runs >= least(len(self.names)) and bool(self.outputs)
        if not self.usable:
            return
        seed = config.random_seed
        x = self._numbers(plan.loc[mine])
        self.formulas = {o: _Formula(x, values[o].to_numpy(), seed) for o in self.outputs}
        inputs = spread(config, ESTIMATES, seed)
        self.estimates = inputs.join(self.estimate(inputs))
        self.scores = self._scores(seed)

    def _numbers(self, inputs: pd.DataFrame) -> np.ndarray:
        """Each range as 0 to 1, and each value of a category but the first as yes or no."""
        columns = []
        for name, i in self.config.inputs.items():
            if i.values:
                columns += [(inputs[name] == v).astype(float) for v in i.values[1:]]
            else:
                columns.append((inputs[name].astype(float) - i.min) / (i.max - i.min))
        return np.column_stack(columns)

    def estimate(self, inputs: pd.DataFrame) -> pd.DataFrame:
        """The outputs for each row of inputs."""
        x = self._numbers(inputs)
        return pd.DataFrame({o: f(x) for o, f in self.formulas.items()}, inputs.index)

    def _scores(self, seed: int) -> pd.DataFrame:
        """How much of each output's ups and downs is each input's doing, as shares:
        Sobol's total effects, as Jansen (1999) works them out."""
        one, other = (spread(self.config, 1000, seed + k) for k in (1, 2))
        now = self.estimate(one)
        moved = {name: ((now - self.estimate(one.assign(**{name: other[name]}))) ** 2).mean() for name in self.names}
        total = pd.DataFrame(moved).loc[self.outputs]
        return total.div(total.sum(axis=1).replace(0, 1), axis=0)

    def checks(self, n: int) -> pd.DataFrame:
        """n more runs to test the meta-model with. For each question, it says yes in
        half of them and no in the other half."""
        sides = []
        for q in self.config.questions:
            if q.output in self.outputs:
                yes = q.yes(self.estimates[q.output])
                if 0.01 <= yes.mean() <= 0.99:
                    sides += [yes, ~yes]
        queues = [list(s.index[s]) for s in sides] or [list(self.estimates.index)]
        rows: list[int] = []
        while len(rows) < n and any(queues):
            for q in queues:
                while q and q[0] in rows:
                    q.pop(0)
                if q and len(rows) < n:
                    rows.append(q.pop(0))
        more = self.estimates.loc[rows, self.names].astype(object)
        return more.assign(kind="check", input="").reset_index(drop=True)


# --- what leads to a result -------------------------------------------------------


@dataclass
class Cause:
    limits: dict  # (input, "above" or "below"): a number, or (input, "is"): values
    covers: float  # the share of all estimates with the result that it holds for
    sure: float  # the share of the estimates it holds for that have the result

    def __str__(self) -> str:
        words = []
        for name in dict.fromkeys(name for name, _ in self.limits):
            low, high = (self.limits.get((name, k)) for k in ("above", "below"))
            if some := self.limits.get((name, "is")):
                words.append(f"{name} is {' or '.join(map(str, some))}")
            elif low is not None and high is not None:
                words.append(f"{name} is between {number(low)} and {number(high)}")
            elif low is not None:
                words.append(f"{name} is above {number(low)}")
            else:
                words.append(f"{name} is below {number(high)}")
        return " and ".join(words)


def _holds(x: pd.DataFrame, limits: dict) -> pd.Series:
    fits = pd.Series(True, x.index)
    for (name, side), limit in limits.items():
        if side == "is":
            fits &= x[name].isin(limit)
        else:
            fits &= x[name] > limit if side == "above" else x[name] < limit
    return fits


def _box(config: SensitivityConfig, x: pd.DataFrame, yes: pd.Series) -> dict:
    """The limits inside which nearly all estimates have the result. It cuts a thin
    slice off whichever side leaves the largest share of them, until that share is
    high enough (PRIM, by Friedman and Fisher, 1999)."""
    limits, inside = {}, pd.Series(True, x.index)
    while yes[inside].mean() < SURE and inside.mean() > SMALLEST:
        best, share = None, yes[inside].mean()
        for name, i in config.inputs.items():
            v = x.loc[inside, name]
            if i.values:
                left = [k for k in i.values if (v == k).any()]
                cuts = [("is", [k for k in left if k != out]) for out in left]
            else:
                cuts = [("above", v.quantile(0.05)), ("below", v.quantile(0.95))]
            for side, limit in cuts:
                keep = inside & _holds(x, {(name, side): limit})
                if 0 < keep.sum() < inside.sum() and yes[keep].mean() > share:
                    best, share = ((name, side), limit, keep), yes[keep].mean()
        if best is None:
            break
        limits[best[0]], inside = best[1:]
    return limits


def causes(config: SensitivityConfig, x: pd.DataFrame, yes: pd.Series) -> list[Cause]:
    """Up to three causes, in as few limits as keep them sure. Each next one is looked
    for in what the ones before it leave out."""
    found, left = [], pd.Series(True, x.index)
    while len(found) < 3 and 10 <= yes[left].sum() < left.sum():
        limits = _box(config, x[left], yes[left])
        sure = lambda some: yes[_holds(x, some)].mean()  # noqa: E731
        if not limits or not sure(limits) >= ENOUGH:
            break
        while len(limits) > 1:  # leave out the limits that it doesn't need
            fewer = [{k: v for k, v in limits.items() if k != out} for out in limits]
            best = max(fewer, key=sure)
            if sure(best) < min(SURE, sure(limits)):
                break
            limits = best
        fits = _holds(x, limits)
        if len(limits) > 3 or (fits & left & yes).sum() < NEW * yes.sum():
            break  # too much to read, or nearly the same cases again
        found.append(Cause(limits, (fits & yes).sum() / yes.sum(), sure(limits)))
        left &= ~fits
    return found


@dataclass
class Answer:
    question: Question
    note: str = ""  # why there is no answer, if there is none
    runs: tuple[int, int] = (0, 0)  # real runs with the result, of how many
    share: float = 0.0  # of the estimates
    causes: list[Cause] = field(default_factory=list)
    covers: float = 0.0  # all the causes together
    right: dict[bool, tuple[int, int]] = field(default_factory=dict)
    """Where the meta-model said yes, and where no: how often right, of how many."""

    off: float = 0.0
    """The farthest from the limit that a real run was, of those it got wrong."""

    weak: bool = False


@dataclass
class Findings:
    """What the report says from the meta-model."""

    runs: int  # that the meta-model was made from
    scores: pd.DataFrame
    accuracy: pd.DataFrame
    answers: list[Answer]
    real: pd.DataFrame  # the outputs of the runs it wasn't made from
    estimated: pd.DataFrame  # and what it says for them


def _answer(q: Question, m: MetaModel, results: pd.DataFrame, found: Findings) -> Answer:
    if q.output not in results:
        groups = [c for c in results if c.startswith(q.output.split(": ")[0])]
        return Answer(q, f"No run has that output. There are: {', '.join(groups)}.")
    real = results.loc[results.problem == "", q.output].astype(float).dropna()
    a = Answer(q, runs=(int(q.yes(real).sum()), len(real)))
    if q.output not in m.outputs:
        a.note = "This output is the same in every run, or is missing in some."
        return a
    a.weak = bool(found.accuracy.weak[q.output])
    estimates, x = m.estimates[q.output], m.estimates[m.names]
    yes = q.yes(estimates)
    a.share = float(yes.mean())
    real, said = found.real[q.output], q.yes(found.estimated[q.output])
    was = q.yes(real)
    a.right = {v: (int((was[said == v] == v).sum()), int((said == v).sum())) for v in (True, False)}
    if (said != was).any():
        a.off = float((real[said != was] - q.limit).abs().max())
    if not 0.01 <= a.share <= 0.99:
        a.note = (
            f"The meta-model has it almost {'never' if a.share < 0.5 else 'always'} "
            f"inside these ranges: its {len(yes):,} estimates go from "
            f"{number(estimates.min())} to {number(estimates.max())}."
        )
        return a
    a.causes = causes(m.config, x, yes)
    covered = pd.Series(False, x.index)
    for c in a.causes:
        covered |= _holds(x, c.limits)
    a.covers = float((yes & covered).sum() / yes.sum())
    return a


def findings(m: MetaModel, plan: pd.DataFrame, results: pd.DataFrame) -> Findings:
    """Try the meta-model on the real runs that it wasn't made from, and answer the
    questions."""
    new = plan.index[(plan.kind != "together") & (results.problem == "")]
    real = results.loc[new, m.outputs].astype(float)
    estimated = m.estimate(plan.loc[new])
    size = results.loc[results.problem == "", m.outputs].astype(float).apply(np.ptp)
    miss = (estimated - real).abs() / size
    accuracy = pd.DataFrame({"typical": miss.mean(), "largest": miss.max()})
    accuracy["weak"] = (accuracy.typical > WEAK) | (len(new) < FEW)
    found = Findings(m.runs, m.scores, accuracy, [], real, estimated)
    found.answers = [_answer(q, m, results, found) for q in m.config.questions]
    return found
