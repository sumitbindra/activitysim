"""TMIP-EMAT's part: it draws the runs with every input varied, and says what the results mean.

From those runs EMAT makes a meta-model: a formula that gives nearly the
model's outputs at once, inside the inputs' ranges. Thousands of its estimates show which inputs
matter, and what leads to a result the scope file names. A few dozen runs are too few for that: an
input can seem to matter by chance. The meta-model can be wrong too, so real runs it never saw say how
close it is: those with one input changed, and some more chosen for it.
"""

import contextlib
import importlib.util
import logging
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

from .scope import Input, Question, Scope, ScopeError

INSTALL = (
    'uv pip install "emat @ git+https://github.com/sumitbindra/tmip-emat@b99d0f97c02634054e397f7ece417102a2108b21"'
)
DRAWS = 300  # EMAT's draws to choose from
SPREAD = 3000  # estimates, spread evenly over the ranges
SURE = 0.9  # a cause holds when at least this share of the estimates it covers have the result
WEAK = 0.1  # a meta-model that typically misses by more than this share of an output's range


def number(v) -> str:
    """Three figures, enough to compare and short enough for a table."""
    if isinstance(v, bool | str) or v is None:
        return str(v)
    if v != v:
        return "–"
    if v == 0:
        return "0"
    digits = max(0, 2 - int(np.floor(np.log10(abs(v)))))
    text = f"{v:,.{min(digits, 6)}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def least(inputs: int) -> int:
    """The fewest runs with every input varied that a meta-model is made from."""
    return max(10, 2 * inputs)


def installed() -> bool:
    return importlib.util.find_spec("emat") is not None


def runs_together(scope: Scope) -> int:
    """How many runs with every input varied. They need EMAT: without it there are none, unless the file asks for them."""
    n = scope.runs["together"]
    if n is None:
        n = 10 * len(scope.inputs) if installed() else 0
    if n and not installed():
        raise ScopeError(f"runs: together needs TMIP-EMAT. To install it: {INSTALL}\n  Or without it: together: 0")
    return n


@contextlib.contextmanager
def _quiet():
    """EMAT and what it uses warn a lot about small samples, which this tool measures itself."""
    before = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(before)


def emat_scope(scope: Scope, outputs: list[str]):
    """The same inputs as EMAT's own scope, with these outputs."""
    import emat

    inputs = {}
    for i in scope.inputs:
        # without dtype, EMAT draws only whole numbers when min and max are whole
        g = {"ptype": i.ptype, "dtype": i.dtype, "default": i.default}
        if i.dtype == "cat":  # as text: EMAT can't sort a mix of words and numbers
            g |= {"values": list(map(str, i.values)), "default": str(i.default)}
        elif i.dtype != "bool":
            g |= {"min": i.min, "max": i.max}
        inputs[i.name] = g | ({"dist": i.dist} if i.dist else {}) | ({"corr": i.corr} if i.corr else {})
    text = {"scope": {"name": scope.name}, "inputs": inputs, "outputs": {o: {"kind": "info"} for o in outputs}}
    try:
        return emat.Scope(scope_file="", scope_def=yaml.safe_dump(text, sort_keys=False))
    except Exception as e:
        raise ScopeError(f"inputs: TMIP-EMAT doesn't accept them: {type(e).__name__}: {e}") from None


def _design(scope: Scope, s, n: int, seed: int, sampler: str = "lhs") -> pd.DataFrame:
    """EMAT's draw, with plain values in the scope file's order."""
    from emat.experiment.experimental_design import design_experiments

    d = design_experiments(s, n_samples=n, random_seed=seed, sampler=sampler)
    columns = {}
    for i in scope.inputs:
        if i.values:
            named = {str(v): v for v in i.values}
            columns[i.name] = [named[str(v)] for v in d[i.name]]
        else:
            columns[i.name] = [int(v) if i.dtype == "int" else float(f"{v:.6g}") for v in d[i.name]]
    return pd.DataFrame(columns).rename_axis("experiment")


def _numbers(scope: Scope, d: pd.DataFrame) -> pd.DataFrame:
    """Inputs as numbers; a category is its place in the list."""
    return pd.DataFrame(
        {i.name: [i.values.index(v) for v in d[i.name]] if i.values else d[i.name].astype(float) for i in scope.inputs},
        index=d.index,
    )


def draw(scope: Scope, n: int) -> pd.DataFrame:
    """n runs with every input varied: EMAT's Latin hypercube, which splits each range into n steps
    and uses each once. Of many draws, the one where inputs move together least, except as corr asks:
    in one draw, two inputs can happen to be high in the same runs, and then look like each other."""
    names = [i.name for i in scope.inputs]
    want = pd.DataFrame(np.eye(len(names)), names, names)
    for i in scope.inputs:
        for j, r in i.corr.items():
            want.loc[i.name, j] = want.loc[j, i.name] = r
    best, off = None, None
    with _quiet():
        s = emat_scope(scope, list(scope.outputs))
        for k in range(DRAWS if n > 2 and len(names) > 1 else 1):
            try:
                d = _design(scope, s, n, scope.seed + k)
            except np.linalg.LinAlgError:
                raise ScopeError("inputs: the links that corr asks for can't all hold at once") from None
            except Exception as e:
                raise ScopeError(f"inputs: TMIP-EMAT can't draw them: {type(e).__name__}: {e}") from None
            miss = (_numbers(scope, d).corr("spearman").fillna(0.0) - want).abs().to_numpy(copy=True)
            np.fill_diagonal(miss, 0.0)
            if best is None or miss.max() < off.max():
                best, off = d, miss
    if n > 2 and off.max() > 0.3:
        a, b = np.unravel_index(off.argmax(), off.shape)
        got = _numbers(scope, best).corr("spearman").iloc[a, b]
        print(
            f"note: with {n} runs, {names[a]} and {names[b]} move together more or less than they should "
            f"({got:.2f}, not {want.iloc[a, b]:g}): more runs together would fix it",
            file=sys.stderr,
        )
    return best


@dataclass
class Cause:
    limits: list[tuple[str, object, object]]  # an input, and its lowest and highest (None: no limit), or its values
    covers: float  # the share of all estimates with the result that it holds for
    sure: float  # the share of the estimates it holds for that have the result

    def __str__(self) -> str:
        return " and ".join(_limit(*c) for c in self.limits)


def _limit(name: str, low, high) -> str:
    if isinstance(low, tuple):
        return f"{name} is {' or '.join(map(str, low))}"
    if low is not None and high is not None:
        return f"{name} is between {number(low)} and {number(high)}"
    return f"{name} is above {number(low)}" if low is not None else f"{name} is below {number(high)}"


def _holds(x: pd.DataFrame, limits: list) -> pd.Series:
    fits = pd.Series(True, x.index)
    for name, low, high in limits:
        if isinstance(low, tuple):
            fits &= x[name].isin(low)
        else:
            fits &= (low is None or x[name] >= low) & (high is None or x[name] <= high)
    return fits


def _box(scope: Scope, x: pd.DataFrame, yes: pd.Series) -> list:
    """The limits of the box that EMAT's PRIM finds, for the inputs that it limits."""
    from emat.analysis.prim import Prim

    if yes.sum() < 10 or yes.all():
        return []
    typed = x.astype({i.name: str for i in scope.inputs if i.values})
    box = Prim(typed, yes.to_numpy(), threshold=0.8, peel_alpha=0.05).find_box()
    if box is None:
        return []
    steps = box.peeling_trajectory
    good = steps[steps.density >= SURE]
    ends = box.box_lims[int(good.coverage.idxmax() if len(good) else steps.density.idxmax())]
    limits = []
    for i in scope.inputs:
        if i.name not in ends:
            continue
        if i.values:
            some = tuple(v for v in i.values if str(v) in set(map(str, ends[i.name].iloc[0])))
            limits += [(i.name, some, None)] if len(some) < len(i.values) else []
        else:
            low, high = float(ends[i.name].iloc[0]), float(ends[i.name].iloc[1])
            low, high = (low if low > x[i.name].min() else None), (high if high < x[i.name].max() else None)
            limits += [(i.name, low, high)] if (low, high) != (None, None) else []
    return limits


def causes(scope: Scope, x: pd.DataFrame, yes: pd.Series) -> list[Cause]:
    """Up to three causes, in as few limits as keep them sure. Each next one is looked for in what the
    ones before it leave out."""
    found, left = [], pd.Series(True, x.index)
    while len(found) < 3:
        limits = _box(scope, x[left], yes[left])
        sure = lambda c: yes[_holds(x, c)].mean()  # noqa: E731
        if not limits or not sure(limits) >= 0.8:
            break
        # one side of one limit at a time: leave out those it doesn't need
        parts = [
            p
            for n, a, b in limits
            for p in ([(n, a, None)] if a is not None else []) + ([(n, None, b)] if b is not None else [])
        ]
        while len(parts) > 1:
            best = max(([q for q in parts if q is not p] for p in parts), key=sure)
            if sure(best) < min(SURE, sure(parts)):
                break
            parts = best
        joined: dict = {}
        for n, a, b in parts:
            was = joined.get(n, (None, None))
            joined[n] = (a if a is not None else was[0], b if b is not None else was[1])
        fits = _holds(x, parts)
        if (fits & left & yes).sum() < 0.05 * yes.sum():
            break
        found.append(Cause([(n, *ab) for n, ab in joined.items()], (fits & yes).sum() / yes.sum(), sure(parts)))
        left &= ~fits
    return found


@dataclass
class Answer:
    question: Question
    note: str = ""  # why there's no answer, if there is none
    runs: tuple[int, int] = (0, 0)  # real runs with the result, of how many
    share: float = 0.0  # of the estimates
    causes: list[Cause] = field(default_factory=list)
    covers: float = 0.0  # all the causes together
    right: dict[bool, tuple[int, int]] = field(default_factory=dict)  # where it said yes, and no: right, of how many
    off: float = 0.0  # the farthest from the limit that a real run was, of those it got wrong
    grid: pd.DataFrame | None = None  # the share of estimates with the result, by the two inputs that matter most
    weak: bool = False


class MetaModel:
    """EMAT's meta-model of the runs with every input varied."""

    def __init__(self, scope: Scope, plan: pd.DataFrame, results: pd.DataFrame):
        from emat.analysis import feature_scores
        from emat.model import create_metamodel

        self.scope, self.names = scope, [i.name for i in scope.inputs]
        mine = plan.index[(plan.kind == "together") & (results.problem == "")]
        values = results.loc[mine].drop(columns=["folder", "problem"]).astype(float)
        self.runs = plan.loc[mine, self.names].infer_objects().join(values).rename_axis("experiment")
        self.outputs = [
            o for o in values if values[o].notna().all() and np.ptp(values[o]) > 1e-9 * abs(values[o]).max()
        ]
        self.usable = len(mine) >= least(len(self.names)) and bool(self.outputs)
        if not self.usable:
            return
        with _quiet():
            self.emat = emat_scope(scope, self.outputs)
            table = self._typed(self.runs[self.names]).join(self.runs[self.outputs])
            self.model = create_metamodel(self.emat, table, random_state=scope.seed, suppress_converge_warnings=True)
            own = self.model.cross_val_scores()
            # EMAT's own check: how well part of the runs tells the rest
            self.own = getattr(own, "data", own).iloc[:, 0]
            spread = _design(scope, self.emat, SPREAD, scope.seed, "ulhs")
            self.estimates = spread.join(self.estimate(spread))
            scores = feature_scores(
                self.emat, self._typed(spread).join(self.estimates[self.outputs]), random_state=scope.seed
            )
            self.scores = getattr(scores, "data", scores)[self.names]

    def _typed(self, x: pd.DataFrame) -> pd.DataFrame:
        """Inputs as EMAT has them (emat_scope)."""
        columns = {}
        for i in self.scope.inputs:
            if i.dtype == "cat":
                columns[i.name] = pd.Categorical(x[i.name].map(str), list(map(str, i.values)))
            else:
                columns[i.name] = x[i.name].astype("bool" if i.dtype == "bool" else "float").to_numpy()
        return pd.DataFrame(columns, x.index)

    def estimate(self, x: pd.DataFrame | None = None, **inputs) -> pd.DataFrame:
        """The outputs for each row of inputs, or for some inputs given by name with the others as today."""
        if x is None:
            x = pd.DataFrame([{i.name: inputs.get(i.name, i.default) for i in self.scope.inputs}])
        with _quiet():
            got = self.model.run_experiments(self._typed(x[self.names]).rename_axis("experiment"))
        return pd.DataFrame(got[self.outputs].to_numpy(float), x.index, self.outputs)

    def checks(self, n: int) -> pd.DataFrame:
        """n more runs to test the meta-model with: for each question, half where it says yes and half no."""
        sides = []
        for q in self.scope.questions:
            if q.output in self.outputs and 0.01 <= (yes := q.yes(self.estimates[q.output])).mean() <= 0.99:
                sides += [yes, ~yes]
        queues = [list(s.index[s]) for s in sides] or [list(self.estimates.index)]
        rows: list[int] = []
        while len(rows) < n and any(queues):
            for q in queues:
                while q and q[0] in rows:
                    q.pop(0)
                if q and len(rows) < n:
                    rows.append(q.pop(0))
        return self.estimates.loc[rows, self.names].reset_index(drop=True)

    def _unseen(self, plan: pd.DataFrame, results: pd.DataFrame) -> pd.Index:
        """The runs it never saw, inside every range."""
        inside = [(plan[i.name] >= i.min) & (plan[i.name] <= i.max) for i in self.scope.inputs if not i.values]
        return plan.index[np.logical_and.reduce([plan.kind != "together", results.problem == "", *inside])]

    def accuracy(self, plan: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
        """For each output, how far the meta-model was from real runs it never saw, as a share of the output's range."""
        new = self._unseen(plan, results)
        miss = (self.estimate(plan.loc[new]) - results.loc[new, self.outputs].astype(float)).abs() if len(new) else None
        size = results.loc[results.problem == "", self.outputs].astype(float).agg(np.ptp)
        t = pd.DataFrame({"own": self.own.reindex(self.outputs)})
        t["typical"], t["largest"] = (miss.mean() / size, miss.max() / size) if len(new) else (np.nan, np.nan)
        t["weak"] = t.typical > WEAK if len(new) >= 5 else ~(t.own >= 0.5)
        return t

    def answer(self, q: Question, plan: pd.DataFrame, results: pd.DataFrame, weak: bool) -> Answer:
        if q.output not in results:
            groups = [c for c in results if c.startswith(q.output.split(": ")[0])]
            return Answer(q, f"No run has an output with that name. There are: {', '.join(groups)}.")
        real = results.loc[results.problem == "", q.output].astype(float).dropna()
        a = Answer(q, runs=(int(q.yes(real).sum()), len(real)), weak=weak)
        if q.output not in self.outputs:
            a.note = "This output is the same in every run, or has no value in some, so there is nothing to explain."
            return a
        est = self.estimates[q.output]
        yes = q.yes(est)
        a.share = float(yes.mean())
        new = self._unseen(plan, results)
        if len(new):
            real = results.loc[new, q.output].astype(float)
            said, was = q.yes(self.estimate(plan.loc[new])[q.output]), q.yes(real)
            a.right = {v: (int((was[said == v] == v).sum()), int((said == v).sum())) for v in (True, False)}
            a.off = float((real[said != was] - q.limit).abs().max()) if (said != was).any() else 0.0
        if a.share < 0.01 or a.share > 0.99:
            often = "almost never" if a.share and a.share < 0.01 else "almost always" if a.share < 1 else "always"
            often = "never" if not a.share else often
            a.note = (
                f"This {often} happens inside these ranges: over {len(est):,} estimates, {q.output} goes from "
                f"{number(est.min())} to {number(est.max())}."
            )
            return a
        x = self.estimates[self.names]
        with _quiet():
            a.causes = causes(self.scope, x, yes)
        any_cause = np.logical_or.reduce([np.zeros(len(x), bool), *(_holds(x, c.limits) for c in a.causes)])
        a.covers = float(yes[any_cause].sum() / yes.sum())
        if len(self.names) > 1:
            first, second = self.scores.loc[q.output].astype(float).nlargest(2).index
            a.grid = yes.groupby([self._bins(first), self._bins(second)], observed=False).mean().unstack()
        return a

    def _bins(self, name: str) -> pd.Series:
        """Five equal parts of an input's range, or its values."""
        i: Input = next(i for i in self.scope.inputs if i.name == name)
        v = self.estimates[name]
        if i.values:
            return pd.Series(pd.Categorical(v.map(str), list(map(str, i.values))), v.index, name=name)
        ends = np.linspace(i.min, i.max, 6)
        names = [f"{number(a)} to {number(b)}" for a, b in zip(ends, ends[1:])]
        return pd.cut(v, ends, labels=names, include_lowest=True).rename(name)


@dataclass
class Findings:
    """What the report says from the meta-model."""

    scores: pd.DataFrame
    accuracy: pd.DataFrame
    answers: list[Answer]
    runs: int  # that the meta-model was made from
    real: pd.DataFrame  # the outputs of the runs it never saw
    estimated: pd.DataFrame  # and what it says for them


def findings(meta_model: MetaModel, plan: pd.DataFrame, results: pd.DataFrame) -> Findings:
    accuracy = meta_model.accuracy(plan, results)
    new = meta_model._unseen(plan, results)
    real = results.loc[new, meta_model.outputs].astype(float)
    weak = accuracy.weak.to_dict()
    answers = [meta_model.answer(q, plan, results, bool(weak.get(q.output))) for q in meta_model.scope.questions]
    estimated = meta_model.estimate(plan.loc[new]) if len(new) else real
    return Findings(meta_model.scores, accuracy, answers, len(meta_model.runs), real, estimated)
