# ActivitySim
# See full license in LICENSE.txt.
"""Chooses the inputs of every run."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta, norm, qmc, triang

from .settings import SensitivityConfig, SensitivityInput


def _rounded(i: SensitivityInput, values) -> list:
    if i.dtype == "int":
        return [int(v) for v in np.rint(values)]
    return [float(f"{v:.6g}") for v in values]


def _at(i: SensitivityInput, share: np.ndarray, as_likely: bool = False) -> list:
    """The input's values at these shares of its range, from 0 to 1. With as_likely,
    its distribution puts more of them where it says values are likely."""
    if i.values:
        n = len(i.values)
        return [i.values[k] for k in np.minimum((share * n).astype(int), n - 1)]
    if as_likely and i.dist.name != "uniform":
        peak = 0.5
        if i.dist.peak is not None:
            peak = (i.dist.peak - i.min) / (i.max - i.min)
        if i.dist.name == "pert":
            share = beta.ppf(share, 1 + 4 * peak, 5 - 4 * peak)
        else:
            share = triang.ppf(share, peak)
    return _rounded(i, i.min + share * (i.max - i.min))


def one_at_a_time(config: SensitivityConfig) -> pd.DataFrame:
    """Run 0 is the model as it is today. Then each input goes from its lowest to its
    highest value, with the others as they are today. An input whose response has an
    expected size is also run close to today's value."""
    today = {name: i.default for name, i in config.inputs.items()}
    rows = [{"kind": "today", "input": "", **today}]
    n = config.runs.one_at_a_time
    measured = {e.when for e in config.expect if e.elasticity}
    for name, i in config.inputs.items() if n else ():
        values = i.values or _rounded(i, np.linspace(i.min, i.max, n))
        if name in measured:
            values = sorted({*values, i.near_today()})
        rows += [
            {"kind": "one", "input": name, **today, name: v}
            for v in dict.fromkeys(values)
            if v != i.default
        ]
    return pd.DataFrame(rows).astype(object).rename_axis("run")


def draw(config: SensitivityConfig, n: int) -> pd.DataFrame:
    """n runs with every input varied: a Latin hypercube, which splits each range into n
    steps and uses each step once.

    By chance, two inputs could be high in the same runs, and then look like each
    other. So the values are put in the order that gives the links that corr asks
    for, and none where it asks for none (Iman and Conover, 1982).
    """
    names = list(config.inputs)
    want = np.eye(len(names))
    for a, i in enumerate(config.inputs.values()):
        for other, r in i.corr.items():
            want[a, names.index(other)] = want[names.index(other), a] = r
    try:
        ask = np.linalg.cholesky(2 * np.sin(np.pi * want / 6))
    except np.linalg.LinAlgError:
        raise RuntimeError("the links that corr asks for can't all hold") from None
    share = qmc.LatinHypercube(len(names), seed=config.random_seed).random(n)
    if n > len(names) > 1:  # with fewer runs, the order can't be chosen freely
        z = norm.ppf((share.argsort(0).argsort(0) + 0.5) / n)
        has = np.linalg.cholesky(np.corrcoef(z.T))
        z = z @ np.linalg.inv(has).T @ ask.T
        order = z.argsort(0).argsort(0)
        share = np.take_along_axis(np.sort(share, 0), order, 0)
    columns = {
        name: pd.Series(_at(i, share[:, a], as_likely=True), dtype=object)
        for a, (name, i) in enumerate(config.inputs.items())
    }
    return pd.DataFrame({"kind": "together", "input": "", **columns})


def spread(config: SensitivityConfig, n: int, seed: int) -> pd.DataFrame:
    """n sets of inputs, spread evenly over the ranges, for the meta-model."""
    share = qmc.LatinHypercube(len(config.inputs), seed=seed).random(n)
    return pd.DataFrame(
        {name: _at(i, share[:, a]) for a, (name, i) in enumerate(config.inputs.items())}
    )
