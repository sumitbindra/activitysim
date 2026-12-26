"""The order of the work: round by round, try combinations of coefficients, rule out what
can't work, and leave what is left in the output folder's ``search``:

* ``combinations.csv``: every combination that was run, with what it gave.
* ``left.csv``: by coefficient, the range that is left.
* ``versions.csv``: the combinations that did all that was asked, the closest to what the
  model has first, each with the folder that has its coefficient files.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..sensitivity.execution import Runner
from ..sensitivity.inputs import Model
from ..sensitivity.orchestrator import check as check_tests
from ..sensitivity.settings import SensitivityConfig
from .combinations import Combination, Limit, limits, raised, try_out
from .narrowing import SURE, Left, Narrowing
from .settings import SearchConfig

logger = logging.getLogger("asim_core")


def check(model: Model, config: SearchConfig, resume: str | None = None) -> SensitivityConfig:
    """Stop before the long runs if they couldn't work; returns what the runs are.
    ``resume``: the step that the command (-r) asks to start after."""
    inputs = config.as_inputs(model)
    check_tests(model, inputs, resume=resume)
    for name, change in config.changes.items():
        if raised(inputs.inputs, name, change.times[0]) == inputs.inputs[name].default:
            raise RuntimeError(f"changes: {name} is 0 today, so it can't be changed by multiplying it")
    if config.runs.start_after and config.runs.start_after not in model.top["models"]:
        raise RuntimeError(f"start_after: there is no {config.runs.start_after} in the model's steps")
    return inputs


def number_of_runs(config: SearchConfig) -> int:
    """The most runs that the search can take."""
    changes = sum(len(config.changes[name].times) for name in {e.when for e in config.expect})
    return config.runs.rounds * config.each_round * (1 + config.runs.resets + changes)


def run_search(model: Model, config: SearchConfig, args: argparse.Namespace, output: Path, start_dir: str) -> list:
    """Do the search in search.yaml; returns the combinations that were run. The same command
    again does only what is left.

    ``args``: the arguments of the run command. ``start_dir``: the folder in which it was
    started.
    """
    inputs = check(model, config, args.resume)
    folder = output.resolve() / "search"
    folder.mkdir(parents=True, exist_ok=True)
    runner = Runner(model, inputs, folder, args, start_dir, config.runs.start_after, list(config.changes))
    try:
        runner.check_start(_moved(config, inputs))
        return _rounds(config, runner, folder)
    finally:  # they are made again if there is more to run
        shutil.rmtree(runner.shared, ignore_errors=True)


def _moved(config: SearchConfig, inputs: SensitivityConfig) -> dict:
    """The model as it is, but for every coefficient at the end of its range that is furthest from what the
    model has, and every constant 1 higher."""
    moved = {name: i.default for name, i in inputs.inputs.items()}
    for name, c in config.coefficients.items():
        moved[name] = c.furthest_from(moved[name])
    for name in config.constants:
        moved[name] += 1
    return moved


def _rounds(config: SearchConfig, runner: Runner, folder: Path) -> list[Combination]:
    asked = limits(config)
    narrowing, tried, left = Narrowing(config, asked), [], None
    own = {name: runner.config.inputs[name].default for name in config.coefficients}
    for n in range(1, config.runs.rounds + 1):
        if left is None:
            wanted = narrowing.first(config.each_round)
        else:
            wanted = narrowing.spread(left.points, config.each_round,
                                      narrowing.ranges.shares([c.coefficients for c in tried]))
        begin = narrowing.constants(tried, wanted)
        logger.info(f"search: round {n} of {config.runs.rounds}: {len(wanted)} combinations, "
                    f"{config.runs.at_once} at once")
        done = _try_all(config, runner, wanted, begin, f"round {n}")
        if n > 1:
            _say_how_close(narrowing, asked, done)
        tried += done
        if all(c.problem for c in tried):
            raise RuntimeError(f"no combination ran: {tried[0].problem}")
        narrowing.learn(tried)
        left = narrowing.left()
        alone = ", ".join(f"{name} {_percent(share)}" for name, share in left.against.items())
        logger.info(f"search: round {n}: of the start, each of these alone rules out: {alone}")
        _write(config, folder, asked, narrowing, tried, left, own)
        if not len(left.points):
            _nothing_fits(asked, tried)
            break
        logger.info(f"search: round {n}: {_percent(left.share)} of the start is left. {_in_words(narrowing, left)}")
    fits = [c for c in tried if _fits(asked, c)]
    logger.info(f"search: {len(fits)} of the {len(tried)} combinations that were run did all that was asked: "
                f"{folder / 'versions.csv'}")
    return tried


def _try_all(config: SearchConfig, runner: Runner, wanted: list[dict], begin: list[dict],
             which: str) -> list[Combination]:
    """These combinations, a few at a time."""
    def one(k: int) -> Combination:
        c = try_out(config, runner, wanted[k], begin[k])
        said = c.problem or (f"constants reset {c.resets} times" + ("" if c.matches else ", still not matching today"))
        numbers = ", ".join(f"{name} {v:.3g}" for name, v in c.measured.items())
        logger.info(f"search: {which}, combination {k + 1} of {len(wanted)}: {said}. {numbers}")
        return c

    pool = ThreadPoolExecutor(config.runs.at_once)
    try:
        return list(pool.map(one, range(len(wanted))))
    finally:  # after Ctrl-C, don't start the runs that wait
        pool.shutdown(cancel_futures=True)


def _fits(asked: list[Limit], c: Combination) -> bool:
    return not c.problem and c.matches and all(limit.holds(c.measured[limit.name]) for limit in asked)


def _say_how_close(narrowing: Narrowing, asked: list[Limit], done: list[Combination]) -> None:
    """How close the meta-model's estimates for this round's combinations were, made before they were run."""
    ran = [c for c in done if not c.problem]
    points = narrowing.ranges.shares([c.coefficients for c in ran])
    for limit in asked:
        if narrowing.formulas[limit.name] is None or not ran:
            continue
        y, error = narrowing.estimate(points, limit.name)
        error = np.hypot(error, narrowing.formulas[limit.name].noise)  # each of these is one run
        off = np.abs(np.array([c.measured[limit.name] for c in ran]) - y)
        logger.info(f"search: {limit.name}: the meta-model was off by {np.nanmedian(off):.2g} for the middle one of "
                    f"these, and {np.nanmean(off <= SURE * error):.0%} were within what it allows for")


def _percent(share: float) -> str:
    return f"{100 * share:.0f}%" if share >= 0.1 or not share else f"{100 * share:.2g}%"


def _in_words(narrowing: Narrowing, left: Left) -> str:
    rows = left_table(narrowing, left).iloc[: len(narrowing.ranges.names)].itertuples()
    return "; ".join(f"{r.coefficient}: {r.from_:.2g} to {r.to:.2g}{' times what it is' if factor else ''}"
                     for r, factor in zip(rows, narrowing.ranges.factors, strict=True))


def left_table(narrowing: Narrowing, left: Left) -> pd.DataFrame:
    """The range that is left of each coefficient (all but the outermost 1% of what is left at each end). And of
    each two that multiply, one times and one divided by the other: rules often say more about those."""
    r = narrowing.ranges
    values = pd.DataFrame(r.table(left.points), columns=r.names)
    corners = np.array(list(itertools.product((0.0, 1.0), repeat=len(r.names))))
    start = pd.DataFrame(r.table(corners), columns=r.names)
    rows = [(n, values[n], start[n]) for n in r.names]
    for a, b in itertools.combinations([n for n, factor in zip(r.names, r.factors, strict=True) if factor], 2):
        rows += [(f"{a} x {b}", values[a] * values[b], start[a] * start[b]),
                 (f"{a} / {b}", values[a] / values[b], start[a] / start[b])]
    return pd.DataFrame([{"coefficient": name, "start_from": s.min(), "start_to": s.max(),
                          "from_": v.quantile(0.01), "to": v.quantile(0.99)} for name, v, s in rows])


def _nothing_fits(asked: list[Limit], tried: list[Combination]) -> None:
    """Which demands can't be met together."""
    ran = [c for c in tried if not c.problem]
    logger.warning("search: nothing is left: no values between these limits do all that was asked")
    for limit in asked:
        values = [c.measured[limit.name] for c in ran]
        met = sum(limit.holds(v) for v in values)
        logger.warning(f"search: {limit.name}: asked {limit}; the combinations gave {np.nanmin(values):.3g} to "
                       f"{np.nanmax(values):.3g}, and {met} of {len(ran)} met it")


def _write(config: SearchConfig, folder: Path, asked: list[Limit], narrowing: Narrowing, tried: list[Combination],
           left: Left, own: dict[str, float]) -> None:
    """``own``: the coefficients that the model has."""
    table = pd.DataFrame([{**c.coefficients, **{f"{n} (added)": v for n, v in c.constants.items()},
                           "resets": c.resets, "matches_today": c.matches, "fits": _fits(asked, c), **c.measured,
                           **{f"today: {n}": v for n, v in c.today.items() if n not in c.measured},
                           "folder": c.folder, "problem": c.problem} for c in tried]).rename_axis("combination")
    table.to_csv(folder / "combinations.csv")
    if len(left.points):
        left_table(narrowing, left).rename(columns={"from_": "from"}).to_csv(
            folder / "left.csv", index=False, float_format="%.4g")
    away = narrowing.ranges.shares([c.coefficients for c in tried]) - narrowing.ranges.shares([own])
    versions = table.assign(distance_from_the_models=np.linalg.norm(away, axis=1))[table.fits]
    versions = versions.sort_values("distance_from_the_models")
    versions.to_csv(folder / "versions.csv")
