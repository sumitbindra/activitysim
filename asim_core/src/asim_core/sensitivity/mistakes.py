"""Looks for mistakes before the long runs: what the model's files say about each input,
and a short trial, which runs each input at its lowest and highest on a few households.

An input can do nothing without any error: a constant that a coefficient replaces, a
copy that another step reads. Its runs then all give the same outputs, which looks like
a model that doesn't respond.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..cpus import available
from . import design
from .execution import Runner
from .inputs import Model, today
from .meta_model import least
from .names import Names, Place, place
from .settings import SensitivityConfig, SensitivityInput

MANY = 20  # more times today's values than this may be meant as a value
SAMPLE = "households_sample_size"


def warnings(model: Model, config: SensitivityConfig, processes: int) -> list[str]:
    """What looks wrong, but could be meant. ``processes``: how many each run uses."""
    said, names = [], Names(model)
    for name, i in config.inputs.items():
        said += [f"{name}: {what}" for what in _of_input(model, names, i)]
    n, together = len(config.inputs), config.together
    if 0 < together < max(5 * n, least(n)):
        said.append(
            f"together: {together} runs with every input varied are few for {n} input{'s' * (n > 1)}. 10 for each is "
            f"usual, and the meta-model needs {least(n)} or more"
        )
    at_once = config.runs.at_once
    if at_once > 1 and at_once * processes > available():
        said.append(
            f"{at_once} runs at once with {processes} process(es) each is more than this machine's {available()} cores"
        )
    return said


def _of_input(model: Model, names: Names, i: SensitivityInput) -> list[str]:
    said, listed = [], {place(a) for a in i.address}
    for a in i.address:
        if a.file in names.not_read:
            said.append(f"this run doesn't read {a.file}. Its settings are in {' and '.join(names.chain)}")
            continue
        if a.kind in ("column", "matrix") and not names.names_file(a.file):
            said.append(f"the model's settings don't name {a.file}")
        if a.change in ("multiply", "divide") and a.kind != "matrix" and not np.any(today(model, a)):
            said.append(f"{a.target} is 0 today, so multiplying does nothing. Use change: add")
        if left := [p for p in names.in_its_place(place(a)) if p not in listed]:
            said.append(
                f"the formulas don't use the {a.target} of {a.file}. They use the coefficients that {left[0][0]} has "
                f"in its place, for each purpose: list {', '.join(p[2] for p in left)} instead"
            )
            listed.update(left)
        elif not names.used(a):
            said.append(f"no formula in the model's files uses {a.target}, so it may do nothing")
        others: dict[str, list[Place]] = {}
        for p in names.elsewhere(place(a)):
            if p not in listed:
                others.setdefault(p[0], []).append(p)
        if others:
            some = ", ".join(_there(names, a.target, file, places) for file, places in others.items())
            said.append(
                f"{a.target} is also in {some}, and stays as it is there. To change it everywhere, list every address"
            )
            listed.update(p for places in others.values() for p in places)
    if not i.values and i.address[0].change == "multiply" and i.max > MANY:
        said.append(f"max is {i.max:g} times today's, not a value of {i.max:g}. Is that meant?")
    return said


def _there(names: Names, target: str, file: str, places: list[Place]) -> str:
    """Another file that has the input, under what name if it isn't the same one, and today's value there."""
    called = ", ".join(p[2] for p in places if p[2] != target)
    now = ", ".join(dict.fromkeys(str(names.value.get(p, "")) for p in places))
    return f"{file}{f' as {called}' if called else ''} ({now} today)"


def trial(
    model: Model, config: SensitivityConfig, args: argparse.Namespace, folder: Path, start_dir: str, households: int
) -> tuple[list[str], list[str]]:
    """Run each input at its lowest and highest, with a sample of households. Returns the values that
    the model doesn't run with, and what looks wrong. ``orchestrator.check`` comes first."""
    runs = config.runs.model_copy(update={"one_at_a_time": 2, "together": 0, "checks": 0, "keep_outputs": False})
    settings = {**config.settings, SAMPLE: households}
    config = config.model_copy(update={"runs": runs, "settings": settings, "expect": [], "what_leads_to": []})
    plan = design.one_at_a_time(config)
    folder.mkdir(parents=True, exist_ok=True)
    runner = Runner(model, config, folder, args, start_dir, choices=True)
    try:
        results = runner.run(plan, len(plan))
    finally:
        shutil.rmtree(runner.shared, ignore_errors=True)
    failed = [f"{r.input} = {r[r.input]}: {results.problem[n]}" for n, r in plan.iterrows() if results.problem[n]]
    return failed, _looks_wrong(plan, results, [d["choices"] for d in runner.done])


def _looks_wrong(plan: pd.DataFrame, results: pd.DataFrame, choices: list[str]) -> list[str]:
    """``choices``: a fingerprint of each run's tours and trips, "" if it ended before them."""
    outputs = results.drop(columns=["folder", "problem"]).astype(float)
    said = [
        f"{o} has no number with the model as it is today. Do its columns fit the model's tables?"
        for o in outputs.columns[outputs.loc[0].isna()]
    ]
    for name in dict.fromkeys(plan.input[plan.input != ""]):
        ran = [n for n in plan.index[plan.input == name] if not results.problem[n]]
        if not ran or not all(np.allclose(outputs.loc[n], outputs.loc[0], rtol=1e-9, equal_nan=True) for n in ran):
            continue
        if not choices[0]:
            said.append(f"{name}: its lowest and highest changed no output, in runs that end before any tours")
        elif all(choices[n] == choices[0] for n in ran):
            said.append(
                f"{name}: its lowest and highest gave the same tours and trips as today. The model may not use it"
            )
        else:
            said.append(f"{name}: it changed tours or trips, but no output. Is one missing that it should change?")
    return said
