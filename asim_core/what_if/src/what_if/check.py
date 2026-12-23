"""Looks for mistakes before the long runs: in the scope file, then by a short trial of every input."""

import dataclasses
import os
from pathlib import Path

import numpy as np

from . import explore
from .changes import SAMPLE, change_of, stuck_at_zero
from .entries import Model
from .runs import Runner
from .scope import Scope, plan


def warnings(scope: Scope) -> list[str]:
    """What looks wrong, but could be meant."""
    said, model = [], Model(scope.command)
    for i in scope.inputs:
        mine = [{k: str(v) for k, v in a.items() if k in ("file", "setting", "row")} for a in i.address]
        for a in i.address:
            if a["file"] in model.not_read:
                said.append(f"{i.name}: this command doesn't read {a['file']}. It reads {' and '.join(model.chain)}.")
            rows = model.by_purpose.get((a["file"], str(a.get("setting", "")).split(".")[-1]), [])
            if left := [x for x in rows if x not in mine]:
                said.append(
                    f"{i.name}: the formulas don't use {a['setting']} of {a['file']}. They use the coefficients that "
                    f"{rows[0]['file']} has in its place, one for each purpose: list {', '.join(x['row'] for x in left)}."
                )
                mine += left
            for m in model.copies(a):
                if left := [x for x in [m.address, *m.also] if x not in mine]:
                    names = ", ".join(str(x.get("row", m.name)) for x in left)
                    said.append(
                        f"{i.name}: {names} {'is' if len(left) == 1 else 'are'} in {m.files} too (today {m.now}), and "
                        "that copy stays as it is. To change both, list both addresses."
                    )
                    mine += left
            what = next(a[k] for k in ("setting", "row", "matrix", "column") if k in a)
            if stuck_at_zero(a, model.files.today(a, i.name)):
                said.append(f"{i.name}: {what} is 0 everywhere today, so multiplying it does nothing. Use change: add.")
            if not model.uses(a):
                said.append(f"{i.name}: no formula in the model's files uses {what}, so it may do nothing.")
        if not i.values and change_of(i.address[0]) == "multiply" and i.max > 20:
            said.append(
                f"{i.name}: goes to {i.max:g} times today's value. Is that meant to be a value? Then use change: set."
            )
    at_once, each, cores = scope.runs["at_once"], model.processes(), os.cpu_count() or 1
    if at_once > 1 and at_once * each > cores:
        said.append(
            f"{at_once} runs at once with {each} process{'es' * (each > 1)} each is {at_once * each}, and this machine has {cores} cores."
        )
    together = explore.runs_together(scope)
    if together and together < 5 * len(scope.inputs):
        said.append(f"{together} runs together is few for {len(scope.inputs)} inputs: 10 for each input is usual.")
    return said


def empty(results) -> list[str]:
    """Outputs that have no number as the model is today."""
    today = results.drop(columns=["folder", "problem"]).loc[0]
    return [
        f"{o}: it has no number as the model is today. Do its columns and zones fit the model's tables?"
        for o in today.index[today.isna()]
    ]


def trial(scope: Scope, folder: Path, households: int) -> tuple[list[str], list[str]]:
    """Every input at its lowest and highest, on a sample of households: (what failed, what looks wrong)."""
    start, words = [], iter(scope.command.start)
    for w in words:  # the sample on the command line would win over the trial's
        if w == f"--{SAMPLE}":
            next(words, None)
        elif not w.startswith(f"--{SAMPLE}="):
            start.append(w)
    small = dataclasses.replace(
        scope,
        command=dataclasses.replace(scope.command, start=start),
        settings={**scope.settings, SAMPLE: households},
        runs={**scope.runs, "one_at_a_time": 2, "keep_outputs": False},
    )
    runs = plan(small)
    runner = Runner(small, folder)
    results = runner.run_all(runs)
    outputs, made = results.drop(columns=["folder", "problem"]).astype(float), [d["choices"] for d in runner.done]
    failed = [
        f"{r.input} = {r[r.input]}: {results.at[n, 'problem']}" for n, r in runs.iterrows() if results.at[n, "problem"]
    ]
    said = empty(results)
    for i in scope.inputs:
        mine = [n for n in runs.index[runs.input == i.name] if not results.at[n, "problem"]]
        if not mine or any(not np.allclose(outputs.loc[n], outputs.loc[0], rtol=1e-9, equal_nan=True) for n in mine):
            continue
        if made[0] and all(made[n] == made[0] for n in mine):
            said.append(
                f"{i.name}: its lowest and highest gave the same tours and trips as today. The model may not use it."
            )
        else:
            said.append(
                f"{i.name}: changed tours or trips, but none of your outputs. Is there an output that it should move?"
            )
    return failed, said
