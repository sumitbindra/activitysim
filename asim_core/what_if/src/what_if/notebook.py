"""The notebook that comes with the report: EMAT's interactive viewer, with these runs already in it."""

import json
import os
from pathlib import Path

import pandas as pd

from . import changes, explore
from .scope import read

CELLS = [
    (
        "markdown",
        "# {title}\n\nThe runs in [report.html](report.html), in TMIP-EMAT's own viewer. Run the cells from the top.\n\n"
        "The numbers are what the model did, or for the meta-model what it would nearly do.",
    ),
    (
        "code",
        "from emat.analysis import Visualizer\nfrom what_if.notebook import load\n\nscope, runs, meta_model = load({file!r}, {results!r})",
    ),
    (
        "markdown",
        "## The runs\n\nEvery input and output, over the runs with all inputs varied. Drag over any chart to pick runs, and the others show the same ones.",
    ),
    ("code", "Visualizer(scope=scope, data=runs).complete()"),
    (
        "markdown",
        "## Estimates\n\nThe meta-model's outputs for any inputs, at once. Inputs left out are as today. "
        "It holds inside the ranges only, and the report says how close it is for each output.",
    ),
    ("code", "meta_model.estimate(**{example!r})"),
    ("markdown", "The same viewer, over {spread:,} estimates spread evenly over the ranges:"),
    ("code", "Visualizer(scope=scope, data=meta_model.estimates).complete()"),
]


def load(file: str, results: str):
    """EMAT's scope, the runs with every input varied, and the meta-model, from a scope file and its results.csv."""
    scope = read(Path(file))
    changes.set_defaults(scope)
    table = pd.read_csv(results, index_col="run").fillna({"problem": "", "input": ""})
    names = [i.name for i in scope.inputs]
    for i in scope.inputs:
        if i.values:
            table[i.name] = table[i.name].astype(str).map({str(v): v for v in i.values})
    meta_model = explore.MetaModel(
        scope, table[["kind", "input", *names]], table.drop(columns=["kind", "input", *names])
    )
    return meta_model.emat, meta_model.runs[[*names, *meta_model.outputs]], meta_model


def write(path: Path, scope, file: Path) -> None:
    """The notebook as a file. It holds no results of its own: it reads the ones next to it."""
    first = scope.inputs[0]
    words = {
        "title": scope.name,
        "file": Path(os.path.relpath(file, path.parent)).as_posix(),
        "results": "results.csv",
        "example": {first.name: first.values[-1] if first.values else first.max},
        "spread": explore.SPREAD,
    }
    cells = [
        {"cell_type": kind, "id": f"cell-{n}", "metadata": {}, "source": text.format(**words)}
        | ({"execution_count": None, "outputs": []} if kind == "code" else {})
        for n, (kind, text) in enumerate(CELLS)
    ]
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    whole = {"cells": cells, "metadata": {"kernelspec": kernel}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(whole, indent=1), encoding="utf-8")
