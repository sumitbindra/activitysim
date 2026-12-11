"""
Telecommute status: whether each worker telecommutes on the simulated day
(1.x: ``abm/models/telecommute_status.py``; SANDAG runs it).

Reads today's telecommute_status.yaml / .csv / coefficients. Choosers are
the persons whose ``CHOOSER_FILTER_COLUMN_NAME`` (default ``is_worker``) is
true, seen as 1.x's ``persons_merged``, with an optional preprocessor.
Writes ``persons.is_telecommuting``: True if the chosen alternative is
``TELECOMMUTE_ALT``, False for everyone else (as 1.x).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..component import Component
from .person_choice import person_choice
from .simple_choice import ChoiceOutput, Choosers, simple_choice_component

STEP = "telecommute_status"
OUTPUT = "is_telecommuting"


def telecommute_status(configs_dirs: Sequence[str | Path],
                       settings_file: str = "telecommute_status.yaml") -> Component:
    settings, definition, common = person_choice(configs_dirs, settings_file, STEP)
    if "TELECOMMUTE_ALT" not in settings:
        raise ValueError(f"{settings_file}: TELECOMMUTE_ALT is required")
    alt = int(settings["TELECOMMUTE_ALT"])
    if not 0 <= alt < len(definition.alternatives):
        raise ValueError(f"{settings_file}: TELECOMMUTE_ALT {alt} is not an alternative's position "
                         f"(alternatives: {definition.alternatives})")
    for key in ("annotate_persons", "annotate_households"):
        if settings.get(key):
            raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
    filter_col = settings.get("CHOOSER_FILTER_COLUMN_NAME") or "is_worker"
    return simple_choice_component(
        **common, output_column=OUTPUT,
        choosers=Choosers(filter_col, lambda v: np.asarray(v, dtype=bool), f"persons with {filter_col}"),
        output=ChoiceOutput(lambda choices: choices == alt, fill=False, dtype=np.bool_),
    )
