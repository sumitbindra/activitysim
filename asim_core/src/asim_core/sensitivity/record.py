"""Remembers what came of the last tests of the rules under ``expect``, and with which files.

Coefficients change by estimation, by calibration and by hand. Whatever changed them, an ordinary run says
whether the model responded as expected when it was last tested, and which files changed since.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import yaml

from ..calibration.settings import FILE_NAME as CALIBRATION_SETTINGS_FILE_NAME
from ..spec.legacy import read_settings
from .settings import SENSITIVITY_RECORD_FILE_NAME, SENSITIVITY_SETTINGS_FILE_NAME

logger = logging.getLogger("asim_core")

# files that say how to run the model, not how it responds
OTHERS = {
    "settings.yaml",
    "network_los.yaml",
    "logging.yaml",
    "estimation.yaml",
    CALIBRATION_SETTINGS_FILE_NAME,
    SENSITIVITY_SETTINGS_FILE_NAME,
    SENSITIVITY_RECORD_FILE_NAME,
}


def _code(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:16]


def files_now(configs: Sequence[str | Path], settings_file: str = "settings.yaml") -> dict[str, str]:
    """The model's formulas, coefficients and settings of steps, each with a code that changes when what is in
    it does; and the rules, as sensitivity.yaml."""
    others = {*OTHERS, settings_file}
    for folder in map(Path, configs):  # a calibration's targets aren't part of the model, also when it is off
        own = read_settings([folder], CALIBRATION_SETTINGS_FILE_NAME, mandatory=False).get("model_settings") or {}
        others |= {step.get("calibration_spec") for step in own.values() if isinstance(step, dict)}
    found: dict[str, str] = {}
    for folder in map(Path, configs):  # the first folder that has a file is the one that the model reads
        for p in sorted(folder.rglob("*")):
            name = p.relative_to(folder).as_posix()
            if p.suffix in (".csv", ".yaml") and not p.name.startswith(".") and name not in others:
                if name not in found and p.is_file():  # git can change the line ends
                    found[name] = _code(p.read_bytes().replace(b"\r\n", b"\n"))
    raw = read_settings(configs, SENSITIVITY_SETTINGS_FILE_NAME, mandatory=False)
    rules = {k: raw.get(k) for k in ("inputs", "outputs", "expect", "settings")}
    found[SENSITIVITY_SETTINGS_FILE_NAME] = _code(json.dumps(rules, sort_keys=True, default=str).encode())
    return dict(sorted(found.items()))


def _path(configs: Sequence[str | Path]) -> Path | None:
    """Next to the sensitivity.yaml that the model reads."""
    folder = next((Path(c) for c in configs if (Path(c) / SENSITIVITY_SETTINGS_FILE_NAME).is_file()), None)
    return folder and folder / SENSITIVITY_RECORD_FILE_NAME


def remember(configs: Sequence[str | Path], settings_file: str, verdicts: list) -> None:
    """Write down what came of the rules."""
    path = _path(configs)
    if not verdicts or path is None:
        return
    record = {
        "tested": f"{datetime.now():%Y-%m-%d %H:%M}",
        "responses": len(verdicts),
        "not_as_expected": [str(v) for v in verdicts if not v.holds],
        "files": files_now(configs, settings_file),
    }
    text = (
        "# Written by asim_core: the last test of the rules under expect in sensitivity.yaml, and the files that\n"
        "# it was with. Keep it with the model's configs: an ordinary run says what changed since.\n"
    )
    try:
        path.write_text(text + yaml.safe_dump(record, sort_keys=False, width=1000), encoding="utf-8")
    except OSError as err:  # a folder that can only be read
        logger.warning(f"expected responses: what came of the tests isn't in a record: {err}")


def say_what_was_tested(configs: Sequence[str | Path], settings_file: str = "settings.yaml") -> None:
    """Before an ordinary run: whether the model responded as expected when last tested, and what changed since."""
    try:
        rules = read_settings(configs, SENSITIVITY_SETTINGS_FILE_NAME, mandatory=False).get("expect")
        path = _path(configs)
        if not rules or path is None:
            return
        again = "To test it: the same command with --sensitivity"
        last = (yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None) or {}
        if not last:
            logger.warning(f"expected responses: this model was never tested. {again}")
            return
        now, then, when = files_now(configs, settings_file), last["files"], last["tested"]
    except Exception as err:  # noqa: BLE001  (an ordinary run doesn't need the rules)
        logger.warning(f"expected responses: they can't be read: {err}")
        return
    wrong = last["not_as_expected"]
    logger.log(
        logging.WARNING if wrong else logging.INFO,
        f"expected responses: {last['responses'] - len(wrong)} of {last['responses']} were as expected when last "
        f"tested ({when})",
    )
    for said in wrong:
        logger.warning(f"expected responses: {said}")
    if changed := sorted(f for f in now | then if now.get(f) != then.get(f)):
        some = ", ".join(changed[:8]) + (f" and {len(changed) - 8} more" if len(changed) > 8 else "")
        logger.warning(f"expected responses: changed since: {some}. {again}")
