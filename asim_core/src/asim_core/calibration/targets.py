"""
A step's calibration targets, and the coefficients they adjust.

A target is a row of the step's ``calibration_spec`` file: a coefficient,
the model's value and the target's (numbers or formulas,
``expressions.py``), and how to close the gap. After each run of the step,
a coefficient whose model value is further from its target than its
``tolerance`` moves by ``damping`` times::

    log_ratio:   log(target / model)
    odds_ratio:  log((target / (1 - target)) / (model / (1 - model)))

within ``min`` and ``max``; where that isn't defined (e.g. a model value of
0) it moves by ``default_increment``. A row marked ``hold_fast`` is
reported and never moved.

A row without a coefficient is only checked: e.g. the share of the option
that has no constant, which is off by all that the others leave. In a file
with such a row, every coefficient goes on moving, also those within their
tolerance, until every row is met. (1.x has no such rows.)
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..spec.legacy import find_config_file, read_coefficient_template, read_coefficients
from .expressions import number

logger = logging.getLogger("asim_core")

COLUMNS = ["description", "coefficient", "model_value", "target_value", "hold_fast", "min", "max", "damping",
           "method", "tolerance"]
DEFAULT_INCREMENT = 2.0
CHECK = "check: "  # a row without a coefficient goes by this and its description, in place of one
# a spec's columns that aren't utilities
_NOT_UTILITIES = {"Description", "Expression", "Label", "description", "expression", "label"}


def read_targets(configs: Sequence[Path], file_name: str) -> pd.DataFrame:
    """A ``calibration_spec`` file, checked, its values ready to use; ``check``: whether a row is only checked."""
    df = pd.read_csv(find_config_file(configs, file_name), comment="#")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{file_name}: no column {', '.join(missing)}")
    if "default_increment" not in df.columns:
        df["default_increment"] = DEFAULT_INCREMENT
    df = df[[*COLUMNS, "default_increment"]].copy()
    increments = pd.to_numeric(df["default_increment"].mask(_blank(df["default_increment"]), DEFAULT_INCREMENT),
                               errors="coerce")
    if (~np.isfinite(increments) | (increments < 0)).any():
        raise ValueError(f"{file_name}: default_increment must be a number, 0 or more")
    df["default_increment"] = increments
    df["check"] = _blank(df["coefficient"])
    df["coefficient"] = df["coefficient"].mask(df["check"], CHECK + df["description"].astype(str))
    if (df["check"] & (_blank(df["description"]) | df["coefficient"].duplicated(keep=False))).any():
        raise ValueError(f"{file_name}: a row without a coefficient (only checked) needs a description of its own")
    for c in ("damping", "method"):  # (not needed there)
        df[c] = df[c].astype(object).mask(df["check"] & _blank(df[c]), 0 if c == "damping" else "log_ratio")
    for c in ("description", "coefficient"):
        df[c] = df[c].astype(str)
    held = df["hold_fast"]
    df["hold_fast"] = held.eq(1) | (held.notna() & held.astype(str).str.strip().str.lower().isin(
        ["1", "true", "t", "yes", "y"]))
    for c in ("min", "max", "damping", "tolerance"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["method"] = df["method"].astype(str).str.strip().str.lower()
    unknown = sorted(set(df["method"]) - {"log_ratio", "odds_ratio"})
    if unknown:
        raise ValueError(f"{file_name}: method must be log_ratio or odds_ratio, not {', '.join(unknown)}")
    for c in ("damping", "tolerance"):
        if df[c].isna().any():
            raise ValueError(f"{file_name}: {c} must be a number in every row")
    if (df["damping"] < 0).any():
        raise ValueError(f"{file_name}: damping can't be negative")
    return df


def _blank(column: pd.Series) -> pd.Series:
    return column.isna() | (column.astype(str).str.strip() == "")


class Coefficients:
    """The coefficients file of a step (its settings' ``COEFFICIENTS``): the first found in the configs folders."""

    def __init__(self, configs: Sequence[Path], settings: dict):
        name = settings.get("COEFFICIENTS")
        if not name:
            raise ValueError("the step's settings name no COEFFICIENTS file. If they name one for each segment, put "
                             "the segment's SPEC and COEFFICIENTS in a settings file of their own in the configs "
                             "folder, and name that file as the step's model_settings_file in calibration.yaml")
        self.path = find_config_file(configs, name)
        read_coefficients(self.path)  # its checks
        self.table = pd.read_csv(self.path, comment="#", index_col="coefficient_name")

    def __contains__(self, name: str) -> bool:
        return name in self.table.index

    def __getitem__(self, name: str) -> float:
        return float(self.table.at[name, "value"])

    def __setitem__(self, name: str, value: float) -> None:
        if self.table["value"].dtype.kind != "f":  # (a file whose values are all whole numbers)
            self.table["value"] = self.table["value"].astype(float)
        self.table.loc[name, "value"] = value

    def write(self) -> None:
        """The whole file, replaced in one move: a run stopped here leaves the old file or the new one."""
        part = self.path.with_name(f".{self.path.name}.tmp")
        self.table.to_csv(part)
        os.replace(part, self.path)


def utility_coefficients(configs: Sequence[Path], settings: dict) -> set[str]:
    """The coefficients the step's utilities use: the names in its spec files (settings ending in ``SPEC``),
    through its template (``COEFFICIENT_TEMPLATE``) if it has one."""
    names: set[str] = set()
    for key, file_name in settings.items():
        if not str(key).upper().endswith("SPEC") or not file_name:
            continue
        path = find_config_file(configs, file_name)
        try:
            spec = pd.read_csv(path, comment="#")
        except (ValueError, OSError):  # a file of another kind than a utility spec: 1.x passes over it too
            continue
        for column in spec.columns:
            if column in _NOT_UTILITIES or spec[column].dtype.kind in "if":
                continue
            for text in spec[column].dropna().astype(str).unique():
                names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
    if settings.get("COEFFICIENT_TEMPLATE"):
        template = read_coefficient_template(find_config_file(configs, settings["COEFFICIENT_TEMPLATE"]))
        return {c for generic, by_segment in template.items() if generic in names for c in by_segment.values()}
    return names


def unused_coefficients(targets: pd.DataFrame, used: set[str]) -> list[str]:
    """Coefficients with a target that no utility uses: moving them would change nothing."""
    return sorted(set(targets["coefficient"][~targets["check"]]) - used)


def add_missing(step: str, targets: pd.DataFrame, coefficients: Coefficients) -> bool:
    """Coefficients with a target the file doesn't have yet, added to it at 0; whether there were any."""
    missing = [c for c in targets["coefficient"][~targets["check"]].unique() if c not in coefficients]
    for name in missing:
        logger.warning("calibration: %s: %s has no %s: added, at 0", step, coefficients.path.name, name)
        coefficients[name] = 0.0
    if missing:
        coefficients.write()
    return bool(missing)


def warn_outside_bounds(step: str, targets: pd.DataFrame, coefficients: Coefficients) -> None:
    for row in targets[~targets["check"]].itertuples():
        value = coefficients[row.coefficient]
        if value < row.min or value > row.max:  # (a blank bound compares False)
            logger.warning("calibration: %s: %s starts at %s, outside its bounds (%s to %s)", step, row.coefficient,
                           value, row.min, row.max)


def change(method: str, model: float, target: float, damping: float, default_increment: float) -> tuple[float, bool]:
    """How far a coefficient moves to bring ``model`` to ``target`` (see the module), and whether the method
    could say (else by ``default_increment``, towards the target)."""
    if method == "log_ratio":
        if model > 0 and target > 0:
            return math.log(target / model) * damping, True
        up, down = model <= 0 < target, target <= 0 < model
    else:
        if 0 < model < 1 and 0 < target < 1:
            return math.log((target * (1 - model)) / (model * (1 - target))) * damping, True
        up, down = target > model, target < model
    return default_increment if up else -default_increment if down else 0.0, False


def evaluate(step: str, targets: pd.DataFrame, coefficients: Coefficients, context: dict, numbers: dict,
             update: bool) -> tuple[list[dict], dict, bool]:
    """
    Every target's model and target value after a run of the step; with ``update``, the coefficients moved
    (in ``coefficients``; the caller writes the file). Returns 1.x's records of it (one per target, and the
    iteration's summary; ``numbers``: their first columns, which iteration it is) and whether every target
    is met.
    """
    values = []
    for row in targets.itertuples():
        what = f"{step} / {row.description}"
        model = number(row.model_value, context, what, "model_value")
        target = number(row.target_value, context, what, "target_value")
        values.append((row, model, target, abs(target - model) <= row.tolerance))
    # whether to move the coefficients whose own target is met too (see the module)
    all_of_them = targets["check"].any() and not all(converged for *_, converged in values)
    records, by_default = [], []
    for row, model, target, converged in values:
        difference = target - model
        after = before = math.nan if row.check else coefficients[row.coefficient]
        # the bounds limit a move; a coefficient that is held or doesn't have to move stays even outside them
        if update and not row.check and not row.hold_fast and (all_of_them or not converged):
            by, defined = change(row.method, model, target, row.damping, row.default_increment)
            if not defined and converged:
                by = 0.0  # (default_increment would take it away from its target)
            elif not defined:
                by_default.append(row.coefficient)
            after = before + by
            if after <= row.min:
                after = float(row.min)
            if after >= row.max:
                after = float(row.max)
            coefficients[row.coefficient] = after
        percent = difference / target * 100.0 if target else math.inf if difference else 0.0
        records.append({**numbers, "description": row.description, "component": step, "coefficient": row.coefficient,
                        "target_value": target, "model_value": model, "difference": difference,
                        "pct_difference": percent, "hold_fast": bool(row.hold_fast), "prev_coefficient": before,
                        "coef_delta": 0.0 if row.check else abs(after - before), "next_coefficient": after,
                        "converged": converged,
                        "at_min": bool(after <= row.min), "at_max": bool(after >= row.max)})
    if by_default:
        logger.warning("calibration: %s: %d coefficients moved by default_increment (a model or target value of 0, or, "
                       "for odds_ratio, 1 or more): %s", step, len(by_default), ", ".join(by_default))
    met = sum(r["converged"] for r in records)
    furthest = max(records, key=lambda r: abs(r["difference"]), default=None)
    moved = max(records, key=lambda r: r["coef_delta"], default=None)
    summary = {**numbers, "component": step,
               "max_difference": abs(furthest["difference"]) if furthest else 0.0,
               "max_difference_coefficient": furthest["coefficient"] if furthest else "",
               "max_change": moved["coef_delta"] if moved else 0.0,
               "max_change_coefficient": moved["coefficient"] if moved else "",
               "num_converged_iter": met, "tot_converged": met, "num_unconverged": len(records) - met}
    return records, summary, met == len(records)
