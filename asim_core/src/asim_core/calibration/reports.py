"""
The files calibration writes to ``output/calibration``, as 1.x writes them:

* ``calibration_progress.json``: how far it is, read when it starts again;
* ``calibration_iteration_records.csv`` and ``calibration_iteration_summary.csv``:
  every target after every run of its step, and one line per run (the final
  run, which 1.x doesn't have, as one more round). A target that is only
  checked has ``check: `` and its description for a coefficient, and no
  values of one;
* ``final_calibrated_coefficients.csv``: the calibrated steps' coefficients
  at the end;
* ``<step>/``: its own records, ``generic_report.csv``, three plots (where
  matplotlib is installed) and what its helper module writes there.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pandas as pd

logger = logging.getLogger("asim_core")

FOLDER = "calibration"
RECORDS = "calibration_iteration_records.csv"
SUMMARY = "calibration_iteration_summary.csv"
FINAL = "final_calibrated_coefficients.csv"
PROGRESS = "calibration_progress.json"
ITERATION = ["global_iter", "attempt", "component_iter"]  # which iteration a line is
COEFFICIENTS_PER_PLOT = 15


def read_progress(output_dir: str | Path) -> dict | None:
    """How far an earlier run of the calibration got (``calibration_progress.json``), if there was one."""
    path = Path(output_dir) / FOLDER / PROGRESS
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_outcome(output_dir: str | Path) -> pd.DataFrame | None:
    """Every target's line of the last run of its step, with ``model_before`` and ``coefficient_before``: the
    model's value and the coefficient before anything moved. After a final run, ``slipped`` says whether the
    target was met until then, and isn't in it. None without targets."""
    path = Path(output_dir) / FOLDER / RECORDS
    if not path.exists():
        return None
    key = ["component", "coefficient"]
    records = pd.read_csv(path)  # the lines written last are the last ones
    first = records.sort_values(ITERATION, kind="stable").drop_duplicates(key).set_index(key)
    outcome = records.drop_duplicates(key, keep="last").set_index(key)
    outcome["model_before"], outcome["coefficient_before"] = first["model_value"], first["prev_coefficient"]
    progress = read_progress(output_dir) or {}
    if progress.get("final_run"):  # (the round after the last)
        rounds = records[records["global_iter"] <= progress["last_completed_global_iteration"]]
        until_then = rounds.drop_duplicates(key, keep="last").set_index(key)["converged"]
        outcome["slipped"] = until_then.reindex(outcome.index, fill_value=False) & ~outcome["converged"]
    return outcome.reset_index()


class Reports:
    def __init__(self, output_dir: str | Path):
        self.folder = Path(output_dir) / FOLDER
        self.folder.mkdir(parents=True, exist_ok=True)
        self._plt = _matplotlib()

    def step_folder(self, step: str) -> Path:
        folder = self.folder / step
        folder.mkdir(exist_ok=True)
        return folder

    def write_progress(self, **values) -> None:
        part = self.folder / f".{PROGRESS}.tmp"
        part.write_text(json.dumps(values, indent=2), encoding="utf-8")
        os.replace(part, self.folder / PROGRESS)

    # --- each iteration ---------------------------------------------------------------------------

    def iteration(self, step: str, records: list[dict], summary: dict, generic: bool) -> None:
        lines = [*ITERATION, "component"]
        _add(pd.DataFrame([summary]), self.folder / SUMMARY, lines)
        if not records:  # (every target commented out)
            return
        frame = pd.DataFrame(records)
        _add(frame, self.folder / RECORDS, [*lines, "coefficient"])
        _add(frame, self.step_folder(step) / RECORDS, [*lines, "coefficient"])
        if generic:
            report = frame[[*lines, "description", "difference", "pct_difference", "converged"]]
            _add(report.sort_values([*ITERATION, "description"]), self.step_folder(step) / "generic_report.csv",
                 [*lines, "description"])

    def final_coefficients(self, coefficients: dict[str, pd.DataFrame]) -> None:
        """Every calibrated step's coefficients file ({step: its table}), one after another."""
        frames = []
        for step, table in coefficients.items():
            frame = table.reset_index()
            frame.insert(0, "component", step)
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(self.folder / FINAL, index=False)

    # --- plots ------------------------------------------------------------------------------------

    def plots(self, step: str) -> None:
        """The step's coefficients over its iterations, and its values against its targets at the last."""
        if self._plt is None:
            return
        try:
            records = pd.read_csv(self.step_folder(step) / RECORDS).sort_values([*ITERATION, "coefficient"])
            names = sorted(records["coefficient"].unique())
            for k in range(0, len(names), COEFFICIENTS_PER_PLOT):
                some = records[records["coefficient"].isin(names[k:k + COEFFICIENTS_PER_PLOT])]
                self._plot(self.step_folder(step), k // COEFFICIENTS_PER_PLOT, some)
        except Exception:  # noqa: BLE001  (as in 1.x: a plot that fails doesn't stop a calibration)
            logger.exception("calibration: %s: its plots couldn't be written", step)

    def _plot(self, folder: Path, number: int, records: pd.DataFrame) -> None:
        plt = self._plt
        moving = records.dropna(subset="next_coefficient")  # (without those that are only checked)
        if len(moving):
            moves = moving.pivot(index=ITERATION, columns="coefficient", values="next_coefficient")
            start = moving.drop_duplicates("coefficient").set_index("coefficient")["prev_coefficient"]
            labels = ["Start", *(f"G{g}-A{a}-C{c}" for g, a, c in moves.index)]
            lines = pd.concat([start.reindex(moves.columns).to_frame().T, moves], ignore_index=True)
            ax = lines.plot(figsize=(10, 5))
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            ax.set(xlabel="Calibration update (global-attempt-component)", ylabel="Coefficient value")
            ax.legend(title="Coefficient label", loc="center left", bbox_to_anchor=(1.02, 0.5))
            self._save(ax, folder / f"coefficient_progress_set_{number}.png")

        last = records[(records[ITERATION] == records[ITERATION].iloc[-1]).all(axis=1)].set_index("coefficient")
        ax = last[["target_value", "model_value"]].plot.bar(figsize=(10, 5))
        ax.set_xlabel("Component value")
        ax.tick_params(axis="x", rotation=45)
        self._save(ax, folder / f"final_components_set_{number}.png")

        plt.figure(figsize=(10, 5))
        ax = ((last["model_value"] - last["target_value"]) / last["target_value"]).plot.bar()
        ax.set(xlabel="Coefficient", ylabel="% Difference between Model and Target")
        ax.tick_params(axis="x", rotation=45)
        self._save(ax, folder / f"final_pct_change_set_{number}.png")

    def _save(self, ax, path: Path) -> None:
        ax.figure.savefig(path, bbox_inches="tight")
        self._plt.close(ax.figure)


def _matplotlib():
    """matplotlib's pyplot, drawing to files in 1.x's style (a helper module's own plots too); None without it."""
    try:
        import matplotlib
    except ImportError:
        logger.warning("calibration: matplotlib isn't installed: no plots (the tables are written)")
        return None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-darkgrid")
    return plt


def _add(lines: pd.DataFrame, path: Path, key: list[str]) -> None:
    """Add lines to a CSV; a line it already has (the same ``key``) is replaced."""
    if path.exists():
        lines = pd.concat([pd.read_csv(path), lines], ignore_index=True).drop_duplicates(key, keep="last")
    lines.to_csv(path, index=False)
