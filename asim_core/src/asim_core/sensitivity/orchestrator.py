"""The order of the work: the model as it is today, one input at a time, every input
at once, the meta-model and its checks, and the report."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import pandas as pd

from ..spec.legacy import read_settings
from . import design, outputs, report
from .execution import Runner
from .inputs import Model, set_defaults, warnings
from .meta_model import MetaModel, findings
from .settings import SensitivityConfig

logger = logging.getLogger("asim_core")


def check(model: Model, config: SensitivityConfig, processes: int = 1, resume: str | None = None) -> list[str]:
    """Stop before the long runs if they couldn't work, and give what is worth a look.
    ``resume``: the step that the command (-r) asks to start after."""
    if read_settings(model.configs, "calibration.yaml", mandatory=False).get("enable"):
        raise RuntimeError(
            "calibration.yaml and sensitivity.yaml are both enabled. Every test would "
            "calibrate the model again and change its files: set enable: False in one"
        )
    if resume or model.top.get("resume_after"):
        raise RuntimeError(
            "sensitivity tests can't start partway: leave out -r and resume_after. "
            "The same command again does only the runs that are left"
        )
    written = model.top.get("output_tables") or {}
    if not written or written.get("h5_store") or written.get("file_type") == "h5":
        raise RuntimeError(
            "sensitivity tests read the model's final tables: output_tables in "
            "settings.yaml has to write them as csv or parquet"
        )
    set_defaults(model, config)
    return warnings(model, config, processes)


def number_of_runs(config: SensitivityConfig) -> int:
    """How many runs the tests are, with the one as it is today. ``check`` comes first."""
    together = config.together
    return len(design.one_at_a_time(config)) + together + (config.runs.checks if together else 0)


def run_sensitivity_tests(
    model: Model,
    config: SensitivityConfig,
    args: argparse.Namespace,
    output: Path,
    start_dir: str,
    processes: int = 1,
) -> pd.DataFrame:
    """Run the tests in sensitivity.yaml, and write results.csv and report.html to the
    folder ``sensitivity`` in the output folder. The same command again does only what
    is left.

    ``args``: the arguments of the run command. ``start_dir``: the folder in which it was
    started. ``processes``: how many each run uses.
    """
    for said in check(model, config, processes, args.resume):
        logger.warning(f"sensitivity tests: {said}")
    folder = output.resolve() / "sensitivity"
    folder.mkdir(parents=True, exist_ok=True)
    runner = Runner(model, config, folder, args, start_dir)
    try:
        return _tests(model, config, folder, runner)
    finally:  # they are made again if there is more to run
        shutil.rmtree(runner.shared, ignore_errors=True)


def _tests(model: Model, config: SensitivityConfig, folder: Path, runner: Runner) -> pd.DataFrame:
    plan, checks, total = design.one_at_a_time(config), config.runs.checks, number_of_runs(config)
    together = design.draw(config, config.together) if config.together else None
    results, found = runner.run(plan, total), None
    failed = plan.index[results.problem != ""]
    if together is not None and len(failed):
        some = ", ".join(f"{r.input} = {r[r.input]}" for _, r in plan.loc[failed].iterrows())
        logger.warning(
            f"sensitivity tests: the model doesn't run with {some}. Many runs with every "
            "input varied would fail too, so they are left out. Give a range without "
            "that, and run this again: it does only what is left"
        )
    elif together is not None:
        plan = _longer(plan, together)
        results = runner.run(plan, total)
        meta_model = MetaModel(config, plan, results)
        if meta_model.usable:
            if checks:
                plan = _longer(plan, meta_model.checks(checks))
                results = runner.run(plan, total)
            found = findings(meta_model, plan, results)

    plan.join(results).to_csv(folder / "results.csv")
    households = [d["households"] for d in runner.done if not d["problem"]]
    page = report.html(config, plan, results, found, households, outputs.all_households(model))
    (folder / "report.html").write_text(page, encoding="utf-8")
    logger.info(f"sensitivity tests: the report is {folder / 'report.html'}")
    return results


def _longer(plan: pd.DataFrame, more: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([plan, more[plan.columns]], ignore_index=True).rename_axis("run")
