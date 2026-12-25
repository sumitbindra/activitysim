# ActivitySim
# See full license in LICENSE.txt.
"""The order of the work: the model as it is today, one input at a time, every input
at once, the meta-model and its checks, and the report."""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from activitysim.core import calibration, workflow

from . import design, expect, outputs, report
from .execution import Runner
from .inputs import set_defaults, warnings
from .meta_model import MetaModel, findings
from .settings import SensitivityConfig, read_sensitivity_settings

logger = logging.getLogger(__name__)


def _check(state: workflow.State, config: SensitivityConfig) -> None:
    """Stop before the long runs if they couldn't work."""
    if calibration.calibration_enabled(state) and not config.runs.only_steps:
        raise RuntimeError(
            "calibration.yaml and sensitivity.yaml are both enabled. Every test would "
            "calibrate the model again and change its files: set enable: False in one"
        )
    if state.settings.resume_after:
        raise RuntimeError("sensitivity tests can't resume: remove resume_after")
    for name, value in config.settings.items():  # the runs get them in their files
        setattr(state.settings, name, value)
    written = state.settings.output_tables
    if not written or written.h5_store or written.file_type == "h5":
        raise RuntimeError(
            "sensitivity tests read the model's final tables: output_tables in "
            "settings.yaml has to write them as csv or parquet"
        )
    set_defaults(state, config)
    for said in warnings(state, config):
        logger.warning(f"sensitivity tests: {said}")


def run_sensitivity_tests(
    state: workflow.State, args: argparse.Namespace, start_dir: str
) -> pd.DataFrame:
    """Run the tests in sensitivity.yaml, and write results.csv and report.html to the
    folder ``sensitivity`` in the output folder. The same command again does only what
    is left.

    Parameters
    ----------
    state : workflow.State
    args : argparse.Namespace
        The arguments of ``activitysim run``.
    start_dir : str
        The folder in which the command was started.
    """
    config = read_sensitivity_settings(state)
    _check(state, config)
    folder = state.get_output_file_path("sensitivity").resolve()
    folder.mkdir(exist_ok=True)
    runner = Runner(state, config, folder, args, start_dir)

    plan, checks = design.one_at_a_time(config), 0
    together = design.draw(config, config.together) if config.together else None
    total = len(plan)
    if together is not None:
        checks = config.runs.checks
        total += len(together) + checks
    results, found = runner.run(plan, total), None
    failed = plan.index[results.problem != ""]
    if together is not None and len(failed):
        some = ", ".join(
            f"{r.input} = {r[r.input]}" for _, r in plan.loc[failed].iterrows()
        )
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
    verdicts = expect.judge(config, plan, results)
    if verdicts:
        expect.table(verdicts).to_csv(folder / "expectations.csv", index=False)
    for v in verdicts:
        wrong = not v.holds or v.size_fits is False
        logger.log(
            logging.WARNING if wrong else logging.INFO, f"sensitivity tests: {v}"
        )
    households = [d["households"] for d in runner.done if not d["problem"]]
    page = report.html(
        config,
        plan,
        results,
        found,
        households,
        outputs.all_households(state),
        verdicts,
    )
    (folder / "report.html").write_text(page, encoding="utf-8")
    logger.info(f"sensitivity tests: the report is {folder / 'report.html'}")
    return results


def _longer(plan: pd.DataFrame, more: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([plan, more[plan.columns]], ignore_index=True).rename_axis("run")
