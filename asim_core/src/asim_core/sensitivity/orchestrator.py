"""The order of the work: the model as it is today, one input at a time, every input
at once, the meta-model and its checks, and the report. In a run that calibrates the
model, the rules under ``expect`` are tested before that too."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import pandas as pd

from ..calibration.reports import read_progress
from ..calibration.settings import read_calibration_settings
from . import design, expect, outputs, report
from .execution import Runner
from .formulas import look_at
from .inputs import Model, end_after_the_last_step, set_defaults
from .meta_model import Findings, MetaModel, findings
from .mistakes import warnings
from .plain_text import markdown
from .record import remember
from .settings import SensitivityConfig
from .with_calibration import BEFORE, REPORT, Calibrated, read_calibrated

logger = logging.getLogger("asim_core")


def check(
    model: Model, config: SensitivityConfig, processes: int = 1, resume: str | None = None, calibrates: bool = False
) -> list[str]:
    """Stop before the long runs if they couldn't work, and give what is worth a look.
    ``resume``: the step that the command (-r) asks to start after. It is where the calibration
    starts in a run that ``calibrates`` the model. The tests are always of the whole model."""
    if (resume or model.top.get("resume_after")) and not calibrates:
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
    end_after_the_last_step(model, config)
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
    calibrated: bool = False,
) -> pd.DataFrame:
    """Run the tests in sensitivity.yaml, and write results.csv and the report to the
    folder ``sensitivity`` in the output folder. The same command again does only what
    is left.

    ``args``: the arguments of the run command. ``start_dir``: the folder in which it was
    started. ``processes``: how many each run uses. ``calibrated``: whether the run
    calibrated the model just before. Then the report is of both, in the output folder.
    """
    for said in check(model, config, processes, args.resume, calibrated):
        logger.warning(f"sensitivity tests: {said}")
    folder = output.resolve() / "sensitivity"
    plan, results, found, households = _run(model, config, args, folder, start_dir)
    plan.join(results).to_csv(folder / "results.csv")
    verdicts = _expected(model, config, plan, results, folder / "expectations.csv")
    everyone, both, page = outputs.all_households(model), None, folder / "report"
    if calibrated:
        both = read_calibrated(read_calibration_settings(model.configs), model.configs, output)
        page = output.resolve() / REPORT
        logger.info(f"calibration and sensitivity tests: {both.short(verdicts)}")
    _write(page, report.html(config, plan, results, found, households, everyone, verdicts, both))
    remember(model.configs, model.settings_file, verdicts)
    if config.stop_if_wrong and not all(v.holds for v in verdicts):
        raise RuntimeError("not every response is as expected, and sensitivity.yaml says stop_if_wrong: True")
    return results


def before_calibration(
    model: Model,
    config: SensitivityConfig,
    args: argparse.Namespace,
    output: Path,
    start_dir: str,
    processes: int = 1,
) -> None:
    """Test the rules under expect with the coefficients as they are before a calibration.
    The report after it says which responses it changed. It takes the arguments of
    ``run_sensitivity_tests``, and stops if the tests couldn't work."""
    for said in check(model, config, processes, calibrates=True):
        logger.warning(f"sensitivity tests: {said}")
    folder = output.resolve() / "sensitivity"
    if read_progress(output) is not None:
        return  # an earlier run began the calibration, so the coefficients aren't those from before it
    (folder / BEFORE).unlink(missing_ok=True)
    if not config.expect:
        return
    logger.info("sensitivity tests: before the calibration")
    config = config.before_calibration()
    plan, results, found, households = _run(model, config, args, folder, start_dir)
    plan.join(results).to_csv(folder / "results_before_calibration.csv")
    verdicts = _expected(model, config, plan, results, folder / BEFORE)
    if config.stop_if_wrong and not all(v.holds for v in verdicts):
        everyone, both = outputs.all_households(model), Calibrated(None, stopped=True)
        page = report.html(config, plan, results, found, households, everyone, verdicts, both)
        _write(output.resolve() / REPORT, page)
        raise RuntimeError(
            "the model isn't calibrated: not every response is as expected, and sensitivity.yaml says "
            "stop_if_wrong: True"
        )


def report_without_tests(configs: list[Path], output: Path) -> Path:
    """The report of a calibration that no tests came with: what it did, and that nothing was tested."""
    both, page = read_calibrated(read_calibration_settings(configs), configs, output), output.resolve() / REPORT
    _write(page, both.without_tests())
    return page.with_suffix(".html")


def _write(page: Path, html: str) -> None:
    """The report as a page, and the same as text."""
    page.with_suffix(".html").write_text(html, encoding="utf-8")
    page.with_suffix(".md").write_text(markdown(html), encoding="utf-8")
    logger.info(f"sensitivity tests: the report is {page}.html, and the same as plain text {page}.md")


def _run(
    model: Model, config: SensitivityConfig, args: argparse.Namespace, folder: Path, start_dir: str
) -> tuple[pd.DataFrame, pd.DataFrame, Findings | None, list]:
    """The plan of runs, their results, what the meta-model says, and the households of each."""
    folder.mkdir(parents=True, exist_ok=True)
    runner = Runner(model, config, folder, args, start_dir)
    try:
        plan, results, found = _tests(config, runner)
    finally:  # they are made again if there is more to run
        shutil.rmtree(runner.shared, ignore_errors=True)
    return plan, results, found, [d["households"] for d in runner.done if not d["problem"]]


def _tests(config: SensitivityConfig, runner: Runner) -> tuple[pd.DataFrame, pd.DataFrame, Findings | None]:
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
    return plan, results, found


def _expected(
    model: Model, config: SensitivityConfig, plan: pd.DataFrame, results: pd.DataFrame, path: Path
) -> list[expect.Verdict]:
    """Judge the rules under expect, write what came of them to ``path``, and say it in the log."""
    if not config.expect:
        return []
    verdicts = expect.judge(config, plan, results)
    failed = [v for v in verdicts if not v.holds]
    if any(v.result != expect.NOT_KNOWN for v in failed):
        from ..model import build_steps  # every step: only when there is something to look for

        steps = [(c.name, c.provides) for c in build_steps(model.configs, model.data, models=model.top.get("models"))]
        for v in failed:
            address = config.outputs[v.rule.then.split(": ")[0]].address
            v.look_at = look_at(model, address, config.inputs[v.rule.when], steps)
    expect.table(verdicts).to_csv(path, index=False)
    logger.info(f"sensitivity tests: {len(verdicts) - len(failed)} of {len(verdicts)} responses are as expected")
    for v in verdicts:
        if not v.holds or v.size_fits is False:
            logger.warning(f"sensitivity tests: {v}")
    return verdicts


def _longer(plan: pd.DataFrame, more: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([plan, more[plan.columns]], ignore_index=True).rename_axis("run")
