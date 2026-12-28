"""What a calibration adds to the report: one page that says whether the model matches its targets, and whether it
responds as expected, before the calibration and after it. As in report.py, every sentence comes from the numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import pandas as pd

from ..calibration.reports import read_outcome
from ..calibration.settings import CalibrationConfig
from ..calibration.targets import Coefficients, read_targets
from ..spec.legacy import read_settings
from .expect import AS_EXPECTED, NOT_KNOWN, Verdict
from .meta_model import number
from .report import _row, _table, page
from .settings import SensitivityConfig

REPORT = "calibration_report"
BEFORE = "expectations_before_calibration.csv"


@dataclass
class Calibrated:
    """What came of a calibration, and of the rules before it."""

    outcome: pd.DataFrame | None
    """Each target, with the model and the coefficient before and now (calibration/reports.py), and how close the
    model has to be."""

    files: dict[str, str] = field(default_factory=dict)
    """By step: the coefficients file that the calibration writes to."""

    before: dict[tuple, dict] = field(default_factory=dict)
    """By rule: its result before the calibration, with the output at the input's lowest and highest value."""

    stopped: bool = False
    """Whether the model wasn't calibrated, because of what came of the rules before."""

    @property
    def files_behind(self) -> str:
        return "" if self.stopped else FILES

    @property
    def met(self) -> int:
        return 0 if self.outcome is None else int(self.outcome.converged.sum())

    @property
    def targets(self) -> int:
        return 0 if self.outcome is None else len(self.outcome)

    def short(self, verdicts: list[Verdict]) -> str:
        """The result in a line, for the log."""
        good, was = sum(v.holds for v in verdicts), sum(b["result"] == AS_EXPECTED for b in self.before.values())
        text = f"{self.met} of {self.targets} targets are met"
        if verdicts:
            text += f", and {good} of {len(verdicts)} responses are as expected"
            text += f" (before the calibration: {was} of {len(self.before)})" if self.before else ""
        return text

    def html(self, config: SensitivityConfig, verdicts: list[Verdict]) -> str:
        items = "".join(f"<li>{said}</li>" for said in [*self._targets(), *self._responses(config, verdicts)])
        return f"<h2>In short</h2><ul>{items}</ul>{self._table()}"

    def without_tests(self) -> str:
        """The whole page of a calibration that no tests came with."""
        said = (
            "<b>How it responds wasn't tested.</b> No sensitivity.yaml in the configs folders has inputs to test. A "
            "model that meets its targets can still respond the wrong way when something changes. To test it now, add "
            "the file, and give the same command with --sensitivity."
        )
        items = "".join(f"<li>{s}</li>" for s in [*self._targets(), said])
        return page("Calibration, without sensitivity tests", f"<h2>In short</h2><ul>{items}</ul>{self._table()}")

    def _targets(self) -> list[str]:
        if self.stopped:
            return [
                "<b>The model wasn't calibrated.</b> It doesn't respond as expected as it is, and sensitivity.yaml "
                "says stop_if_wrong: True. No coefficient was changed."
            ]
        if self.outcome is None:
            return ["<b>The calibration had no targets</b>, so no coefficient was changed."]
        said = f"{self.met} of {self.targets} targets are met."
        final = "slipped" in self.outcome
        if final:
            said += " That is in the final run: the whole model, from its input files, with the new coefficients."
        if self.met == self.targets:
            return [f"<b>It matches its targets.</b> {said}"]
        text = f"<b>It doesn't match all its targets.</b> {said}"
        missed = self.outcome[~self.outcome.converged]
        if final and missed.slipped.any():
            names = ", ".join(escape(str(d)) for d in missed.description[missed.slipped])
            text += (
                f" These were met when their step was calibrated, and aren't in the final run: {names}. The steps "
                "before it use the new coefficients there too, so their results can change. To go on from here, ask "
                "for more rounds (global_iterations) and run it again in the same output folder."
            )
            missed = missed[~missed.slipped]
        stuck = missed[missed.at_min | missed.at_max]
        if len(stuck):
            names = ", ".join(f"<code>{escape(c)}</code>" for c in stuck.coefficient)
            text += (
                f" These coefficients are at the limit (min or max) that the targets file gives them, and can't move "
                f"further: {names}. Look at whether the target and the limit are right."
            )
        if len(stuck) < len(missed):
            text += (
                " More runs of a step (submodel_max_iterations in calibration.yaml) or more rounds "
                "(global_iterations) can bring the others closer."
            )
        return [text]

    def _responses(self, config: SensitivityConfig, verdicts: list[Verdict]) -> list[str]:
        if not verdicts:
            return [
                "<b>Whether it responds as it should isn't known.</b> sensitivity.yaml has no rules under expect. The "
                "tests below show what the model does, and the reader has to judge."
            ]
        good = sum(v.holds for v in verdicts)
        said = [f"{good} of {len(verdicts)} responses are as expected."]
        if self.before and not self.stopped:
            was = sum(b["result"] == AS_EXPECTED for b in self.before.values())
            said.append(f"Before the calibration it was {was} of {len(self.before)}.")
        if good == len(verdicts):
            out = [f"<b>It responds as expected.</b> {' '.join(said)}"]
        else:
            out = [f"<b>It doesn't respond as expected everywhere.</b> {' '.join(said)}"]
        for v in verdicts:
            if not v.holds:
                out.append(self._wrong(v))
            elif v.size_fits is False:
                low, high = v.rule.elasticity
                out.append(
                    f"<b>{escape(v.rule.when)} up, {escape(v.rule.says(v.output))}</b>, but the elasticity is "
                    f"{number(v.size)}, and {low:g} to {high:g} was expected. It is worth a look."
                )
        if none := self._no_rules(config):
            out.append(
                f"<b>No rule is about {escape(', '.join(none))}.</b> The calibration changed coefficients there, and "
                "nothing says how that step should respond."
            )
        return out

    def _wrong(self, v: Verdict) -> str:
        """One response that isn't as expected, and where that comes from."""
        text = f"<b>{escape(v.rule.when)} up, {escape(v.rule.says(v.output))}: {escape(v.result)}.</b>"
        if v.result == NOT_KNOWN:
            return f"{text} Some of the runs that it needs failed, or gave no number."
        was = self.before.get(v.key, {}).get("result")
        if self.stopped or (was and was not in (AS_EXPECTED, NOT_KNOWN)):
            if not self.stopped:
                text += " It was so before the calibration too, so the calibration isn't the cause."
            return (
                f"{text} Adjusting constants to meet targets doesn't repair it: look at the coefficients under Where "
                "to look."
            )
        if was == AS_EXPECTED:
            return (
                f"{text} It was as expected before, so the calibration changed it: look at the coefficients that "
                "moved most, and at their limits (min and max) in the targets file."
            )
        return f"{text} Look at the coefficients under Where to look."

    def _no_rules(self, config: SensitivityConfig) -> list[str]:
        """The calibrated steps that no rule is about, if the outputs say which steps they come from."""
        steps = {config.outputs[e.then.split(": ")[0]].step for e in config.expect}
        if None in steps or self.outcome is None:
            return []
        return [s for s in dict.fromkeys(self.outcome.component) if s not in steps]

    def _table(self) -> str:
        if self.outcome is None:
            return ""
        rows = []
        for t in self.outcome.itertuples():
            limit = " (at its limit)" if t.at_min or t.at_max else ""
            moves = f"{number(t.coefficient_before)} to {number(t.next_coefficient)}{limit}"
            if t.hold_fast:
                moves = f"{number(t.next_coefficient)} (held)"
            if t.check:
                moves = "only checked"
            rows.append(
                _row(
                    t.description if isinstance(t.description, str) else t.coefficient,
                    [
                        escape(t.component),
                        f"{number(t.target_value)}, give or take {number(t.tolerance)}",
                        number(t.model_before),
                        number(t.model_value),
                        "met" if t.converged else '<td class="bad"><b>not met</b></td>',
                        "" if t.check else f"<code>{escape(t.coefficient)}</code>",
                        moves,
                    ],
                )
            )
        head = ["What", "Step", "Target", "Before calibration", "After calibration", "Result", "Coefficient", "Moved"]
        checks = " A row without one is only checked." if self.outcome.check.any() else ""
        wrote = "; ".join(f"<code>{escape(file)}</code> ({escape(step)})" for step, file in self.files.items())
        return (
            f"<h2>Does it match its targets?</h2><p>{self.met} of {self.targets} targets are met. Each one has a "
            f"coefficient that the calibration moves until the model gives the target.{checks}</p>"
            f"{_table(head, rows, 'text')}"
            f"<p>The coefficients are in the model's own files now: {wrote}.</p>"
        )


def read_calibrated(config: CalibrationConfig, configs: Sequence[Path], output: Path) -> Calibrated:
    """What the calibration left in the output folder, and what came of the rules before it."""
    files, close = {}, []
    for step in config.run.calibrate_models:
        own = config.model_settings[step]
        files[step] = str(Coefficients(configs, read_settings(configs, own.settings_file(step))).path)
        targets = read_targets(configs, own.calibration_spec)
        close.append(targets[["coefficient", "tolerance", "check"]].assign(component=step))
    outcome = read_outcome(output)
    if outcome is not None:
        outcome = outcome.merge(pd.concat(close), on=["component", "coefficient"])
    before, path = {}, output / "sensitivity" / BEFORE
    if path.exists():
        for r in pd.read_csv(path).to_dict("records"):
            key = r["when"], r["then"], r["goes"]
            before[key] = {"result": r["result"], "low": r["at_lowest"], "high": r["at_highest"]}
    return Calibrated(outcome, files, before)


FILES = f"""<details><summary>The files behind this page</summary><p>In the output folder:</p><ul>
<li><code>{REPORT}.html</code> and <code>{REPORT}.md</code>: this page, and the same as plain text</li>
<li><code>calibration/calibration_iteration_records.csv</code>: every target after every run of its step</li>
<li><code>calibration/final_calibrated_coefficients.csv</code>: the coefficients of the calibrated steps</li>
<li><code>sensitivity/{BEFORE}</code> and <code>sensitivity/expectations.csv</code>: each rule's result before the
calibration and after it</li>
<li><code>sensitivity/results_before_calibration.csv</code> and <code>sensitivity/results.csv</code>: the inputs and
outputs of every run</li>
</ul></details>"""
