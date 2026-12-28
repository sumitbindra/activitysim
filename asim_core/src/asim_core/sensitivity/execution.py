"""Runs the model once for each row of the plan.

Every run is a normal asim_core run in a program of its own, started with the same
command as this one, but with its own folders. So the model starts clean each time,
any input can change, travel times too, and runs can go side by side. Runs that don't
change the travel times share one converted copy of them, as a run and its worker
processes do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .. import __version__
from ..log import T0_VARIABLE
from ..skims import prepare_skims_from_settings
from . import outputs
from .inputs import Model, RunFiles
from .settings import SENSITIVITY_RECORD_FILE_NAME, SENSITIVITY_SETTINGS_FILE_NAME, SensitivityConfig

logger = logging.getLogger("asim_core")

KINDS = {
    "today": "as it is today",
    "together": "every input varied",
    "check": "to check the meta-model",
}


def same_command(args: argparse.Namespace, settings: Mapping) -> list[str]:
    """The command that started this program, without its folders, which each run gets
    its own way. So a script that adds steps of its own still adds them. ``settings``:
    those of sensitivity.yaml. They are for these runs only, so they win over the sample
    size and the number of processes on the command line."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-c", "--config", action="append")
    parser.add_argument("-d", "--data", action="append")
    parser.add_argument("-o", "--output")
    parser.add_argument("--sensitivity", action="store_true")  # each run is one of the tests
    parser.add_argument("-r", "--resume")  # and starts from the beginning, wherever a calibration starts
    if checks := getattr(args, "command", "") == "check":  # for its trial: the runs are of the run command
        parser.add_argument("--trial", nargs="?")
        parser.add_argument("--out")
        parser.add_argument("--no-input-checks", action="store_true")
        parser.add_argument("--no-skim-checks", action="store_true")
    if sample := "households_sample_size" in settings:
        parser.add_argument("--households_sample_size", type=int)
    one_process = not settings.get("multiprocess", True)
    if processes := one_process or "num_processes" in settings:
        parser.add_argument("-m", "--multiprocess", default=False, const=-1, nargs="?", type=int)
    given, rest = parser.parse_known_args(sys.argv[1:])
    if any(getattr(given, k) != getattr(args, k) for k in ("config", "data", "output")):
        raise RuntimeError(
            "sensitivity tests start each run with the command that started this one, "
            "so the folders have to be on the command line (-c, -d and -o)"
        )
    if checks:
        rest[0] = "run"
    left_out = []
    if sample and given.households_sample_size not in (None, settings["households_sample_size"]):
        left_out.append(f"--households_sample_size {given.households_sample_size}")
    if processes and (n := given.multiprocess) is not False:
        if not one_process:
            rest.append("-m")  # as many as num_processes says
        if one_process or n not in (-1, settings["num_processes"]):
            left_out.append("-m" if n == -1 else f"-m {n}")
    if left_out and not checks:
        logger.info(
            f"sensitivity tests: their runs use the settings in {SENSITIVITY_SETTINGS_FILE_NAME}, "
            f"not {' and '.join(left_out)} from the command line"
        )
    start = sys.orig_argv[1 : len(sys.orig_argv) - len(sys.argv) + 1]
    return [sys.executable, *start, *rest]


def _minutes(seconds: float) -> str:
    return f"{seconds:.0f} seconds" if seconds < 90 else f"{seconds / 60:.0f} minutes"


class Runner:
    """``choices``: whether to keep a fingerprint of the tours and trips of each run."""

    def __init__(
        self,
        model: Model,
        config: SensitivityConfig,
        folder: Path,
        args: argparse.Namespace,
        start_dir: str,
        choices: bool = False,
    ):
        self.model, self.config, self.folder, self.choices = model, config, folder, choices
        self.command, self.start_dir = same_command(args, config.settings), start_dir
        # a file that changed since makes every run a new one
        files = [
            [str(p), p.stat().st_size, p.stat().st_mtime_ns]
            for d in [*model.configs, *model.data]
            for p in sorted(d.rglob("*"))
            if p.is_file()
            and p.name not in (SENSITIVITY_SETTINGS_FILE_NAME, SENSITIVITY_RECORD_FILE_NAME)
            and folder not in p.parents
            and "__pycache__" not in p.parts
        ]
        self.files = hashlib.sha256(json.dumps(files).encode()).hexdigest()
        self.done: list[dict] = []
        self.locks: dict[str, threading.Lock] = {}
        self.shared, self.sharing, self.ready = folder / "travel_times", threading.Lock(), False

    def run(self, plan: pd.DataFrame, total: int) -> pd.DataFrame:
        """Do the plan's runs that aren't done yet, and return the outputs of all.
        ``total`` counts the runs that a later plan adds, for the messages."""
        if not self.done:  # alone: if the model doesn't work as it is, stop there
            began = time.time()
            first = self._one(0, plan.loc[0], total)
            if first["problem"]:
                raise RuntimeError(f"the model as it is today: {first['problem']}")
            if total > 1 and first["ran"]:
                at_once = self.config.runs.at_once
                left = _minutes((time.time() - began) * (total - 1) / at_once)
                logger.info(
                    f"sensitivity tests: {total - 1} more runs, {at_once} at once: about {left}, less any that are done"
                )
            self.done = [first]
        pool = ThreadPoolExecutor(self.config.runs.at_once)
        try:
            rows = range(len(self.done), len(plan))
            self.done += pool.map(lambda n: self._one(n, plan.loc[n], total), rows)
        finally:  # after Ctrl-C, don't start the runs that wait
            pool.shutdown(cancel_futures=True)
        table = outputs.as_table(self.config.outputs, [d["values"] for d in self.done])
        for column in ("problem", "folder"):
            table.insert(0, column, [d[column] for d in self.done])
        return table.rename_axis("run")

    def _one(self, n: int, row: pd.Series, total: int) -> dict:
        """One run, or its outputs from an earlier time if it was done already."""
        inputs = {name: row[name] for name in self.config.inputs}
        # what makes this run what it is
        what = {
            "inputs": {
                name: {
                    "value": inputs[name],
                    "address": [a.model_dump(exclude_none=True) for a in i.address],
                }
                for name, i in self.config.inputs.items()
                if inputs[name] != i.default
            },
            "settings": self.config.settings,
            "command": self.command,
            "asim_core": __version__,
            "model_files": self.files,
        }
        text = json.dumps(what, indent=1, default=str)
        folder = self.folder / "runs" / hashlib.sha256(text.encode()).hexdigest()[:10]
        began, record, problem, ran = time.time(), {}, "", False
        # two rows can be the same run
        with self.locks.setdefault(folder.name, threading.Lock()):
            try:
                record, ran = self._record(folder, text, inputs)
            except RuntimeError as err:
                problem = str(err)
        which = KINDS.get(row["kind"]) or f"{row['input']} = {row[row['input']]}"
        took = _minutes(time.time() - began) if ran else "done earlier"
        logger.info(f"sensitivity run {n} of {total - 1}: {which}: {problem or took}")
        return {
            "folder": folder.name,
            "problem": problem,
            "values": record.get("values", {}),
            "households": record.get("households"),
            "choices": record.get("choices", ""),
            "ran": ran,
        }

    def _record(self, folder: Path, text: str, inputs: dict) -> tuple[dict, bool]:
        """A run's outputs, and whether the model had to run for them."""
        files = RunFiles(self.model, folder, self.shared)
        path, addresses = folder / "outputs.json", {}
        for name, o in self.config.outputs.items():
            addresses[name] = o.address
        if finished := path.is_file():  # it is written once the model has run
            record = json.loads(path.read_text("utf-8"))
            if record.get("addresses") == addresses:
                return record, False
        # with its tables still there, only the outputs are new
        run_model = not (finished and files.output.is_dir())
        if run_model:
            self._clear(folder)
            files.write(self.config, inputs)
            (folder / "inputs.json").write_text(text, "utf-8")
            if not files.skims_changed:
                self._share_travel_times(files)
            self._run_model(files)
            path.write_text("{}\n", "utf-8")
        values, households = outputs.measure(self.model, self.config.outputs, files.output, files.data)
        record = {"addresses": addresses, "values": values, "households": households}
        if self.choices:
            record["choices"] = outputs.choices(self.model, files.output)
        path.write_text(json.dumps(record, indent=1), "utf-8")
        if not self.config.runs.keep_outputs:
            shutil.rmtree(files.output)
            shutil.rmtree(files.data)
        return record, run_model

    def _clear(self, folder: Path) -> None:
        """Remove what is left of a run that stopped halfway."""
        if folder.exists():
            if not (folder / "configs").is_dir():
                raise RuntimeError(f"{folder} exists, and isn't a sensitivity run")
            shutil.rmtree(folder)

    def _share_travel_times(self, files: RunFiles) -> None:
        """Convert the OMX files once, for the first run that needs them as they are."""
        with self.sharing:
            if self.ready:
                return
            try:
                prepare_skims_from_settings(
                    [files.configs, *self.model.configs], [files.data, *self.model.data], files.output
                )
            except Exception as err:
                raise RuntimeError(f"its travel times: {err}") from err
            self.ready = True

    def _run_model(self, files: RunFiles) -> None:
        line = list(self.command)
        for option, folders in (
            ("-c", [files.configs, *self.model.configs]),
            ("-d", [files.data, *self.model.data]),
            ("-o", [files.output]),
        ):
            for f in folders:
                line += [option, str(f)]
        path = files.folder / "run.log"
        own = {k: v for k, v in os.environ.items() if k != T0_VARIABLE}  # its log's times are from its own start
        with open(path, "w", encoding="utf-8") as log:
            log.write(f"{subprocess.list2cmdline(line)}\n\n")
            log.flush()
            code = subprocess.run(line, cwd=self.start_dir, env=own, stdout=log, stderr=subprocess.STDOUT).returncode
        if code < 0:  # by a signal, so the log doesn't say why
            raise RuntimeError(
                "the system stopped it, most often because memory ran out: a lower "
                f"at_once, or fewer households, needs less ({path})"
            )
        if code:
            said = path.read_text("utf-8", errors="replace").strip().splitlines()
            raise RuntimeError(f"it stopped with an error: {said[-1][:300]} ({path})")
