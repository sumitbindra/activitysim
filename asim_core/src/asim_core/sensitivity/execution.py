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
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .. import __version__
from ..checkpoints import changed
from ..log import T0_VARIABLE
from ..skims import prepare_skims_from_settings
from . import outputs
from .inputs import Model, RunFiles
from .settings import SensitivityConfig

logger = logging.getLogger("asim_core")

CHECKPOINTS = Path("asim_core") / "checkpoints"
KINDS = {
    "today": "as it is today",
    "together": "every input varied",
    "check": "to check the meta-model",
}


def same_command(args: argparse.Namespace) -> list[str]:
    """The command that started this program, without its folders, which each run gets
    its own way. So a script that adds steps of its own still adds them."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-c", "--config", action="append")
    parser.add_argument("-d", "--data", action="append")
    parser.add_argument("-o", "--output")
    given, rest = parser.parse_known_args(sys.argv[1:])
    if any(getattr(given, k) != getattr(args, k) for k in ("config", "data", "output")):
        raise RuntimeError(
            "sensitivity tests start each run with the command that started this one, "
            "so the folders have to be on the command line (-c, -d and -o)"
        )
    start = sys.orig_argv[1 : len(sys.orig_argv) - len(sys.argv) + 1]
    return [sys.executable, *start, *rest]


def _minutes(seconds: float) -> str:
    return f"{seconds:.0f} seconds" if seconds < 90 else f"{seconds / 60:.0f} minutes"


class Runner:
    def __init__(
        self,
        model: Model,
        config: SensitivityConfig,
        folder: Path,
        args: argparse.Namespace,
        start_dir: str,
        start_after: str | None = None,
        early: Sequence[str] = (),
    ):
        """``start_after``: a step that no input changes anything before, but those in ``early``.
        The model runs up to it once for each of their values, and every run starts there."""
        self.model, self.config, self.folder = model, config, folder
        self.start_after, self.early, self.starts = start_after, early, {}
        self.command, self.start_dir = same_command(args), start_dir
        # a file that changed since makes every run a new one
        files = [
            [str(p), p.stat().st_size, p.stat().st_mtime_ns]
            for d in [*model.configs, *model.data]
            for p in sorted(d.rglob("*"))
            if p.is_file() and p.name not in model.off and folder not in p.parents and "__pycache__" not in p.parts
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
        done = self.measure({name: row[name] for name in self.config.inputs})
        which = KINDS.get(row["kind"]) or f"{row['input']} = {row[row['input']]}"
        logger.info(f"sensitivity run {n} of {total - 1}: {which}: {done['problem'] or done['took']}")
        return done

    def measure(self, inputs: dict) -> dict:
        """The outputs of the run with these inputs: from an earlier time if it was done already."""
        text = self._what(inputs)
        folder = self.folder / "runs" / hashlib.sha256(text.encode()).hexdigest()[:10]
        began, record, problem, ran = time.time(), {}, "", False
        # two rows can be the same run
        with self.locks.setdefault(folder.name, threading.Lock()):
            try:
                record, ran = self._record(folder, text, inputs)
            except RuntimeError as err:
                problem = str(err)
        return {
            "folder": folder.name,
            "problem": problem,
            "values": record.get("values", {}),
            "households": record.get("households"),
            "ran": ran,
            "took": _minutes(time.time() - began) if ran else "done earlier",
        }

    def _what(self, inputs: dict) -> str:
        """What makes a run with these inputs what it is."""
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
            **({"start_after": self.start_after} if self.start_after else {}),
        }
        return json.dumps(what, indent=1, default=str)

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
            files.write(
                self.config,
                inputs,
                {"resume_after": self.start_after} if self.start_after else {},
            )
            (folder / "inputs.json").write_text(text, "utf-8")
            if not files.skims_changed:
                self._share_travel_times(files)
            if self.start_after:
                shutil.copytree(self._start(inputs), files.output / CHECKPOINTS, dirs_exist_ok=True)
            self._run_model(files)
            path.write_text("{}\n", "utf-8")
        values, households = outputs.measure(self.model, self.config.outputs, files.output, files.data)
        record = {"addresses": addresses, "values": values, "households": households}
        path.write_text(json.dumps(record, indent=1), "utf-8")
        if not self.config.runs.keep_outputs:
            shutil.rmtree(files.output)
            shutil.rmtree(files.data)
        return record, run_model

    def check_start(self, moved: dict) -> None:
        """Stop if the inputs that aren't in ``early`` change anything up to ``start_after``: every run would
        miss that, as it starts there. ``moved``: the inputs, with those ones away from what the model has."""
        if not self.start_after:
            return
        files, text = RunFiles(self.model, self.folder / "start" / "check", self.shared), self._what(moved)
        path = files.folder / "inputs.json"  # it is written once nothing was found to change
        if path.is_file() and path.read_text("utf-8") == text:
            return
        logger.info(f"checking that the runs can start after {self.start_after}")
        self._clear(files.folder)
        self._write_up_to_start(files, moved)
        if not files.skims_changed:
            self._share_travel_times(files)
        start = self._start({name: i.default for name, i in self.config.inputs.items()})
        try:
            self._run_model(files)
        except RuntimeError as err:
            raise RuntimeError(f"start_after: the run that checks it failed: {err}") from None
        found = changed(start, files.output / CHECKPOINTS, self.start_after)
        if found:
            steps = self.model.top["models"]
            by = min(found.values(), key=lambda s: steps.index(s) if s in steps else -1)
            what = ", ".join([name for name, step in found.items() if step == by][:3])
            raise RuntimeError(
                f"start_after: {self.start_after} is too late: what the runs change has an effect in {by} already "
                f"(on {what}), and they would miss it. Give a step before {by}, or leave start_after out"
            )
        shutil.rmtree(files.output)
        path.write_text(text, "utf-8")

    def _write_up_to_start(self, files: RunFiles, inputs: dict) -> None:
        """The files of a run that ends where the others start."""
        steps = list(self.model.top["models"])
        steps = steps[: steps.index(self.start_after) + 1]
        files.write(self.config, inputs, {"models": steps, "checkpoints": [self.start_after]})

    def _start(self, inputs: dict) -> Path:
        """The checkpoint that a run with these inputs starts from. The first one that needs it makes it."""
        early = {name: inputs[name] if name in self.early else i.default for name, i in self.config.inputs.items()}
        key = tuple(early.values())
        with self.sharing:
            if key not in self.starts:
                files = RunFiles(self.model, self.folder / "start" / str(len(self.starts)), self.shared)
                self._clear(files.folder)
                self._write_up_to_start(files, early)
                self._run_model(files)
                self.starts[key] = files.output / CHECKPOINTS
        return self.starts[key]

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
