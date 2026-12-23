"""Runs the model once for each row of the plan, and works out the outputs of each run."""

import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from . import measures
from .changes import RunFiles
from .scope import Scope, ScopeError


def minutes(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def _clear(folder: Path) -> None:
    """Remove a run's folder that this tool made earlier (its links, not the files they point to)."""
    if folder.exists():
        if not (folder / "inputs.json").is_file():
            raise ScopeError(f"{folder} exists and isn't one of this tool's runs: choose another output folder")
        shutil.rmtree(folder)


class Runner:
    def __init__(self, scope: Scope, output: Path):
        self.scope, self.output = scope, output
        self.plan, self.done, self.total = pd.DataFrame(), [], 0
        self.locks: dict[str, threading.Lock] = {}
        # a file that changed since makes every run a new one
        folders = [*scope.command.configs, *scope.command.data]
        self.files = [
            [str(p), p.stat().st_size, p.stat().st_mtime_ns]
            for f in folders
            for p in sorted(f.iterdir())
            if p.is_file()
        ]

    def run_all(self, plan: pd.DataFrame, total: int = 0) -> pd.DataFrame:
        """Do the plan's runs that aren't done yet, and give every run's outputs. Run 0 goes first,
        alone: if the model doesn't work as it is, stop there. The total counts runs that a later plan adds."""
        self.plan, self.total = plan, max(total, len(plan))
        self.output.mkdir(parents=True, exist_ok=True)
        if not self.done:
            self.first(self.total - 1)
        with ThreadPoolExecutor(self.scope.runs["at_once"]) as pool:
            self.done += pool.map(self.one, range(len(self.done), len(plan)))
        results = measures.table(self.scope.outputs, [d["outputs"] for d in self.done])
        results.insert(0, "problem", [d["problem"] for d in self.done])
        results.insert(0, "folder", [d["folder"] for d in self.done])
        return results.rename_axis("run")

    def first(self, others: int) -> None:
        began, at_once = time.time(), self.scope.runs["at_once"]
        self.done = [self.one(0)]
        if problem := self.done[0]["problem"]:
            self.done = []
            raise ScopeError(f"the model didn't run as it is today: {problem}")
        if others and self.done[0]["ran"]:
            left = minutes((time.time() - began) * others / at_once)
            print(f"{others} more, {at_once} at a time: about {left}, less any that are done", file=sys.stderr)

    def one(self, n: int) -> dict:
        """Run n, or its outputs from an earlier time if the same run was done already."""
        scope, inputs = self.scope, {i.name: self.plan.at[n, i.name] for i in self.scope.inputs}
        # what makes this run what it is: each address with its value, and how the model runs
        what = json.dumps(
            {
                "files": self.files,
                "command": scope.command.line(scope.command.configs, scope.command.data, Path("out")),
                "settings": scope.settings,
                "inputs": [[i.address, inputs[i.name]] for i in scope.inputs if inputs[i.name] != i.default],
            },
            default=str,
            indent=1,
        )
        folder = self.output / "runs" / hashlib.sha256(what.encode()).hexdigest()[:10]
        with self.locks.setdefault(folder.name, threading.Lock()):  # two rows of the plan can be the same run
            return self._one(n, folder, what, inputs)

    def _one(self, n: int, folder: Path, what: str, inputs: dict) -> dict:
        scope, began = self.scope, time.time()
        done, wanted = folder / "outputs.json", {k: o["address"] for k, o in scope.outputs.items()}
        if done.is_file():
            earlier = json.loads(done.read_text(encoding="utf-8"))
            if earlier["addresses"] == wanted and "households" in earlier:
                return self.finish(n, folder, "done earlier", earlier, ran=False)
        files = RunFiles(scope.command, folder)
        if done.is_file() and (folder / "out").is_dir():  # its tables were kept, so only the outputs are new
            files.data = [Path(d) for d in earlier["data"]]
        else:
            _clear(folder)
            (folder / "out").mkdir(parents=True)
            (folder / "inputs.json").write_text(what, encoding="utf-8")
            for i in scope.inputs:
                if inputs[i.name] != i.default:
                    files.apply(i, inputs[i.name])
            files.settings(scope.settings)
            if problem := self.model(files, folder):
                return self.finish(n, folder, problem)
        try:
            record = {
                "addresses": wanted,
                "values": measures.measure(scope.outputs, folder / "out", files),
                "choices": measures.choices(folder / "out"),
                "households": measures.households(folder / "out"),
                "data": [str(d) for d in files.data],
            }
        except ScopeError as e:
            if n == 0:
                raise
            return self.finish(n, folder, str(e))
        done.write_text(json.dumps(record, indent=1), encoding="utf-8")
        if not scope.runs["keep_outputs"]:
            for part in [folder / "out", *folder.glob("data_*")]:  # its tables, and its copies of skims
                shutil.rmtree(part)
        return self.finish(n, folder, minutes(time.time() - began), record)

    def model(self, files: RunFiles, folder: Path) -> str:
        """Run the model, and say what went wrong if something did."""
        line = self.scope.command.line(files.configs, files.data, folder / "out")
        with open(folder / "run.log", "w", encoding="utf-8") as log:
            try:
                code = subprocess.run(
                    line, cwd=self.scope.command.folder, stdout=log, stderr=subprocess.STDOUT
                ).returncode
            except OSError as e:
                raise ScopeError(f"model: command: {line[0]}: {e.strerror}") from None
        if not code:
            return ""
        said = [x for x in (folder / "run.log").read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
        return f"it stopped with an error: {said[-1].strip()[:300] if said else code} ({folder / 'run.log'})"

    def finish(self, n: int, folder: Path, text: str, record: dict | None = None, ran: bool = True) -> dict:
        r, record = self.plan.loc[n], record or {}
        which = {"today": "as it is today", "together": "all inputs varied", "check": "to check the meta-model"}.get(
            r.kind
        ) or f"{r.input} = {r[r.input]}"
        # one write for the whole line, so that lines of runs that end together don't mix
        print(f"run {n} of {self.total - 1}: {which}: {text}\n", end="", file=sys.stderr, flush=True)
        return {
            "folder": folder.name,
            "outputs": record.get("values", {}),
            "problem": "" if record.get("values") else text,
            "choices": record.get("choices", ""),
            "households": record.get("households"),
            "ran": ran,
        }
