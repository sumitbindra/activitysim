"""Run an ActivitySim model many times with different inputs, and report what its outputs do.

    what_if init FILE [COMMAND]   start a scope file, for the model that COMMAND runs
    what_if add FILE WORDS        find an input or output by a word, and add it to the file
    what_if check FILE            look for mistakes, with a short trial of every input
    what_if run FILE              do the runs and write the report (again: only what's left)

See README.md.
"""

import argparse
import shlex
import sys
from pathlib import Path

import pandas as pd

from . import changes, check, entries, explore, measures, notebook, report, runs
from .scope import Scope, ScopeError, plan, read


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="what_if", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="do", required=True)
    init = sub.add_parser("init", help="start a scope file")
    init.add_argument("file", type=Path)
    init.add_argument(
        "command", nargs=argparse.REMAINDER, help="the line you run the model with (asked for if left out)"
    )
    add = sub.add_parser("add", help="find an input or output by a word, and add it to the file")
    add.add_argument("file", type=Path)
    add.add_argument("words", nargs="+")
    add.add_argument("--pick", help="which of the matches, such as 1 or 1-4: asks nothing")
    add.add_argument("--name", help="the input's name in the report")
    add.add_argument("--min", type=float, help="the input's lowest value")
    add.add_argument("--max", type=float, help="the input's highest value")
    for name, text in (("check", "look for mistakes, with a short trial"), ("run", "do the runs and write the report")):
        q = sub.add_parser(name, help=text)
        q.add_argument("file", type=Path)
        q.add_argument("-o", "--output", type=Path, help="output folder (default: the scope file's name with _runs)")
        if name == "check":
            q.add_argument("--no-trial", action="store_true", help="don't run the model")
            q.add_argument("--households", type=int, default=1000, help="households in the trial (default: 1000)")
    return p.parse_args(argv)


def _planned(scope: Scope) -> str:
    kinds, together = plan(scope).kind.value_counts(), explore.runs_together(scope)
    parts = {"as it is today": 1, "with one input changed": kinds.get("one", 0), "with every input varied": together}
    parts["to check what those say"] = scope.runs["checks"] if together else 0
    return f"{sum(parts.values())} runs: " + ", ".join(f"{n} {what}" for what, n in parts.items() if n)


def _check(scope: Scope, folder: Path, a: argparse.Namespace) -> int:
    said = check.warnings(scope)
    if explore.runs_together(scope):  # EMAT reads the ranges and links too, and says what's wrong with them
        explore.draw(scope, explore.runs_together(scope))
    for w in said:
        print(f"look at: {w}")
    failed: list[str] = []
    if not a.no_trial:
        print(f"trial: every input at its lowest and highest, with {a.households} households", file=sys.stderr)
        failed, more = check.trial(scope, folder / "trial", a.households)
        for f in failed:
            print(f"failed: {f}")
        for w in more:
            print(f"look at: {w}")
        said += more
    print(_planned(scope))
    if failed:
        print("Not ready: an input's range has values that the model can't run with.")
        return 1
    print(f"{'Nothing stops it' if said else 'Ready'}: what_if run {shlex.quote(str(a.file))}")
    return 0


def _run(scope: Scope, folder: Path, file: Path) -> int:
    for w in check.warnings(scope):
        print(f"look at: {w}", file=sys.stderr)
    n = explore.runs_together(scope)
    todo = plan(scope, explore.draw(scope, n) if n else None)
    runner = runs.Runner(scope, folder)
    alone = todo[todo.kind != "together"]  # they come first
    for said in check.empty(runner.run_all(alone[:1], len(todo))):
        print(f"look at: {said}", file=sys.stderr)
    results, found = runner.run_all(alone, len(todo)), None
    failed = [f"{r.input} = {r[r.input]}" for k, r in alone.iterrows() if results.problem[k]]
    if n and failed:
        print(
            f"stopped before the {n} runs with every input varied, as many of them would fail too: the model doesn't run with "
            f"{', '.join(failed)}. Give a range without that, and run this again: it does only what's left.",
            file=sys.stderr,
        )
        n, todo = 0, alone
    if n:
        results = runner.run_all(todo)
        meta_model = explore.MetaModel(scope, todo, results)
        if meta_model.usable:
            if scope.runs["checks"]:
                more = meta_model.checks(scope.runs["checks"]).assign(kind="check", input="")
                todo = pd.concat([todo, more[todo.columns].astype(object)], ignore_index=True).rename_axis("run")
                results = runner.run_all(todo)
            found = explore.findings(meta_model, todo, results)
            notebook.write(folder / "explore.ipynb", scope, file)
    todo.join(results).to_csv(folder / "results.csv")
    c = scope.command
    sample = report.households(
        [d["households"] for d in runner.done if not d["problem"]],
        measures.all_households(changes.Files(c.configs, c.data, c.settings_file)),
    )
    (folder / "report.html").write_text(report.html(scope, todo, results, found, sample), encoding="utf-8")
    for name in ("report.html", "results.csv", *(["explore.ipynb"] if found else [])):
        print(folder / name)
    return 1 if (results.problem != "").any() else 0


def main(argv: list[str] | None = None) -> int:
    a = _arguments(argv)
    try:
        if a.do == "init":
            words = a.command[1:] if a.command[:1] == ["--"] else a.command
            return entries.init(a.file, words[0] if len(words) == 1 else shlex.join(words))
        if a.do == "add":
            return entries.add(a.file, " ".join(a.words), a.pick, a.name, a.min, a.max)
        scope = read(a.file)
        changes.set_defaults(scope)
        folder = (a.output or a.file.with_name(f"{a.file.stem}_runs")).resolve()
        return _check(scope, folder, a) if a.do == "check" else _run(scope, folder, a.file.resolve())
    except KeyboardInterrupt:
        print("stopped: the same command goes on from here", file=sys.stderr)
        return 130
    except (ScopeError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
