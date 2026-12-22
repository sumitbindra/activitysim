"""Run an ActivitySim model many times with different inputs, and report what its outputs do.

    python asim_core/what_if new                 ask what to vary and what to report, and write the file
    python asim_core/what_if find FILE WORD      list inputs in the model whose name has WORD
    python asim_core/what_if plan FILE           check the file and list the runs, without running them
    python asim_core/what_if run FILE            do the runs and write the report (again: only what's left)

See README.md.
"""

import argparse
import sys
from pathlib import Path

import ask
import changes
import report
import runs
from scope import ScopeError, plan, read


def main() -> int:
    p = argparse.ArgumentParser(
        prog="what_if", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="do", required=True)
    new = sub.add_parser("new", help="ask what to vary and what to report, and write the scope file")
    new.add_argument("file", nargs="?", default="what_if.yaml", type=Path)
    find = sub.add_parser("find", help="list inputs in the model whose name has a word")
    find.add_argument("file", type=Path)
    find.add_argument("word")
    for name, text in (("plan", "check the scope file and list the runs"), ("run", "do the runs and write the report")):
        q = sub.add_parser(name, help=text)
        q.add_argument("file", type=Path)
        q.add_argument("-o", "--output", type=Path, help="output folder (default: the scope file's name with _runs)")
    a = p.parse_args()
    try:
        if a.do == "new":
            return ask.new(a.file)
        scope = read(a.file)
        if a.do == "find":
            return ask.show(ask.find(scope.command, a.word))
        changes.set_defaults(scope)
        todo = plan(scope)
        if a.do == "plan":
            print(todo.to_string())
            return 0
        folder = (a.output or a.file.with_name(f"{a.file.stem}_runs")).resolve()
        results = runs.Runner(scope, todo, folder).run_all()
        todo.join(results).to_csv(folder / "results.csv")
        (folder / "report.html").write_text(report.html(scope, todo, results), encoding="utf-8")
        print(f"{folder / 'report.html'}\n{folder / 'results.csv'}")
        return 1 if (results.problem != "").any() else 0
    except KeyboardInterrupt:
        print("stopped: the same command goes on from here", file=sys.stderr)
        return 130
    except (ScopeError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
