#!/usr/bin/env python
"""
Which of a region's model steps asim_core can run today, from its configs
alone: nothing is run and no 1.x is needed. For each step in the settings'
``models`` list (the first settings.yaml found in ``--configs``, so put the
multiprocess folder first, as 1.x reads them):

* **ready**: asim_core builds it from these configs;
* **can't build**: asim_core has the step, but these configs use something
  it doesn't support yet (the reason is asim_core's own error);
* **not ported**: asim_core has no such step (a region's own step, from its
  extensions or its fork of 1.x).

Example (SANDAG's example)::

    python asim_core/harness/check_region.py --example-dir path/to/sandag-abm3-example \\
        --configs configs/resident --data data --out check_sandag.md

Exit status 0 when every step is ready, 1 otherwise.

To run a region as it is, ``asim_core check`` (cli.py) is the better
starting point: it reads the same arguments as ``activitysim run`` and says
which steps run in asim_core and which run with 1.x's own code through the
bridge. This script stays for planning ports (a markdown report).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "asim_core" / "src"))

from asim_core.model import STEPS, build_steps, step_name  # noqa: E402
from asim_core.spec.legacy import load_top_settings  # noqa: E402


def check(configs: list[Path], data_dirs: list[Path]) -> list[tuple[str, str, str]]:
    """(step, status, reason) for each step of the models list, in order."""
    settings = load_top_settings(configs)
    models = list(settings.get("models") or [])
    if not models:
        raise SystemExit(f"no models list in the settings of {[str(c) for c in configs]}")
    not_built: dict[str, str] = {}
    built = {c.name for c in build_steps(configs, data_dirs, 100, not_built, only=set(models))}
    known = {step_name(make): make.__name__ for make in STEPS}
    rows = []
    for step in models:
        if step in built:
            rows.append((step, "ready", ""))
        elif step in known:
            reason = not_built.get(known[step], "")
            rows.append((step, "can't build", " ".join(reason.split())[:300]))
        else:
            rows.append((step, "not ported", ""))
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--example-dir", required=True, help="the model's folder (configs and data inside it)")
    p.add_argument("--configs", nargs="+", required=True, help="configs folders, in 1.x's order")
    p.add_argument("--data", nargs="+", default=["data"], help="data folders")
    p.add_argument("--out", default=None, help="also write the table to this markdown file")
    args = p.parse_args(argv)
    example = Path(args.example_dir).resolve()
    configs = [example / c for c in args.configs]
    data_dirs = [example / d for d in args.data]
    rows = check(configs, data_dirs)
    counts = {s: sum(r[1] == s for r in rows) for s in ("ready", "can't build", "not ported")}
    ready, cant, missing = counts["ready"], counts["can't build"], counts["not ported"]
    lines = [f"# asim_core and {example.name}: which steps it can run", "",
             f"Configs {args.configs}, data {args.data}: {len(rows)} steps; {ready} ready, "
             f"{cant} can't build, {missing} not ported.", "",
             "| # | step | status | reason |", "|---|---|---|---|"]
    lines += [f"| {i} | {s} | {st} | {why.replace('|', '/')} |" for i, (s, st, why) in enumerate(rows, 1)]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0 if counts["ready"] == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
