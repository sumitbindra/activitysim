#!/usr/bin/env python
"""
Check pull request 4 (the branch ``skim-label-lookups``: time periods mapped
to skims without a Python call per row) on this computer: meant for Windows,
works anywhere. Your checkout isn't changed: like ``windows_check.py``, the
script fetches ``main`` and ``skim-label-lookups`` from ``origin`` and writes
each one's ``activitysim/`` (without the example models) into
``asim_core/work/pr_skim_label_lookups/``, exactly as committed, and runs
from those. Then:

1. 1.x's tests of skims (``test_los.py``, ``test_skim.py``) on the branch.
   Windows is where the change's one subtle point shows: numpy 1.x's default
   integer there is 32 bits, and the new lookup must give the same integer
   type as the old one. Its tests compare the two, type included.
2. Whole models with ActivitySim's shipped settings, each run on the branch
   and then on ``main`` and compared table by table, every column, and timed:

   * MTC's example, one process, 2,000 households;
   * MTC's example in 2 processes (Windows starts each one afresh), all
     households;
   * ARC's example, 4,000 households;
   * SEMCOG's example (two zones), 2,000 households.

   The branch runs first, so that if the first run of a model is slowed by
   reading files from a cold disk, it's the branch's: the times are, if
   anything, unfair to the change.

Writes ``asim_core/work/pr_skim_label_lookups/report.md`` (paste it back)
and keeps going after a failed stage. From the repository root, in the
environment with ActivitySim 1.x's requirements::

    python memmap_pr_testing/labels_windows_check.py

About 30 to 60 minutes. Runs already done with the same commits are skipped;
``--again`` redoes them all.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys

import windows_check as wc  # this folder's pull request 1 check: fetch, run and compare the same way

WORK = wc.REPO / "asim_core" / "work" / "pr_skim_label_lookups"
SRC = {"main": WORK / "src_main", "branch": WORK / "src_changed"}

# name, example, configs, data, households (None: the example's own), extra arguments
MODELS = [
    ("mtc", "prototype_mtc", ["configs"], "data", 2000, []),
    ("mtc_mp2", "prototype_mtc", ["configs_mp", "configs"], "data", None, []),
    ("arc", "prototype_arc", ["configs"], "data", 4000, []),
    ("semcog", "production_semcog", ["configs"], "data", 2000, wc.SEMCOG),
]


def step_times(out) -> dict:
    """Each model step's time (s), from the harness's profile."""
    f = out / "asim_core_profile.csv"
    if not f.exists():
        return {}
    times = {}
    for r in csv.DictReader(open(f, encoding="utf-8")):
        times[r["step"]] = times.get(r["step"], 0.0) + float(r["wall_s"] or 0)
    return times


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--again", action="store_true", help="redo the runs already done")
    p.add_argument("--branch", default="skim-label-lookups", help="the pull request's branch, on origin")
    args = p.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    report = [f"# Pull request 4 (time periods mapped to skims without a Python call per row, `{args.branch}`): "
              "check on this computer", ""]
    try:
        import numpy
        import pandas
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.0f} GB"
        versions = f"numpy {numpy.__version__}, pandas {pandas.__version__}"
    except Exception as err:  # noqa: BLE001 (only for the report)
        ram, versions = "?", f"({err})"
    report += [f"- {platform.platform()}, Python {platform.python_version()}, {versions}, "
               f"{os.cpu_count()} CPUs, {ram} memory", ""]

    print(f"== fetching main and {args.branch} from origin", flush=True)
    commits = {"main": wc.export_branch("main", SRC["main"]), "branch": wc.export_branch(args.branch, SRC["branch"])}
    report += [f"- `main`: {commits['main']}", f"- `{args.branch}`: {commits['branch']}"]
    for src in SRC.values():
        where = subprocess.run([sys.executable, "-c", "import activitysim; print(activitysim.__file__)"],
                               env=wc.env_for(src), cwd=WORK, capture_output=True, text=True)
        report += [f"- runs from `{src.name}` import 1.x from `{(where.stdout or where.stderr).strip()}`"]
    report += [""]

    print(f"== 1.x's tests of skims, on {args.branch}", flush=True)
    log = WORK / "tests.log"
    rc, secs = wc.call(["-m", "pytest", "activitysim/core/test/test_los.py", "activitysim/core/test/test_skim.py",
                        "-q", "-p", "no:cacheprovider"], log, wc.env_for(SRC["branch"]), cwd=SRC["branch"])
    summary = [ln for ln in wc.tail(log, 5).splitlines() if "passed" in ln or "failed" in ln or "error" in ln]
    report += ["## Tests", "", f"exit {rc}, {secs:.0f} s: {summary[-1] if summary else '(no summary)'}", ""]
    if rc:
        report += ["```", wc.tail(log, 40), "```", ""]
    print(f"   exit {rc}, {secs:.0f} s", flush=True)

    rows = ["## Whole models", "",
            f"| model | `main` | `{args.branch}` | faster by | own memory, highest (MB): `main`, branch "
            "| the two runs |",
            "|---|---|---|---|---|---|"]
    steps, failures = [], []
    for name, ex, configs, data, hh, extra in MODELS:
        example = wc.EXAMPLES / ex
        result = {}
        for code in ("branch", "main"):  # the branch first: see the docstring
            run = f"{name}_{code}"
            out, log, done = WORK / run, WORK / f"{run}.log", WORK / f"{run}.json"
            before = json.loads(done.read_text()) if done.exists() else {}
            if not args.again and before.get("rc") == 0 and before.get("commit") == commits[code]:
                result[code] = before
                print(f"== {run}: done before with the same commit, kept", flush=True)
                continue
            print(f"== {run}", flush=True)
            cache = WORK / f"{run}_cache"
            for d in (out, cache):
                if d.exists():
                    shutil.rmtree(d)
            cmd = ["asim_core/harness/run_asim1.py", "--example-dir", example, "--configs", *configs, "--data", data,
                   *(["--households", hh] if hh else []), *extra, "--set", f"cache_dir={cache}", "--out", out,
                   "--split-memory"]
            rc, secs = wc.call(cmd, log, wc.env_for(SRC[code]))
            result[code] = {"rc": rc, "secs": secs, "commit": commits[code]}
            done.write_text(json.dumps(result[code]))
            print(f"   exit {rc}, {secs:.0f} s", flush=True)
            if rc:
                failures.append((run, log))
        main_out, branch_out = WORK / f"{name}_main", WORK / f"{name}_branch"
        if result["main"]["rc"] == 0 and result["branch"]["rc"] == 0:
            c = subprocess.run([sys.executable, "asim_core/harness/compare_asim1_runs.py", main_out, branch_out],
                               cwd=wc.REPO, env=wc.env_for(SRC["main"]), capture_output=True, text=True)
            cmp = ((c.stdout + c.stderr).strip().splitlines() or ["?"])[-1]
            t_main, t_branch = result["main"]["secs"], result["branch"]["secs"]
            faster = f"{(t_main - t_branch) / t_main:.0%}"
            before_steps, after_steps = step_times(main_out), step_times(branch_out)
            changed = sorted(((before_steps[s] - after_steps[s], s) for s in before_steps if s in after_steps),
                             reverse=True)[:5]
            steps += [f"| {name} | {s} | {before_steps[s]:.1f} | {after_steps[s]:.1f} |"
                      for saved, s in changed if saved >= 0.5]
        else:
            cmp, faster = "not compared (a run failed)", ""
        mem = " / ".join(wc.peaks(WORK / f"{name}_{code}")[0] or "?" for code in ("main", "branch"))
        rows.append(f"| {name} | {result['main']['secs']:.0f} s (exit {result['main']['rc']}) "
                    f"| {result['branch']['secs']:.0f} s (exit {result['branch']['rc']}) | {faster} | {mem} "
                    f"| {cmp} |")
    report += rows + ["", "One run each, the branch first, so a cold start counts against it. These examples have "
                      "25 to 184 zones, so the gain is small and a few seconds' noise shows; it grows with zones "
                      "and rows (full MTC, 1,475 zones: 31%).", ""]
    if steps:
        report += ["## The steps that gained most (s; the harness records none for MTC in 2 processes)", "",
                   "| model | step | `main` | branch |", "|---|---|---|---|", *steps, ""]
    for run, log in failures:
        report += [f"### {run} failed: end of its log", "", "```", wc.tail(log, 40), "```", ""]

    out = WORK / "report.md"
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nreport written: {out}\n")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
