#!/usr/bin/env python
"""
Check pull request 1 (the branch ``memmap-map-once``: memory-mapped skims
mapped once) on this computer: meant for Windows, works anywhere. Your
checkout isn't changed: the script fetches ``main`` and ``memmap-map-once``
from ``origin`` and writes each one's ``activitysim/`` (without the example
models) into ``asim_core/work/pr_memmap_map_once/``, exactly as committed
(``git archive``), and runs from those. Then:

1. 1.x's tests of skims (``test_los.py``, ``test_skim.py``) on the branch.
2. Whole models, each run with skims in memory (1.x's default, ``main``) and
   with ``skim_dict_factory: MemMapSkimFactory`` (the branch), and compared
   table by table, every column:

   * MTC's example, one process, 2,000 households: mapped once (the change's
     default) and ``memmap_skim_access: jit`` (the previous behavior);
   * MTC's example in 2 processes (Windows starts each one afresh), all
     households, mapped once;
   * SEMCOG's example (two zones), 2,000 households, mapped once.

   Each memory-mapped run starts without a skim cache file, so 1.x writes it
   first, then maps it.

Writes ``asim_core/work/pr_memmap_map_once/report.md`` (paste it back) and
keeps going after a failed stage. From the repository root, in the
environment with ActivitySim 1.x's requirements::

    python memmap_pr_testing/windows_check.py

About 20 to 40 minutes. Runs already done with the same commits are skipped;
``--again`` redoes them all.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WORK = REPO / "asim_core" / "work" / "pr_memmap_map_once"
SRC_MAIN = WORK / "src_main"  # 1.x's main
SRC_CHANGED = WORK / "src_changed"  # the pull request's branch
EXAMPLES = REPO / "activitysim" / "examples"

# name, example, configs, data, households (None: all), extra arguments, skims, the run to compare with.
# skims: "in_memory" (1.x's default) or MemMapSkimFactory with memmap_skim_access left out ("default") or "jit"
SEMCOG = ["--ext", "extensions", "--data-model", "data_model"]
RUNS = [
    ("mtc_in_memory", "prototype_mtc", ["configs"], "data", 2000, [], "in_memory", None),
    ("mtc_map_once", "prototype_mtc", ["configs"], "data", 2000, [], "default", "mtc_in_memory"),
    ("mtc_jit", "prototype_mtc", ["configs"], "data", 2000, [], "jit", "mtc_in_memory"),
    ("mtc_mp2_in_memory", "prototype_mtc", ["configs_mp", "configs"], "data", None, [], "in_memory", None),
    ("mtc_mp2_map_once", "prototype_mtc", ["configs_mp", "configs"], "data", None, [], "default",
     "mtc_mp2_in_memory"),
    ("semcog_in_memory", "production_semcog", ["configs"], "data", 2000, SEMCOG, "in_memory", None),
    ("semcog_map_once", "production_semcog", ["configs"], "data", 2000, SEMCOG, "default", "semcog_in_memory"),
]


def export_branch(branch: str, dest: Path) -> str:
    """``origin/<branch>``'s ``activitysim/`` (without the example models: 1.x's command line needs only the
    files directly in ``activitysim/examples``) and change log, fetched and written to ``dest`` exactly as
    committed. Returns the commit."""
    git = ["git", "-C", str(REPO)]
    subprocess.run([*git, "fetch", "--quiet", "origin", branch], check=True)
    commit = subprocess.run([*git, "rev-parse", "FETCH_HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    proc = subprocess.Popen([*git, "archive", "--format=tar", commit, "--", "activitysim",
                             "docs/dev-guide/changes.md", ":(exclude,glob)activitysim/examples/*/**"],
                            stdout=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # a Python without extraction filters
            tar.extractall(dest)
    if proc.wait():
        raise RuntimeError(f"git archive of {branch} ({commit}) failed")
    return commit


def env_for(src: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def call(args: list, log: Path, env: dict, cwd: Path = REPO) -> tuple[int, float]:
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        rc = subprocess.call([sys.executable, *map(str, args)], cwd=cwd, env=env, stdout=f,
                             stderr=subprocess.STDOUT)
    return rc, time.perf_counter() - t0


def tail(log: Path, n: int = 25) -> str:
    return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]) if log.exists() else ""


def skim_classes(out: Path, log: Path) -> str:
    """Which class held the skims, from 1.x's logs ("get_skim_data taz SkimData ...")."""
    found = set()
    for f in [log, *out.glob("*.log")]:
        found.update(re.findall(r"get_skim_data taz ([A-Z]\w*)", f.read_text(encoding="utf-8", errors="replace")))
    return ", ".join(sorted(found)) or "?"


def peaks(out: Path) -> tuple[str, str]:
    """Highest own memory (private bytes on Windows) and working set of any step, MB, from the profile."""
    f = out / "asim_core_profile.csv"
    if not f.exists():
        return "", ""
    rows = list(csv.DictReader(open(f, encoding="utf-8")))

    def top(col):
        vals = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
        return f"{max(vals):,.0f}" if vals else ""
    return top("anon_peak_mb"), top("peak_mb")


def overlay(name: str, example: Path, configs: list[str], skims: str) -> Path:
    """The example's network_los.yaml, with 1.x's memory-mapped skims."""
    src = next(example / c / "network_los.yaml" for c in configs if (example / c / "network_los.yaml").exists())
    dest = WORK / "overlays" / name
    dest.mkdir(parents=True, exist_ok=True)
    text = src.read_text(encoding="utf-8") + "\nskim_dict_factory: MemMapSkimFactory\n"
    if skims == "jit":
        text += "memmap_skim_access: jit\n"
    (dest / "network_los.yaml").write_text(text, encoding="utf-8")
    return dest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--again", action="store_true", help="redo the runs already done")
    p.add_argument("--branch", default="memmap-map-once", help="the pull request's branch, on origin")
    args = p.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    report = [f"# Pull request 1 (memory-mapped skims mapped once, `{args.branch}`): check on this computer", ""]
    try:
        import numpy
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.0f} GB"
        versions = f"numpy {numpy.__version__}"
    except Exception as err:  # noqa: BLE001 (only for the report)
        ram, versions = "?", f"({err})"
    report += [f"- {platform.platform()}, Python {platform.python_version()}, {versions}, "
               f"{os.cpu_count()} CPUs, {ram} memory", ""]

    print(f"== fetching main and {args.branch} from origin", flush=True)
    commits = {"main": export_branch("main", SRC_MAIN), args.branch: export_branch(args.branch, SRC_CHANGED)}
    report += [f"- `{name}`: {commit}" for name, commit in commits.items()]
    for src in (SRC_MAIN, SRC_CHANGED):
        where = subprocess.run([sys.executable, "-c", "import activitysim; print(activitysim.__file__)"],
                               env=env_for(src), cwd=WORK, capture_output=True, text=True)
        report += [f"- runs from `{src.name}` import 1.x from `{(where.stdout or where.stderr).strip()}`"]
    report += [""]

    print(f"== 1.x's tests of skims, on {args.branch}", flush=True)
    log = WORK / "tests.log"
    rc, secs = call(["-m", "pytest", "activitysim/core/test/test_los.py", "activitysim/core/test/test_skim.py",
                     "-q", "-p", "no:cacheprovider"], log, env_for(SRC_CHANGED), cwd=SRC_CHANGED)
    summary = [ln for ln in tail(log, 5).splitlines() if "passed" in ln or "failed" in ln or "error" in ln]
    report += ["## Tests", "", f"exit {rc}, {secs:.0f} s: {summary[-1] if summary else '(no summary)'}", ""]
    if rc:
        report += ["```", tail(log, 40), "```", ""]
    print(f"   exit {rc}, {secs:.0f} s", flush=True)

    report += ["## Whole models", "",
               "| run | 1.x | skims held by | exit | time | own memory, highest (MB) | working set, highest (MB) "
               "| against the in-memory run |",
               "|---|---|---|---|---|---|---|---|"]
    failures = []
    for name, ex, configs, data, hh, extra, skims, baseline in RUNS:
        example = EXAMPLES / ex
        out, log, done = WORK / name, WORK / f"{name}.log", WORK / f"{name}.json"
        src = SRC_MAIN if skims == "in_memory" else SRC_CHANGED
        commit = commits["main"] if skims == "in_memory" else commits[args.branch]
        before = json.loads(done.read_text()) if done.exists() else {}
        if not args.again and before.get("rc") == 0 and before.get("commit") == commit:
            result = before
            print(f"== {name}: done before with the same commit, kept", flush=True)
        else:
            print(f"== {name}", flush=True)
            cache = WORK / f"{name}_cache"
            for d in (out, cache):
                if d.exists():
                    shutil.rmtree(d)
            cfg = configs if skims == "in_memory" else [str(overlay(name, example, configs, skims)), *configs]
            cmd = ["asim_core/harness/run_asim1.py", "--example-dir", example, "--configs", *cfg, "--data", data,
                   *(["--households", hh] if hh else []), *extra, "--set", f"cache_dir={cache}", "--out", out,
                   "--patch", "no_numexpr", "--split-memory"]
            rc, secs = call(cmd, log, env_for(src))
            result = {"rc": rc, "secs": secs, "commit": commit}
            done.write_text(json.dumps(result))
            print(f"   exit {result['rc']}, {secs:.0f} s", flush=True)
        cmp = ""
        if baseline:
            base_ok = (WORK / f"{baseline}.json").exists() and \
                json.loads((WORK / f"{baseline}.json").read_text())["rc"] == 0
            if result["rc"] == 0 and base_ok:
                c = subprocess.run([sys.executable, "asim_core/harness/compare_asim1_runs.py", WORK / baseline, out],
                                   cwd=REPO, env=env_for(SRC_MAIN), capture_output=True, text=True)
                cmp = ((c.stdout + c.stderr).strip().splitlines() or ["?"])[-1]
            else:
                cmp = "not compared (a run failed)"
        own, ws = peaks(out)
        what = "in memory, `main`" if skims == "in_memory" else \
            f"memory-mapped, {'map_once (default)' if skims == 'default' else 'jit'}, `{args.branch}`"
        report.append(f"| {name} | {what} | {skim_classes(out, log)} | {result['rc']} | {result['secs']:.0f} s "
                      f"| {own} | {ws} | {cmp} |")
        if result["rc"]:
            failures.append((name, log))
    report += [""]
    for name, log in failures:
        report += [f"### {name} failed: end of its log", "", "```", tail(log, 40), "```", ""]

    out = WORK / "report.md"
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nreport written: {out}\n")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
