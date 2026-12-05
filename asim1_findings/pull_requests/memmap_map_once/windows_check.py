#!/usr/bin/env python
"""
Check the draft 1.x change (``memmap_map_once.diff``) on this computer: meant
for Windows, works anywhere. Your checkout isn't changed: the script copies
1.x's code (``activitysim/``, without the examples) twice into
``asim_core/work/pr_memmap_map_once/``, applies the change to one copy, and
runs from the copies. Then:

1. 1.x's tests of skims (``test_los.py``, ``test_skim.py``) with the change.
2. Whole models, each run with skims in memory (1.x's default, the copy
   without the change) and with ``skim_dict_factory: MemMapSkimFactory`` (the
   copy with the change), and compared table by table, every column:

   * MTC's example, one process, 2,000 households: mapped once (the change's
     default) and ``memmap_skim_access: jit`` (the previous behavior);
   * MTC's example in 2 processes (Windows starts each one afresh), all
     households, mapped once;
   * SEMCOG's example (two zones), 2,000 households, mapped once.

   Each memory-mapped run starts without a skim cache file, so 1.x writes it
   first, then maps it.

Writes ``asim_core/work/pr_memmap_map_once/report.md`` (paste it back) and
keeps going after a failed stage. From the repository root, in the
environment with ActivitySim 1.x installed::

    python asim1_findings/pull_requests/memmap_map_once/windows_check.py

About 20 to 40 minutes. Runs already done are skipped; ``--again`` redoes
them all.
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
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DIFF = HERE / "memmap_map_once.diff"
WORK = REPO / "asim_core" / "work" / "pr_memmap_map_once"
SRC_MAIN = WORK / "src_main"  # 1.x as checked out
SRC_CHANGED = WORK / "src_changed"  # 1.x with the change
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


def _leave_out(folder: str, names: list[str]) -> set[str]:
    """What copy_1x leaves out: compiled files, test outputs, and the example models (1.x's command line
    needs the files directly in ``activitysim/examples``, such as its manifest, but not the models)."""
    skip = {n for n in names if n in ("__pycache__", "output") or n.endswith(".pyc")}
    here = Path(folder)
    if here.name == "examples" and here.parent.name == "activitysim":
        skip |= {n for n in names if (here / n).is_dir()}
    return skip


def copy_1x(dest: Path) -> None:
    """1.x's code (and the change log the diff also touches), without the example models."""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(REPO / "activitysim", dest / "activitysim", ignore=_leave_out)
    (dest / "docs" / "dev-guide").mkdir(parents=True)
    shutil.copy2(REPO / "docs" / "dev-guide" / "changes.md", dest / "docs" / "dev-guide" / "changes.md")


def apply_diff(diff: str, root: Path) -> list[str]:
    """Apply a unified diff (git's) to the files under ``root``: each hunk's old lines must be found exactly
    once. Line endings are made LF first (a Windows checkout may have CRLF), so no git is needed."""
    changed = []
    for part in re.split(r"^diff --git ", diff, flags=re.M)[1:]:
        path = re.search(r"^\+\+\+ b/(\S+)", part, flags=re.M).group(1)
        target = root / path
        text = target.read_text(encoding="utf-8").replace("\r\n", "\n")
        for hunk in re.split(r"\n@@ [^\n]*", part[part.index("\n@@"):])[1:]:
            lines = hunk.split("\n")[1:]
            if lines and lines[-1] == "":
                lines.pop()
            old = [ln[1:] for ln in lines if ln[:1] in (" ", "-")]
            new = [ln[1:] for ln in lines if ln[:1] in (" ", "+")]
            old_text, new_text = "\n".join(old) + "\n", "\n".join(new) + "\n"
            if text.count(old_text) != 1:
                raise RuntimeError(f"{path}: a part of the diff found {text.count(old_text)} times, not once")
            text = text.replace(old_text, new_text)
        target.write_text(text, encoding="utf-8", newline="\n")
        changed.append(path)
    return changed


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
    args = p.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    report = ["# Draft 1.x change (memory-mapped skims mapped once): check on this computer", ""]
    try:
        import numpy
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.0f} GB"
        versions = f"numpy {numpy.__version__}"
    except Exception as err:  # noqa: BLE001 (only for the report)
        ram, versions = "?", f"({err})"
    report += [f"- {platform.platform()}, Python {platform.python_version()}, {versions}, "
               f"{os.cpu_count()} CPUs, {ram} memory", ""]

    print("== copying 1.x and applying the change", flush=True)
    copy_1x(SRC_MAIN)
    copy_1x(SRC_CHANGED)
    changed = apply_diff(DIFF.read_text(encoding="utf-8"), SRC_CHANGED)
    report += [f"- change applied to {', '.join(changed)}"]
    for src in (SRC_MAIN, SRC_CHANGED):
        where = subprocess.run([sys.executable, "-c", "import activitysim; print(activitysim.__file__)"],
                               env=env_for(src), cwd=WORK, capture_output=True, text=True)
        report += [f"- runs from `{src.name}` import 1.x from `{(where.stdout or where.stderr).strip()}`"]
    report += [""]

    print("== 1.x's tests of skims, with the change", flush=True)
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
        if done.exists() and not args.again and json.loads(done.read_text())["rc"] == 0:
            result = json.loads(done.read_text())
            print(f"== {name}: done before, kept", flush=True)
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
            result = {"rc": rc, "secs": secs}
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
        what = "in memory, as checked out" if skims == "in_memory" else \
            f"memory-mapped, {'map_once (default)' if skims == 'default' else 'jit'}, with the change"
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
