# Draft pull request for ActivitySim: memory-mapped skims mapped once

A change to ActivitySim 1.x from finding 32 (`../../README.md`), ready to
review. Nothing here has been sent to ActivitySim.

| File | What it is |
|---|---|
| `memmap_map_once.diff` | the change: a plain diff, with no author in it |
| `COMMIT_MESSAGE.txt` | a suggested commit message |
| `PULL_REQUEST.md` | the pull request's title and description, to paste on GitHub |
| `windows_check.py` | the same checks on your own computer (meant for Windows) |

The diff was made against this fork's `main` (e945c4c, "Merge branch
'ActivitySim:main' into main"). It changes four files: 102 lines added and
10 removed, of which about 6 are code; the rest are documentation, a test
and a change log entry.

## To open the pull request

From a clone of your fork, with ActivitySim's repository as the `upstream`
remote. The commit takes your own git name and email:

```bash
git fetch upstream
```

```bash
git checkout -b memmap-map-once upstream/main
```

```bash
git apply --check /path/to/memmap_map_once.diff && git apply /path/to/memmap_map_once.diff
```

```bash
git commit -a -F /path/to/COMMIT_MESSAGE.txt
```

```bash
git push -u origin memmap-map-once
```

Then open a pull request from `memmap-map-once` to `ActivitySim:main` on
GitHub, and paste the title and description from `PULL_REQUEST.md`.

## How it was checked

- 1.x's `activitysim/core/test/test_los.py` and `test_skim.py`, with the
  new test: 22 passed. The new test fails when a lookup through the cache
  file returns a wrong value (tried by adding 1 to every value read).
- Whole models, 1.x run with the change, each compared table by table and
  column by column with the same model run with skims in memory
  (`asim_core/harness/compare_asim1_runs.py`): all identical. Runs with
  `asim_core/harness/run_asim1.py --patch no_numexpr`, as all of this
  repository's 1.x comparisons, with the diff's 1.x first on `PYTHONPATH`;
  the in-memory runs are those of `probes/skim_layout/asim1/check_examples.sh`
  and `run_flipped.sh`.

## On Windows

From the repository root, in the environment with ActivitySim 1.x
installed (your checkout isn't changed; the script works on copies of 1.x
in `asim_core/work/pr_memmap_map_once/`):

```bash
python asim1_findings/pull_requests/memmap_map_once/windows_check.py
```

It runs 1.x's skim tests with the change, then MTC's example (one process,
mapped once and `jit`; two processes), and SEMCOG's (two zones), each
against the same model with skims in memory. It writes
`asim_core/work/pr_memmap_map_once/report.md`; paste it back. About 20 to
40 minutes.

