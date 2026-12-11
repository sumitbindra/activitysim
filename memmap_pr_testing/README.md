# Pull requests to ActivitySim: memory-mapped skims, scheduling logsums and skim lookups

Three changes to ActivitySim 1.x's `MemMapSkimFactory`, one to its tour
scheduling and one to its skim lookups, ready to open as pull requests from
this fork, and the checks run for them on the 32 GB Windows laptop (for
pull requests 1, 2, 4 and 5; all done, their results in the descriptions).
This branch is only for those: delete it once the pull requests are open.

**Open the pull requests from the `pr-` branches** (made 8 December). The
branches in the table below start from this fork's `main`, which also holds
`.github/dosu-beta.yml` and five merge commits that ActivitySim's `main`
doesn't have, so a pull request from them would carry those too. Each `pr-`
branch is one of them rebuilt on ActivitySim's own `main` (`4916024`, #1130
of 6 November, its latest), with only that pull request's commits, still
yours; apart from that file, its code is the same as its branch's:

| Pull request | Branch | Builds on |
|---|---|---|
| 1 | `pr-memmap-map-once` | ActivitySim's `main` |
| 2 | `pr-memmap-flipped` | 1 |
| 3 | `pr-logsum-dedupe` | ActivitySim's `main` |
| 4 | `pr-skim-label-lookups` | ActivitySim's `main` |
| 5 | `pr-memmap-shared-whole-skims` | 2 |

On each `pr-` branch, 8 December, with ActivitySim's CI environment
(`uv sync --locked`, Python 3.12, black 22.12.0): `black --check`, and
pytest of `activitysim.core`, `activitysim.abm.models`,
`activitysim.abm.test`, `activitysim.cli` and the four tests under `test/`
all passed. `activitysim.core`: 278 (1), 288 (2), 276 (3), 291 (4) and 292
(5), each with its 9 expected failures; `activitysim.abm.models` 96 (105 on
3, with its tests); `activitysim.abm.test` 78; `activitysim.cli` 25;
`test/` 8. Run as CI runs them: from a clean checkout of `test/`
(`test_random_seed` leaves its config folders behind, and fails if they're
there), with the environment's `activitysim` command on `PATH`.

**Later on 8 December, pull requests 2 and 5 gained a commit each**, on the
`pr-` branches only (not on the branches in the second table below, nor on
`all-prs-combined`). A flipped file's name held a fingerprint of the skims'
names, and the files were built only if missing: when a feedback loop's
assignment rewrote the OMX files between runs, the next run kept using the
flipped files built from the first skims, without a warning, and with skims
read whole (from the OMX files) it mixed new skims with old. Now a file's
name also holds a fingerprint of the files its skims come from (their
paths, sizes and modification times): rewritten skim files give new names,
so the files are built again, and the ones built from the earlier skims are
deleted. Pull request 5's files of skims read whole (`shared`) do the same;
`pr-memmap-shared-whole-skims` merges `pr-memmap-flipped`'s new commit, then
adds its own. Skims in parquet files go through the skim cache file, which
is now built again when the parquet files change. The skim cache file of
`map_once` and `jit` is used as it is once built, as 1.x uses it today.
Checked with:

- unit tests: the skim tests, 35 passed on `pr-memmap-flipped` and 40 on
  `pr-memmap-shared-whole-skims`, also with deleting or replacing a mapped
  file made to fail, as on Windows. The new tests rewrite a skim file with
  one skim's values doubled and check the new values are read; without the
  fix, they fail;
- the CI suites above, on both branches (`pr-memmap-flipped` at `1b42ffd`,
  `pr-memmap-shared-whole-skims` at `59c2d1a`): all passed, `activitysim.core`
  291 and 296 with their 9 expected failures, the others as above;
- the fix for processes writing the same skim's file at once on Windows,
  first tested in `test-five-prs`, then put on the pull requests' branches:
  `pr-memmap-flipped`'s fifth commit (`2660c0a`), merged into
  `pr-memmap-shared-whole-skims`, which uses it for its own files in a
  commit of its own (`edb24d3`). The CI suites again on both: all passed,
  `activitysim.core` 296 and 301 with their 9 expected failures, the others
  as above; the skim tests 40 and 45 passed, also with a plugin that takes
  the code's Windows branch, and the new tests fail without the fix. On
  Windows, with the same code in `test-five-prs`: `test_flipped_skims.py` 15
  passed, and `windows_race_check.py` had 13 of 1,600 opens refused before
  the fix and none after. `prototype_mtc` in two processes with `shared`:
  identical to skims in memory;
- `prototype_mtc` in two processes (`configs_mp`) with `flipped`, with
  `private` and with `shared`, run three times from one cache folder:
  as it is; after the OMX file's modification time moved on, as if
  assignment had rewritten it; and after `DIST` and `SOV_TIME__AM` were
  scaled by 1.1 in the file. Every run identical to the same model with
  `NumpyArraySkimFactory` on the same skims (the third differs from the
  first in 7 tables, so the new skims were read). In each later run the 6
  earlier flipped files were deleted (by the main process), and with
  `shared` the 751 earlier files of skims read whole too (by the worker
  processes), with no warning. A first try of `shared` here, with less than
  10 GB free, kept the skims in memory as it should; and, before the last
  fix, two workers deleting the same earlier file logged 191 warnings that
  a file was left that was in fact gone (now passed over without one).

**On the laptop**, if you run `sandag_laptop.py --branch pr-memmap-flipped`
(or any branch with this commit): its flipped files are named differently
now, so it builds them again (25 minutes, 160 GB), and doesn't recognise
the ones built before as its own, so it never deletes them. Delete the
`flipped_taz` folder in the script's cache folder (`<work>/cache`, by
default `asim1_pr/cache` beside the data folder) before that run.

`ISSUE.md` is a draft of an issue to post on ActivitySim before opening
them: the five together, their results side by side, the order to open
them in, and two bugs found along the way.

| Branch | Pull request | Its commits on `main` |
|---|---|---|
| `memmap-map-once` | 1: map the skim cache file once (`memmap_skim_access: map_once`, the new default, or `jit`, the old behavior) | one |
| `memmap-flipped-v2` | 2: files by time period and zone pair (`memmap_skim_access: flipped`), for skims bigger than memory. At SANDAG's full scale, with its second commit (a skim looked up for every zone pair read whole, `memmap_whole_skims_mb`; without it `compute_accessibility` took 3.8 h): 1.09 h against `map_once`'s 4.83 h, identical. Its third commit has a multiprocess run's main process build the skim files before the worker processes start | pull request 1's, then three of its own (the second, the fix; the third, the files built before the workers start) |
| `memmap-shared-whole-skims` | 5: skims read whole kept in files every process maps (`memmap_whole_skims: shared`; the default, `private`, keeps them in each process, as before). Identical, but on the laptop at full scale no faster and no smaller; for runs in many processes. Separate so that it can be taken or left on its own | pull request 2's, then one of its own |
| `logsum-dedupe` | 3: tour scheduling computes one mode choice logsum for all durations when the logsums don't read duration (`SHARE_LOGSUMS_ACROSS_DURATIONS`); see its section below | one |
| `skim-label-lookups` | 4: time-of-day skim lookups map each row's time period to its skim without a Python call per row; see the section at the end | one |

All five start from this fork's `main` at `e945c4c`, ActivitySim's `main` as of
4 December 2026. The commits are yours (your GitHub no-reply address), with
the commit messages the pull requests need.

Pull request 2's description has a section on sharrow: on full-scale MTC,
sharrow against `flipped`, and sharrow reading pull request 2's layout (a
test). The test patches are in `sharrow/`.

`memmap-flipped` is pull request 2's earlier branch, where skims read whole
were shared by default and the change was in pull request 2. It was split
in two on 8 December, on new branches since the old one had been pushed:
`memmap-flipped-v2` (the same first two commits; the files built before the
workers start) and `memmap-shared-whole-skims` (sharing, off by default).
`memmap-flipped` isn't needed any more, and can be deleted.

`all-prs-combined` (`91e0270b`) is only for testing, not a pull request:
`memmap-flipped` (pull requests 1 and 2) with `logsum-dedupe` and
`skim-label-lookups` merged in, to measure all four together, then
`memmap-flipped`'s third and fourth commits, and, since the split,
`memmap-shared-whole-skims` (pull requests 2 and 5 as they are now, with
`private` the default). On it at `4e7736dd` (before the third commit), as
for each branch: `black --check`, and `activitysim.core` (300 passed, 9
expected failures), `activitysim.abm.models` (105), `activitysim.abm.test`
(78), `activitysim.cli` (25) and the four tests under `test/` (8) all
passed; ARC, SEMCOG and MTC (two processes) with `flipped` were identical
to `main` with skims in memory. At `848fcaf4` and at `91e0270b`: `black
--check` and `activitysim.core` (307 passed, 9 expected failures), also
with deleting or replacing a file the process has mapped made to fail, as
on Windows; at `91e0270b`, pull request 3's scheduling tests (10). Its
files from pull requests 1, 2 and 5 are `memmap-shared-whole-skims`'s, and
from 3 and 4 their branches'. Its SANDAG full-scale runs are in
`results/README.md`.

| File | What it is |
|---|---|
| `PULL_REQUEST_1.md` to `PULL_REQUEST_5.md` | each pull request's title and description, to paste on GitHub |
| `logsum_dedupe_bits.py` | pull request 3: every scheduling logsum computed both ways and compared bit for bit (ARC) |
| `windows_check.py` | pull request 1 on this computer: 1.x's skim tests, and the MTC and SEMCOG examples against skims in memory (20 to 40 minutes) |
| `sandag_laptop.py` | both pull requests on SANDAG's full-scale model (a day or more); `--processes N` runs it with 1.x's own multiprocessing |
| `labels_windows_check.py` | pull request 4 on this computer: 1.x's skim tests, and the MTC, ARC and SEMCOG examples on `main` and the branch, compared and timed (30 to 60 minutes) |
| `windows_race_check.py` | pull request 5 on this computer: 16 processes write and map the same skims' files at once, as a run's workers do with `memmap_whole_skims: shared`, using the installed ActivitySim; counts refused opens (about a minute) |

## How they were checked

- **ActivitySim's own CI**, run as its workflow does, with its locked
  environment (`uv sync --locked`, Python 3.12) on `memmap-flipped` (its
  first two commits, the same as `memmap-flipped-v2`'s):
  `black --check` (22.12.0), and pytest of `activitysim.core`,
  `activitysim.abm.models`, `activitysim.abm.test`, `activitysim.cli`,
  `activitysim.examples.test` and the four tests under `test/`.
  All passed: core 283 (and its 9 expected failures), abm.models 96,
  abm.test 78, cli 25, and the 8 under `test/`. On `memmap-map-once` alone
  too: black, core 278, abm.models 96, abm.test, cli and `test/`.
  `activitysim.examples.test`'s two tests download an example from another
  GitHub repository, which this machine's network refused (403); they don't
  reach the change. GitHub runs them when the pull requests are opened.
- **Whole models**, each compared table by table and column by column with
  the same model run with skims in memory: all identical. Full-scale MTC
  (10,000 households, with memory to spare and limited to 4 GB), ARC, SEMCOG
  (two zones), MTC in two processes, and SANDAG's example data (two zones).
  These ran on the same code before it was committed: the six files the
  branches change are byte-identical to it.
- **The flipped files built from the OMX files** (pull request 2 no longer
  needs the skim cache file): on full MTC, each of the six is byte for byte
  the file built from the skim cache file; full MTC (10,000 households,
  the files built during the run), ARC, SEMCOG and MTC in two processes
  identical to skims in memory, with no skim cache file made.
- **The two scripts below**, against the branches as pushed, on Linux:
  `windows_check.py`, every run identical to skims in memory;
  `sandag_laptop.py` with SANDAG's example data in place of the full-scale
  data (100 households) and its drive reported short: the flipped files
  built from the OMX files, the `flipped` run, the flipped files deleted for
  room, the skim cache file built, the `map_once` run, and the two runs
  identical. Its small stage (skims in memory against `flipped`, identical)
  was tried before the change to build from the OMX files.
- **On the Windows laptop** (`windows_check.py`, pull request 1): the skim
  tests passed, and MTC (one and two processes) and SEMCOG with `map_once`
  and `jit` were identical to `main` with skims in memory.
- **On the laptop, `sandag_laptop.py`** (both pull requests; its report is
  in `results/`): the skim tests passed, and on SANDAG's example data
  `flipped` was identical to skims in memory. At full scale the flipped
  files were built from the OMX files in 25 minutes (the skim cache file in
  34), but all three runs stopped for memory in disaggregate accessibility,
  before the skims mattered: 1.x computes its location logsums for all
  60,000 proto-population workers at once (5.5 million rows), and its
  explicit chunk doesn't reach that part.
- **The harness patch `location_logsum_blocks`** (`asim_core/harness/asim1_patches.py`),
  which `sandag_laptop.py` now gives its full-scale runs so that 1.x gets
  past disaggregate accessibility: it computes those logsums a block of
  choosers at a time. On SANDAG's example data (2,000 households), with
  blocks of 5,000 rows, every table was identical to the unpatched run and
  the run's own memory peak went from 6.0 to 2.2 GB. The script's dry run
  with it (100 households, `flipped` and `map_once`): identical, 2.1 GB.
- **SANDAG's whole model at full scale, on the laptop** (`sandag_laptop.py`
  again, with `location_logsum_blocks`; 10,000 households, one process,
  160 GB of skims, 30 GB of memory; report in `results/`): all three runs
  finished, identical. `map_once` 4.83 h, `jit` 7.03 h, `flipped` 4.77 h:
  about 1 h for its other steps, but 3.8 h in `compute_accessibility`
  (`map_once`: 6 min), which reads a few skims for every zone pair.
- **The fix for `compute_accessibility`** (pull request 2's second commit):
  lookups of a skim for every destination of a set of origins, or every
  origin of a set of destinations, read the skim whole from the OMX files
  and keep it, up to `memmap_whole_skims_mb` (2 GB). Full MTC,
  `compute_accessibility` alone, limited to 2 GB: 363 MB read from disk
  instead of 5.2 GB (`map_once`: 834 MB). The whole model, 10,000
  households, limited to 4 GB, the same day: 246 s and 3.2 GB read, against
  249 s and 10.9 GB without the fix (`map_once`: 662 s, 200 GB); no step
  slower; identical, as are ARC, SEMCOG and MTC in two processes.
- **SANDAG at full scale again, on the laptop, with the fix** (`flipped`
  only; report `results/sandag_laptop_report_whole_skims.md`):
  `compute_accessibility` 486 s instead of 3.8 h (`map_once`: 366 s), the
  whole run 1.09 h instead of 4.77 h, 48 GB read from disk instead of
  4,600 GB; identical to `map_once`, and the example data identical to
  skims in memory.
- **Pull request 2's third commit, for several processes**, first made
  together with what is now pull request 5, as `memmap-flipped`'s third
  commit (`memmap_whole_skims: shared` its default, and the skim files
  built before the worker processes start): `black --check` and the CI suites passed
  (`activitysim.core` 292, `activitysim.abm.models` 96,
  `activitysim.abm.test` 78, `activitysim.cli` 25, `test/` 8); the three
  skim test files 36. ARC, SEMCOG and MTC in two processes identical to
  skims in memory, the skims read whole in files of their own (711, 1,207
  and 751 of them). SANDAG's example data (2,000 households): in one
  process identical to skims in memory; in two, the main process built the
  six flipped files (24 s) before the workers started, and every table was
  identical to the same run before the change. `sandag_laptop.py` on the
  pushed `all-prs-combined` (SANDAG's example data, two processes,
  `--tag shared`): its skim tests passed (51), the main process found
  the flipped files built, and `flipped_mp2_shared` was identical to
  `flipped_mp2` (the same run before the change), the report showing the
  two side by side.
- **On the laptop, that commit's `test_build_flipped_files` failed**
  (`PermissionError: [WinError 32]`): it deleted a flipped file the test's
  own `FlippedSkims` had mapped, which Windows refuses (Linux allows it).
  The code doesn't delete files it has mapped; the test was wrong. A fourth
  commit built the files in a folder of its own (in `memmap-flipped-v2`,
  that test is written so from the start). Here, with a pytest
  plugin that makes deleting or replacing a file the process has mapped
  fail, as Windows does: the old test failed the same way, and nothing
  else; with the fix, the laptop script's 51 skim tests and
  `activitysim.core` (307) passed.
- **Split in two, 8 December** (`memmap-flipped-v2` at `f097457d`,
  `memmap-shared-whole-skims` at `a4ff7b43`): on each, `black --check` and
  the CI suites passed (`activitysim.core` 288 and 292, with 9 expected
  failures; `activitysim.abm.models` 96, `activitysim.abm.test` 78,
  `activitysim.cli` 25, `test/` 8); the three skim test files 32 and 36,
  also with deleting or replacing a mapped file made to fail, as on
  Windows. ARC, SEMCOG and MTC in two processes with `flipped`, identical
  to skims in memory: on pull request 2's branch; on pull request 5's with
  `shared` (711, 1,207 and 751 files of skims read whole) and with its
  default (none); each MTC run's main process built the six flipped files
  before its workers started. SANDAG's example data (2,000 households) in
  two processes on pull request 2's branch, with no files built yet: the
  main process built the six flipped files (18 s) before the workers
  started, and every table was identical to the same run before the change.

## To open the pull requests

1. On GitHub, open the fork and press **Sync fork** if it says it's behind
   ActivitySim's `main`. If it was behind, ask Claude to move the two
   branches onto the new `main` and check them again first.
2. Pull request 1: open
   <https://github.com/ActivitySim/activitysim/compare/main...sumitbindra:activitysim:memmap-map-once>,
   and paste the title and description from `PULL_REQUEST_1.md`.
3. Pull request 2: open
   <https://github.com/ActivitySim/activitysim/compare/main...sumitbindra:activitysim:memmap-flipped-v2>,
   and paste from `PULL_REQUEST_2.md`, with `#PR1` (twice) replaced by pull
   request 1's number. Until pull request 1 is merged, GitHub shows its
   commit in it too; its description says so.
4. Pull request 5 (whenever you like, or not at all: pull request 2
   doesn't need it): open
   <https://github.com/ActivitySim/activitysim/compare/main...sumitbindra:activitysim:memmap-shared-whole-skims>,
   and paste from `PULL_REQUEST_5.md`, with `#PR1` and `#PR2` replaced by
   their numbers. Then edit pull request 2's description: its `#PR5`
   (once) becomes this one's number, or, if you don't open it, delete
   that sentence.

Each description has its Windows and SANDAG results.

## On the laptop

From the repository root, on this branch, in the environment with
ActivitySim 1.x's requirements:

```bash
git fetch origin memmap-pr-testing && git checkout memmap-pr-testing
```

Nothing is left to run. To run SANDAG at full scale with pull request 5's
`shared` again, use `all-prs-combined` (or `memmap-shared-whole-skims`) and
`--whole-skims shared`: since the split, `private` is the default there.

Done before, their reports in `results/`: `windows_check.py` (pull
request 1), `sandag_laptop.py` (pull requests 1 and 2; again for pull
request 2's second commit; all four combined; in several processes; with
skims read whole shared, now pull request 5) and
`labels_windows_check.py` (pull request 4).

Each fetches its pull request's branch from `origin` and runs it exactly as
committed, in a work folder; your checkout isn't changed.

- `labels_windows_check.py` tests `skim-label-lookups` and writes
  `asim_core/work/pr_skim_label_lookups/report.md`. It needs nothing but the
  examples in the repository.
- `windows_check.py` tests `memmap-map-once` (`--branch` for another) and
  writes `asim_core/work/pr_memmap_map_once/report.md`.
- `sandag_laptop.py` tests `memmap-flipped-v2` (`--branch` for another) with SANDAG's example and
  full-scale data (`C:/sandag_full/sandag-abm3-example` and
  `C:/sandag_full/data-full`; or `--example-dir` and `--data`). It works in
  `C:/sandag_full/asim1_pr` (`--work`) and needs about 185 GB free there:
  one copy of the skims (172 GB) at a time, and room for the runs. It
  checks first and stops if the drive is short. Its stages: the example
  data with skims in memory and `flipped` (about an hour); then the whole
  model with `flipped`, `map_once` and `jit`, each stopped after 8 hours or
  if memory runs short, with the harness patch `location_logsum_blocks`
  (`--no-logsum-blocks` for 1.x as it is). Before each run it builds the
  skim files it reads from the OMX files, if they aren't there: the flipped
  files for `flipped`, 1.x's skim cache file for `map_once` and `jit` (each
  half an hour or so), deleting the other if the drive is short; the runs
  whose files are there go first. Ctrl+C stops it; the same command goes on
  from where it stopped, and redoes the runs made without the patch. It
  writes `report.md` in the work folder after each stage.

Paste the reports back to Claude to fill in the pull requests' lines.

## A model's own runs: `model_ab.py`

For a model that runs today on a version of ActivitySim with the pull
requests' base in its history (one zone system, one process or several): its
own run with sharrow off, against the same run on all five pull requests, on
the model's computer, in the model's own Python environment. The test build
is `test-five-prs`: the version the model pins (`49c86c0`: ActivitySim's
`main` and the memory-miser branch) with the five `pr-` branches merged,
nothing else; only `docs/dev-guide/changes.md` needed a hand (both sides
kept). On it, 9 December, with ActivitySim's CI environment: `black --check`
and `activitysim.core` (373 passed, 9 expected failures),
`activitysim.abm.models` (105), `activitysim.abm.test` (154),
`activitysim.cli` (25) and the four tests under `test/` passed; the
park-and-ride models' tests (20) passed with skims in memory and with each
of `map_once`, `flipped` and `flipped` with `memmap_whole_skims: shared`;
and `prototype_mtc` set up as such a model (one process, shadow pricing,
1.x's explicit chunks, sharrow off) gave the same tables on the pinned
version and on the test build, with skims in memory and with `flipped` and
`shared`.

```
<model python> memmap_pr_testing/model_ab.py --model <the model's ActivitySim folder, prepared>
    --configs <its configs folders, first wins> --ext extensions --work <folder on a local SSD>
```

Two runs, one after another, both with sharrow off: `in_memory` (the pinned
version, skims in memory) and `flipped` (the test build, `MemMapSkimFactory`
with `flipped` and `memmap_whole_skims: shared`). `--runs as_today in_memory
flipped` adds the model's run as configured (sharrow as set) first, for
reference, after compiling sharrow's code on 20,000 households. Before them
a quick check on `--small-households` (5,000): does the model run with
sharrow off, and do the two match. Each run's step times, the system's
commit charge (growth at its highest), its processes' private bytes and
working set, the lowest available memory, the page file and the disk read
and written; the flipped files' build timed on its own (a feedback loop
builds them once per iteration); the OMX files' modification time moved on
and the files built again; `flipped` compared with `in_memory` (must match)
and, if run, `as_today` with `in_memory`. The model's folders are copied
into the work folder first and the versions written out there (`git
archive`): the model, its environment and your checkout aren't changed. Its
report: `report.md` in the work folder.

## Pull request 3: tour scheduling logsums shared across durations

Branch `logsum-dedupe`, one commit on this fork's `main` at `e945c4c`, yours
(your GitHub no-reply address). It is asim1 finding 2 as a change to 1.x:
without a `tour_departure_and_duration_segments.csv` file, and when the tour
mode choice formulas and their preprocessor never read `duration`, tour
scheduling computes one logsum per tour and (departure period, return
period) instead of one per duration as well. Among the examples only ARC's
mandatory tour scheduling takes it; the others have the segments file or
read `duration`.

How it was checked, on Linux (4 CPUs, 15 GB):

- ActivitySim's CI checks as its workflow runs them (`uv sync --locked`,
  Python 3.12): all passed, the new tests included.
- ARC, 4,000 households, with the setting on and off: every table and column
  identical; mandatory tour scheduling 15.6 s against 51.4 s, the run's
  memory peak 1.4 against 2.9 GB.
- `logsum_dedupe_bits.py`: all 6,360,778 logsums bit for bit identical; 81,759
  computed instead of 1,245,334.
- ARC, all 24,061 households: 333 s, 5.8 GB peak (1.x without it ran out of
  memory, about 14 GB, in an earlier run).

To repeat the ARC comparison (from the repository root, with the
`logsum-dedupe` branch's 1.x installed; `off_configs` holds a
`mandatory_tour_scheduling.yaml` with `inherit_settings: True` and
`SHARE_LOGSUMS_ACROSS_DURATIONS: False`):

```bash
python asim_core/harness/run_asim1.py --example-dir <prototype_arc> --households 4000 --out work/arc_on
```

```bash
python asim_core/harness/run_asim1.py --example-dir <prototype_arc> --configs <off_configs> configs --households 4000 --out work/arc_off
```

```bash
python asim_core/harness/compare_asim1_runs.py work/arc_off work/arc_on
```

```bash
python memmap_pr_testing/logsum_dedupe_bits.py <prototype_arc> work/arc_bits
```

To open it: <https://github.com/ActivitySim/activitysim/compare/main...sumitbindra:activitysim:logsum-dedupe>,
with the title and description from `PULL_REQUEST_3.md`. It doesn't depend
on pull requests 1 or 2.

## Pull request 4: time-of-day skim lookups without a Python call per row

Branch `skim-label-lookups`, one commit on this fork's `main` at `e945c4c`,
yours (your GitHub no-reply address). It came from profiling 1.x's
destination choice on full MTC: every time-of-day skim lookup
(`odt_skims['SOV_TIME']`) mapped each row's time period to its skim with
`np.vectorize(dict.get)`, a Python call per row for every skim a formula
reads, and trip destination's size terms did the same for each row's
purpose. The change looks up each distinct label once (`pd.factorize`) and
spreads the results back; anything unusual goes to `np.vectorize` as
before. It touches only `activitysim/core/skim_dictionary.py` (and its
tests), so it helps every model run without sharrow, one zone or two.

How it was checked, on Linux (4 CPUs, 15 GB):

- ActivitySim's CI checks as its workflow runs them (`uv sync --locked`,
  Python 3.12): all passed (`black`; core 291 and its 9 expected failures, abm.models 96,
  abm.test 78, cli 25, the 8 under `test/`), the new tests included.
- Full MTC (1,475 zones), 50,000 households, the whole model on `main` and
  on the branch: every table, every `final_*.csv` and all 115 trip matrices
  identical; 454 s against 658 s (31% faster); trip destination 119 s
  against 185 s, workplace location 50 s against 89 s; memory unchanged
  (peak 12.6 GB).
- The shipped examples (MTC in one process and two, ARC, SEMCOG, MWCOG, MTC
  extended): all identical, 4 to 17% faster (they have 25 to 53 zones;
  the gain grows with zones and rows).
- `labels_windows_check.py`, against the branch as pushed, here (Linux):
  the skim tests passed (35), and MTC (one process and two), ARC and SEMCOG
  were identical to `main` (ARC 22% faster; the others within a few
  seconds). On the Windows laptop (`results/labels_windows_report.md`): 35
  passed, all four identical to `main`, 2%, 6%, 16% and -1% faster.

What it doesn't change: sharrow's lookups (`skim_dataset.py`), which do the
same once per table rather than once per skim.

To open it: <https://github.com/ActivitySim/activitysim/compare/main...sumitbindra:activitysim:skim-label-lookups>,
with the title and description from `PULL_REQUEST_4.md`. It doesn't depend
on pull requests 1 to 3.
