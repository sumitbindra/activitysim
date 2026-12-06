# Draft pull request 2 for ActivitySim: memory-mapped skims by time period and zone pair

The second change to ActivitySim 1.x from finding 32 (`../../README.md`), ready
to review. It builds on pull request 1 (`../memmap_map_once/`): it adds a value,
`flipped`, to that pull request's `memmap_skim_access` setting. Nothing here
has been sent to ActivitySim.

| File | What it is |
|---|---|
| `memmap_flipped.diff` | the change, on top of pull request 1: a plain diff, with no author in it |
| `COMMIT_MESSAGE.txt` | a suggested commit message |
| `PULL_REQUEST.md` | the pull request's title and description, to paste on GitHub |
| `sandag_laptop.py` | 1.x on SANDAG's full-scale model on your laptop, with both changes |

The diff changes six files: 430 lines added and 5 removed. About 210 of
them are code (the new `activitysim/core/flipped_skims.py`, and the setting
and `get_skim_data`). The rest are docstrings, tests and a change log
entry.

## To open the pull request

Open pull request 1 first. Pull request 2's branch starts from pull request
1's, so its diff on GitHub shows only this change until pull request 1 is
merged. From a clone of your fork, with pull request 1's branch
`memmap-map-once` already made (see `../memmap_map_once/README.md`):

```bash
git checkout -b memmap-flipped memmap-map-once
```

```bash
git apply --check /path/to/memmap_flipped.diff && git apply /path/to/memmap_flipped.diff
```

```bash
git add activitysim/core/flipped_skims.py activitysim/core/test/test_flipped_skims.py
```

```bash
git commit -a -F /path/to/COMMIT_MESSAGE.txt
```

```bash
git push -u origin memmap-flipped
```

Then open a pull request from `memmap-flipped` to `ActivitySim:main` on GitHub,
and paste the title and description from `PULL_REQUEST.md`. Until pull request
1 is merged, GitHub shows both changes in it; the description says so.

Two lines of the description wait on the laptop run below: SANDAG at full
scale ("to come") and Windows ("not tested yet").

## How it was checked

- 1.x's `test_los.py` and `test_skim.py` with both changes, and the new
  `test_flipped_skims.py`: 25 passed. The new tests fail when a lookup
  through the flipped files returns a wrong value (tried by adding 1 to the
  values read for one zone pair).
- Whole models, 1.x with both changes, each compared table by table and
  column by column with the same model run with skims in memory
  (`asim_core/harness/compare_asim1_runs.py`): all identical. ARC (2,000
  households), SEMCOG (two zones, 2,000 households), MTC in two processes
  (all households), full-scale MTC (10,000 households; also with the process
  limited to 4 GB).
- `sandag_laptop.py` was run end to end on SANDAG's example data (385
  zones, 874 MAZs, 2,000 households), on Linux: every stage worked, and the
  `flipped`, `map_once` and `jit` runs were identical to the run with skims
  in memory. A run took about 27 minutes, 17 of them disaggregate
  accessibility.

## On your laptop: SANDAG at full scale

From the repository root, in the environment with ActivitySim 1.x's
requirements:

```bash
python asim1_findings/pull_requests/memmap_flipped/sandag_laptop.py
```

It uses the example and data from the asim_core SANDAG study
(`C:/sandag_full/sandag-abm3-example`, `C:/sandag_full/data-full`; or give
`--example-dir` and `--data`), and works in `C:/sandag_full/asim1_pr`
(`--work`). It needs about 355 GB free there: 1.x's skim cache file (172 GB)
and the flipped files (172 GB), plus the runs. It checks first and stops if
the drive is short. asim_core's flipped files for SANDAG (103 GB) can go if
room is needed: asim_core builds them again when it needs them.

What it does, in stages (`report.md` in the work folder after each; paste it
back):

1. checks the memory and disk;
2. copies 1.x, applies both diffs, runs 1.x's skim tests;
3. runs SANDAG's example data (385 zones) with skims in memory and with
   `flipped`, and compares them (about 25 minutes a run on 4 CPUs, two
   thirds of it disaggregate accessibility);
4. builds 1.x's skim cache file from the full-scale OMX files, then the
   flipped files (maybe an hour);
5. runs the whole model, 10,000 households, with `flipped`, then `map_once`,
   then `jit`, each stopped after 8 hours (`--max-hours`) if it hasn't
   finished, or if memory runs short;
6. compares the finished runs.

Expect a day or more in all: SANDAG's fixed costs at full scale
(disaggregate accessibility, accessibility over 24,333 zones) are hours in
1.x. Stop it any time with Ctrl+C. Run it again and it goes on from the
stage it was in; a run that was stopped is done again only with `--again`.
Plug the laptop in and keep it from sleeping.
