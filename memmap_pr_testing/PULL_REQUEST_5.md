# Pull request 5

**Title:** Flipped skims: skims read whole can be shared by the processes (`memmap_whole_skims: shared`)

**Branch:** `sumitbindra:pr-memmap-shared-whole-skims` into `ActivitySim:main`

---

This builds on #PR2 (`memmap_skim_access: flipped`), which builds on #PR1.
Until those are merged, this branch holds their commits too. This pull
request's own changes are three commits: "Flipped skims: skims read whole
can be shared by the processes", "Shared skims read whole: write new files
when the skim files are rewritten" and "Shared skims read whole: worker
processes writing the same skim's file at once". The two merges between
them bring in #PR2's last two commits, which the second and third build on.
It's separate so that it can be
taken or left on its own: it changes no result, it's off by default, and
on the machine we could test it on at full scale it made no difference
(below).

## Summary

With `memmap_skim_access: flipped` (#PR2), a lookup of a skim for every
zone pair of a block of origins (accessibility; sampling from every
destination) reads the skim whole, from the OMX files, and each process
keeps its own copy, up to `memmap_whole_skims_mb` (2 GB by default). A
multiprocess run holds those skims once in each process, and reads each
from the OMX files once in each process.

This pull request adds a setting to keep them once for all the processes:

```yaml
skim_dict_factory: MemMapSkimFactory
memmap_skim_access: flipped
memmap_whole_skims: shared
```

- **`private`** (the default): in each process's own memory, as before.
- **`shared`**: a skim read whole is written, the first time, to a file of
  its own in the flipped files' `whole` folder, and every process maps it.
  The operating system keeps one copy for all the processes. Later runs
  use the files as they are, until the skims' OMX files are rewritten (as a
  feedback loop rewrites them): then new files are written, and the earlier
  ones deleted, as #PR2 does for the flipped files. A file is written only
  while 10 GB of the
  drive stays free; past that, skims are kept as `private` keeps them.

Results are the same either way.

## Why

A skim is zones × zones × 4 bytes: 98 MB at SANDAG's 4,947 zones. SANDAG's
whole model at full scale read 14 skims whole, 1.3 GB. Kept in each
process, that is 1.3 GB per process that reads them: SANDAG's
`settings_mp.yaml` asks for 10 accessibility processes, up to 13 GB of
copies, where `shared` keeps 1.3 GB. (That's arithmetic from the sizes,
not a measurement: we haven't had a machine that runs SANDAG in 10
processes.)

**What we measured.** SANDAG at full scale (4,947 zones, 160 GB of
flipped files), 10,000 households, on a Windows 11 laptop with 30 GB of
memory, with `flipped` skims and all the pull requests combined:

| Run | Whole run | Steps' time | Own memory, highest | Disk read |
|---|---|---|---|---|
| 3 processes, `shared` | 0.82 h | 2,863 s | 7.3 GB (write_trip_matrices) | 76 GB |
| 3 processes, `private` | 0.82 h | 2,848 s | 7.3 GB (write_trip_matrices) | 74 GB |
| 1 process, `shared` | 0.98 h | 3,512 s | 14.2 GB (compute_disaggregate_accessibility) | 49 GB |
| 1 process, `private` | 0.98 h | 3,511 s | 14.3 GB (compute_disaggregate_accessibility) | 47 GB |

Identical results, and every step within the laptop's run-to-run noise.
There was little to share here: the 14 skims are most likely
`compute_accessibility`'s, whose workers run after disaggregate
accessibility's, not beside them; and what limits the laptop to 3 processes is disaggregate accessibility's
own tables (14 GB in one process), not skims. With 4 processes, the run
stopped for memory at the start of disaggregate accessibility, with
`shared` as with `private`.

So this is for runs in many processes, at many zones, on machines where
memory is tight. If that isn't a case worth a setting, this pull request
can be closed without affecting #PR2.

## What it costs

- **Disk**, with `shared`: a file for each skim read whole, zones × zones
  × 4 bytes (8.7 MB at full MTC's 1,475 zones, 98 MB at SANDAG's 4,947).
  At SANDAG's full scale, 14 files, 1.3 GB. They're kept in the cache
  directory with the flipped files, and, like them, are written again when
  the skims' files are rewritten, the earlier ones deleted.
- **Memory reported**: the files' pages a process has read stay mapped, so
  memory logs and tools that show resident memory or the working set count
  them in each process that maps them, though the operating system holds
  them once.
- **Code**: 192 lines added and 49 removed in `flipped_skims.py`: the
  shared files' writing and mapping, and a `MappedFile` class the flipped
  files now share with them.

## Changes

- `activitysim/core/flipped_skims.py`: with `shared`, a skim read whole
  is written to a `.npy` file of its own and mapped. It's written and
  opened as #PR2 writes and opens the flipped files: under a temporary
  name, then given its name, a file another process has put in place
  meanwhile kept and used (on Windows never replaced: `os.rename`, not
  `os.replace`); on Windows, an open or rename refused for a moment
  (`PermissionError`) tried again for up to 30 seconds; a temporary file
  that can't be deleted left, with a warning. The flipped files and these files share a
  `MappedFile` class for the mapping and the read-ahead. A file's name
  holds the fingerprint and version #PR2 gives the flipped files; the file
  from an earlier version of the skim's OMX file is deleted.
- `activitysim/core/skim_dict_factory.py`: passes `memmap_whole_skims` to
  the flipped skims.
- `activitysim/core/configuration/network.py`: `memmap_whole_skims`
  (`private` or `shared`, `private` by default), with its description.
- `activitysim/core/test/test_flipped_skims.py`: skims read whole into
  files of their own, mapped, and used as they are by a second reader;
  kept in memory when the drive has no room for their files; on Windows, a
  skim's file another process put in place while this one wrote its own
  kept and mapped, with no temporary file left
  (`test_shared_whole_skim_written_meanwhile`); a value other than
  `private` or `shared` refused. `test_shared_whole_skims_when_skims_change`:
  one of two OMX files rewritten between runs, with its skims' values
  doubled, gives new files for its skims only (read whole, and flipped),
  the earlier ones deleted, and the new values.
- `activitysim/core/test/test_los.py`: `test_one_zone_memmap_skims` also
  with `shared`, from OMX and from parquet skims, against
  `NumpyArraySkimFactory`'s values; it checks that the skims it looks up
  for every zone pair are read whole into files of their own.
- `docs/dev-guide/changes.md`: an entry under Upcoming Changes.

## Testing

- ActivitySim's CI checks, in the environment its workflow makes
  (`uv sync --locked`, Python 3.12): `black --check`, and pytest of
  `activitysim.core`, `activitysim.abm.models`, `activitysim.abm.test`,
  `activitysim.cli` and the tests under `test/`: all passed.
- `test_los.py`, `test_skim.py` and `test_flipped_skims.py`: 45 passed,
  also with the pytest plugin of our test harness that makes deleting or
  replacing a mapped file fail, as on Windows, and with one that takes the
  code's Windows branch (`os.rename` refusing a name that's taken). Without
  the second commit, `test_shared_whole_skims_when_skims_change` fails: 28
  of the 70 values looked up were the earlier skims'. Without the third,
  `test_shared_whole_skim_written_meanwhile` fails: the other process's
  file is replaced.
- On Windows 11, `test_flipped_skims.py` with the third commit's code: 15
  passed.
- Whole models with `flipped`, with `shared` and with the default, each
  compared table by table and column by column with the same model run
  with `NumpyArraySkimFactory`. All identical:

  | Example | Households | Files of skims read whole (`shared`) |
  |---|---|---|
  | `prototype_arc` | 2,000 | 711 |
  | `production_semcog` (two zones) | 2,000 | 1,207 |
  | `prototype_mtc` in two processes (`configs_mp`) | all | 751, each process mapping the files the other had written |

- A feedback loop, with the second commit: `prototype_mtc` in two
  processes (`configs_mp`) with `shared`, run three times from one cache
  folder: as it is (751 files of skims read whole); after the OMX file's
  modification time moved on, as if assignment had rewritten it; and after
  `DIST` and `SOV_TIME__AM` were scaled by 1.1 in the file. In each of the
  later runs, the processes deleted the 751 earlier files and the 6 earlier
  flipped files and wrote new ones, with no warning, and the folders held
  only the new ones. Each run identical to the same model with
  `NumpyArraySkimFactory` on the same skims.
- SANDAG's example data (two zones, 2,000 households) with `shared`, in one
  process (identical to skims in memory) and in two (identical to the same
  run with `private`): 236 files of skims read whole.
- SANDAG at full scale on the Windows 11 laptop, as above: the skim tests
  passed, and the runs with `shared` were identical to those with
  `private`.
- `memmap_pr_testing/windows_race_check.py` in our testing branch: 16
  processes, released together, write and map the same 100 skims' files
  with this code, as a run's workers do. On Windows 11, before the third
  commit, 13 of the 1,600 opens were refused (`PermissionError`), the
  error that stopped TransLink's run; with it, none were, and none had to
  be tried again. On Linux, each skim's file was written by 5 or 6
  processes, with no errors before or after the third commit, as expected:
  Linux doesn't refuse opening a file being replaced.

## For reviewers

- **The files** are plain `.npy` files, named by the skim's OMX key, a
  fingerprint of its key, type, zones and OMX file's path, so a model with
  other skims writes files of its own, and a version: a fingerprint of the
  OMX file's size and modification time, as #PR2 names the flipped files.
  Each holds the skim as `private` would keep it:
  read from where the flipped files are built from, cast the same way.
- **A process keeps every file it has used mapped** (mapping costs address
  space, not memory) and asks for the file's pages once for each batch of
  zone pairs, as #PR2 does for the flipped files.
- **Processes writing the same file at once** each write it under their
  own temporary name, and the first one put in place is kept. A
  multiprocess run's workers go through a step at about the same pace, so
  this is common: in a 16-process run of TransLink's model, each skim's file
  was written by 6 or 7 processes. On Windows, the others' files are never
  put in place over it. `os.replace` would succeed while no process has the
  file mapped yet, and while it replaces the file, a process opening it is
  refused (`PermissionError: [Errno 13] Permission denied`). The second
  commit's version did that, and it stopped that run after 20 minutes in
  `mandatory_tour_scheduling`. Opening is also tried again if refused, for
  up to 30 seconds, since the new file can be held for a moment as it's
  renamed, or by an antivirus scanner reading it. On Linux and macOS,
  `os.replace` is kept: a process that has the file open keeps the one it
  opened. The code for this is #PR2's (its last commit), shared by both
  kinds of file; the third commit here only uses it.
- **The 10 GB floor** is checked before each file is written
  (`shutil.disk_usage`). Below it, the skim is kept in the process's
  memory, as `private` keeps it, so a full drive slows nothing and fails
  nothing.
