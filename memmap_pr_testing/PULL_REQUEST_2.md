**Title:** MemMapSkimFactory: skims by time period and zone pair, for skims bigger than memory (`memmap_skim_access: flipped`)

**Branch:** `sumitbindra:pr-memmap-flipped` into `ActivitySim:main`

---

This builds on #PR1, which adds the `memmap_skim_access` setting. Until that is
merged, this branch holds its commit too; this pull request's own changes
are the last five commits: the flipped files; skims read whole for lookups
of every zone pair (which made `compute_accessibility` fast again); for
multiprocess runs, the skim files built before the worker processes start;
the flipped files built again when the skims' files are rewritten, as a
feedback loop rewrites them; and, on Windows, a skim file in place never
replaced by another process's copy.
(#PR5, on top of this one, lets the processes of a multiprocess run share
the skims read whole.)

## Summary

The default `NumpyArraySkimFactory` holds every skim in memory. A region's
skims can be much bigger than its population tables: SANDAG's full-scale
skims are 172 GB, which is why it runs on a server with 1 TB of memory.
`MemMapSkimFactory` keeps the skims in a file on disk instead and reads what
each lookup needs. When the file is bigger than the memory the operating
system can keep it in, that becomes slow.

The reason is the file's order. The skim cache file holds one skim after
another, each one origin row after another. A step looks up many skims for
the same zone pairs: a mode choice model reads hundreds for each trip. So a
trip's values sit in as many places in the file, one skim's size apart. Each
of those places is a separate read from disk, and the next step reads them
again.

This pull request adds a third value to `memmap_skim_access`:

```yaml
skim_dict_factory: MemMapSkimFactory
memmap_skim_access: flipped
```

- **The files.** The skims are copied from their OMX files, the first time,
  into a file for each time period (and one for skims without a period).
  Each file holds, for each origin and destination, all of that period's
  skims side by side. A trip's values for a period are then in one place,
  read from disk together. The skim cache file isn't made.
- **Reading ahead.** A step looks up the same zone pairs in skim after skim.
  So the first lookup of a batch of zone pairs in a file asks the operating
  system for all those pairs' pages at once, and the drive reads them
  together instead of one page at a time. Linux and macOS use
  `madvise(MADV_WILLNEED)`, Windows `PrefetchVirtualMemory`. This is a hint:
  the values are the same either way.
- **Skims read whole, for lookups of every zone pair.** Accessibility looks
  up a skim for every destination of a block of origins (and for the
  reversed pairs), and destination sampling for every destination of its
  choosers' zones. From the flipped files, each of those values would bring
  in its zone pair's row of all the period's skims. So such a lookup reads
  the skim whole instead, from the OMX files, and keeps it in the process's
  memory for the next lookups, up to `memmap_whole_skims_mb` (2048 MB by
  default), the most recently used kept. `0` reads such lookups from the
  flipped files.
- **Built before the workers start.** A multiprocess run builds the
  `MemMapSkimFactory`'s files (the flipped files, or the skim cache file
  with `map_once` and `jit`) in the main process before the worker
  processes start. Before, the first steps that read skims built them: if
  those ran in several processes, each worker built all of them at once.
- **Built again when the skims change.** A flipped file's name holds a
  fingerprint of the skims it holds, of the files they're read from, and of
  those files' sizes and modification times. When the OMX files are
  rewritten between runs, as a feedback loop's assignment rewrites them, the
  next run builds new flipped files and deletes the ones built from the
  earlier skims. (The skim cache file of `map_once` and `jit` is used as it
  is once built, as today.)

Results are identical. The default is unchanged: `flipped` is used only when
set. At SANDAG's full scale (160 GB of skims), 10,000 households on a laptop
with 30 GB of memory, the whole model took 1.09 h, against 4.83 h with
`map_once` and 7.03 h with `jit`, reading 48 GB from disk instead of 4.5 to
5.2 TB.

Sharrow loads its skims into shared memory and doesn't use this setting.
We also tried sharrow reading this layout, as a test: it kept sharrow's
speed with a fifth of the memory (see "Sharrow" below).

## Why

Full-scale MTC (1,475 zones, 826 skims, a 7.2 GB skim cache file), 10,000
households, the whole model in one process. Linux, 4 CPUs, 15 GB of memory.
The process was limited to 4 GB with a cgroup limit, which counts the
operating system's file cache too, so the skims couldn't stay in memory
beside the model. Before each run, the skim files' pages were dropped from
the file cache.

| `memmap_skim_access` | Whole run | Read from disk | Own memory, highest |
|---|---|---|---|
| `jit` (1.x today) | 711 s | 220 GB | 1.3 GB |
| `map_once` (#PR1) | 662 s | 200 GB | 1.3 GB |
| `flipped` (this pull request) | **246 s** | **3.2 GB** | 1.7 GB |
| `flipped`, `memmap_whole_skims_mb: 0` | 249 s | 10.9 GB | 1.6 GB |

With the skims in the skim cache file's order, the run read the 7.2 GB file
about 28 times over. With `flipped`, less than half of it, once. The steps
that read the most skims for each row gained the most, in seconds:

| Step | `map_once` | `flipped` |
|---|---|---|
| trip_destination | 262.7 | 72.9 |
| mandatory_tour_scheduling | 86.4 | 25.6 |
| trip_mode_choice | 64.5 | 9.7 |
| tour_mode_choice_simulate | 51.4 | 9.7 |
| compute_accessibility | 2.3 | 3.0 (8.7 with `memmap_whole_skims_mb: 0`) |

The `jit` run is from an earlier day, with 1.x as it is (the same code as
`jit` here); that day the same machine ran `map_once` in 696 s, and
`flipped` before skims were read whole in 315 s. This machine's disk is
fast, so reading 10.9 GB instead of 3.2 cost little here;
on a laptop's SSD at SANDAG's scale, it's what made `compute_accessibility`
slow (below).

With memory to spare (no limit), on the same machine:

| Skims | Whole run | Own memory, highest |
|---|---|---|
| `NumpyArraySkimFactory` (the default) | 320 s, of which 59 s loading the skims | 8.7 GB |
| `MemMapSkimFactory`, `jit` | 319 s | 1.3 GB |
| `MemMapSkimFactory`, `map_once` | 231 s | 1.3 GB |
| `MemMapSkimFactory`, `flipped` | 255 s | 1.7 GB |

`map_once` and `flipped` are from the same day as the runs above; the first
two from the earlier day, when `map_once` took 278 s. With memory to spare,
`flipped` gains nothing and is about 10% slower than `map_once`: the skims
stay in memory after they're first read either way. It's for skims that
don't fit.

SANDAG at full scale (4,947 zones, 1,755 skims, 172 GB as the skim cache
file), 10,000 households, one process, on a Windows 11 laptop with 30 GB
of memory. All runs identical. (For 1.x to fit in memory at all,
they computed disaggregate accessibility's location logsums a block of
choosers at a time, a patch in our test harness, not part of this PR.)

| Skims | Whole run | `compute_accessibility` | The other 51 steps | Read from disk |
|---|---|---|---|---|
| `jit` | 7.03 h | 409 s | 6.9 h | 5,188 GB |
| `map_once` | 4.83 h | 366 s | 4.7 h | 4,459 GB |
| `flipped` | **1.09 h** | 486 s | **0.94 h** | **48 GB** |
| `flipped`, first commit only | 4.77 h | 13,724 s (3.8 h) | 0.95 h | 4,600 GB |

| Step | `map_once` | `flipped` |
|---|---|---|
| trip_destination | 8,929 s | 432 s |
| compute_disaggregate_accessibility | 3,749 s | 2,473 s |
| non_mandatory_tour_scheduling | 1,272 s | 65 s |
| trip_mode_choice | 832 s | 16 s |
| mandatory_tour_scheduling | 669 s | 30 s |
| compute_accessibility | 366 s | 486 s |

The `flipped` run with both commits was made the next day, from the same
flipped files; the others are from the run before.

**`compute_accessibility`** was the one step the first commit made slow:
it reads a few skims for every pair of zones, the order the skim cache file
suits and the flipped files suit worst. Each value brought in its zone
pair's whole row of that period's skims, and with about 20 GB of the
160 GB in memory, each chunk of origins read them again: 3.8 h. The second
commit reads those skims whole: 486 s, near `map_once`'s 366 s, and the
whole run read 48 GB from disk instead of 4,600 GB. On full MTC limited to
2 GB, `compute_accessibility` alone read 363 MB instead of 5.2 GB
(`map_once`: 834 MB).

## What it costs

- **Disk.** The flipped files take as much disk as the skim cache file,
  which isn't made: they're built straight from the OMX files, a block of
  origins at a time. They're kept in the cache directory's
  `flipped_<skim tag>` folder. (Skims in parquet files still go through the
  skim cache file.) When the skims change, the files built from the earlier
  skims are deleted before the new ones are built, so a feedback loop
  doesn't fill the drive.
- **Building them.** Once, the first time: 105 s for full MTC's 826 skims
  (7.2 GB) from its 734 MB OMX file, where the skim cache file takes about
  60 s. SANDAG's 1,755 skims (160 GB) on a laptop's SSD: 25 minutes, where
  the skim cache file took 34. Memory while building: about 2 GB. In a
  multiprocess run, the main process builds them before the worker
  processes start.
- **Memory for skims read whole**: up to `memmap_whole_skims_mb`, 2 GB by
  default, of each process's memory. A skim is zones × zones × 4 bytes:
  8.7 MB at full MTC's 1,475 zones, 98 MB at SANDAG's 4,947. SANDAG's whole
  model read 14 skims whole, 1.3 GB.
- **Memory reported**: as with `map_once`, the pages read stay mapped, so
  memory logs and tools that show resident memory or the working set count
  them.

## Sharrow

With `sharrow` on, 1.x loads its skims its own way, into shared memory, and
this setting isn't used. We compared the two on the machine above:
full-scale MTC, 10,000 households, one thread per process, the same day,
one run at a time. "Memory held" is the processes' own memory (pages that
forked worker processes share counted once) plus shared memory; the pages of
memory-mapped skim files aren't counted, since the operating system can drop
them. "Limited to 4 GB" is the cgroup limit above. The machine was faster
that day than on the days of the tables above (`flipped`, with memory to
spare: 209 s, against 255 s).

| One process | Whole run | Memory held | Limited to 4 GB |
|---|---|---|---|
| `NumpyArraySkimFactory` (the default) | 215 s | 8.4 GB | can't: its skims are 7.2 GB |
| `flipped` | 209 s | 1.5 GB | 217 s |
| `flipped`, with #PR4 | 183 s | 1.5 GB | 202 s |
| sharrow | 129 s | 7.8 GB | stopped after 9 s, out of memory |
| sharrow, reading this layout (a test) | 134 s | 1.6 GB | 158 s |

| Two processes (`configs_mp`) | Whole run | Memory held | Limited to 4 GB |
|---|---|---|---|
| `NumpyArraySkimFactory` | 200 s | 9.1 GB | can't |
| `flipped`, with #PR4 | 171 s | 2.0 GB | 160 s |
| sharrow | 141 s | 8.3 GB | can't: its skims alone are 6.4 GB |
| sharrow, reading this layout | 140 s | 2.3 GB | 202 s |

"With #PR4" is the branch with all the pull requests (#PR3 doesn't apply to
MTC, and #PR5's default is this pull request's behaviour). Every `flipped`
run gave results identical to `NumpyArraySkimFactory`'s. Sharrow's results
differ a little from 1.x's without it, as they do today (a few choices out of
tens of thousands; logsums by about 1e-7 in most rows); sharrow reading this
layout gave results identical to sharrow's.

**Sharrow reading this layout** is a test, not part of this pull request: a
patch of about 100 lines in our test harness (we can share it), wrapping
`skim_dataset._finalize_skim_dataset`. It writes sharrow's skims once to one
file of (origin, destination, time period, skim), so that a zone pair's
skims for every period sit side by side, and the 10 skims read for every
zone pair (the ones this pull request reads whole) to files of their own.
Sharrow then gets read-only numpy views of those files instead of copies in
shared memory. Sharrow and the model's expressions are unchanged; numba
compiled the flows once more, for the views' layout. It kept sharrow's speed
at this pull request's memory, and ran limited to 4 GB, which sharrow can't.

What a version of it in 1.x would take, from the test:

- a setting, instead of the patch;
- the file built a block of origins at a time, as the flipped files are (the
  test wrote it a skim at a time: 19 minutes);
- land-use zones in another order than the skims'. MTC's are the skims'
  first 1,454 of 1,475, so a slice of the views kept them views; sharrow's
  own realignment (a reindex) copies every skim into memory;
- the skims read whole chosen as this pull request chooses them (the test
  was given them);
- reading ahead. Limited to 4 GB in two processes, sharrow read 64 GB from
  disk where `flipped` read 3.1 GB: its compiled code touches the pages one
  at a time, and the kernel reads 128 KB around each, where this pull
  request asks for a batch's pages at once (`MADV_WILLNEED`). With
  `MADV_RANDOM` on the file, sharrow in one process read 3.4 GB instead of
  19.5 GB, but took 171 s instead of 158 s. Asking for a batch's pages
  before sharrow runs its compiled code would need a hook in sharrow.

Sharrow's first run, compiling its flows, needs more memory than this: up
to 9.7 GB here, for the compiler.

1.x also has a memory-mapped option for sharrow's skims
(`taz_skims.backend`), but the settings model drops it (`TAZ_Settings` has
no `backend` field). Patched in, sharrow ran limited to 4 GB but read 765 GB
from disk in 26 minutes, and was stopped at the 10th of 34 steps: those
arrays hold one skim after another, the order this pull request moves away
from.

## Changes

- `activitysim/core/flipped_skims.py` (new): the files' layout, how they're
  built (from the OMX files, a block of origins at a time in whole stored
  chunks; from the skim cache file for skims in parquet files), the lookups
  (indexed as the skim cache's array is, with numpy's rules), the
  read-ahead, and the skims read whole for lookups of every zone pair. A
  file's name holds a fingerprint of the skims it holds and of the files
  they're read from (paths, sizes, modification times); the files built
  from those files' earlier versions are deleted. A file is written under a
  temporary name, then given its name; on Windows (`os.rename`, not
  `os.replace`) a file already in place is never replaced, and opening or
  renaming a file that's refused for a moment (`PermissionError`) is tried
  again, for up to 30 seconds. A temporary file that can't be deleted is
  left, with a warning, instead of stopping the run.
- `activitysim/core/skim_dict_factory.py`: `get_skim_data` returns the
  flipped skims when `memmap_skim_access: flipped`. The OMX files are opened
  only if a flipped file has to be built; the skim cache file is built and
  read only then, and only for skims in parquet files; it's built again
  when the parquet files change (the fingerprint of the files it was built
  from is kept beside it, in `cached_<skim tag>.mmap.version`).
  `build_skim_files`
  (a no-op for the other factories) builds the flipped files or the skim
  cache file, if they aren't built yet.
- `activitysim/core/los.py` and `activitysim/core/mp_tasks.py`:
  `Network_LOS.build_skim_files`, called by a multiprocess run's main
  process before the worker processes start.
- `activitysim/core/configuration/network.py`: `flipped` added to
  `memmap_skim_access`, with its description; `memmap_whole_skims_mb`.
- `activitysim/core/test/test_flipped_skims.py` (new): lookups of one skim,
  of a skim for each row, with positions below zero and past the end,
  against numpy's indexing of the same array; the files reused when built;
  files built from two OMX files (float64, in chunks of 3 origins, built in
  blocks with a part block at the end) against the values the skim cache
  file would hold; which batches of zone pairs count as full blocks; skims
  read whole, kept up to the memory given, the least recently used pushed
  out, but never one the same batch read whole; flipped files built only
  when missing, the same files `FlippedSkims` builds; files built from an
  earlier version of the same skim files deleted, another model's files in
  the same folder kept, and one another process deleted meanwhile passed
  over without a warning; a file another process built meanwhile kept,
  however giving a file its name is refused; on Windows, the first file put
  in place kept when a second process gives its file the same name, a
  refused open tried again (and raised after 30 seconds, or at once
  elsewhere), and a temporary file that can't be deleted left.
- `activitysim/core/test/test_los.py`: `test_one_zone_memmap_skims` also
  for `flipped`, from OMX and from parquet skims, against
  `NumpyArraySkimFactory`'s values; it checks the skim cache file is made
  only for the parquet skims, that the flipped files are used as they are
  once built, and that the skims it looks up for every zone pair are read
  whole, into this process's memory. `test_memmap_build_skim_files`: the main process's
  `build_skim_files` builds the flipped files (or the skim cache file), and
  a worker's `load_data` then uses them as they are.
  `test_flipped_skims_when_skims_change`: the skim file (OMX, and parquet)
  rewritten between two builds, with one skim's values doubled, gives new
  flipped files, the earlier ones deleted, and lookups read the new values;
  the same skim files twice give the same files.
- `docs/dev-guide/changes.md`: an entry under Upcoming Changes.

## Testing

- ActivitySim's CI checks, in the environment its workflow makes
  (`uv sync --locked`, Python 3.12): `black --check`, and pytest of
  `activitysim.core`, `activitysim.abm.models`, `activitysim.abm.test`,
  `activitysim.cli` and the tests under `test/`: all passed, after each
  commit.
- `test_los.py`, `test_skim.py` and `test_flipped_skims.py`: 40 passed. The
  new tests fail if a lookup through the flipped files returns a wrong value,
  and, without the fourth commit, if rewritten skim files leave the flipped
  files as they were. The three files also passed with a pytest plugin of
  our test harness that makes deleting or replacing a file another process
  has mapped fail, as on Windows, and, after the fifth commit, with one that
  takes the code's Windows branch and makes `os.rename` refuse a name that's
  taken, as on Windows. On Windows 11, `test_flipped_skims.py` with the fifth
  commit's code (and #PR5's) passed.
- Whole models with `flipped`, each compared table by table and column by
  column with the same model run with `NumpyArraySkimFactory`, with each
  commit. All identical:

  | Example | Households | Runs |
  |---|---|---|
  | full-scale MTC | 10,000 | with memory to spare, and limited to 4 GB; with the files built from the OMX file during the run (74 s) |
  | `prototype_arc` | 2,000 | |
  | `production_semcog` (two zones) | 2,000 | |
  | `prototype_mtc` in two processes (`configs_mp`) | all | |
  | SANDAG's example data (two zones) | 2,000 | |

  With the third commit, MTC in two processes built its flipped files in
  the main process, before the worker processes started.
- A feedback loop, with the fourth commit: `prototype_mtc` in two
  processes (`configs_mp`) with `flipped`, run three times from one cache
  folder: as it is; after the OMX file's modification time moved on, as if
  assignment had rewritten it (the main process deleted the six flipped
  files and built them again); and after `DIST` and `SOV_TIME__AM` were
  scaled by 1.1 in the file. Each run identical to the same model with
  `NumpyArraySkimFactory` on the same skims; the third differs from the
  first in 7 tables, so the new skims were read.
- SANDAG's example data in two processes (`settings_mp.yaml`'s steps), with
  the third commit and no files built yet: the main process built the six
  flipped files (18 s) before the worker processes started, and the
  workers used them as they were; every table identical to the same run
  before the third commit. (SANDAG's
  results in several processes aren't exactly its results in one: its
  `adjust_auto_operating_cost` scales the operating costs by an average
  each process takes over its own households.)
- Windows 11 (Python 3.13), with the first commit: the three test files,
  27 passed; SANDAG's example data (two zones, 2,000 households) with
  `flipped` identical to skims in memory; SANDAG's full-scale flipped files
  built from the OMX files (24 minutes), and its whole model at full scale
  with `flipped`, `map_once` and `jit`, identical (above). With the second
  commit: the three test files, 29 passed; SANDAG's example data identical
  to skims in memory; SANDAG's whole model at full scale with `flipped`,
  1.09 h, identical to `map_once`. With the third commit (tested together
  with #PR5's change, in a branch with all the pull requests): the skim
  tests passed; SANDAG's whole model at full scale with `flipped`, in one
  process and with 1.x's multiprocessing in three (0.98 h and 0.82 h, the
  flipped files built already), identical to the runs before it.

## For reviewers

- **Which skims go together.** A file per time period, from the `__` in the
  OMX keys (`SOV_TIME__AM`). Skims are looked up by period, so a lookup's
  skims are in one file. Any grouping gives the same values.
- **Every skim goes in the files**, as in the skim cache file.
- **Skims read whole.** A batch of zone pairs is a full block when it has at
  least as many pairs as zones and its distinct pairs fill at least half of
  (its origins × its destinations): two bincounts and a bitmap, once per
  batch (the last 16 are remembered). The skims read whole are kept least
  recently used first. A batch never pushes out a skim it has read whole
  itself, so past the memory given it reads the rest from the flipped files.
  A skim is read whole from where the flipped files are built from, cast the
  same way, so its values are the files' values.
- **The read-ahead** knows a batch of zone pairs by a short fingerprint of
  them, and remembers the last 16 batches for each file. A mistaken match
  only leaves the pages to be read as they're touched.
- **The values** are read from the OMX files as the skim cache file reads
  them (`omx_file[key]`, assigned to the skims' dtype). On full MTC, each of
  the six files built from the OMX file is byte for byte the same as the
  file built from the skim cache file.
- **When the skims change.** A file is named
  `<period>-<what it holds>-<version>.npy`. "What it holds" is a
  fingerprint of the skims' type, the zones, the skims' names and the paths
  of the files they're read from, so a model with other skims, or skims from
  other files, builds files of its own. "Version" is a fingerprint of those
  files' sizes and modification times, as a feedback loop's assignment
  changes them: the next run builds new files, and first deletes the ones
  with the same "what it holds" and another version (on Windows, a file
  another process has mapped can't be deleted: it's left, with a warning,
  for a later run; one another process has deleted meanwhile is passed
  over). The version comes from the files' sizes and modification
  times, not their contents: reading every skim to check would cost what
  building the files does. A skim file restored with its old modification
  time would be missed. Skims in parquet files go through the skim cache
  file, which is now built again when the parquet files' version differs
  from the one it was built from. The skim cache file of `map_once` and
  `jit` is still used as it is once built, as 1.x uses it today.
- **Several processes.** Each maps the files. A multiprocess run's main
  process builds them first (`Network_LOS.build_skim_files`, from
  `run_multiprocess`, beside the shared buffers it allocates for the other
  skim factories). If two processes build the same file at once all the
  same (two runs with one cache directory), each writes it under its own
  temporary name, and the first one put in place is kept. On Windows the
  others are never put in place over it: `os.replace` would succeed while no
  process has the file mapped yet, and while it replaces the file, a process
  opening it is refused (`PermissionError: [Errno 13] Permission denied`).
  #PR5's files of skims read whole, which a multiprocess run's workers often
  write at once, stopped a 16-process run of TransLink's model that way. The
  fifth commit adds this safeguard, and #PR5 writes and opens its files with
  the same code. Opening is also
  tried again if refused, for up to 30 seconds, since a new file can be held
  for a moment as it's renamed, or by an antivirus scanner reading it. On
  Linux and macOS, `os.replace` is kept: a process that has the file open
  keeps the one it opened.
