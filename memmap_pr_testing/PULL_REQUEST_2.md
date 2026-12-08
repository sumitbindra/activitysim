**Title:** MemMapSkimFactory: skims by time period and zone pair, for skims bigger than memory (`memmap_skim_access: flipped`)

---

This builds on #PR1, which adds the `memmap_skim_access` setting. Until that is
merged, this branch holds its commit too; this pull request's own changes
are the last four commits: the flipped files; skims read whole for lookups
of every zone pair (which made `compute_accessibility` fast again); for
multiprocess runs, those skims kept in files every process shares, and the
files built before the worker processes start; and a fix to one of the
third commit's tests, which deleted a file it had mapped (Windows refuses
that).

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
  the skim whole instead, from the OMX files, and keeps it for the next
  lookups (`memmap_whole_skims`, below).
- **Several processes share them.** By default (`memmap_whole_skims:
  shared`) a skim read whole is written, the first time, to a file of its
  own beside the flipped files, and every process maps it: the operating
  system keeps one copy for all the processes of a multiprocess run, and
  later runs use the files as they are. `private` keeps it in each
  process's own memory instead, up to `memmap_whole_skims_mb` (2048 MB by
  default), and `none` reads such lookups from the flipped files.
- **Built before the workers start.** A multiprocess run builds the
  `MemMapSkimFactory`'s files (the flipped files, or the skim cache file
  with `map_once` and `jit`) in the main process before the worker
  processes start. Before, the first steps that read skims built them: if
  those ran in several processes, each worker built all of them at once.

Results are identical. The default is unchanged: `flipped` is used only when
set. At SANDAG's full scale (160 GB of skims), 10,000 households on a laptop
with 30 GB of memory, the whole model took 1.09 h, against 4.83 h with
`map_once` and 7.03 h with `jit`, reading 48 GB from disk instead of 4.5 to
5.2 TB.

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
  skim cache file.)
- **Building them.** Once, the first time: 105 s for full MTC's 826 skims
  (7.2 GB) from its 734 MB OMX file, where the skim cache file takes about
  60 s. SANDAG's 1,755 skims (160 GB) on a laptop's SSD: 25 minutes, where
  the skim cache file took 34. Memory while building: about 2 GB.
- **Disk for skims read whole** (`shared`, the default): a file for each
  skim read whole, zones × zones × 4 bytes: 8.7 MB at full MTC's 1,475
  zones, 98 MB at SANDAG's 4,947. A file is written only while 10 GB of the
  drive stays free; past that, skims are kept in each process's memory, as
  `private` keeps them. With `private`: up to `memmap_whole_skims_mb`, 2 GB
  by default, of each process's memory.
- **Memory reported**: as with `map_once`, the pages read stay mapped, so
  memory logs and tools that show resident memory or the working set count
  them.

## Changes

- `activitysim/core/flipped_skims.py` (new): the files' layout, how they're
  built (from the OMX files, a block of origins at a time in whole stored
  chunks; from the skim cache file for skims in parquet files), the lookups
  (indexed as the skim cache's array is, with numpy's rules), the
  read-ahead, and the skims read whole for lookups of every zone pair.
- `activitysim/core/skim_dict_factory.py`: `get_skim_data` returns the
  flipped skims when `memmap_skim_access: flipped`. The OMX files are opened
  only if a flipped file has to be built; the skim cache file is built and
  read only then, and only for skims in parquet files. `build_skim_files`
  (a no-op for the other factories) builds the flipped files or the skim
  cache file, if they aren't built yet.
- `activitysim/core/los.py` and `activitysim/core/mp_tasks.py`:
  `Network_LOS.build_skim_files`, called by a multiprocess run's main
  process before the worker processes start.
- `activitysim/core/configuration/network.py`: `flipped` added to
  `memmap_skim_access`, with its description; `memmap_whole_skims` and
  `memmap_whole_skims_mb`.
- `activitysim/core/test/test_flipped_skims.py` (new): lookups of one skim,
  of a skim for each row, with positions below zero and past the end,
  against numpy's indexing of the same array; the files reused when built;
  files built from two OMX files (float64, in chunks of 3 origins, built in
  blocks with a part block at the end) against the values the skim cache
  file would hold; which batches of zone pairs count as full blocks; skims
  read whole, kept up to the memory given, the least recently used pushed
  out, but never one the same batch read whole (`private`); in files of
  their own, mapped, and used as they are by a second reader (`shared`);
  kept in memory when the drive has no room for their files; a file another
  process has written meanwhile kept; flipped files built only when
  missing.
- `activitysim/core/test/test_los.py`: `test_one_zone_memmap_skims` also
  for `flipped`, from OMX and from parquet skims, against
  `NumpyArraySkimFactory`'s values; it checks the skim cache file is made
  only for the parquet skims, that the flipped files are used as they are
  once built, and that the skims it looks up for every zone pair are read
  whole, into files of their own (`shared`) or this process's memory
  (`private`). `test_memmap_build_skim_files`: the main process's
  `build_skim_files` builds the flipped files (or the skim cache file), and
  a worker's `load_data` then uses them as they are.
- `docs/dev-guide/changes.md`: an entry under Upcoming Changes.

## Testing

- ActivitySim's CI checks, in the environment its workflow makes
  (`uv sync --locked`, Python 3.12): `black --check`, and pytest of
  `activitysim.core`, `activitysim.abm.models`, `activitysim.abm.test`,
  `activitysim.cli` and the tests under `test/`: all passed, after each
  commit.
- `test_los.py`, `test_skim.py` and `test_flipped_skims.py`: 36 passed. The
  new tests fail if a lookup through the flipped files returns a wrong value.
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

  With the third commit (`memmap_whole_skims: shared`, the default) the
  skims read whole went to files of their own: ARC 711, SEMCOG 1,207, MTC in
  two processes 751 (each process mapping the files the other had
  written), SANDAG 236.
- SANDAG's example data in two processes (`settings_mp.yaml`'s steps), with
  the third commit: the main process built the six flipped files (24 s)
  before the worker processes started, and the workers used them as they
  were; every table identical to the same run before it, when each worker
  kept its own copies of the skims read whole. (SANDAG's results in several
  processes aren't exactly its results in one: its
  `adjust_auto_operating_cost` scales the operating costs by an average
  each process takes over its own households.)
- Windows 11 (Python 3.13), with the first commit: the three test files,
  27 passed; SANDAG's example data (two zones, 2,000 households) with
  `flipped` identical to skims in memory; SANDAG's full-scale flipped files
  built from the OMX files (24 minutes), and its whole model at full scale
  with `flipped`, `map_once` and `jit`, identical (above). With the second
  commit: the three test files, 29 passed; SANDAG's example data identical
  to skims in memory; SANDAG's whole model at full scale with `flipped`,
  1.09 h, identical to `map_once`.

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
- **When the skims change**, the flipped files have to be deleted, as the
  skim cache file has to be today: neither is checked against the OMX
  files. Each file's name holds a fingerprint of the skims it
  holds, so a model with other skims builds files of its own.
- **Several processes.** Each maps the files. If two processes build the same
  file at once, each writes it under its own temporary name and one is kept
  (on Windows, a file another process has mapped can't be replaced: the
  second one is dropped). The same goes for the files of skims read whole.
- **Skims read whole, shared.** Each is a plain `.npy` file named by the
  skim's OMX key and a fingerprint of its key, type and zones. A process
  keeps every one it has used mapped (mapping costs address space, not
  memory), and asks for the file's pages once for each batch of zone pairs,
  as for the flipped files.
