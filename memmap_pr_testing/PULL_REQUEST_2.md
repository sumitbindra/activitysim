**Title:** MemMapSkimFactory: skims by time period and zone pair, for skims bigger than memory (`memmap_skim_access: flipped`)

---

This builds on #PR1, which adds the `memmap_skim_access` setting. Until that is
merged, this branch holds its commit too; this pull request's own change is
the last commit.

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

Results are identical. The default is unchanged: `flipped` is used only when
set.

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
| `map_once` (#PR1) | 696 s | 199 GB | 1.3 GB |
| `flipped` (this pull request) | **315 s** | **10.9 GB** | 1.5 GB |

With the skims in the skim cache file's order, the run read the 7.2 GB file
about 28 times over. With `flipped`, about one and a half times. The steps
that read the most skims for each row gained the most, in seconds:

| Step | `map_once` | `flipped` |
|---|---|---|
| trip_destination | 313.6 | 94.2 |
| trip_mode_choice | 77.9 | 12.2 |
| mandatory_tour_scheduling | 74.2 | 31.7 |
| tour_mode_choice_simulate | 62.0 | 9.8 |
| compute_accessibility | 3.0 | 11.6 |

The `jit` run is from earlier, the same day, with 1.x as it is (the same code
as `jit` here).

With memory to spare (no limit), on the same machine:

| Skims | Whole run | Own memory, highest |
|---|---|---|
| `NumpyArraySkimFactory` (the default) | 320 s, of which 59 s loading the skims | 8.7 GB |
| `MemMapSkimFactory`, `jit` | 319 s | 1.3 GB |
| `MemMapSkimFactory`, `map_once` | 278 s | 1.3 GB |
| `MemMapSkimFactory`, `flipped` | 297 s | 1.6 GB |

With memory to spare, `flipped` gains nothing: the skims stay in memory
after they're first read either way. It's for skims that don't fit.

SANDAG at full scale (4,947 zones, 1,755 skims, 172 GB as the skim cache
file), 10,000 households, one process, on a Windows 11 laptop with 30 GB
of memory. All three runs identical. (For 1.x to fit in memory at all,
they computed disaggregate accessibility's location logsums a block of
choosers at a time, a patch in our test harness, not part of this PR.)

| Skims | Whole run | `compute_accessibility` | The other 51 steps |
|---|---|---|---|
| `jit` | 7.03 h | 409 s | 6.9 h |
| `map_once` | 4.83 h | 366 s | 4.7 h |
| `flipped` | 4.77 h | **13,724 s (3.8 h)** | **0.95 h** |

| Step | `map_once` | `flipped` |
|---|---|---|
| trip_destination | 8,929 s | 434 s |
| non_mandatory_tour_scheduling | 1,272 s | 64 s |
| trip_mode_choice | 832 s | 16 s |
| mandatory_tour_scheduling | 669 s | 30 s |
| compute_disaggregate_accessibility | 3,749 s | 2,475 s |
| compute_accessibility | 366 s | 13,724 s |

**Open issue: `compute_accessibility`.** It reads a few skims for every
pair of zones, the order the skim cache file suits and `flipped` suits
worst: each value brings in its zone pair's whole row of that period's
skims, and with about 20 GB of the 160 GB in memory, each chunk of origins
reads them again. Every other step is as fast or much faster.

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
- **Steps that read a few skims for every zone pair** are slower this way.
  `compute_accessibility` took 6.4 s instead of 2 s on full MTC, because
  each skim's values are now spread across the files.
- **Memory reported**: as with `map_once`, the pages read stay mapped, so
  memory logs and tools that show resident memory or the working set count
  them.

## Changes

- `activitysim/core/flipped_skims.py` (new): the files' layout, how they're
  built (from the OMX files, a block of origins at a time in whole stored
  chunks; from the skim cache file for skims in parquet files), the lookups
  (indexed as the skim cache's array is, with numpy's rules) and the
  read-ahead.
- `activitysim/core/skim_dict_factory.py`: `get_skim_data` returns the
  flipped skims when `memmap_skim_access: flipped`. The OMX files are opened
  only if a flipped file has to be built; the skim cache file is built and
  read only then, and only for skims in parquet files.
- `activitysim/core/configuration/network.py`: `flipped` added to
  `memmap_skim_access`, with its description.
- `activitysim/core/test/test_flipped_skims.py` (new): lookups of one skim,
  of a skim for each row, with positions below zero and past the end,
  against numpy's indexing of the same array; the files reused when built;
  files built from two OMX files (float64, in chunks of 3 origins, built in
  blocks with a part block at the end) against the values the skim cache
  file would hold.
- `activitysim/core/test/test_los.py`: `test_one_zone_memmap_skims` also
  for `flipped`, from OMX and from parquet skims, against
  `NumpyArraySkimFactory`'s values; it checks the skim cache file is made
  only for the parquet skims, and that the flipped files are used as they
  are once built.
- `docs/dev-guide/changes.md`: an entry under Upcoming Changes.

## Testing

- ActivitySim's CI checks, run as its workflow runs them (`uv sync --locked`,
  Python 3.12): `black --check`, and pytest of `activitysim.core`,
  `activitysim.abm.models`, `activitysim.abm.test`, `activitysim.cli` and
  the tests under `test/`: all passed.
- `test_los.py`, `test_skim.py` and `test_flipped_skims.py`: 27 passed. The
  new tests fail if a lookup through the flipped files returns a wrong value.
- Whole models with `flipped`, each compared table by table and column by
  column with the same model run with `NumpyArraySkimFactory`. All
  identical:

  | Example | Households | Runs |
  |---|---|---|
  | full-scale MTC | 10,000 | with memory to spare, and limited to 4 GB; with the files built from the OMX file during the run (74 s) |
  | `prototype_arc` | 2,000 | |
  | `production_semcog` (two zones) | 2,000 | |
  | `prototype_mtc` in two processes (`configs_mp`) | all | |

- Windows 11 (Python 3.13): the three test files, 27 passed; SANDAG's
  example data (two zones, 2,000 households) with `flipped` identical to
  skims in memory; SANDAG's full-scale flipped files built from the OMX
  files (24 minutes), and its whole model at full scale with `flipped`,
  `map_once` and `jit`, identical (above).

## For reviewers

- **Which skims go together.** A file per time period, from the `__` in the
  OMX keys (`SOV_TIME__AM`). Skims are looked up by period, so a lookup's
  skims are in one file. Any grouping gives the same values.
- **Every skim goes in the files**, as in the skim cache file.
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
  file at once, each writes it under its own temporary name and one is kept.
