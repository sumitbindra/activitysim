# Experiment: holding and looking up skims (full MTC zones)

The first experiment with the swappable pieces. On full MTC zones (1,475
zones, 826 skims, 7.2 GB; 10,000 households; see [mtc_full.md](mtc_full.md)),
skims are the largest part of asim_core's time in the steps that use them.
Two questions:

1. Which part costs the time: getting the skim values into the process
   (pages of the memory-mapped file), or the lookups themselves?
2. Does another way of holding or looking up skims make the steps faster,
   with exactly the same results?

## Summary

- **Every variant gives exactly 1.x's results** in all six steps tried (30
  combinations of step and variant; every compared column the same bit for
  bit, against 1.x with numexpr off).
- **Whether the skim file is in the operating system's page cache matters
  most.** Tour mode choice takes 0.87 s when it is (warm) and 6.1 s when it
  isn't (cold); 1.x takes 6.0 s with its skims already in memory. Mandatory
  scheduling: 4.4 s warm, 10.1 s cold, 1.x 16.1 s. In a whole run, the cost
  of a cold cache is paid once per page, not in every step: in one process
  the 8 ported steps take 18 s, against 71 s for 1.x (mtc_full.md).
- **Mapping pages up front (`prefault`) helps when cold, if the step reads
  most of the skims it declares:** tour mode choice 6.1 → 3.6 s, mandatory
  scheduling 10.1 → 8.0 s. It hurts the location and destination steps
  (for example school location 3.7 → 5.6 s): they declare 733 skims but read
  pages of only a quarter of them, and `prefault` reads them all. When warm
  it makes no difference.
- **Copying the skims into memory (`in_memory`, as 1.x holds them) is the
  slowest in every step**, warm or cold, and adds 6.5 GB of the process's own
  memory. Not worth pursuing.
- **A one-dimensional gather (`flat_take`) is 4 to 15% faster in the three
  destination choice steps** (school, workplace, non-mandatory destination:
  0.1 to 0.9 s per step, in every run), and makes no difference elsewhere.
  On its own, it is 30 to 40% faster than NumPy's two-dimensional indexing
  for random zone pairs.
- **What to do next** (end of this page): keep `memory_map` and make
  `flat_take` the default; declare only the skims a step can read, so that
  `prefault` can be on everywhere; work out the flat positions once per set
  of zone pairs instead of once per skim. The largest opportunity is the
  layout: tour mode choice reads 6 GB of pages to use 128 MB of values.
- **Done since** (below, "Follow-up"): `flat_take` with positions shared
  across skims is the default, and steps declare only the skims they read.
  Warm, the steps are 4 to 45% faster than with the old default (all
  results still exactly 1.x's), and `prefault` now helps every step that
  reads many skims when cold (14 to 43%).

## What was compared

Two seams (swappable pieces), and how the skim file sits in the operating
system's page cache when the step starts:

| Seam | Implementation | What it does |
|---|---|---|
| `skim_access` | `memory_map` (reference) | look up straight from the memory-mapped file; the operating system brings each page in the first time a lookup touches it |
| | `prefault` | before the step, ask the operating system to map every page of the skims the step declares, in one call per run of adjacent skims (`madvise(MADV_POPULATE_READ)`) |
| | `in_memory` | before the step, read the skims it declares from the file into the process's own memory, and look up from the copies |
| `skim_lookup` | `numpy` (reference) | `matrix[orig, dest]` |
| | `flat_take` | `matrix.ravel().take(orig * zones + dest)` |

| Page cache | What happens before each run |
|---|---|
| cold | the skim file is dropped from the cache (`posix_fadvise(DONTNEED)`), as after a reboot or once other programs have pushed it out |
| warm | the skim file is read once, so all of it is in the cache, as when the model ran on the same machine just before |

The time to `prefault` or copy the skims is part of the step's time. Each
combination ran 3 times in a fresh process, from 1.x's saved state before
the step (`harness/run_experiments.py --page-cache cold warm`;
`harness/experiments_skims.yaml`). The share of the skim file in the page
cache when each run started was measured (`mincore`): 0.00 for every cold
run, 1.00 for every warm one.

## Time

Median wall time in seconds, 3 runs each. 1.x: the same step in a fresh
process with its skims already in memory (not timed: loading them).

| Step | Page cache | `memory_map` + `numpy` (reference) | `prefault` | `in_memory` | `flat_take` | `prefault` + `flat_take` | 1.x |
|---|---|---|---|---|---|---|---|
| compute_accessibility | cold | 0.76 | 0.83 | 0.82 | 0.73 | 0.68 | 1.30 |
| | warm | 0.71 | 0.80 | 0.92 | 0.69 | 0.69 | |
| school_location | cold | 3.71 | 5.62 | 8.06 | 3.26 | 5.15 | 7.32 |
| | warm | 2.15 | 2.25 | 9.20 | 2.06 | 2.09 | |
| workplace_location | cold | 6.93 | 9.15 | 11.02 | 6.45 | 8.58 | 18.71 |
| | warm | 6.08 | 6.02 | 12.61 | 5.17 | 5.21 | |
| mandatory_tour_scheduling | cold | 10.09 | 7.97 | 10.72 | 9.61 | 8.55 | 16.08 |
| | warm | 4.38 | 5.18 | 11.93 | 4.58 | 4.14 | |
| non_mandatory_tour_destination | cold | 6.42 | 8.60 | 10.70 | 5.52 | 7.82 | 18.30 |
| | warm | 5.30 | 5.36 | 12.56 | 4.49 | 4.73 | |
| tour_mode_choice_simulate | cold | 6.14 | 3.59 | 5.85 | 6.33 | 4.01 | 5.99 |
| | warm | 0.87 | 0.88 | 8.45 | 0.86 | 0.85 | |

Differences under about 0.5 s are within the spread of the runs, except for
`flat_take` in the three destination choice steps, where all three runs
were faster than the reference's fastest (for example non-mandatory
destination, warm: 4.43 to 4.60 s against 5.30 to 5.56 s).

## Memory

Median MB. Own: the process's own memory, its peak during the step above
where it started. Mapped: the most pages of mapped files it held (the skims,
plus about 65 MB of program libraries). Both sampled every 5 ms (the
profiler's `split_memory`). Warm runs; cold runs are within a few percent.

| Step | Reference: own | Reference: mapped | `prefault`: mapped | `in_memory`: own | 1.x: own, extra (holding 8,000 before) |
|---|---|---|---|---|---|
| compute_accessibility | 378 | 245 | 251 | 561 | 195 |
| school_location | 438 | 1,767 | 6,154 | 6,505 | 825 |
| workplace_location | 474 | 1,828 | 6,205 | 6,608 | 984 |
| mandatory_tour_scheduling | 483 | 6,147 | 6,155 | 6,567 | 517 |
| non_mandatory_tour_destination | 391 | 1,307 | 6,155 | 6,476 | 309 |
| tour_mode_choice_simulate | 59 | 6,054 | 6,154 | 6,156 | 46 |

`flat_take` changes neither. Mapped pages are the operating system's file
cache: shared between processes that read the same file, and dropped when
memory is needed (read again if used). The process's own memory is not.

## Why

**Reading pages costs more than looking up values.** Tour mode choice
declares 733 skims (every time period of every skim its formulas name). Its
32,020 tours use 43,569 distinct zone pairs (each way), 2% of all pairs:
0.17 MB of values in each 8.7 MB skim. But the pairs are spread over almost
every origin, so they touch 95% of each skim's 4 KB pages: the step reads
6 GB of pages to use 128 MB of values. From the page cache, mapping those
pages takes 0.14 s (`prefault`) to 0.26 s (touching them one by one), so a
warm step's time is the work itself. From the disk, it takes 2.5 s at best
on this machine:

| Bringing in the 6.4 GB tour mode choice declares, fresh process | Cold | Warm |
|---|---|---|
| touching one value per page, in order (kernel read-ahead helps) | 2.5 to 4.8 s | 0.26 s |
| `madvise(MADV_POPULATE_READ)` (`prefault`) | 2.5 to 2.6 s | 0.14 s |
| `posix_fadvise(WILLNEED)`, then `MADV_POPULATE_READ` | 2.5 s | |
| 4 or 8 threads reading the file, then `MADV_POPULATE_READ` | 1.9 to 2.1 s | |

During the step, lookups touch pages in no particular order, so the
reference pays more than this (6.1 − 0.87 = 5.3 s): `prefault` turns that
into one ordered read (3.6 − 0.88 = 2.7 s).

**`prefault` reads what a step declares, not what it reads.** The location
and destination steps also declare 733 skims, but take mode choice logsums
at fixed time periods (MTC's school tours: periods 8 and 14), so they read
pages of only 1.3 to 1.8 GB of them. Declared skims are worked out from the
formulas, which name a skim with a period variable (`skim.SOV_TIME[o, d,
period]`), so every period counts.

**`in_memory` copies 6.4 GB in every step.** Into fresh memory the operating
system has to supply page by page, while the file's pages also fill the page
cache: on this 15 GB machine the two together leave little room, and warm
runs are slower than cold ones. 1.x does the same copy once, before the
first step (34 to 36 s, from OMX).

**`flat_take`: NumPy's two-dimensional indexing does more work per value**
(it walks two index arrays and checks both) than a gather with one
precomputed position. Measured on its own, a 1,475 × 1,475 skim:

| Zone pairs | `matrix[orig, dest]` | `flat_take` | gather with positions worked out once |
|---|---|---|---|
| 50,000 | 0.58 ms | 0.33 ms | 0.17 ms |
| 800,000 | 6.22 ms | 4.48 ms | 3.81 ms |

The destination choice steps look up hundreds of skims for every chooser ×
sampled zone (up to 800,000 pairs), which is where the gain shows. Tour mode
choice looks up 32,020 tours: too few for it to show.

## What to do next

1. ~~**Make `flat_take` the default**~~ (done, see "Follow-up").
2. ~~**Declare only the skims a step can read**~~ (done).
3. ~~**Work out positions once per set of zone pairs**~~ (done).
4. **Skim layout.** Values used together could be stored together: for
   example, by blocks of origin zones, or all skims of one period for each
   zone pair. Tour mode choice would read more than 15 times fewer pages
   from the disk; accessibility, which reads whole skims, would read more. A
   cache format change, so worth its own experiment.
5. **Whole-run profiles on full zones** alongside the per-step ones: a
   fresh process pays for reading skim pages in every step, a whole run once.

Memory needs no work here: asim_core's own memory stays under 540 MB in
every step; the mapped pages are the operating system's to manage.

## Follow-up: the new default

Items 1 to 3 above, done:

- **`flat_take` is the reference implementation of `skim_lookup`**; the old
  default stays as the alternative `index_2d`.
- **Positions shared across skims.** A step's zone pairs are a `ZonePairs`
  (`skims.py`): the flat positions (`orig * zones + dest`) are worked out
  once, when the first skim needs them, and shared by every other skim
  looked up for the same pairs, as are the reversed pairs and the rows of
  each time period. Tour mode choice (and so every step's logsums),
  destination choice and accessibility use them (`ctx.zone_pairs`).
- **Steps declare only the skims they read.** Location and destination
  choice take logsums at fixed periods, so they now declare those periods'
  skims only:

  | Step (full MTC) | Skims declared before | Now |
  |---|---|---|
  | school_location | 733 (6.38 GB) | 205 (1.78 GB) |
  | workplace_location | 733 (6.38 GB) | 212 (1.84 GB) |
  | non_mandatory_tour_destination | 733 (6.38 GB) | 149 (1.30 GB) |

  Mandatory scheduling and tour mode choice use every period, and still
  declare all of them.

**Results: the same values.** MTC, MWCOG, ARC and full MTC (10,000
households) still match 1.x exactly, every compared column; all 18
combinations below too.

**Time, full MTC,** median of 3 fresh processes per cell. All three variants
ran in the same session, one after the other, so they compare with each
other. Compare within this table only: the first table above came from
another session, where the old default ran 6 to 55% faster than it did in
this one (the same machine, busier or not; not investigated).

| Step | Old default (`index_2d`), warm | New default, warm | New default, cold | New default + `prefault`, cold | 1.x |
|---|---|---|---|---|---|
| compute_accessibility | 1.10 | **0.60** (−45%) | 0.81 | 0.79 | 1.30 |
| school_location | 2.68 | **2.10** (−22%) | 4.62 | **3.26** (−29%) | 7.32 |
| workplace_location | 6.47 | **5.45** (−16%) | 8.01 | **6.59** (−18%) | 18.71 |
| mandatory_tour_scheduling | 5.36 | 5.14 (−4%) | 11.78 | **9.77** (−17%) | 16.08 |
| non_mandatory_tour_destination | 6.84 | **5.16** (−25%) | 6.60 | **5.70** (−14%) | 18.30 |
| tour_mode_choice_simulate | 1.04 | **0.93** (−11%) | 7.78 | **4.46** (−43%) | 5.99 |

(1.x: fresh process, skims already in memory, from mtc_full.md.) The ranges
of the three runs don't overlap for the gains in bold, except mandatory
scheduling's (4.79 to 5.42 against 5.09 to 5.33), which is within noise.

**`prefault` now helps every step that reads many skims when cold** (not
accessibility, which reads 0.19 GB), since it reads only what a step uses. When warm it is mixed: no change in four steps, slower in
workplace location (6.21 against 5.45 s, all three runs) and non-mandatory
destination (5.57 against 5.16 s, ranges overlapping). Mapping 1.8 GB of
cached pages takes about 0.05 s, so the cause is something else, not found
yet. So `memory_map` stays the default; `prefault` is the better choice when
the skims are unlikely to be in the operating system's cache (a fresh
machine, or one short of memory).

Memory: unchanged (own memory 60 to 530 MB per step; mapped pages as
before, slightly more with `prefault`, which maps every page of the declared
skims).

## Follow-up 2: each skim looked up once per batch

The JAX experiment ([jax_experiment.md](jax_experiment.md)) cut skim lookup
time by 26% for a reason that has nothing to do with JAX: it looks up each
distinct skim once per formula set, while the formulas as written often
name the same skim more than once:

| Model (MTC) | Skim lookups written in the formulas | Distinct |
|---|---|---|
| tour mode choice (also every step's mode choice logsums) | 281 | 211 |
| non-mandatory destination | 26 | 6 |
| workplace location | 4 | 4 |

The calculation of positions shared since Follow-up 1 saves working out
*where* to read; this saves reading the *same values* again.

**New piece `skim_reuse`**, an alternative (`skim_reuse.py`):

- `as_written` (the reference, the default): every lookup as written.
- `once`: each skim the formulas name more than once (counted in their
  generated source, the preprocessor's included) is looked up once per
  batch and shared, and let go after its last use, so memory doesn't grow.
  Shared values are read-only: a formula that tried to change one would
  fail rather than change another formula's input. Mode choice (with its
  preprocessor) and destination choice use it.

**Results: the same values,** necessarily (the same reads, fewer times):
every compared column of the five steps below matches 1.x exactly on full
MTC, as do tour mode choice, destination, scheduling and school location
on MTC's example.

**Time, full MTC.** In one process (`profile_pieces.py`, second run of the
8 steps), three repeats each, alternating:

| | `as_written` (default) | `once` |
|---|---|---|
| skim lookups | 8.34, 7.04, 7.05 s (median 7.05) | 4.92, 6.15, 5.51 s (median 5.51, −22%) |
| all 8 steps | 23.18, 21.74, 22.30 s (median 22.30) | 17.91, 20.56, 19.93 s (median 19.93, −11%) |

Every `once` run was faster than every `as_written` run. (This session's
machine was slower than earlier ones; compare within the table.)

Each step in a fresh process (median of 3, skims in the page cache):

| Step | `as_written` | `once` | Own memory (both) |
|---|---|---|---|
| school_location | 2.10 (1.79 to 2.25) | 2.20 (2.01 to 2.23) | 446 / 454 MB |
| workplace_location | 5.93 (5.16 to 6.22) | 5.20 (4.85 to 5.52) | 513 / 512 MB |
| non_mandatory_tour_destination | 4.88 (4.75 to 4.89) | 4.84 (4.45 to 5.26) | 387 / 387 MB |
| mandatory_tour_scheduling | 5.58 (4.53 to 5.77) | **4.12** (3.95 to 4.25) | 495 / 494 MB |
| tour_mode_choice_simulate | 1.03 (0.83 to 1.47) | 0.89 (0.84 to 1.01) | 64 / 62 MB |

The gain shows where mode choice logsums are computed for many rows
(mandatory scheduling: −26%, every run faster); elsewhere it is within the
runs' spread. Memory is unchanged.

**Status:** an alternative. Exact, no memory cost, faster overall (−11% of
the 8 steps in one process); per step in fresh processes, faster in
mandatory scheduling and not measurably different elsewhere.

## Follow-up 3: each skim read whole (`whole`)

**Why.** SANDAG's full-scale skims are 172 GB. On a 32 GB laptop, where
they can't stay in memory, reading each skim whole (one plain read) was
about 8 times faster than the memory map (`probes/sandag_full`: trip mode
choice 2.6 against 21.9 min of skim reading at 100,000 households). The
question here: what would that way cost a region whose skims fit in memory,
if it were the default?

**What it does.** `skim_access: whole` reads a skim whole from the skim file
the first time a lookup asks for it, and keeps the most recently used ones
up to 1 GB (about 120 of full MTC's skims, 10 of SANDAG's). The steps
themselves are unchanged: they ask for skims as their formulas and batches
need them, and a skim let go is read again when asked for again.

**Full MTC** (1,475 zones, 826 skims, 7.2 GB, all in memory), 50,000
households, one process, `initialize_landuse` through `trip_mode_choice`.
Two runs each, alternating, skim file warmed first; 2 December 2026.

| | asim_core default (`memory_map`) | `whole` | 1.x |
|---|---|---|---|
| all these steps | 120.5, 122.3 s | 306.9, 315.1 s (2.5 to 2.6 times) | 582 s (603 s with the output steps) |
| own memory, highest | 1.26 GB | 2.22 GB | |
| results | 219 of 219 columns 1.x's | 219 of 219 columns 1.x's | |

Where the time goes (seconds, faster of the two runs; 1.x from its full run,
`profiles_by_step.md`):

| Step | default | `whole` | 1.x |
|---|---|---|---|
| trip_destination | 35.5 | 152.4 | 165.0 |
| mandatory_tour_scheduling | 12.8 | 43.0 | 72.0 |
| trip_mode_choice | 4.8 | 19.7 | 18.6 |
| tour_mode_choice_simulate | 2.1 | 15.2 | 10.5 |
| workplace_location | 17.4 | 24.1 | 82.3 |
| school_location | 5.8 | 8.7 | 32.0 |
| non_mandatory_tour_destination | 15.3 | 17.5 | 74.8 |

- **As a default it would give back most of the gain on regions whose
  skims fit:** 2.5 times slower than today's default, still about 1.9
  times faster than 1.x; slower than 1.x in the two mode choice steps.
- **Most of the cost is skims read again.** A step asks for a skim in each
  batch (trip destination: per purpose, sample and leg), and the 1 GB kept
  doesn't hold a step's skims, so each batch reads them whole again: trip
  destination 35.5 → 152.4 s. The memory map reads only the pages the
  lookups touch, and they stay in the system's cache.
- **For skims bigger than memory, the same holds.** The probe's 8 times
  assumed each skim read once per step. With today's batches, a step would
  read some skims several times. To get the probe's gain, a step would
  have to look each skim up for all its rows at once.
- **So `memory_map` stays the default; `whole` is an experiment** for skim
  files bigger than memory, and is only worth using together with that
  restructuring.

## Follow-up 4: flipped skims (an experiment outside asim_core)

**What.** A file per time period holding, for each zone pair, all of the
period's trip mode choice skims side by side, instead of one skim after
another (`probes/skim_layout`). A trip's values are then in one place
instead of 148 places. The values are only moved, so results can't change.

**Full MTC**, trip mode choice's skim reads for the 442,682 trips of the
50,000-household run, four runs each, values the same every way:

| Way | From disk | From memory |
|---|---|---|
| `memory_map` (default) | 9.0 to 9.9 s | 0.76 to 1.25 s |
| `whole` | 2.2 to 2.9 s | 1.4 to 2.0 s |
| flipped files | 4.1 to 4.4 s | 0.46 to 0.56 s |

From memory, the flipped files read about twice as fast as the default;
from disk, `whole` is faster at MTC's size. The flipped files take 6.4 GB
for the five periods and are built in 64 s. Not in asim_core: a step would
have to gather all its skims for a set of zone pairs at once. Details:
`probes/skim_layout/README.md`.

**SANDAG at full scale**, on a 32 GB Windows laptop (`probes/sandag_full`):
midday's 209 skims, 409,570 trips. From disk: the default 157.6 s, `whole`
17.0 s, the flipped file in file order 17.4 s. From memory: 4.31, 7.43 and
0.67 s. The flipped file reads only 2.2 GB of its 20.5 GB for these trips,
little enough to stay in memory for later steps. On Linux, with a made-up
file of that size, it was slowest from disk; real skims on Linux still to
try.

## Follow-up 5: flipped skims in asim_core (`skim_access: flipped`)

**What.** `skim_flipped.py` builds, next to the skim cache, a flipped file
per time period: every skim of that period, side by side for each zone
pair, built from the cache the first time a step needs it, and gone with
the cache. The files hold every skim, so they depend only on the skims,
not on a model. With `--seams '{"skim_access": "flipped"}'`, a step's
lookups for one set of zone pairs (shared by the batch) read a block: all
of the period's skims for those pairs at once, at the second skim asked
for. The batch's later skims are columns of that block. These are looked
up as by `memory_map` instead:

- the first skim of a period for a set of pairs;
- a period the step declares fewer than 8 skims of;
- pairs covering more than an eighth of all zone pairs (choosers × every
  zone, as in destination sampling);
- blocks over 1 GB.

Every lookup goes through `StepContext.skim`, so no component changed.

**Same results.** Each region's whole model from the input files:

| Region | Columns | Output files |
|---|---|---|
| MTC example | 219 of 219 | 40 of 40 |
| ARC | 379 of 379 | 16 of 16 |
| MWCOG | 310 of 310 | 27 of 27 |
| SANDAG one-zone | 219 of 219 | 16 of 16 |

Full MTC at 50,000 households: 219 of 219 every run.

**Time**, two runs each, alternating, skim cache reused, 2 December 2026:

| Region | Default | `flipped` |
|---|---|---|
| full MTC, 50,000 households, through trip mode choice | 170.7, 173.2 s | 188.6, 190.8 s |
| SANDAG one-zone, all steps | 80.8 s (second run) | 82.6 s (second run) |

Full MTC by step (faster run of each): mandatory tour scheduling 23.1 to
20.8 s, trip mode choice 6.6 to 6.1 s, tour mode choice 3.0 to 2.6 s;
but workplace location 22.1 to 34.7 s, non-mandatory destination 17.9 to
23.1 s, trip destination 47.9 to 51.0 s, school location 10.4 to 12.6 s.
In workplace location, each block held all 167 of a period's skims for
about 88,000 zone pairs, and the step read about 78 of them; gathering
the blocks took 11 s. On this 15 GB machine the skim file (7.2 GB) and
the flipped files (7.2 GB) also crowd each other out of memory. The
default runs here were slower than earlier in the day (121 to 122 s) for
the same reason, alternating with runs that read the flipped files.
Building the flipped files takes about 30 s on full MTC, once per skim
cache.

**Two changes since** (same checks, all exact again):

- **The block is read at the first skim asked for,** in a period the step
  declares at least 8 skims of. So flipped mode no longer reads one skim
  of the cache per batch and period.
- **A block is let go as soon as its batch's zone pairs are.** It used to
  be kept until 2 GB of blocks had built up.

Full MTC, 50,000 households, the faster of two runs of each step (the
default's from runs alternating with flipped ones):

| | Default | Flipped, as first built | Flipped now |
|---|---|---|---|
| sum of step times | 154.0 s | 168.3 s | 160.9 s |
| asim_core's own memory, highest | 1.23 GB | 3.45 GB | 1.86 GB |
| skim pieces the process held, highest | 6.28 GB | | 4.94 GB |
| own memory and skim pieces, highest step | 7.46 GB | | 6.30 GB |

By step:

| Step | Default | Flipped now |
|---|---|---|
| mandatory tour scheduling | 21 s | 17 s |
| trip destination | 50 s | 46 s |
| trip mode choice | 7 s | 6 s |
| workplace location | 21 s | 29 s |
| non-mandatory destination | 19 s | 23 s |
| school location | 9 s | 10 s |

With the default, the process keeps every skim piece it has touched for
the rest of the run; flipped opens the flipped files afresh in each step.
SANDAG one-zone: 86.4 and 87.6 s with flipped, 87.3 and 91.8 s with the
default.

**Filtered flipped files.** The runner now notes every skim the run's
steps declare (`SkimStore.declared`), and the flipped files hold only
those, per period. Each file's name carries a fingerprint of its skims,
so a model declaring other skims gets files of its own. A skim the files
don't hold is looked up as usual, so nothing can fail. The four regions
are exact again. Full MTC's steps declare 751 of its 826 skims (152 of
167 per period), so its files shrink by 9% only: 6.5 GB instead of 7.2.
Time and memory are the same within the runs' spread:

| Full MTC, 50,000 households | Default | Flipped, all skims | Flipped, declared skims |
|---|---|---|---|
| sum of step times | 154.0 s | 160.9 s | 164.6 s |
| own memory and skim pieces, highest step | 7.46 GB | 6.30 GB | 6.45 GB |

Filtering matters where a model reads a smaller share of its skims:
SANDAG's resident model reads 215 of its 353 skims, so its rows would be
about 40% shorter. The laptop probe's flipped file
(`probes/sandag_full/flip_test.py`) already held only trip mode choice's
209 skims, so its numbers are for filtered rows.

**So.** The results are always exactly the default's.
- **It helps** steps that read most of a period's skims for their pairs:
  mode choice, scheduling and trip destination.
- **It hurts** steps that read about half: work, school and non-mandatory
  location logsums.
- **On full MTC overall:** 4% slower, with 16% less memory at the
  highest step (own memory plus skim pieces).
- **SANDAG one-zone:** its skims are so small that it changes little.
- **Not the default.** Whether it pays where the skims don't fit in
  memory, SANDAG at full scale (`probes/sandag_full`: 7 times faster in
  memory for trip mode choice's reads), needs SANDAG's model to run.

## Follow-up 6: flipped skims for two-zone models

**What.** SANDAG's model now runs in asim_core
([sandag_two_zone.md](sandag_two_zone.md)), and its skims are TAZ skims
looked up by MAZ. With `skim_access: flipped`, the two-zone store turns each
batch's MAZ pairs into TAZ pairs once, and the flipped files are read for
those TAZ pairs. The flipped files hold the TAZ skims the run declares.
The MAZ-to-MAZ walk and bike tables still give the pairs they list.
`prefault`, `in_memory` and `whole` still refuse two-zone skims.

**Same results.** SANDAG's ABM3 example from the input files, 5,000
households: 1,977 of 1,977 columns and 39 of 39 output files, with the
usual rules and with every lookup forced through the flipped files (1,931
blocks read).

**Time and memory on the example**, one process, skim cache reused, two
runs of each, alternating:

| | 5,000 households | 55,269 households (all) |
|---|---|---|
| default, steps | 62.0, 61.8 s | 312.0, 315.7 s |
| flipped, steps | 59.7, 61.4 s | 317.5, 315.1 s |
| default, process peak | 1.7 GB | 5.8 GB |
| flipped, process peak | 1.8 GB | 5.7 GB |

The same within the runs' spread, as expected. The example's TAZ skims are
385 zones (about 1 GB, 1,755 skims), so both ways keep them in memory. With
flipped, trip destination's process holds about 0.5 GB more (its blocks).
Whether flipped pays on SANDAG's full-scale skims (4,947 TAZs, 172 GB) is
still to be measured, on a machine that holds them.

After the output steps' memory fix ([sandag_two_zone.md](sandag_two_zone.md)),
one run each: the steps take 60.0 and 271.5 s by default, 58.2 and 274.9 s
flipped; the process peaks at 1.5 and 2.4 GB by default, 2.0 and 2.9 GB
flipped.

## Reproducing

```bash
python asim_core/harness/run_experiments.py --config asim_core/harness/experiments_skims.yaml \
  --step tour_mode_choice_simulate --repeat 3 --page-cache cold warm --no-baselines \
  --example-dir asim_core/work/mtc_full/prototype_mtc_full \
  --asim1-out asim_core/work/mtc_full/asim1_10k --match-run asim_core/work/mtc_full/asim1_10k_no_numexpr \
  --read-skim-cache true --out asim_core/work/mtc_full/experiments/tour_mode_choice_simulate
```

The 1.x times come from `harness/profile_step.py --engine asim1`, 3 runs per
step, from the same saved state.
