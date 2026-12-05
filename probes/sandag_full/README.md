# SANDAG full scale: can this computer read the skims?

A test, separate from asim_core, of the one thing that decides whether
SANDAG's full-scale model (ABM3, ActivitySim's two-zone SANDAG example) can
run on a workstation: its skims.

- **The problem.** 1,755 skim matrices of 4,947 x 4,947 zones come to
  172 GB (160 GiB) as float32. 1.x as SANDAG runs it holds all of them in
  memory, which is why SANDAG asks for a server with 1 TB of memory.
- **What asim_core does instead.** It keeps the skims in one file on disk
  and reads them as a step needs them (memory mapping). The computer keeps
  in memory what fits.
- **What this measures.** Whether that is fast enough when the file is
  several times bigger than memory. It doesn't run the model: asim_core
  can't run SANDAG's model yet (two-zone system, 17 steps and shadow
  pricing still to do).

`probe.py` uses asim_core's skim file and lookups as they are and changes
nothing in asim_core.

## Result on a 32 GB Windows laptop

Yes, it can read them. The way asim_core reads skims today is the slow way
once they don't fit in memory, and reading each skim whole is the fast way.

"asim_core today" means asim_core's current default, not 1.x: the skims in
asim_core's one file on disk (memory-mapped), each value looked up in the
order the rows come. All three ways below read that same file. 1.x as
SANDAG runs it isn't in the table because it can't run on this laptop: it
loads all 172 GB of skims into memory before the first step. 1.x's
disk-read option (`skim_dict_factory: MemMapSkimFactory`) works like
asim_core's default but opens the file again for every lookup; it wasn't
timed.

The laptop: Intel i7-14650HX (16 cores), 32 GB of memory, a 1 TB NVMe SSD
(1.74 GB/s reading the skim file in order), Windows 11. It was plugged in
on the Balanced power mode. 100,000 households (of the region's 1,276,883),
2 December 2026.

Skim reading time per step, from disk:

| Step | Skim reads | Rows' order (asim_core today) | File order | Each skim whole |
|---|---|---|---|---|
| trip mode choice (952,488 trips) | 1,771 | 21.9 min (0.74 s per skim) | 4.7 min (0.16 s) | **2.6 min (0.09 s)**, timed whole: 2.6 min |
| tour mode choice (352,168 tours) | 3,522 | 39.8 min (0.68 s) | 8.9 min (0.15 s) | **4.7 min (0.08 s)** |
| work location logsums (128,534 workers x 30) | 704 | 5.3 min (0.46 s) | 2.1 min (0.18 s) | **1.4 min (0.12 s)** |

- **From memory the order flips.** Today's way is the fastest when the
  skims fit in memory: 0.015 s per skim for trip mode choice, against
  0.038 s for reading each skim whole. So today's way stays right for
  regions whose skims fit (MTC, ARC, MWCOG). Reading each skim whole is for
  skim files bigger than memory.
- **Memory stayed comfortable.** The process held at most 3 GB, and the
  system kept at least 22 GB available throughout.
- **All three ways gave the same values** in every step.
- **The timed steps read more skims than SANDAG's model does.** The probe
  gave each trip and tour all of its period's skims (about 351); SANDAG's
  mode choice formulas name 209 per period, and the whole model 215 of the
  353 skims (1,069 of 1,755 matrices, 105 of 172 GB; 1.x's own lookups,
  recorded, ask for exactly those). So the step times above are about 40%
  too high in every column; the comparison between the ways stands.
- **The disk wasn't the limit.** The whole 172 GB file read in order took
  99 s. Trip mode choice reading each skim whole read about that much in
  156 s.

Setting up took 56 minutes in all:

| Stage | Minutes |
|---|---|
| download (30.0 GB, about 14.5 MB/s) | 34.4 |
| unpack (31.0 GB) | 1.6 |
| skim file (171.8 GB, asim_core's own import; process memory up to 1.5 GB) | 14.4 |
| timing | 5.8 |

**Earlier, on this repository's cloud machine** (Linux, 17 GB of memory, a
disk reading about 1 GB/s, a made-up 25 GB skim file at SANDAG's zone
size), per skim from disk:

| Step | Rows' order | File order | Each skim whole |
|---|---|---|---|
| trip mode choice | 0.15 s | 0.07 s | 0.09 s |
| tour mode choice | 0.13 s | 0.04 s | 0.06 s |
| work location logsums | 0.23 s | 0.17 s | 0.10 s |

Today's way cost much less, relative to file order, there than on the
laptop: 1.4 to 3 times file order's time, against 2.5 to 4.7 times. The
setups differ (a file 1.5 times memory there, 5 times on the laptop), so a
full-scale run on Linux would show how much of the gap is the operating
system.

## Run it

From the repository root, in the environment with asim_core's requirements:

```bash
pip install zstandard
```

```bash
python probes/sandag_full/probe.py --delete-parts
```

To put the data and the skim file on other drives (local SSDs, not network
drives), use `--work` for the skim file and report and `--data` for the
downloaded and unpacked data:

```bash
python probes/sandag_full/probe.py --delete-parts --work D:/sandag_full --data E:/sandag_data/data-full
```

It writes `report.md` (paste it back) and `results.json` in the work
folder. Each stage is skipped when it's already done, so it can be stopped
and started again; an interrupted download resumes.

| Stage | What | Disk | Time on the laptop |
|---|---|---|---|
| check | memory, cores, power, free disk, drive types | | seconds |
| download | ActivitySim's full-scale SANDAG data, 16 parts, each checked against its checksum | 30 GB, next to the data folder | 34 min (depends on the connection) |
| unpack | the parts streamed in order into the data folder, every file checked against its checksum | 31 GB | 2 min |
| skims | asim_core's skim file, built by asim_core's own import | 172 GB, in the work folder | 14 min |
| reads | the timing (below) | | 6 min, with the whole step |

On one drive, about 208 GB at the peak with `--delete-parts` (the parts are
deleted once the data is unpacked and checked), 239 GB without.
`--stages reads` redoes only the timing, e.g. with `--households 200000` or
`--households 0` (the whole region).

Laptop: plug it in. A hot laptop slows down, so compare runs made one after
another.

## What the timing does

It sets up three model steps as skim reads, for 100,000 households by
default. Each step looks up its skims at random zone pairs: origins are
drawn by households and destinations by households and jobs, from the land
use. Tours, trips and time periods follow the example's own reference run.

- **trip mode choice**: every trip, the skims of its time period;
- **tour mode choice**: every tour, the skims of both legs' periods;
- **work location logsums**: half the persons, 30 sampled destinations
  each, the AM and PM skims.

Each step's skims are read three ways, which all give the same values (the
report checks):

1. **memory-mapped, rows' order**: as asim_core's steps read skims today
   (its current default, not 1.x);
2. **memory-mapped, file order**: the same lookups sorted by their place in
   the file, the values then put back in the rows' order;
3. **each skim read whole, one at a time**: one plain read of the matrix,
   lookups in memory, then let go.

For each way it reports:

- the seconds per skim read from disk: skims not read since more than
  memory's worth of the file. On Linux the file is dropped from the
  system's cache instead;
- the seconds per skim read again right after, from memory;
- the whole step estimated from the first.

If the best estimate for trip mode choice is under 45 minutes, it then
times that whole step for real. The report also gives the disk's own speed
(the whole file read in order) and how low the memory available got.

## Flipped skims: `flip_test.py`

The skim file holds one skim after another, so a trip's values sit in as
many places as it reads skims (209 for SANDAG's trip mode choice in a
period, `trip_mode_choice_skims.txt`). A flipped file holds, for each zone
pair, those skims side by side (`probes/skim_layout` has the idea and the
full MTC results).

`flip_test.py` builds the flipped file for one period, midday by default
(about 20 GB), from the skim file. It then times the reads of that period's
trip mode choice trips four ways: the skim file a skim at a time (the
default), each skim read whole, the flipped file, and the flipped file in
file order. Each is timed from disk and then from memory, and it checks
that every way gives the same values.

```bash
python probes/sandag_full/flip_test.py --data C:/sandag_full/data-full
```

It writes `flip_report.md` and `flip_results.json`; the flipped file stays
in `work/flipped` (delete it when done). On Windows, "from disk" means
after reading 1.5 times the computer's memory of other skims first; on
Linux, the files are dropped from the system's cache.

**On the 32 GB Windows laptop**, with SANDAG's real skims: midday, 209
skims, 409,570 random trips for 100,000 households, 2 December 2026. The
flipped file (20.5 GB) was built in 1.9 min, and every way gave the same
values. "From disk" means after reading 48 GB of other skims first.

| Way | From disk | From memory | Memory available (lowest) | Process (highest; own) |
|---|---|---|---|---|
| the default | 157.6 s | 4.31 s | 8.3 GB | 16.7 GB; 1.4 GB |
| each skim read whole | 17.0 s | 7.43 s | 24.0 GB | 0.2 GB; 1.5 GB |
| flipped file | 48.2 s | **0.62 s** | 22.7 GB | 2.2 GB; 1.7 GB |
| flipped file, file order | **17.4 s** | 0.67 s | 22.6 GB | 2.2 GB; 2.1 GB |

- **From disk, the flipped file in file order tied reading whole skims.**
  Both were about 9 times faster than the default.
- **From memory, it was 7 times faster than the default and 12 times
  faster than reading whole skims.**
- **Only about 2.2 GB of the 20.5 GB file was read** for the period's
  trips. The five periods would come to about 5 to 10 GB, which can stay in
  the laptop's memory for later steps. The default's skims (about 100 GB
  for the five periods) can't, and reading whole skims copies 20 GB a
  period every time.
- **Linux behaved differently**: on the made-up file below, the flipped
  file was the slowest from disk. A Linux run with real skims is still to
  do.

Tried here on a made-up skim file at SANDAG's zone size (4,947 zones, 100
of the 209 skims, random values, 430,174 random midday trips on a 17 GB
Linux machine), with the same values every way:

| Way | From disk | From memory |
|---|---|---|
| the default | 19.9 s | 1.59 s |
| each skim read whole | 4.8 s | 3.40 s |
| flipped file | 32.2 s | 0.60 s |
| flipped file, file order | 22.4 s | 0.86 s |

- **From disk, the flipped file was slowest.** Linux reads 128 KB around
  each piece a lookup asks for, and with random trips those reads covered
  nearly the whole file (the process held 9 GB of the 9.8 GB file) in
  scattered order.
- **From memory, it was fastest.**
- **Windows reads smaller pieces around each one, so it may come out
  differently.** The test's trips are drawn at random (origins by
  households, destinations by households and jobs), not short like real
  trips.

## What it doesn't tell

- **The model's own computing.** Only skim reads are timed.
- **Skims read more than once in a step.** A real step may read the same
  skim more than once, e.g. per segment; once memory is full, each read
  comes from disk again.
- **asim_core's household tables.** Their memory, at 100,000 households:
  a few GB for MTC at that size.
- **Whether 1.x can run here with its own disk-read option**
  (`skim_dict_factory: MemMapSkimFactory`).

## Whole model at full scale: `run_scale.py`

`run_scale.py` runs SANDAG's whole model (52 steps) from the input files in
one asim_core process, one thread, at a ladder of household samples, each
in its own process, and writes `scale_report.md` and `scale_results.json`.
The only settings changed: shadow pricing off and the sample size. It
reuses the probe's skim file: its fingerprint is the one asim_core computes
from `network_los.yaml` (the same 10 OMX files, sizes and times, periods,
zone order), so a junction `work/cache/asim_core_taz_e8acc925869b3b07` ->
`work/skims` lets `prepare_skims_from_settings` open it (5 s) without
importing it again.

```bash
python probes/sandag_full/run_scale.py --households 1000 --skims default
```

`--processes N` runs it in N processes instead: SANDAG's own multiprocess
groups (`configs/resident/settings_mp.yaml`), every group in N processes
and one thread each, through asim_core's `run_in_groups`. Disaggregate
accessibility and the households' steps run in the worker processes;
initialising, compute_accessibility and the output steps in the main one.
The workers open the same skim file and the same flipped files (built once,
by the main process, before the first workers start). Its runs go in their
own section of the report, against the one-process run of the same sample
and skims; the parent also records every process's private bytes together.

```bash
python probes/sandag_full/run_scale.py --households 100000 --skims flipped --processes 4
```

The `flipped_sorted` runs in the report were `flipped` with trip
destination's logsum rows in the skim files' order (asim_core's
`logsum_order: skim_file`, the same results). It made no difference here
(below), so the option was removed, from asim_core and from `--skims`.

`--skims flipped_prefetch` is `flipped` with each batch's pages asked of
the operating system all at once before they're read (asim_core's
`skim_access: flipped_prefetch`, the same results; Windows'
`PrefetchVirtualMemory`): the drive reads them together, and only the
pages the rows need. Its runs are labelled `<households>_flipped_prefetch`;
compare them with the `flipped` run of the same sample in the report's
"Disk reads" section.

```bash
python probes/sandag_full/run_scale.py --households 25000 --skims flipped_prefetch
```

Runs also record the bytes read from disk: the drives' own counters, for
the whole system (on Windows a process's own counters leave out the pages
of memory-mapped files, which is how the skims are read). They are recorded
per step in one process, per group in several (all its processes
together), and every 5 s in the memory trace; the report's "Disk reads"
section has them. Since anything else reading counts too, leave the laptop
otherwise idle. They tell apart the two reasons trip_destination gained
only 12% from 4 to 6 processes: if the households' group reads about the
same bytes at 6 as at 4, the drive is the limit; if it reads more, the
workers' memory has left less room to cache skim pages, so pages are read
again.

**On the 32 GB laptop, 3 and 4 December 2026** (`scale_report.md` has every
number, per step and run):

| Households | Skims | asim_core | Result | Steps' time | Own peak |
|---|---|---|---|---|---|
| 1,000 | default | 2ec0413 | finished | 2,612 s (44 min) | 7.3 GB (compute_accessibility) |
| 25,000 | default | 2ec0413 | failed in trip_purpose_and_destination | 21,142 s (5.9 h) | 7.4 GB (compute_accessibility) |
| 25,000 | flipped | 2ec0413 | failed in trip_purpose_and_destination | 3,439 s, about 1,050 s of it building the flipped files | 7.3 GB (compute_accessibility) |
| 25,000 | flipped | 124e357 | **finished** | 2,490 s (42 min) | 7.4 GB (compute_accessibility) |
| 100,000 | flipped | 124e357 | **finished** | 5,463 s (1.5 h) | 7.6 GB (write_trip_matrices) |
| 250,000 | flipped | 89d2b7f | **finished** | 11,347 s (3.2 h) | 14.3 GB (write_trip_matrices) |

- **250,000 households ran in 3.2 hours of steps with 14.3 GB of own
  memory**, with flipped skims, in one process on one thread: 641,436
  persons, 882,790 tours, 2,512,180 trips; 4.7 GB of output files. The
  system kept at least 5 GB available in the household steps. 100,000
  households took 1.5 hours and 7.6 GB.
- **The fixed costs**, whatever the sample: disaggregate accessibility
  about 1,030 s (5,000 sampled origins) and compute_accessibility about
  165 s with 7.4 to 7.7 GB of own memory (24,333 x 24,333 MAZ pairs, in
  batches of about a million pairs).
- **What grows with the households (flipped)**: about 39 ms of steps per
  household (39.6 between 25,000 and 100,000, 39.2 between 100,000 and
  250,000), and 40 to 46 KB of own memory at the household steps' peak,
  write_trip_matrices (the trips table SANDAG keeps, 246 columns: 4.7,
  7.6, 14.3 GB), with trip_mode_choice next (11.4 GB at 250,000).
  trip_destination is more than half the time (6,277 s at 250,000).
- **Projected** on a straight line through 100,000 and 250,000: 28 GB of
  own memory at about 570,000 households, 6 hours of steps at about
  510,000; 500,000 households about 25 GB and 5.9 hours; the whole region
  59 GB and 14.3 hours, more than this laptop's 32 GB in one process.
- **Flipped skims against the default's**, at 25,000 households: 2,490 s
  against more than 21,142 s (the default didn't finish: it stopped in
  trip_purpose_and_destination, then unsupported, after 5.9 hours),
  about 8.5 times faster, with the same own memory. Per step:
  trip_destination 764 s against 14,426 s, non-mandatory tour scheduling
  80 against 2,731, mandatory tour scheduling 57 against 1,446, tour mode
  choice 4 against 613. Disaggregate accessibility gains nothing (1,029 s
  against 1,014 s, own memory 6.0 against 4.5 GB): its presampling reads
  the TAZ skims directly. The default skims weren't run again at 25,000
  or larger.
- **The flipped files** (six, 103 GB, on C: through a junction
  `work/skims/flipped`) were built once, in 17 minutes, during the first
  25,000 run (inside its disaggregate accessibility, 2,159 s), and reused
  by both later runs (no file built again).
- **Failed trips**: 3 trips failed in trip_destination at 25,000 and at
  100,000, all on one tour (`64596929`, household 470475, an othmaint
  tour's inbound leg: its three stops after MAZ 14009); 5 at 250,000,
  the same 3 and 2 on a school tour (`99627883`, household 741052, the
  inbound stops after MAZ 14010). trip_purpose_and_destination chose them
  and their leg mates again (4 and 7 trips, 2 iterations, as SANDAG's
  `MAX_ITERATIONS: 2`) and dropped those still failed (3 and 5). Every
  failure is a stop on the way back from MAZ 14009 or 14010, next to
  each other: likely zones from which no sampled stop is available. Until asim_core 292d387 it stopped there instead
  (`NotImplementedError`). The failed trips and their tour's trips are
  saved as `work/scale_runs/<run>.failed_trips.csv`. In that table,
  trip_destination's output, the trips after the first failed one start
  at origin -1, where 1.x gives them the failed trip's origin; to check.
- **In several processes** (SANDAG's own multiprocess groups,
  `--processes N`, 100,000 households, flipped skims, 4 December 2026):
  - **4 processes finished in 2,045 s of steps, 2.7 times faster** than
    one process (5,463 s). Disaggregate accessibility's group 349 s
    (1,017 s in one), the households' steps 1,421 s (trip_destination
    859 s in the slowest process, 2,596 s in one), the main process's
    steps 274 s. All processes' own memory 17.7 GB at the highest (the
    four workers in disaggregate accessibility, about 4 GB each; one
    process: 7.6 GB). No flipped file built. 1,005,674 trips at the end,
    one fewer than in one process: the runs aren't the same, as 1.x's own
    aren't (finding 30).
  - **6 processes finished in 1,785 s, 3.1 times faster** than one:
    disaggregate accessibility's group 283 s, the households' steps 1,229 s
    (trip_destination 755 s in the slowest process), the main process's
    steps 272 s. All processes' own memory 23.6 GB at the highest (six
    workers of about 3.6 GB in disaggregate accessibility, with the main
    process); counting the skim pages Windows can drop, at least 4.5 GB
    stayed available by the stop rule of the time, which counted shared
    skim pages once per worker: by today's, about no room was left (the
    stop rule, below). No flipped file built; the same 1,005,674 trips as
    in 4 processes. From 4 to 6 processes saved 260 s (13%): the
    households' group 14%, the main process's steps (274 s) not at all.
  - **8 processes were stopped for memory**, 29 s into the run, as the
    eight workers started disaggregate accessibility: their own memory
    together 27.8 GB, 0.8 GB available. Not retried.
- **Disk reads** (4 December 2026; the drives' own counters, so the
  mapped skim pages count; laptop otherwise idle):
  - 25,000 households, one process: trip_destination 623 s and 148.8 GB
    read (245 MB/s) with `flipped_sorted`, 626 s and 150.9 GB (247 MB/s)
    with `flipped`: the logsums in the skim files' order make no
    difference here. Both are faster than the earlier flipped run's 764 s.
    Whole runs 2,012 and 2,016 s.
  - Disaggregate accessibility reads about 190 GB however it runs: 853-855 s
    in one process (about 229 MB/s), 340 s in 4 (195 GB, 585 MB/s), 285 s
    in 6 (178 GB, 640 MB/s).
  - 100,000 households, the households' group: 1,390 s and 772 GB in 4
    processes (568 MB/s), 1,238 s and 798 GB in 6 (660 MB/s): about the
    same reads (3% more at 6), read 16% faster. Whole runs 2,006 and 1,796 s.
- **`flipped_prefetch`** (4 December 2026, asim_core 76c670a; each
  batch's flipped-file pages asked of Windows at once,
  PrefetchVirtualMemory; laptop idle):
  - 25,000 households, one process, against `flipped`: trip_destination
    168 s and 14.1 GB read (86 MB/s), was 626 s and 150.9 GB (247 MB/s),
    73% less time; disaggregate accessibility 281 s and 19.5 GB (71 MB/s),
    was 855 s and 190.7 GB (228 MB/s); whole run 839 s, was 2,016 s
    (43.1 GB read, was 391.8 GB). The same 3 failed trips; no flipped file
    built. Pages fetched once in bulk are read once, not again and again.
  - So 100,000 households in 6 processes was run too (trip_destination at
    least 15% faster). It was **stopped for memory** 52 s in, as the six
    workers started disaggregate accessibility: their own memory 20.5 GB,
    with prefetched skim pages on top (working set 25.5 GB), 0.1 GB
    available (room for own memory by today's stop rule, estimated: 0.9 GB,
    stopped too). The plain `flipped` run at 6 processes (1,796 s; households'
    group 1,238 s and 798 GB; disaggregate accessibility 285 s and 178 GB)
    had no comparison; not retried.
  - **100,000 households in 4 processes finished in 906 s**, against 2,006 s
    for `flipped` in 4 processes, 1,796 s in 6 and 5,463 s in one (6.0
    times faster than one process). Disaggregate accessibility's group
    109 s and 14.9 GB read (139 MB/s), was 340 s and 194.5 GB (585 MB/s);
    the households' group 521 s and 86.7 GB (171 MB/s), was 1,390 s and
    771.7 GB (568 MB/s); the whole run read 104.8 GB, was 970.1 GB. The
    main process's steps the same (274 s), so now a third of the run. All
    processes' own peak 17.2 GB, about 6 GB of room left by today's stop
    rule (estimated); the same 1,005,674 trips; no flipped file built.
  - **250,000 households in 4 processes finished in 1,714 s (29 min)**,
    against 11,347 s (3.2 h) for `flipped` in one process: 6.6 times
    faster. Disaggregate accessibility's group 119 s and 21.3 GB read; the
    households' group 1,199 s and 186.9 GB (160 MB/s), each worker at most
    4.5 GB of its own; the main process's steps 394 s (write_trip_matrices
    224 s with 19.2 GB of its own, the run's highest single process). All
    processes' own peak 21.1 GB; at least 4.1 GB available counting skim
    pages (the earlier stop rule: this run came before 6f82f6e). The
    whole run read 213.5 GB. 2,512,179 trips, one fewer than in one
    process (multiprocess runs differ, as 1.x's do); no flipped file built.
  - **Why the main process held 10.7 GB going into the output steps** (5.9
    GB in one process): pyarrow's own allocator kept the memory of the
    workers' tables it had read back (`asim_core/docs/multiprocess.md`,
    "Memory the Parquet files left behind"). With pyarrow's system allocator
    in every process, 100,000 households, 4 processes, against the run
    before it: the main process went into the output steps with 3.8 GB
    instead of 6.8, and `write_trip_matrices` peaked at 7.4 GB instead of
    10.3; but each households worker peaked 0.5 GB higher from its first
    step (4.1 GB instead of 3.6), and the disaggregate accessibility workers
    0.8 GB more together, so the highest the processes held together rose
    from 17.2 to 19.2 GB, in the workers. Steps 914 s against 906. With the
    system allocator in the main process only (now the default), the main
    process kept its saving (3.8 GB into the output steps,
    `write_trip_matrices` 7.4 GB) and the workers came in below the run
    before both (households workers 3.3 to 3.4 GB each instead of 3.6;
    disaggregate accessibility 2.8 to 3.3 GB instead of 3.6 to 4.0): the one
    change left in them is that they now give back what pyarrow's allocator
    kept after reading their tables. All processes together 16.2 GB
    at most instead of 17.2, the lowest room 5.1 GB, steps 903 s. What
    `write_trip_matrices` adds is then mostly the 244 columns
    `SAVE_TRIPS_TABLE` keeps on the trips, as 1.x does: about 2 KB per trip,
    5 GB at 250,000 households.
- **Up to 250,000 households memory doesn't limit this laptop; with the
  default skims, time does.** The default skims fill the working set
  with skim pages (20 to 24 GB; Windows drops them as needed), and steps
  that read skims per chooser wait on random reads of the 172 GB file.
- **The laptop's own guard stopped the first ladder.** Claude Code stops
  background commands when the system's memory is low, which the skim
  pages make it all run long; the ladder was then started outside it
  (`work/ladder.sh`), and the 1,000-household run, whose watching process
  was stopped with it, was recorded from its events (`--recover`).
- **The driver's stop rule.** A run is stopped when the *room left for
  the processes' own memory* falls below 1.5 GB: the memory available
  when the run started, less what Windows' commit charge (every process's
  private memory, each page once, whether in memory or in the page file;
  `GetPerformanceInfo`) has grown by since. The skim pages aren't counted
  against it, as they are clean pages of a file, which Windows drops
  without writing them anywhere; with available memory alone, the first
  run was stopped in disaggregate accessibility with 4.3 GB of its own
  (`work/scale_diagnosis.json`). Recorded per run as the lowest room
  (`min_room_mb`, and `room_mb` and `commit_mb` in the memory trace).
  Runs are also stopped after 6 hours, and a sample isn't started with
  the default skims once a smaller one ran past that.
- **The stop rule until 5 December 2026 counted shared skim pages once
  per process.** It added the system's available memory to the processes'
  working sets beyond their own memory. One process: the same thing.
  Several: each worker's working set holds the skim pages it has mapped,
  and pages the workers share were counted once per worker. The `flipped`
  runs in 6 processes went on with working sets and available memory
  adding up to the laptop's 32 GB (29.9 and 2.1 GB at 121 s), and own
  memory reached 23.6 GB, about all the room there was (about 23 GB
  available at the start); the `flipped_prefetch` run in 6 was stopped at
  52 s with 20.5 GB. Counting own memory against the room at the start,
  as the rule now does (estimated from the old traces): one process 7.5
  to 16 GB of room left at the lowest, 4 processes 3.8 to 6.2 GB, 6
  processes -0.1, 0.1 and 0.9 GB (all three stopped by the new rule), 8
  processes -4.3 GB. The 8-process run's own memory (27.8 GB) was already
  past its working set (22.5 GB): in the page file.
