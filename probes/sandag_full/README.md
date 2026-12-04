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

**On the 32 GB laptop, 3 December 2026** (`scale_report.md` has every
number):

| Households | Skims | Result | Steps' time | Own peak |
|---|---|---|---|---|
| 1,000 | default | finished | 2,612 s (44 min) | 7.3 GB (compute_accessibility) |
| 25,000 | default | failed in trip_purpose_and_destination | 21,142 s (5.9 h) | 7.4 GB (compute_accessibility) |
| 25,000 | flipped | failed in trip_purpose_and_destination | 3,439 s (57 min), of it about 1,050 s building the flipped files | 7.3 GB (compute_accessibility) |

- **The ladder stops at 25,000 households, on something asim_core doesn't
  support yet.** Three trips found no destination in trip_destination.
  SANDAG's `trip_purpose_and_destination.yaml` (`MAX_ITERATIONS: 2`,
  `CLEANUP: True`) has 1.x choose them again and drop those that still
  fail; asim_core stops instead (`NotImplementedError: trip_purpose_and_destination:
  3 trips failed in trip_destination; choosing them again is not supported
  yet`). Flipped skims give the same values, and the same 3 trips. 1,000
  households had none; the samples between weren't tried.
- **Memory is not the limit.** The model's own memory is 3 to 4.5 GB in the
  household steps at both samples; the peak, 7.3 GB, is compute_accessibility
  (the zone accessibilities, in batches of about a million MAZ pairs), a
  fixed cost. With the default skims the process's working set is 20 to 24
  GB, nearly all of it pages of the skim file, which Windows drops as
  needed; with flipped skims, 4 to 8 GB after the accessibility steps.
- **Time is, with the default skims.** Steps that read skims per chooser
  wait on random reads of the 172 GB file: trip_destination 1,004 s at
  1,000 households and 14,426 s at 25,000; non-mandatory tour scheduling
  142 s and 2,731 s.
- **Flipped skims are 6 times faster at 25,000 households** (16 times
  without building the files), with the same own memory, a little higher
  in the steps that read flipped blocks (disaggregate accessibility 6.0
  against 4.5 GB). Per step, default against flipped: trip_destination
  14,426 s against 754 s, non-mandatory tour scheduling 2,731 against 80,
  mandatory tour scheduling 1,446 against 56, tour mode choice 613 against
  4. Disaggregate accessibility 1,014 s against 2,159 s, the flipped files
  (six, 103 GB, on C: through a junction) built inside it; they are built
  once and reused by every later flipped run.
- **Fixed costs** (the same at any sample): disaggregate accessibility
  about 1,000 s with the default skims, compute_accessibility about 135 s.
- **The laptop's own guard stopped the first ladder.** Claude Code stops
  background commands when the system's memory is low, which the skim
  pages make it all run long; the ladder was then started outside it
  (`work/ladder.sh`), and the 1,000-household run, whose watching process
  was stopped with it, was recorded from its events (`--recover`).
- **The driver's stop rule.** A run is stopped when the system's available
  memory *plus the child's mapped pages* (its working set beyond its own
  memory) falls below 1.5 GB, not available memory alone: the skim pages
  are clean pages of a file, which Windows drops without writing them
  anywhere. With available memory alone, the first run was stopped in
  disaggregate accessibility with 4.3 GB of its own
  (`work/scale_diagnosis.json`). Runs are also stopped after 6 hours, and
  a sample isn't started with the default skims once a smaller one ran
  past that.
