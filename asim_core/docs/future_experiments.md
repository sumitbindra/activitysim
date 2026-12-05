# Future experiments

Ideas measured enough to be worth trying, not done yet. Each would go in as
an option next to today's way, which stays the reference until the new one
is shown to be better in every respect.

## 1. A cache of the parsed input tables

**What it is.** Keep the households and persons tables (and land use)
parsed, in a binary file next to the inputs' fingerprints, as the skim cache
does for OMX files: parse each CSV once, then reuse the parsed columns while
the file is unchanged.

**Why.** `initialize_households` is the one ported step slower than 1.x on
full MTC: 4.9 s against 3.4 s at 10,000 households (one process,
`run_standalone.py`). Almost all of it is parsing all 2.9 million
households and 7.6 million persons with pandas, the same call as 1.x (2.7 s
at best on this machine, up to 4.7 s from run to run), then copying the
kept columns (about 0.5 s). Its memory peak, 1.25 GB, is the full parsed
files, before the sample is taken. The input checks parse the same files a
second time (with Arrow, about 0.6 s).

**What it could save.** Reading parsed columns from a binary file takes a
fraction of a second. With a sample, only the sampled households' rows and
their persons need reading, so the peak would follow the sample (about
0.1 to 0.2 GB at 10,000 households instead of 1.25 GB). Roughly 4 s per run
on full MTC.

**When it pays.** Every run reads unchanged inputs: repeated test and
experiment runs, sampled runs, and above all a model's feedback loop, where
each global iteration starts again from `initialize_households` with the
same input files (in agency model loops each global iteration typically runs
the whole model again). A single full-population run saves only the parse time
(all rows are needed, so memory is the same), a small share of a run that
takes an hour or more.

**Design sketch.**

- Parse with exactly 1.x's call (`inputs/reader.py`, `read_frame`), so the
  values are 1.x's to the last bit; then store each column as it came out
  (NumPy arrays: `.npy` per column, or one Parquet file), with the dtypes.
- Key the cache like the skim cache: the file's path, size and
  modification time, the table's settings (renames, kept columns, dtypes),
  and the reader's code version. A changed file or setting makes a new
  cache; an old one is never overwritten (safe with several processes).
- Read only the needed columns, and with a sample, the sampled rows:
  households by position (1.x's draw depends only on positions), persons by
  household ID (a sorted index of persons per household, kept in the cache,
  avoids scanning 7.6 million rows).

**The exactness risk.** Columns mixing numbers and text. pandas infers each
column's type per block of rows when parsing (its default), and 1.x keeps
what comes out: MWCOG's `NAICSP` has text values and missing values (`NaN`)
in one object column; in a larger file a column could hold numbers in some
blocks and text in others. The cache must give back exactly those Python
objects: store such columns as text plus a per-value type code, or keep them
out of the cache (read from the CSV) if they can't round-trip. Parquet would
turn the missing values into `None`, which is not what 1.x holds in memory
(the comparison treats both as missing, but formulas could tell them apart).

**How to test.** The initialize steps from the cache against 1.x on all
four regions (`run_milestone1.py`, and `run_standalone.py` for full MTC at
10,000 and 50,000 households); every column's dtype and every value, missing
values included, the same as from the CSV; a changed CSV (one value) makes
a new cache; two processes building the same cache at once.

## 2. Skims bigger than memory: read each skim whole, once per step

**What it is.** For a region whose skim file doesn't fit in memory, a step
would read each skim it needs in one plain read, look up all its rows in
it, and let it go before the next. The reading part exists as the
`skim_access` alternative `whole` (each skim read whole when first needed,
the most recently used kept up to 1 GB). What doesn't exist yet: steps
asking for each skim once for all their rows. Today they ask in every
batch, and skim reuse (`once`) shares a skim only within a batch.
`in_memory` copies all of a step's skims at once, which for SANDAG would be
34 GB or more per step.

**Why.** SANDAG's full-scale skims are 172 GB (1,755 matrices of 4,947
zones), and 1.x as SANDAG runs it needs a 1 TB server. On a 32 GB Windows
laptop (`probes/sandag_full`, 100,000 households), skim reading per step
from disk:

| Step | Today (memory-mapped, rows' order) | Each skim whole |
|---|---|---|
| trip mode choice | 21.9 min | 2.6 min (timed whole) |
| tour mode choice | 39.8 min | 4.7 min |
| work location logsums | 5.3 min | 1.4 min |

From memory the order flips (0.015 s per skim today, against 0.038 s), so
today's way stays the default for regions whose skims fit. Measured on full
MTC (skims in memory, `skim_experiments.md`, follow-up 3): with `whole`
the run takes 2.5 times as long (307 to 315 s against 121 s; 1.x 582 s),
mostly skims read again in each batch (trip destination 35 → 152 s).

**Choosing.** It could be picked by a setting, or automatically when the
skim file is bigger than the memory available. The values are the same
either way: it only changes how the skims are read.

**How to test.** The same values on MTC, ARC and MWCOG with each way; then
SANDAG at full scale once its two-zone system and steps are ported. Time
it on Windows and on Linux: the laptop and a cloud machine differed in how
much today's way cost from disk.

## 3. Next: one shared copy of the MAZ-to-MAZ tables

**What it is.** A two-zone model's MAZ-to-MAZ tables (SANDAG:
`maz_maz_walk.csv`, `maz_maz_bike.csv`) are read from their CSV files by
every process, the main one and each worker (`two_zone.two_zone_skims`,
through `skims.open_skims`), and each keeps its own copy. Instead, the
first run would write them as they are after reading (MAZ pairs sorted,
each column in the skims' type) to array files in the skim cache folder,
and every process would memory-map them, as it does the skim file: the
operating system keeps one copy for all processes, and later runs skip the
CSV files.

**Why.** On the 32 GB laptop each SANDAG process holds about 1.7 GB of its
own memory before its first step, and 2.7 GB for a moment while loading
(250,000-household run: 2.7 GB at 10 s, 1.7 GB at 15 s). That run started
with 21.7 GB available, so 8 processes would hold about 14 GB before doing
anything, and up to 22 GB while they all load. How much of the 1.7 GB is
the MAZ tables isn't measured: the example's two files are 33 MB for 874
MAZs, and the full region has 24,333 MAZs. The rest is the steps built
from the configs, land use and the libraries.

**What settles it.** The 4- and 8-process runs at 100,000 households
(all processes' own peak, lowest available memory); then one process's own
memory after opening the skims, with and without.

**How to test.** The values are stored, not changed, so it can become the
default once checked: SANDAG 5,000 households in 1 and 2 processes against
1.x, all regions, and a changed MAZ file making a new cache (a fingerprint
of the files, as the skim cache has).

## 4. Many skim reads at once, in one process

**Built** for flipped skims: `skim_access: flipped_prefetch`
(experiments.md, "Asking for a batch's skim pages at once"). On full MTC
with memory capped, trip_destination 44% faster with a tenth of the bytes
read; the laptop test (Windows, SANDAG at full scale) is next.

**What it is.** When a step's skim reads go to disk, one process asks for
one page at a time: it touches a page, waits for the SSD, then the next.
Instead, before a batch's values are gathered, all of its pages would be
asked for at once (Windows' `PrefetchVirtualMemory`, Linux's
`madvise(MADV_WILLNEED)`, or a few threads touching them), so the SSD works
on many reads together, which NVMe drives do far faster than one by one.
The values are the same.

**Why.** At 250,000 households (flipped skims, one process) the CPU works
only 48% of the run's wall time. trip_destination is 55% of the run (6,277
s) at 37% CPU: its 20.2 million sampled destinations need about 40 million
zone pairs' skims, spread over 96 GB of flipped files (three times the
laptop's memory), at roughly 0.1 ms per read from the SSD. Disaggregate
accessibility runs at 40% CPU.

**What settles it.** The multiprocess runs already put several reads in
flight (one per process). If trip_destination speeds up with processes
more than the steps that use the CPU fully do, the disk's waiting is what
they saved, and this would bring part of it to one process.

## 5. The laptop's GPU: little to gain here, for now

**Which GPU.** If the only GPU is the graphics built into the CPU, nothing
here is worth trying. Laptops with this CPU (i7-14650HX) usually also have
an NVIDIA RTX card with 6 to 8 GB of its own memory (Task Manager,
Performance, GPU 1); the rest assumes one.

**Where it could be used, and why each is weak here:**

- **Formulas and utilities** (35% of the compute on full MTC,
  [where_time_goes.md](where_time_goes.md)). The JAX alternative
  (`utilities: jax`, `interaction_utilities: jax`) would run on the GPU
  with JAX's CUDA build, without new code. Against it:
  - JAX's CUDA build runs on Linux only: on the laptop that means WSL2,
    with the skim files copied to WSL's own disk (reading them from the
    Windows drive is slow) and WSL's memory limit raised (half the memory by
    default). CuPy runs on Windows itself, but would need a new backend;
  - results are close, not exact: as with JAX on the CPU (50,000 MTC
    households: every choice 1.x's, logsums within 7.2e-7), sums are
    rounded in another order, so it could only ever be an option;
  - these cards compute in float64, 1.x's precision, at 1/64 of their
    float32 speed: no faster than this CPU's 16 cores. Float32 would
    change choices;
  - every input crosses the PCIe link, which is slower than the CPU reading
    its own memory, and formula values are read once and used once, so
    the copy costs about as much as the work;
  - multiprocessing already spreads this work over the 16 cores; 8
    processes would queue for one GPU.
- **Skims in the GPU's memory.** A lookup copies stored values, so this
  part would be exact, and the GPU's memory is fast. But the step that
  waits on the SSD, trip_destination, computes logsums with trip mode
  choice's 209 skims, nearly all of the 215 the model reads, in 5 periods:
  it can touch nearly all of the 96 GB of flipped files, and 6 to 8 GB
  holds under a tenth. With several processes, each would hold its own
  copy.
- **The exact pieces** (sampling by binary search, random draws, skim
  gathers: comparisons, integers and copies come out the same on a GPU):
  a few percent of the time together, less than copying their inputs.
- **Zone-by-zone work** (compute_accessibility: 166 s at 250,000
  households, nearly all CPU, and the same at any number of households):
  suits a GPU, but sums would round in another order, and it is 1.5% of
  the run.

**Why it's low on the list.** At 250,000 households the CPU is busy for
48% of the run (trip_destination: 37%): the time goes to waiting for the
SSD, and the limit is memory. A GPU helps with neither. The compute it
could take over is what multiprocessing already spreads over the cores.

**What would change that.** If the 4- and 8-process runs show the steps
limited by computing rather than by the disk, a short test is cheap: in
WSL2, the JAX alternative on the GPU against the CPU on the 50,000-household
MTC steps of [jax_experiment.md](jax_experiment.md), with copying and
compiling timed apart and the largest logsum difference reported.

## Smaller candidates noticed

- **A skim file with only the skims the steps read.** Steps declare their
  skims before the run, so the skim file could be built from those alone.
  SANDAG's resident model reads 215 of its 353 skims: 105 GB instead of
  172 GB at full scale (asim1 findings, 22), less disk and a shorter
  import. The file would be per model (its fingerprint would include the
  skim list), and a step added later would need a new one.

- **Re-check skims only when the skims change.** The input checks keep one
  report per version of all inputs, so a change to the households file
  re-checks every skim too (6 s from the skim cache on full MTC, 25 s from
  the OMX file). Keeping the skim part of the report by the skim files'
  fingerprint (plus land use and the skim definitions) would skip that.
- **Give freed memory back between steps.** Freed memory can stay with the
  process: after the input checks it was about 1 GB until the C allocator
  was asked to return it (`asim_core/memory.py`, now called after the
  checks). Calling it after every step is cheap (milliseconds); measure
  whether it lowers what later steps hold.
- **CDAP at the full population.** 1.25 s at 50,000 households, about
  70 s projected for 2.9 million (1.x: about 420 s). Of the 1.25 s,
  0.53 s is random numbers (one seeded generator per row, needed for 1.x's
  numbers), 0.24 s ranking (pandas sorts, kept so ties go as in 1.x) and
  0.14 s the household chooser tables (pandas merges). The merges could be
  done with positions (each member's row by household and rank); the ranks
  only with care for ties.
- **Random numbers in general.** Matching 1.x means reseeding a generator
  for every row, about 2 µs per row. **Done**: the same numbers can be
  worked out for all rows at once in NumPy (each row's first 113 draws in a
  step), bit for bit; now the default (`vectorized`), the row-by-row loop
  kept as `asim1` (`experiments.md`). Whole model, full MTC, 50,000
  households: 148 s → 134 to 139 s. Left: normal draws and rows past 113
  draws (row by row still). The `counter` alternative (not 1.x's numbers)
  remains for those who accept different numbers.
- **Joint tour participation with positions instead of pandas.** 1.8 s at
  50,000 households against 2.6 s in 1.x: the closest of the block 2 steps
  ([block2.md](block2.md)). Building the candidates (a merge of joint tours
  with household members) and each round's check of which parties are
  complete (a groupby over tour and composition) are 1.x's pandas code. Both
  could work on row positions (members by household, candidates by tour),
  keeping the draw order so the results stay 1.x's.
- **Trip scheduling in NumPy: done.** See "Trip scheduling" in
  [experiments.md](experiments.md): three exact changes (`random_positions`,
  `trip_retries`, `trip_attempts`), each with the way before behind
  `--seams`.
- **Trip destination: measured, logsums are not worth deduplicating.** Full
  MTC, 50,000 households, skim file warm, timers around the step's parts
  (results still 1.x's): 80 s in all; sampling 44 s (55%: every zone's
  utility for each of 91,524 stops, 135 million rows, then 30 draws each),
  logsums 30 s (14 + 15 s, of which the trip mode choice preprocessor 5 s),
  choice 2 s, the rest 4 s. Of 2,094,154 logsum rows each way, only 42 (od)
  and 28 (dp) repeat another row's inputs: the person's value of time, the
  trip number and the zones make nearly every row different. Even the zone
  pairs with their period are 86 to 90% distinct, and 98% of stops have
  their own sample inputs (origin, leg destination, purpose, direction, tour
  mode). Deduplicating saves nothing here.
- **Trip destination's sampling: measured; skims are not the cost.** The
  same run, sampling only (39 s; 133 million stop × zone rows), with
  timers around its parts: building the rows (every column the stops carry,
  copied for every zone) 17.2 s (44%); utilities 18.1 s (46%), of which
  `size_terms.get` 10.3 s, skim fetches 3.5 s (zone → leg destination, a
  column of the matrix, 2.6 s; origin → zone, a row, 0.9 s) and formula
  arithmetic 4.2 s; probabilities, draws, picks and deduplication 3.6 s
  (picks only 1.0 s, so binary-search sampling would not help). Fetching
  whole rows and columns of skims would save at most about 3 s. Two exact
  changes would remove most of the rest: copy out only the columns the
  sample spec reads (about six, of every column the stops carry), and take
  each stop's sizes as its purpose's column of the size table (the zones are
  all zones in order; today 133 million zone IDs and purpose names are
  matched, twice per batch). **Done**: both changes made, results still
  exactly 1.x's (MTC, MWCOG, ARC, full MTC at 10,000 and 50,000
  households); trip destination at 50,000 households went from 68 to 71 s
  to 46 to 48 s (two runs each, skim file warm), its own memory peak from
  1.08 to 1.13 GB to 0.98 to 1.01 GB. They are the defaults of two seams,
  `sample_columns` (`spec_reads`) and `size_lookup` (`by_position`); the
  way it worked before is `all_columns` and `match`, also exactly 1.x's.
  Measured again with each setting (full MTC, 50,000 households, skim file
  warm): the default 43.7 s, own memory peak 991 MB; the way before 71.2
  and 75.4 s, 1,132 and 1,126 MB.
- **Read the skims a step uses before it runs.** The same trip destination
  run took 181 s with the skim file not in memory and 80 s with it read
  first (`cat` of the whole 6.7 GB file: 6 s). The difference is the first
  logsum pass (104 s against 14 s): random page faults on the ~100
  time-of-day skims it reads. A sequential read of the skims a run declares,
  at the start, would avoid this after a reboot or when other jobs have
  pushed the file out of memory.

- **Multiprocessing: done** ([multiprocess.md](multiprocess.md)): as 1.x,
  from its settings, every output file 1.x's in as many processes; two-zone
  SANDAG too, with disaggregate accessibility in processes. Next there: the
  output steps in parallel (each trip matrix file; they are a third of a
  4-process full MTC run), shadow pricing across processes, accessibility
  (split by zone) in processes, and faster worker start-up (each SANDAG
  worker rebuilds its 43 steps from the configs, 10 to 15 s on a 4-CPU
  machine: e.g. build once and hand the workers the parsed specs).
