# Skim layout: flipped skims

An experiment, separate from asim_core: it uses asim_core's skim file and
lookups and changes nothing in them.

**The idea.** asim_core's skim file holds one skim after another: each
skim has every origin and every destination. A trip in mode choice needs
one value from each of the skims its period's formulas name, so its values
sit in that many places, one skim's size apart. A flipped file holds, for
each origin and destination, all of a period's mode choice skims side by
side: a trip's values in one place. The values are only moved, so results
can't change.

**`flip_mtc.py`** (Linux): full MTC, trip mode choice's 148 skims per
period, the 442,682 real trips of the 50,000-household 1.x run with their
periods. It builds a flipped file per period, then times the trips' skim
reads four ways, each from disk (the files dropped from the system cache)
and again from memory, and checks the values are the same.

```bash
python probes/skim_layout/flip_mtc.py /tmp/flip_mtc
```

Results on this repository's cloud machine (4 CPUs, 15 GB, a disk reading
about 1 to 2 GB/s), 2 December 2026, four runs each. The flipped files: 6.4
GB for the five periods, built in 64 s. Every way gave the same values.

| Way | From disk | From memory |
|---|---|---|
| skim file, a skim at a time, trips' order (asim_core's default) | 9.0 to 9.9 s | 0.76 to 1.25 s |
| skim file, each skim read whole | **2.2 to 2.9 s** | 1.4 to 2.0 s |
| flipped files | 4.1 to 4.4 s | **0.46 to 0.56 s** |
| flipped files, file order | 4.4 to 4.9 s | 0.57 to 0.70 s |

- **From memory**, the usual case for MTC: the flipped files are the
  fastest, about twice as fast as the default. For comparison, the whole
  trip mode choice step takes about 4.8 s.
- **From disk**: the flipped files read 2 to 2.5 times faster than the
  default, but reading each skim whole is faster still at MTC's size.
  Whole skims are read in long runs: 6.4 GB in 2 to 3 s. The flipped
  files' reads are short and scattered: about one 4 KB piece per trip.
- **Sorting the reads into file order** didn't help here.

**SANDAG at full scale** (4,947 zones, 209 skims a period), midday trips of
100,000 households on a 32 GB Windows laptop (`probes/sandag_full`,
`flip_test.py`): the default 157.6 s from disk and 4.31 s from memory;
whole skims 17.0 and 7.43 s; the flipped file in file order 17.4 and
0.67 s, reading only 2.2 GB of its 20.5 GB. On a made-up file of the same
size on Linux, the flipped file was the slowest from disk: Linux reads
128 KB around each piece, and with random trips that covered the whole
file.

## 1.x's own switch: `ROW_MAJOR_LAYOUT` (`asim1/`)

1.x can memory-map its skims (`skim_dict_factory: MemMapSkimFactory` in
`network_los.yaml`), and a module constant, `ROW_MAJOR_LAYOUT` in
`activitysim/core/skim_dictionary.py`, switches its cache file from one
skim after another to each zone pair's skims together, as the flipped
files are. `asim1/run.sh` runs 1.x on full MTC zones, the whole model,
with the skims in memory, then memory-mapped in each order, with the
process's memory capped at 8 GB (a cgroup v1 limit, which counts the page
cache too) and not, and checks every run's results against the first.
`asim1/transpose_cache.py` writes the pair-major cache file from the
skim-major one (1.x's own build of it took over 30 minutes and didn't
finish); `asim1/fault_check.py` times one skim lookup the way 1.x does
it, in each order.

```bash
bash probes/skim_layout/asim1/run.sh /tmp/asim1_layout
```

Results on this repository's cloud machine, 10,000 households, 5 December
2026 (1.x's code as merged that day; the harness's `no_numexpr` patch, as
the saved 1.x runs). Every memory-mapped run gave the in-memory run's
results exactly.

| 1.x's skims | Time | Process memory, highest | Disk read |
|---|---|---|---|
| in memory (1.x's default) | 279 s | 8.8 GB | 1.1 GB |
| memory-mapped, one skim after another, capped at 8 GB | 361 s | 1.5 GB | 8.8 GB |
| the same, not capped | 367 s | 1.5 GB | 8.2 GB |
| memory-mapped, each pair's skims together, capped | 827 s | 8.1 GB | 7.0 GB |
| the same, not capped | 914 s | 8.0 GB | 8.1 GB |

- **1.x's memory-mapped skims in its default order** use a sixth of the
  memory for 30% more time, capped or not. The time goes to the steps
  that look up many zone pairs: trip_destination 68 to 89 s, workplace
  location 24 to 36 s, mandatory tour scheduling 26 to 75 s.
- **The switch makes 1.x three times slower** and takes back the memory
  saved. The steps' CPU time is their whole time: they wait on page
  mapping, not the disk. 1.x looks up one skim at a time, opening the file
  again for each lookup. With each pair's 826 values together (3.3 KB),
  one skim's values for N pairs are on about N pages, each mapped again at
  every lookup. `fault_check.py`, one skim for 100,000 pairs, file in
  memory: 134 page faults and 3 ms one skim after another; 52,534 faults
  and 213 ms with the switch.
- **Why the flipped files differ**: each holds only one period's declared
  skims, a batch reads all of a pair's skims in one call, the file is
  mapped once, and `flipped_prefetch` asks for a batch's pages at once.
  The switch alone gives 1.x none of this.

## A prototype in 1.x: files by time period and zone pair (`asim1/flipped_skims.py`)

What of the flipped files does 1.x need? `asim1/flipped_skims.py` puts,
in place of 1.x's `JitMemMapSkimData` (the cache file opened at every
skim lookup), one of three classes; 1.x's own files are not changed and
its formulas still look up one skim at a time (`asim1/run_flipped.py`
runs the harness's `run_asim1.py` with them):

- `mapped_once`: 1.x's cache file, mapped once for the run. This is 1.x's
  own `JIT = False` branch in `MemMapSkimFactory.get_skim_data`, which its
  code has but doesn't use.
- `flipped`: a file per time period of that period's skims, zone pair
  after zone pair, as asim_core builds them, written once from 1.x's
  cache file (99 s) and mapped once. 1.x looks up every one of full MTC's
  826 skims (its `skim_usage.txt`), so all are in the files.
- `flipped_prefetch`: `flipped`, and a batch's first lookup in a period's
  file asks the operating system for the pages of all its zone pairs'
  rows at once.

```bash
bash probes/skim_layout/asim1/run_flipped.sh /tmp/asim1_flipped
RUNS="jit_capped mapped_once_capped flipped_capped flipped_prefetch_capped" CAP_GB=4 \
  bash probes/skim_layout/asim1/run_flipped.sh /tmp/asim1_flipped
```

Results on this repository's cloud machine, 10,000 households, the whole
model, 5 December 2026 (the harness's `no_numexpr` patch; the skim files'
pages dropped from memory before each run). Every run gave the in-memory
run's results exactly; each patch also gave 1.x's saved run exactly on
the small MTC example. Time, then disk read:

| 1.x's skims | memory to spare | capped at 8 GB | capped at 4 GB | own memory, highest |
|---|---|---|---|---|
| in memory (1.x's default) | 337 s; 1.0 GB | | | 8.7 GB |
| memory-mapped, as shipped | 313 s; 6.2 GB | 279 s; 6.2 GB | 711 s; 220 GB | 1.3 GB |
| mapped once | **256 s**; 6.2 GB | 258 s; 6.2 GB | 694 s; 204 GB | 1.3 GB |
| flipped | 294 s; 5.7 GB | 293 s; 5.7 GB | **316 s; 16.8 GB** | 1.3 GB |
| flipped, prefetch | 276 s; 4.6 GB | 289 s; 4.6 GB | **316 s; 10.9 GB** | 1.6 GB |

The cap is a cgroup v1 memory limit, which counts the page cache. At
8 GB the runs never reached it (the skim pages they read, at most 6.2 GB,
fit beside 1.3 GB of their own); at 4 GB they can't keep the skims. The
in-memory run's first step loads the skims (57 s); the memory-mapped runs
read a cache file built before. Without that step it took 267 s. Times
here vary by about 10% from run to run (as shipped: 313 and 279 s, both
with the skims fitting).

- **With memory to spare, mapping the file once is all 1.x needs**: as
  fast as skims in memory, step by step (trip_destination 70 s against 76,
  workplace location 25 against 27), with 1.3 GB of its own memory
  instead of 8.7. What 1.x's memory-mapped skims lose is opening the file
  at every lookup: mandatory tour scheduling 45 s against 32, tour mode
  choice 12.5 against 7.6. The skim pages are the operating system's page
  cache: shared, given up when memory is needed.
- **With memory short, the flipped files keep it**: 316 s at 4 GB,
  against 694 to 711 s in 1.x's order, which read its 7.2 GB file 30
  times over. A mode choice row reads 100 or more skims of one zone pair:
  in 1.x's order on as many pages, in a flipped file on one or two (a
  period's 167 skims, 668 bytes). By step, 4 GB, as shipped / mapped once
  / flipped:

  | step | as shipped | mapped once | flipped |
  |---|---|---|---|
  | trip_destination | 310 s | 327 s | 97 s |
  | trip_mode_choice | 91 s | 77 s | 12 s |
  | tour_mode_choice_simulate | 66 s | 66 s | 10 s |
  | mandatory_tour_scheduling | 82 s | 67 s | 35 s |
  | compute_accessibility | 2.1 s | 2.0 s | 9.1 s |

- **What flipped costs**: steps that read one skim for many zone pairs,
  as compute_accessibility does (every pair, a few skims): 16 s flipped
  against 2 s with memory to spare, as each value is on a page of its own;
  6.5 s with prefetch. With memory to spare the flipped runs were 20 to
  40 s slower than mapped once.
- **Prefetch** cut the bytes read by a third at 4 GB (16.8 to 10.9 GB),
  for the same time on this machine's disk, and took 0.3 GB more of the
  process's own memory: 1.x looks up a whole step's rows at once, so the
  lists of pages to ask for are long (asim_core asks in pieces of 100,000
  rows).
- **Why 1.x's own switch was three times slower** (the section above):
  each zone pair's 826 skims of all five periods in one row (3.3 KB), and
  the file opened again at every lookup, which the prototype doesn't do.
  Not tried: that layout mapped once.

### On the example models that ship with ActivitySim (`asim1/check_examples.sh`)

Does the prototype work beyond MTC? Each example below ran five ways:
its skims in memory (as it ships), 1.x's memory-mapped skims as shipped,
and each of the three patches. Every run gave the in-memory run's tables
exactly (`compare_asim1_runs.py`: every table the run saves, every
column). 2,000 households each (MTC in two processes: all 5,000),
5 December 2026.

| example | what it tests |
|---|---|
| MWCOG | one zone; its own steps (work from home, transit passes, telecommuting) |
| ARC | one zone; its own trip scheduling and departure steps |
| MTC extended | MTC with input checks, disaggregate accessibility, vehicle type choice, school escorting, vehicle allocation |
| SEMCOG | two zones: MAZ-to-MAZ walk and bike tables beside TAZ skims (1,934 skims, 51 zones), 53 steps |
| MTC in two processes | each worker process maps the files the first process built |

These check the results, not the time: the examples' skims stay in
memory, and several checks shared the machine at once. SANDAG's two-zone
placeholder (`placeholder_sandag`) isn't here: part of its data
(`maz_to_maz_bike.csv`) comes with `activitysim create`, not in the
repository. ActivitySim no longer supports three-zone models.

```bash
bash probes/skim_layout/asim1/check_examples.sh /tmp/asim1_examples          # all five
bash probes/skim_layout/asim1/check_examples.sh /tmp/asim1_examples semcog   # one
```
