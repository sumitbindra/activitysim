# Multiprocessing

asim_core runs a model in several processes the way ActivitySim 1.x does,
from the same settings, so a region's multiprocess configs work unchanged,
and its output files are 1.x's, byte for byte, in 1.x's row order.

## How it works

The plan is 1.x's own settings in `settings.yaml`: `multiprocess`,
`num_processes` and `multiprocess_steps` (MTC's `configs_mp` is the usual
example). Each `multiprocess_steps` entry is a group of steps:

- **A group without `slice`** runs in the main process (`mp_initialize`,
  `mp_summarize`).
- **A group sliced by households** (`mp_households`), **or by the proto
  population** (SANDAG's `mp_disaggregate_accessibility`: proto households,
  persons and tours), runs in `num_processes` worker processes. As 1.x:
  process k gets every `num_processes`-th household starting at the k-th,
  in table order; persons, tours, trips and any table whose index or one of
  whose columns is the index of a table already split follow; tables that
  don't (land use, accessibility, size terms) go whole to every process.
  Afterwards the split tables, and the tables the steps made that follow
  them (disaggregate accessibility's results), are put back together in
  process order, and the others taken from process 0.
- **A group sliced by zones** (`mp_accessibility`) runs once in the main
  process (its values don't depend on the split), with its rows put in the
  order 1.x's split leaves them.

Checkpoints are named as 1.x names them in multiprocess runs (`init`, the
steps of the first group, `mp_initialize`, `mp_accessibility`,
`mp_households`, then the output steps), and the first step of each later
group re-saves every table, as 1.x's fresh process does, so
`final_checkpoints.csv` and the data dictionary match too.

**Worker processes are started fresh on every system** (`spawn`, the only
way Windows can start them): each rebuilds its steps from the configs
(`asim_core.model.build_steps`), opens the skim file itself (memory-mapped,
so the operating system keeps one copy for every process), reads its tables
from Parquet files the main process wrote, and writes its tables back the
same way. Nothing relies on memory inherited from the main process.

- **Two-zone models** (SANDAG): each worker opens the skims as the main
  process does (`skims.open_skims`): the TAZ skim file, plus the MAZ
  lookups and MAZ-to-MAZ tables, read from the data folder.
- **The skims the model declares** are worked out once, in the main
  process, for the whole model (as a run in one process does), and every
  group and worker keeps them. So with `skim_access: flipped` every process
  reads the same flipped files, with the same names as a run in one
  process: files built for one-process runs are reused. The main process
  builds any missing before the first workers start, so workers never build
  the same files at the same time.
Workers keep the main process's thread settings for the numeric libraries,
as 1.x's do: the BLAS library's last digits depend on its thread count
(asim1 findings, 24), so on a 24-CPU Windows PC, workers with 12 threads
against 1.x's 24 made 3 of 39 files differ in logsums' last digits.
`--threads-per-process` sets them instead (e.g. CPUs / processes), which
can change last digits.

Code: `src/asim_core/multiprocess.py` (`plan_groups`, `slice_rules`,
`split_store`, `coalesce`, `run_in_groups`); harness:
`harness/run_multiprocess.py`.

```bash
# 1.x, then asim_core, MTC example in 2 processes (configs_mp)
python asim_core/harness/run_asim1.py --configs configs_mp configs --out asim_core/work/asim1_mp2
python asim_core/harness/run_multiprocess.py --configs configs_mp configs \
    --asim1-out asim_core/work/asim1_mp2 --asim1-single asim_core/work/asim1_legacy \
    --out asim_core/work/multiprocess_mtc
```

SANDAG's two-zone example in 2 processes: its `settings_mp.yaml` groups,
every one set to 2 processes (`asim_core/work/sandag_abm3/configs_mp2`,
a `settings.yaml` that inherits the rest):

```bash
EX=$PWD/sandag-abm3-example
W=$PWD/asim_core/work/sandag_abm3
python asim_core/harness/run_asim1.py --example-dir $EX --configs $W/configs_mp2 configs/common configs/resident --data data --ext extensions --households 5000 --set use_shadow_pricing=False cleanup_pipeline_after_run=False --patch no_numexpr --out $W/asim1_5k_mp2
python asim_core/harness/run_multiprocess.py --example-dir $EX --configs $W/asim1_5k_mp2/_overlay_configs $W/configs_mp2 configs/common configs/resident --data data --asim1-out $W/asim1_5k_mp2 --asim1-single $W/asim1_5k --out $W/mp2_check
```

A region without multiprocess configs gets them as 1.x's examples do: a
folder with a `settings.yaml` that inherits the rest
(`inherit_settings: True`, `multiprocess: True`, `fail_fast: True`, which
1.x requires in multiprocess runs, `num_processes` and the four groups),
put first in the configs list (`asim_core/work/sandag/configs_mp4`).

## Settings

As in 1.x:

- **Number of processes**: `num_processes` in `settings.yaml`
  (`asim_core/configs/multiprocess/settings.yaml` sets 4: list that folder
  first, before the region's configs). On the command line `-m N`
  (`--multiprocess N`, also `--processes N`) overrides it, as 1.x's `-m N`.
  More processes use more cores and more memory: each holds its share of the
  households and its own copy of the model (about 0.5 to 0.9 GB at 50,000
  households on full MTC zones); the skims are one shared file.
- **Threads**: one per process by default, as 1.x's command line (only its
  `--fast` lifts the limit): `--threads N`, or `--fast` for no limit, in
  `run_standalone.py`, `run_multiprocess.py` and `run_asim1.py` (set before
  NumPy loads, `harness/_threads.py`); worker processes inherit it, and
  `--threads-per-process N` sets theirs alone. More threads hardly help:
  most of the work runs on one core whatever the setting (on a 24-core
  Windows PC, full MTC in one process: 134.9 s with 1 thread, 129.5 s with
  4, 129.3 s with 24, and 24 threads reserved 0.7 GB more). One thread also
  keeps results independent of the machine's cores (the BLAS library's last
  digits depend on its thread count, asim1 findings 24), keeps a
  multiprocess run from starting a thread per core in every process, and
  matches 1.x run from its command line. Use processes, not threads, to use
  more cores.
- Reference 1.x runs made before this setting had no thread limit; compare
  with them using `--fast`, or remake them (they default to one thread now).
  Checked on the MTC example (4-CPU machine): asim_core at one thread, 40 of
  40 output files 1.x's at one thread, and still 40 of 40 against the older
  run without a limit; in 2 processes, 39 of 39 against 1.x's 2-process run
  at one thread.

Time and memory against the number of processes, on any computer:

```bash
python asim_core/harness/mp_benchmark.py                       # full MTC, 50,000 households, 1/8/16/24 processes
python asim_core/harness/mp_benchmark.py --processes 1 4 8 12   # other counts
```

It runs the model with each number of processes (one thread each, after a
warm-up run), checks every run against the 1-process run value by value by
ID, and writes `asim_core/work/mp_benchmark/report.md`: run time, speed-up,
the households' steps against the main process's set-up and output files,
and memory per process and together. Its settings are at the top of the
script.

## Results are 1.x's

| Region | Processes | Output files against 1.x in as many processes | Values by ID against 1.x in one process |
|---|---|---|---|
| MTC example | 2 (`configs_mp`) | 39 of 39 exact, row order included | the same but `sample_rate` (configs_mp's sample size) and 8 school logsums' last digits, as 1.x's own 2-process run |
| SANDAG one-zone | 4 | 16 of 16 exact | 1 tour's stop frequency, 2 trips and 20 logsums' last digits differ, as in 1.x's own 4-process run |
| SANDAG one-zone | 2 | (no 1.x run) | 177 of 177 columns exact |
| SANDAG two-zone example, 5,000 households | 2 (SANDAG's groups) | 39 of 39 exact, row order included; the same with `skim_access: flipped` | 761 of 790 columns exact; the other 29 differ as 1.x's own 2-process run does (finding 30: SANDAG scales vehicle operating costs per process) |
| Full MTC, 50,000 households | 2, 4 | (no 1.x run) | 4 to 5 tours' stop frequency and their trips, 8 logsums' last digits |

Where a multiprocess run differs from a run in one process, 1.x differs the
same way: its results depend on the number of processes (asim1 findings,
23). MTC's stop frequency spec looks up household tour counts by person ID
(finding 19), which finds the household whose ID equals the person's ID only
if that household runs in the same process; and some logsums' last digits
depend on which rows are computed together. A run is reproducible for a
given number of processes.

## Shadow pricing

School and workplace location can be shadow priced in worker processes
([location choice](location_choice.md#shadow-pricing)), as in 1.x. Each
process chooses for its own persons, but the prices must follow the whole
region's choices. So after each run of the step, 1.x adds up every
process's modeled sizes in shared memory (`synchronize_modeled_size`):
every process then compares the same totals with the zones' sizes, gets
the same prices, and stops after the same run. 1.x does this in every
multiprocess location choice, shadow priced or not, so the modeled size
tables it saves (`school_modeled_size`, `workplace_modeled_size`) are the
whole region's.

asim_core does the same through files (`src/asim_core/processes.py`, the
step's `ctx.processes`). Each process writes its numbers to a small file in
the group's work folder, waits at a barrier for the others, reads every
file and adds them up in process order, then waits again before removing
its own. If a process fails, the barrier is broken, so the others stop
with an error at once instead of waiting forever. A run in one process
adds up nothing (`ONE_PROCESS`). What is added up:

- each run's modeled sizes (and, without shadow pricing, the step's
  modeled size table);
- for the simulation method, the number of processes with persons
  choosing again in this run (1.x's `TALLY_PENDING_PERSONS`): 1.x also
  stops when none had any, a check it makes only in multiprocess runs.

Each process draws which of its own persons choose again, from the whole
region's shares, as 1.x does. Only process 0 writes each run's trace files
(modeled sizes and prices), as 1.x's first process does.

MTC example, all 5,000 households in 2 processes (`configs_mp`), each
method against 1.x in 2 processes:

| Method | School: runs | Workplace: runs | Output files | Each run's sizes and prices | Values by ID against 1.x in one process |
|---|---|---|---|---|---|
| ctramp | 10 | 10 | 39 of 39 exact | 42 of 42 files identical | 177 of 177 columns exact |
| daysim | 10 | 10 | 39 of 39 exact | 42 of 42 | 177 of 177 |
| simulation | 5 | 4 | 39 of 39 exact | 20 of 20 | 176 of 177: 8 school logsums' last digits, as 1.x's own 2-process run |

Simulation's school location stops after 5 runs here and 10 in one
process, in 1.x as well (the check above); the choices are the same.

**This found one last-bit difference outside shadow pricing.** With
simulation, workplace location's fourth run had a single person choosing
again in one process and segment. For one chooser, NumPy hands the matrix
product of term values and coefficients to BLAS's vector-matrix routine,
which adds the terms in an order that depends on how the coefficient table
is laid out in memory. 1.x multiplies by `spec.astype(np.float64).values`,
which pandas gives in column order; asim_core had them in row order, so
that person's mode choice logsum, and then location logsum, differed from
1.x's in the last bit. asim_core now passes the coefficients in column
order (`logit.utilities`; `tests/test_logit.py`). From two choosers on,
both orders give the same results, which is why no run had shown it.

The 1.x runs (each `asim_core/configs/shadow_pricing/mtc_<m>` folder's
`shadow_pricing.yaml` sets the method), then asim_core against them:

```bash
python asim_core/harness/run_asim1.py --configs $PWD/asim_core/configs/shadow_pricing/mtc_<m> configs_mp configs --out asim_core/work/shadow/asim1_mp2_<m> --set use_shadow_pricing=True
```

```bash
python asim_core/harness/run_multiprocess.py --configs $PWD/asim_core/work/shadow/asim1_mp2_<m>/_overlay_configs $PWD/asim_core/configs/shadow_pricing/mtc_<m> configs_mp configs --asim1-out asim_core/work/shadow/asim1_mp2_<m> --asim1-single asim_core/work/shadow/asim1_mtc_<m> --out asim_core/work/shadow/core_mp2_<m>
```

`tests/test_multiprocess.py` runs each method this way and checks every
output file and every run's trace files; `tests/test_processes.py` checks
the adding up in 3 processes, and that a failing process stops the others.

## Time and memory

The times below were measured with CPUs / processes threads per worker (now `--threads-per-process`; on this 4-CPU machine the default makes no difference to the results' bits, see above). This machine has 4 CPUs and 15 GB. One asim_core process already uses
about 2.2 CPUs on average (NumPy's maths libraries run some work in
threads), so on it 4 processes can't be 4 times faster; machines with more
cores leave more room.

**SANDAG one-zone** (48,769 households), whole model:

| Run | All steps | Households steps (school location to trip mode choice) | Own memory |
|---|---|---|---|
| asim_core, one process | 64 to 69 s | about 58 s | 1.36 GB peak |
| asim_core, 2 processes | 64 s | 54 s (each process 50 to 52 s) | 0.84 GB per process |
| asim_core, 3 processes | 54 s | 43 s | 0.69 to 0.72 GB per process |
| asim_core, 4 processes | 44 s | 33 s (each 29 to 31 s) | 0.60 GB per process; main process 0.2 GB then, 0.9 GB writing the trip matrices |
| 1.x, 4 processes | 255 s | | |
| 1.x, one process | 341 s (as shipped) | | 3.7 GB |

(2 and 3 processes measured before the worker start-up savings below; 4
after.)

**Full MTC zones, 50,000 households**, runs alternating, skim file in
memory:

| Run | All steps | Households steps | Own memory |
|---|---|---|---|
| asim_core, one process | 175, 171 s | 144 s | 1.4 GB in the model steps; 2.5 GB peak (summarize) |
| asim_core, 2 processes | 109, 109 s (1.6 times faster) | 80 s (each process 78 s) | 0.84 to 0.87 GB per process and the main process's 0.65 GB while they run (about 2.4 GB in all); main 2.1 GB in summarize |
| asim_core, 4 processes | 76, 79 s (2.2 to 2.3 times faster) | 46 to 49 s (each 43 to 47 s) | 0.63 to 0.68 GB per process and the main process's 0.65 GB (about 3.3 GB in all); main 2.2 GB in summarize |

The skims (7.2 GB) are one memory-mapped file shared by every process, not
counted above. (This machine was slower than in the morning's runs, when
one process took 134 to 138 s; compare within the table only.)

Where the rest of the time goes, at 4 processes:

- **The main process's steps**: setting up (initialize, accessibility),
  then the output steps (trip matrices, tables, summaries) after the
  workers: 10 s of SANDAG's 44, 29 to 30 s of full MTC's 76 to 79. 1.x runs these in one
  process too.
- **Starting a worker**: about 3 to 5 s (Python and its libraries, building
  the steps from the configs, reading and writing its tables). Settings
  files are parsed once per process with PyYAML's C parser (building the
  steps: 5.2 s to 3.2 s), JAX is loaded only if one of its alternatives
  runs, and a worker builds only its own steps.
- **Steps that don't shrink with fewer households**: joint tour
  participation, trip scheduling and non-mandatory tour frequency repeat
  rounds a fixed number of times.

**SANDAG two-zone example** (5,000 households, 2 processes, one thread
each, this 4-CPU machine): 79 to 86 s, against about 60 s for the steps in
one process. Each worker's steps take less time (the households' steps
22 s per process against 36 s; disaggregate accessibility 12 to 13 s
against 22 s), but each worker first rebuilds SANDAG's steps from the
configs (43 steps for the households group: about 10 to 15 s here),
imports its libraries and reads its tables; that is paid once per group.
At this size that outweighs the gain; at the laptop's 100,000 households
(the households' steps about 68 minutes, disaggregate accessibility 17 in
one process) it is small.

**Memory the Parquet files left behind.** The tables go between the
processes as Parquet files, read and written through pyarrow. By default
pyarrow allocates with an allocator of its own (mimalloc, on Windows too)
that keeps the memory it frees. The main process reads back every worker's
tables to merge them, so it kept about as much again as the tables it had
read, to the end of the run: at 250,000 households on the 32 GB laptop
(SANDAG at full scale, 4 processes) the main process held 10.7 GB going
into the output steps against 5.9 GB in one process, and peaked at
19.2 GB in `write_trip_matrices`. The main process of a run in processes
now uses pyarrow's system allocator, and gives freed memory back after
reading or writing a set of tables (`store.use_system_arrow_allocator`,
`release_arrow_memory`), unless `ARROW_DEFAULT_MEMORY_POOL` chooses an
allocator. The workers keep pyarrow's own: they read their tables once, at
the start, and on Windows the system allocator left each of them 0.5 GB
higher from their first step. Only where memory comes from changes: the
same files and values. In 2 processes the output files are still 1.x's,
39 of 39.

SANDAG's example, all 55,269 households, 4 processes, this machine (the
run before the change twice; "all" is the system allocator in every
process, as first tried):

| | pyarrow's own | system, all | **system, main process** |
|---|---|---|---|
| main process going into the output steps | 1,915, 1,890 MB | 928, 941 MB | **942 MB** |
| `write_trip_matrices`, highest | 2,391, 2,368 MB | 1,594, 1,614 MB | **1,619 MB** |
| households workers together, highest | 4,647 MB | 4,407 MB | **4,640 MB** |
| all steps | 159, 178 s | 174, 179 s | 185 s |

The main process now goes into the output steps with less than a run in
one process holds (1,381 MB). Times on this machine vary by about 15%
from run to run. On the laptop (Windows), SANDAG at full scale, 100,000
households, 4 processes:

| | pyarrow's own | system, all | **system, main process** |
|---|---|---|---|
| main process going into the output steps | 6,818 MB | 3,841 MB | **3,844 MB** |
| `write_trip_matrices`, highest | 10,337 MB | 7,363 MB | **7,381 MB** |
| each households worker, highest | 3,552 to 3,613 MB | 4,087 to 4,107 MB | **3,332 to 3,407 MB** |
| each disaggregate accessibility worker, highest | 3,564 to 4,017 MB | 3,896 to 4,272 MB | **2,808 to 3,256 MB** |
| all processes together, highest | 17,158 MB | 19,170 MB | **16,203 MB** |
| all steps | 906 s | 914 s | 903 s |

The most the processes hold together comes while the workers run; the
main process's saving comes later, in the output steps. With the system
allocator in every process the workers' 2 GB more (together) raised it.
With it in the main process only, the workers are lower than before: the
one change left in them is `release_arrow_memory` after reading their
tables, which on Windows gives back what pyarrow's allocator freed but
kept counted against the process (on Linux it made no difference: 4,647
and 4,640 MB for the households workers together).

## Not done yet

- **Windows**: checked on a 24-CPU Windows PC (`harness/windows_check.py`,
  Windows' cp1252 default encoding): MTC example in one process 40 of 40
  output files 1.x's, in 2 processes 39 of 39 (after workers kept the main
  process's thread settings; with 12 threads against 1.x's 24, 3 files
  differed in last digits). The check also found a skim cache naming clash
  that only Windows' file locking exposes (fixed).
- **The output steps in parallel** (each trip matrix file, summaries).
- **Accessibility in processes**: 1.x's `mp_accessibility` (split by zone)
  still runs once in the main process (SANDAG full scale: about 160 s).
- **Faster worker start-up**: building SANDAG's steps from the configs is
  most of it.
