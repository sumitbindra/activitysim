# SANDAG at full scale on Modal, 100%: 1.x with the five pull requests and asim_core

SANDAG's ABM3 example on its full-scale data (4,947 TAZs, 24,333 MAZs), every
household: 1,276,883. Both in 8 processes, SANDAG's own multiprocess groups,
on identical Modal machines (8 cores, 336 GiB, preemptible). Shadow pricing
off; otherwise SANDAG's settings.

- **1.x with the five pull requests** (`all-prs-latest` at 7f7df79: 1.x's
  main with the latest heads of the five PR branches, as TransLink's
  `test-five-prs` has them): skims as PR 2's memory-mapped flipped files
  (160 GB on disk, built before the model), whole skims shared (PR 5); 1.x's
  own chunking on (`explicit_chunk` 160,000: 20,000 choosers per process;
  25,000 for accessibility) and location logsums in blocks (the harness's
  `location_logsum_blocks` patch), as planned for 1.x as SANDAG runs it at
  this scale. Run `1211-060743-asim1-p100_prs_latest_p8-8ab8`.
- **asim_core** at 9e6496f of this branch, its default skim access (its skim
  file, memory-mapped), no chunking. Run `1211-055248-asim_core-p100_p8-4b52`.
  (It started before the output steps' speedups were merged, so its trip
  matrices and tables were written the old way.)

Each run's summary.json, memory.csv, step profiles, log and outputs are on
the Modal volume `sandag-runs`.

## Time and memory

| | 1.x with the PRs | asim_core | |
|---|---|---|---|
| building the skim files (before the model) | 13.6 min | 11.9 min | |
| **the model, every step from the input files** | **195.7 min** | **62.1 min** | **3.2 times as fast** |
| of which the 52 steps' own time | 187.4 min | 59.5 min | 3.1 times |
| **peak memory, the whole machine** | **239 GB** | **49 GB** | **4.9 times less** |
| estimated cost (list prices, the app's estimate) | about $11.10 | about $4.15 | |

Both peaks include pages of memory-mapped skim files that the system cached
(Modal's machines don't report a process's own memory apart from them).

asim_core in 16 processes (run `1211-044508-asim_core-p100-409d`): the model
in 50.2 min, peak 58 GB.

## The slowest steps (minutes)

| Step | 1.x with the PRs | asim_core | |
|---|---|---|---|
| trip_destination | 69.8 | 16.8 | 4.1 times |
| write_trip_matrices (one process) | 24.0 | 15.9 | 1.5 times (asim_core's old writer) |
| workplace_location | 13.5 | 2.9 | 4.6 times |
| non_mandatory_tour_destination | 13.4 | 2.9 | 4.5 times |
| non_mandatory_tour_scheduling | 11.6 | 2.8 | 4.2 times |
| mandatory_tour_scheduling | 10.9 | 2.9 | 3.8 times |
| vehicle_type_choice | 5.0 | 1.2 | 4.3 times |
| write_data_dictionary (one process) | 4.5 | 0.0 | |
| school_location | 4.3 | 1.0 | 4.4 times |
| compute_disaggregate_accessibility | 3.8 | 0.9 | 4.1 times |
| write_tables (one process) | 3.6 | 4.3 | 0.8 times (asim_core's old writer) |
| trip_mode_choice | 3.5 | 1.1 | 3.2 times |

In the worker processes, asim_core's steps are about 4 times as fast as 1.x's
with the pull requests. The rest of the gap is in the steps the main process
runs alone at the end; asim_core's are since faster (trip matrices grouped
once and written by worker processes, tables by threads; not yet measured on
Modal).

## Results

| | 1.x with the PRs | asim_core, 8 processes | asim_core, 16 processes |
|---|---|---|---|
| households | 1,276,883 | 1,276,883 | 1,276,883 |
| persons | 3,282,455 | 3,282,455 | 3,282,455 |
| tours | 4,524,996 | 4,525,001 | 4,525,004 |
| trips | 12,877,426 | 12,877,458 | 12,877,468 |

Close but not identical: 5 tours and 32 trips apart out of 12.9 million, as
at 25% (where the differences start in the accessibility steps). asim_core
also differs slightly between 8 and 16 processes; not yet explained.

## 1.x as SANDAG runs it (no pull requests): not finished at this scale

- 16 processes, skims in memory, chunking on: ran out of memory (335 of
  336 GB) in workplace_location; cancelled.
- 8 processes, the same: stopped by Modal (preempted); cancelled. The one
  retry planned after these runs was not started.
