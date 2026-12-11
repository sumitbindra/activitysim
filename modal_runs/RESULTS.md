# SANDAG at full scale: asim_core and ActivitySim 1.x compared

The first runs of SANDAG's ABM3 at full sample size: every household of the
region, on its full-scale data. All of them ran on Modal on December 11,
2026, on identical machines, with the same data, settings and software. This
page is the record to compare later runs against. The details of each set
are in [results_p25.md](results_p25.md) and [results_p100.md](results_p100.md).

## What was run

- **Model and data:** SANDAG's ABM3 example
  ([sandag-abm3-example](https://github.com/ActivitySim/sandag-abm3-example)
  at 68b23d4) on its full-scale data: 4,947 TAZs, 24,333 MAZs, 1,276,883
  households, 31 GB of inputs. All 52 model steps, from the input files to
  the output files.
- **Settings:** SANDAG's own, with two changes for every run: shadow pricing
  off, and SANDAG's multiprocess groups run in the number of processes shown.
- **Machines:** Modal, preemptible, one physical core per process, 336 GiB
  of memory, 512 GiB of local disk. Python 3.11.12; NumPy 2.2.6, pandas
  2.3.2, numba 0.62.0, sharrow 2.16.2 (`modal_runs/app.py` pins every
  package).
- **Times:** the model is every step plus each program's own setup and
  multiprocessing, timed apart from copying the data and from preparing
  skims or compiled code. Peak memory is the whole machine's (Modal's
  cgroup), including cached pages of memory-mapped skim files.
- **Costs:** estimates at Modal's list prices for preemptible machines
  (8 cores and 336 GiB: about $3.06 an hour; 16 cores: about $3.44).

## The comparison at 100% (1,276,883 households)

| | asim_core | 1.x with the 5 PRs | asim_core | 1.x with sharrow | 1.x as SANDAG runs it |
|---|---|---|---|---|---|
| Processes | 8 | 8 | 16 | 8 | 16 / 8 |
| Prepared before the model | skim file, **11.9 min** | memory-mapped skim files (160 GB), **13.6 min** | skim file, 9.0 min | compiled code, **91.6 min** (once) | nothing (skims read in the model) |
| **Model** | **62.1 min** | **195.7 min** | **50.2 min** | did not finish | did not finish |
| of which the steps | 59.5 min | 187.4 min | 47.4 min | | |
| **Peak memory** | **49 GB** | **239 GB** | 58 GB | ran out (336 GB) | ran out (336 GB) at 16 |
| Outcome | finished | finished | finished | out of memory 38 min in, in mandatory tour scheduling (22 steps done) | with chunking on; 16: out of memory in workplace location; 8: stopped by Modal (preempted) |
| Cost | $4.15 | $11.07 | $3.81 | $6.61 | |

- **asim_core against 1.x with the five pull requests, 8 processes each:**
  3.2 times as fast, with 4.9 times less memory.
- **1.x with the pull requests** ran with 1.x's own chunking on (20,000
  choosers per process) and location logsums computed in blocks (the
  harness's `location_logsum_blocks` patch). Without those, 1.x as SANDAG
  runs it ran out of memory. asim_core needs neither.
- **1.x with sharrow** ran with the same chunking. Its compile is done once
  per model and sharrow version and is reused after; it ran out of memory in
  a step 1.x doesn't chunk (tour scheduling), with its skims in memory.
- **Both asim_core runs** wrote their trip matrices and tables with the old,
  one-process writers (15.9 and 16.8 min for the trip matrices). The faster
  writers merged since then haven't been measured at this scale.

### The slowest steps, 8 processes (minutes)

| Step | 1.x with the 5 PRs | asim_core | |
|---|---|---|---|
| trip_destination | 69.8 | 16.8 | 4.1 times |
| write_trip_matrices (one process) | 24.0 | 15.9 | 1.5 times |
| workplace_location | 13.5 | 2.9 | 4.6 times |
| non_mandatory_tour_destination | 13.4 | 2.9 | 4.5 times |
| non_mandatory_tour_scheduling | 11.6 | 2.8 | 4.2 times |
| mandatory_tour_scheduling | 10.9 | 2.9 | 3.8 times |
| vehicle_type_choice | 5.0 | 1.2 | 4.3 times |
| write_data_dictionary (one process) | 4.5 | 0.0 | |
| school_location | 4.3 | 1.0 | 4.4 times |
| compute_disaggregate_accessibility | 3.8 | 0.9 | 4.1 times |
| write_tables (one process) | 3.6 | 4.3 | 0.8 times |
| trip_mode_choice | 3.5 | 1.1 | 3.2 times |

## The comparison at 25% (319,221 households, 16 processes)

| | asim_core | 1.x as SANDAG runs it | 1.x with sharrow |
|---|---|---|---|
| Prepared before the model | skim file, 12.5 min | nothing (skims read in the model) | compile stopped by Modal (preempted) after 24 min |
| **Model** | **18.6 min** | **54.0 min** | not reached |
| of which the steps | 16.3 min | 38.5 min | |
| **Peak memory** | **42 GB** | **280 GB** | |
| Cost | $1.95 | $3.50 | $1.36 |

1.x as SANDAG runs it here: skims in memory, numexpr on, no chunking.
asim_core: 2.9 times as fast, with 6.7 times less memory.

## Results

| | 100%: 1.x with the PRs | 100%: asim_core, 8 | 100%: asim_core, 16 | 25%: 1.x | 25%: asim_core |
|---|---|---|---|---|---|
| households | 1,276,883 | 1,276,883 | 1,276,883 | 319,221 | 319,221 |
| persons | 3,282,455 | 3,282,455 | 3,282,455 | 817,998¹ | 817,998 |
| vehicles | 2,276,646 | 2,276,647 | 2,276,647 | 568,777 | 568,778 |
| tours | 4,524,996 | 4,525,001 | 4,525,004 | 1,126,521 | 1,126,524 |
| trips | 12,877,426 | 12,877,458 | 12,877,468 | 3,205,610 | 3,205,634 |

¹ The same sampled households as asim_core's (SANDAG's seed), and with them the same persons.

Close, not identical. At 25% the first differences are in the accessibility
steps: compute_accessibility's values by at most 1e-7 relative, and
disaggregate accessibility's logsums by up to 0.25%; a few choices follow.
Not yet explained (candidates: 1.x as SANDAG runs it uses numexpr, which
rounds differently from asim_core's reference; disaggregate accessibility
hadn't been compared at full scale before). asim_core also differs slightly
between 8 and 16 processes. On SANDAG's example data, asim_core matches 1.x
exactly, in one process and in two: every step and all 39 output files.
Sharrow computes in 32-bit, so its results differ from 1.x without sharrow.

## The runs

| Run | Program | Sample | Processes | Code |
|---|---|---|---|---|
| `1211-055248-asim_core-p100_p8-4b52` | asim_core | 100% | 8 | `modal-sandag-runs` 9e6496f |
| `1211-060743-asim1-p100_prs_latest_p8-8ab8` | 1.x + 5 PRs | 100% | 8 | `all-prs-latest` 7f7df79, runner 9e6496f |
| `1211-044508-asim_core-p100-409d` | asim_core | 100% | 16 | `modal-sandag-runs` 484148d |
| `1211-113307-asim1-p100_sharrow_p8-b36b` | 1.x + sharrow | 100% | 8 | `modal-sandag-runs` 31e9829 |
| `1211-044843-asim1-p100_chunked-df7c` | 1.x as SANDAG runs it | 100% | 16 | `modal-sandag-runs` |
| `1211-052056-asim1-p100_chunked_p8-ca88` | 1.x as SANDAG runs it | 100% | 8 | `modal-sandag-runs` |
| `1211-033630-asim_core-p25-3481` | asim_core | 25% | 16 | `modal-sandag-runs` 42420bd |
| `1211-033626-asim1-p25-f158` | 1.x as SANDAG runs it | 25% | 16 | `modal-sandag-runs` 42420bd |
| `1211-150554-asim1-p25_sharrow-dd6b` | 1.x + sharrow | 25% | 16 | `modal-sandag-runs` 31e9829 |

Each run's spec, status, summary (time per phase and per step, peak memory
by phase), memory every 2 seconds, step profiles, log and outputs are on the
Modal volume `sandag-runs`, under `runs/<run>/`.
