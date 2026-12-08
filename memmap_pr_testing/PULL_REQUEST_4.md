# Pull request 4

**Title:** Skim lookups: map time periods to skims without a Python call per row

**Branch:** `sumitbindra:pr-skim-label-lookups` into `ActivitySim:main`

---

## Summary

Every time-of-day skim lookup (`odt_skims['SOV_TIME']` and the like)
maps each row's time period label to its skim with
`np.vectorize(dict.get)` (`SkimDict.lookup_3d`), which calls Python once
per row, for every skim a formula reads. Trip destination's size terms
(`size_terms.get(df.dest_taz, df.purpose)`, `DataFrameMatrix.get`) do the
same for each row's purpose.

This adds `map_with_dict`, which looks up each distinct label once and
spreads the results back by position (`pd.factorize`; a categorical
column, as `skim_time_period_label(as_cat=True)` gives, through its
codes). It returns the same array, with the same dtype, as
`np.vectorize(mapping.get)`; anything unusual (empty input, missing
values, labels the dict doesn't have) goes to `np.vectorize` itself, so
it behaves, and fails, as before. `lookup_3d`, `DataFrameMatrix.get` and
`DataFrameMatrix.get_cols` use it.

The results are the same, and models run without sharrow get faster
wherever they look up time-of-day skims: destination choice and its mode
choice logsums, tour scheduling's logsums, tour and trip mode choice. On
`prototype_mtc` with all 1,475 zones and 50,000 households, the whole
model took 454 s instead of 658 s.

## Why

Python's profiler on `main`, `prototype_mtc` with all 1,475 zones
(826 skims), 50,000 households, shipped settings:

| Step | Step time | `np.vectorize(dict.get)` |
|---|---|---|
| `workplace_location` | 96 s | 37.5 s (39%), all in time-of-day skim lookups |
| `trip_destination` | 248 s (190 s without the profiler) | 77.5 s (31%): 58 s in time-of-day skim lookups, 19 s in size terms |

In `workplace_location`, the time period column is a categorical:
`np.vectorize` first turns it into an array of Python strings (10.3 s of
the 37.5 s), then calls `dict.get` for each row.

The whole model, same data, `main` and this branch, one run each on the
same machine (Linux, 4 CPUs, 15 GB):

| Step | `main` | this branch | saved |
|---|---|---|---|
| `trip_destination` | 185.3 s | 118.5 s | 36% |
| `workplace_location` | 88.8 s | 49.8 s | 44% |
| `mandatory_tour_scheduling` | 84.6 s | 54.0 s | 36% |
| `non_mandatory_tour_destination` | 82.7 s | 49.4 s | 40% |
| `school_location` | 37.2 s | 22.4 s | 40% |
| `trip_mode_choice` | 20.3 s | 15.0 s | 26% |
| `atwork_subtour_destination` | 14.8 s | 10.7 s | 28% |
| `tour_mode_choice_simulate` | 12.2 s | 9.5 s | 22% |
| **all steps** | **658.2 s** | **453.7 s** | **31%** |

Memory is unchanged (the run's peak 12.6 GB on both).

## Changes

- `activitysim/core/skim_dictionary.py`: `map_with_dict`; `SkimDict.lookup_3d`
  (also used by `MazSkimDict`, so two-zone models get it too),
  `DataFrameMatrix.get` and `DataFrameMatrix.get_cols` call it instead of
  `np.vectorize(dict.get)`.
- `activitysim/core/test/test_skim.py`: `map_with_dict` against
  `np.vectorize` for lists, NumPy arrays, string, object and categorical
  Series (with unused categories), integer and float keys, NumPy integer
  values, values of mixed types, and the fallbacks (same results, same
  dtypes, the same errors); 3-D lookups with a categorical period column;
  `DataFrameMatrix.get` and `get_cols` with string and categorical
  purposes.
- `docs/dev-guide/changes.md`: an entry under Upcoming Changes.

## Testing

- ActivitySim's CI checks, run as its workflow runs them (`uv sync --locked`,
  Python 3.12): all passed: `black --check` (22.12.0);
  pytest of `activitysim.core` (291 passed, and its 9 expected failures),
  `activitysim.abm.models` (96), `activitysim.abm.test` (78),
  `activitysim.cli` (25) and the four tests under `test/` (8).
- `prototype_mtc` with all 1,475 zones, 50,000 households, the whole
  model on `main` and on this branch: every table and column identical,
  every `final_*.csv` byte for byte (but `final_checkpoints.csv`, whose
  timestamps differ), and all 115 matrices of the five trip matrix files
  identical.
- The shipped examples, the whole model on `main` and on this branch,
  compared table by table and column by column: all identical. Times,
  one run each, three runs at a time on the same 4 CPUs:

  | Example | Households | `main` | this branch |
  |---|---|---|---|
  | `prototype_mtc` | all 5,000 | 95 s | 87 s |
  | `prototype_mtc`, 2 processes | all 5,000 | 97 s | 93 s |
  | `prototype_arc` | 4,000 | 141 s | 117 s |
  | `production_semcog` (two zones) | 2,000 | 129 s | 113 s |
  | `prototype_mwcog` | 2,000 | 99 s | 83 s |
  | `prototype_mtc_extended` | 2,000 | 106 s | 96 s |

  The gain grows with the number of zones and rows: these examples have
  25 to 53 zones (SEMCOG's, 184 MAZs), against full MTC's 1,475.
- Windows, where NumPy 1.x's default integer is 32 bits (the tests check
  the dtype against `np.vectorize`'s): Windows 11, Python 3.13, numpy
  2.4: the skim tests, 35 passed; MTC, MTC in two processes, ARC and SEMCOG
  each identical to `main`, one run each (2%, 6%, 16% and -1% faster; ARC's
  mandatory tour scheduling 37.0 to 23.1 s).
- SANDAG's full-scale model (two zones: 4,947 TAZs, 24,333 MAZs, 160 GB
  of skims), 10,000 households, on the same Windows laptop, with this
  branch merged with pull requests 1 to 3 and `memmap_skim_access: flipped`
  (pull request 3 doesn't apply to SANDAG, which has a segments file):
  identical to the run on pull request 1's code. Against an earlier run
  of pull request 2 alone, the steps took 3,511 s instead of 3,879 s (9%):
  `compute_disaggregate_accessibility` 2,167 s against 2,473 s,
  `trip_destination` 400 s against 432 s, `trip_mode_choice` 13.8 s
  against 16.4 s. Steps without time-of-day skim lookups took the same
  time (`compute_accessibility` 485.9 s against 486.2 s,
  `write_trip_matrices` 74.6 s against 75.0 s).

## For reviewers

- **Sharrow** looks up skims through `skim_dataset.py`, which has the same
  pattern in three places, once per table rather than once per skim. It
  isn't changed here.
- **Fallbacks.** `map_with_dict` sends empty input, missing values,
  labels the dict doesn't have, and input that isn't one-dimensional to
  `np.vectorize`, so those cases give exactly what they gave before,
  errors included (the tests check this).
- **The result's dtype** is the first row's result's, as `np.vectorize`
  infers it.
