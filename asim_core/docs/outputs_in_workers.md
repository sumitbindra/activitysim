# Experiment: the output steps' work done in the worker processes

Branch `claude/outputs-in-workers`. An experiment, kept apart from the main
asim_core branch until it has shown itself.

## The idea

In a multiprocess run, the household steps run in worker processes, each on
its own households. Then the main process, alone, reads every worker's tables
back, puts them together and runs the output steps one after another
(`write_trip_matrices`, `write_tables`, `summarize`). At full MTC scale with
16 processes, that was 4.3 minutes of one process working while the others
had finished (the user's run: write_trip_matrices 89 s, write_tables 81 s,
summarize 89 s), plus about 35 s putting the tables back together.

Here each worker, once its household steps are done, does its share of the
output steps over its own rows. The main process then only combines the
shares:

| Step | A worker's share | The main process |
|---|---|---|
| `write_tables` | its rows of each table split between the processes, as CSV text without the header line, each column of the type the whole table's column has | joins the parts in process order (the whole table's order); with `sort`, merges them in the sorted order, a run of rows at a time |
| `write_trip_matrices` | the preprocessor's columns, the trips grouped by matrix cell; each counted trip's cell and weight; each table's column where it isn't 0 | adds the columns up by cell, works out each cell's mean weight, divides, writes the OMX files |
| `summarize` | its rows of the merged tables the expressions read (persons, households, tours and trips merged), with the preprocessor's columns, AGGREGATE and BIN | joins the rows in process order and evaluates the expressions |

`ASIM_CORE_OUTPUTS_IN_WORKERS=0` turns it off (the main process alone, as
before).

## Why the files stay the same

Every output file must be the one the main process alone writes, byte for
byte (OMX files: every matrix and attribute). The rules that keep it so:

- **Row order.** The main process puts the workers' tables together one
  worker's rows after another (`multiprocess.coalesce`). A worker's rows of
  anything made row by row, joined in process order, are the whole table's.
  So a share is done only where the work goes row by row: the merges (each
  trip's tour, person, household are in the same worker), the preprocessors
  (checked formula by formula: no totals such as `.sum()`, no one-value
  flags, no lookups in a table split between the processes, nothing left to
  1.x's evaluation), and only AGGREGATE and BIN by manual breaks with labels
  (quantile and interval bins use every row's values).
- **Column types.** When the main process puts the tables together, pandas
  decides each column's type from every worker's (a category column whose
  categories differ between workers becomes text; integers with missing
  values elsewhere become floats). Each worker shares one value of each
  column with the others (its first value that isn't missing), so each can
  work out the type the whole table's column gets, and writes its rows with
  it.
- **Sums.** A matrix cell is the sum of its trips' values divided by their
  mean weight, added up by pandas (compensated summation) in the trips'
  order. Where every value is a whole number of 1/65536ths (counts; MTC's
  shared-ride counts divided by 2), any order gives the same sum, so the
  workers' sums are simply added up. Where it isn't (MTC's 3+ shared-ride
  counts, divided by 3.33), the main process adds each trip's value in the
  whole table's order, as before. The mean weights are worked out the same
  way from every trip's weight. Workers send only values that aren't 0
  (most trips count in one mode and one period), so the main process gets
  a few numbers per trip, not one per table.
- **When a share can't be done, the step runs as before.** A worker writes a
  `done` mark for each share it did; the main process combines a step only
  if every worker has one. A step that changes the tables (adds columns)
  ends the shares: those after it would be worked out from tables the main
  process no longer has.

## Results

MTC, full zones (1,454), 300,000 households, 4 processes, a 4-core machine
(the main process's time for each output step; the workers' shares run at the
same time in every worker):

| | Before | After | Each worker's share |
|---|---|---|---|
| write_trip_matrices | 17.2 s | 8.0 s | 2.0–2.2 s |
| write_tables | 9.2 s | 0.9 s | 1.8–2.1 s |
| summarize | 9.5 s | 4.4 s | 2.6–2.8 s |
| **The output steps in the main process** | **36.4 s** | **13.9 s** | 6.5–7.6 s |
| Main process's peak in summarize | 6.9 GB | 2.8 GB | |
| The machine's peak (sampled each second) | 5.0 GB | 5.1–5.4 GB | |

So at this size the tail goes from 36 s to about 21 s (14 s in the main process
after the workers' 7 s). With more processes each worker's share is smaller
(1/16 of the rows at 16 processes, not 1/4), so the gain grows. The household
steps took 259 to 309 s in runs of the same code on this shared machine, so the
whole runs' times say nothing here; the tail's do.

Two of the changes make the main process faster whether or not the workers do
a share, with the same files:

- **Decoded columns** (`decode_columns`, zone positions back to zone IDs) were
  mapped with a Python call per row; now all rows at once (the type pandas'
  `map` would give, taken from `map` over one row of each kind).
  `write_tables` in one process: 7.9 s to 3.3 s at 300,000 households.
- **Bin labels** (1.x's `construct_bin_labels`, used by summarize's
  `spaced_intervals`, `quantiles`, ...) were made row by row; now 1.x's own
  code makes them over one row of each bin in use, and each row gets its bin's.
  1.1 s to almost nothing at 300,000 households.

The main process's combine at 300,000 households, where its time goes:
trip matrices 4.9 s (the OMX files written by 2 processes, and the sums), and
summarize 4.4 s (the expressions over every row, 3 s; loading the workers'
merged tables, 1.7 s).

### Checked

- MTC example, 2 processes: all 37 output files the same as the main process
  alone writes (CSV byte for byte, OMX every matrix and attribute).
- `test_mtc_in_two_processes_matches_1x_in_two_processes`: 39 of 39 files
  exactly 1.x's, with all three shares done in the workers.
- `test_sandag_two_zone_in_two_processes_matches_1x_in_two_processes`: 39 of
  39 exactly 1.x's, with trip matrices (SAVE_TRIPS_TABLE: the saved columns
  from the shares) and `write_tables` (sorted: the merge) done in the workers.
- Full MTC zones, 300,000 households: every CSV (tables and the 24
  summaries), the data dictionary and the 5 OMX files the same as the run
  without shares.
- The whole asim_core test suite: 672 passed.

### What didn't work at first

- **Nothing was shared.** `write_trip_matrices` had no share yet and stopped
  the later steps' shares; the rule is now that only a step that changes the
  tables stops them.
- **Only households and persons were written by the workers.** The tables
  split between the processes were worked out before the household steps
  made tours and trips; now from each worker's tables at the end.
- **The row-by-row check turned away MTC's trip matrices**, for a lookup of
  each trip's tour (`trips.tour_id.map(tours.number_of_participants)`). A
  household's persons, tours and trips are always in the same worker (the
  household steps rely on it), so such lookups are row by row.
- **SANDAG had no shares**: its trip matrices save columns to the trips
  (SAVE_TRIPS_TABLE), so every later step's share would have been out of
  date. The share now returns the columns (text columns with every worker's
  categories, sorted, as the whole table's), and the main process takes them
  from the shares.
- **The sorted merge failed** on pyarrow's sort order (unsigned integers;
  taking row offsets from them gave floats).
- **Disk**: each full-zone run keeps its own 6.7 GB skim cache.

### Not shared (the step runs in the main process as before)

summarize with quantile or interval BINs on the merged tables, or a
preprocessor with totals (`.sum()`, ...); trip matrices or summarize
preprocessors with random draws or formulas left to 1.x's evaluation;
Parquet output; a table whose decoded columns are positions in a table split
between the processes; a run with households set aside
(`skip_failed_choices`) in trip matrices.

## Next

- **The main process still reads every worker's tables back** and puts them
  together (about 35 s at full MTC scale, and about 7.7 GB held). When every
  output step is combined from shares, MTC's last group needs only the land
  use and the tables' column lists, so this could be skipped.
- **The three combines don't depend on each other** and could run side by
  side in the main process. Measured, not built (the combines on the 300,000
  households run's shares, threads in one process): one after another 10.4 s
  (14.8 s the first time, files not yet cached), side by side 7.4 s, about the
  longest one (trip matrices, slowed from 5.1 s by the others). Building it
  means the runner running some steps at once.
- **Putting the workers' tables back together** took about 6 s of the
  households group at 300,000 households (4 processes) and 34 s at full MTC
  scale (16 processes).
- **summarize's expressions** still run once over every row in the main
  process (3 s at 300,000 households).
