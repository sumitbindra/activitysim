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

To be filled in.
