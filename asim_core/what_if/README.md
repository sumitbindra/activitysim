# what_if: what does the model do when its inputs change?

Runs an ActivitySim model many times with different inputs and writes one report on what its
outputs did. A model can match today's numbers and still go wrong when an input moves past
what it was estimated on. This shows that before a forecast depends on it.

It shows what the model does. Whether that is right, and what to do next, is for the reader.

It works with asim_core and with ActivitySim 1.x: it runs the command you already use, in its
own folders. The model's files never change.

## Use it

From the repository's folder:

```bash
python asim_core/what_if new my_test.yaml
```

This asks for the command you run the model with, the inputs to vary and their ranges, and the
outputs to report, and writes them to a file you can edit. Then:

```bash
python asim_core/what_if plan my_test.yaml
```

checks the file against the model and lists the runs, without running them.

```bash
python asim_core/what_if run my_test.yaml
```

does the runs and writes `my_test_runs/report.html` and `results.csv`. If it stops part way, or
you add inputs, ranges or runs, the same command does only what's left. If a file in the model's
folders changed since, it does every run again. It can't see changes to the model's code: after
those, give a new output folder with `-o`.

To look for an input by a word in its name:

```bash
python asim_core/what_if find my_test.yaml parking
```

## The file

[examples/mwcog.yaml](examples/mwcog.yaml) is a complete one.

```yaml
scope:
    name: Parking and fuel
model:
    command: asim_core run -c configs -d data     # or activitysim run; folders are relative to this file
    settings: {households_sample_size: 10000}     # optional: settings.yaml for these runs only
runs:
    one_at_a_time: 4      # values to try for each input, with the others as they are today
    together: 20          # runs with every input varied at once
    at_once: 2            # runs at the same time: each needs the memory of one model run
    keep_outputs: False   # True keeps every run's tables, so outputs added later need no new runs
inputs:
    parking cost:
        ptype: lever      # something policy sets; or uncertainty
        min: 0
        max: 3
        address: {file: land_use.csv, column: PRKCST}
outputs:
    drive-alone tours:
        kind: info
        address: (tours.tour_mode == "DRIVEALONE").mean()
```

An input's `address` says where it is in the model:

| What | Address | Without `change` |
|---|---|---|
| A setting | `{file: constants.yaml, setting: costPerMile}`, or `CONSTANTS.costPerMile` for one inside another | set to the value |
| A coefficient, or any cell of a configs CSV | `{file: auto_ownership_coefficients.csv, row: coef_cars2_asc}`; `row` is the text in the first column, and `column` is `value` unless given | set to the value |
| A column of an input table | `{file: land_use.csv, column: PRKCST}`; add `where: "TAZ < 50"` for some rows only | multiplied by it |
| Travel times, costs or fares | `{file: skims.omx, matrix: "WLK_TRN_WLK_IWAIT__*"}`; `*` is any text, and a list is fine | multiplied by it |

`change: set`, `multiply`, `divide` or `add` says otherwise. A list of addresses changes them
together, such as a cost that tour and trip mode choice each have.

`dtype` can be `float`, `int`, `bool` or `cat`, with `values` for `cat`. `default` can be left
out: it is what the model has today, and a different one is an error.

An output's `address` is a pandas expression over the model's output tables, as in ActivitySim's
calibration files. One that gives several numbers, such as
`trips.trip_mode.value_counts(normalize=True)`, becomes one output for each.
`skim("SOV_DIST__MD", trips.origin, trips.destination)` looks up distances or times in that
run's skims. The columns have to be zone numbers of the .omx file.

## The report

- **Worth a look**: for each input, the outputs that at least double or halve, or end with nearly
  everyone or no one; those that turn around part way (rise, then fall); and inputs that changed
  nothing. Groups with less than 1% of the total are left out of this list.
- **One input at a time**: a chart for each input and output, on a shared scale in each row.
- **All inputs varied at once**: how far each output can go, and which inputs it follows.
  The runs are chosen so that no two inputs rise and fall together, which would make one's effect
  look like the other's. That needs more runs than inputs: 5 for each input is a fair start.
- **Every run**, with its inputs, its outputs and any error.

Runs use the same random numbers, so a difference comes from the inputs. A small sample of
households still makes small shares jumpy.

## TMIP-EMAT

The `scope`, `inputs` and `outputs` sections are [TMIP-EMAT](https://tmip-emat.github.io/)'s
scope file, and the two kinds of runs are its univariate and Latin hypercube designs. EMAT leaves
`address` to each model and ignores `model` and `runs`, so an agency that has EMAT can read the
same file there. EMAT's `dist` and `corr` (uneven and linked ranges) aren't supported here.

## Limits

- Zones, households and networks stay as they are: only numbers change. New travel times need
  new skims; here they can only be scaled.
- A run that changes skims makes its own copy of the .omx file, and removes it when it ends.
- Tables have to be CSV files, not HDF5.
