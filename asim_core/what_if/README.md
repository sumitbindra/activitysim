# what_if: what does the model do when its inputs change?

Runs an ActivitySim model many times with different inputs and writes one report on what its
outputs did. A model can match today's numbers and still go wrong when an input moves past
what it was estimated on. This shows that before a forecast depends on it.

It shows what the model does. Whether that is right, and what to do next, is for the reader.

It works with ActivitySim 1.x and with asim_core: it runs the command you already use, in its
own folders. The model's files never change.

## Install

In the environment that runs the model, from the repository's folder:

```bash
uv pip install -e "asim_core/what_if[emat]"
```

`[emat]` adds [TMIP-EMAT](https://tmip-emat.github.io/), which draws the runs with every input
varied and works out what they mean. It brings about 150 packages. Without it, the runs that
change one input at a time still work.

## Use it

**1. Start a file**, with the line you run the model with:

```bash
what_if init my_test.yaml activitysim run -c configs -d data
```

**2. Add what to vary**, by a word:

```bash
what_if add my_test.yaml parking
```

This lists what fits, with today's values. It looks in names and in what formulas say they are for,
so *parking* finds the column `PRKCST`. Pick a number, give the lowest and highest, with today's value
between them, and it is in the file. A constant that several files have is changed in all of them. Outputs are added the same way:
`what_if add my_test.yaml trips`.

**3. Look for mistakes** before the long runs:

```bash
what_if check my_test.yaml
```

This checks the file against the model, then runs the model at each input's lowest and highest with
1,000 households (`--households` for another number, `--no-trial` for none). It says:

- what is wrong in the file: a name, file or column that isn't there, or one the model doesn't read
- which values stop the model, and with what error
- inputs that change no tour or trip, or none of your outputs
- outputs that have no number
- constants that another file has a copy of, which would stay as it is
- settings files that your command doesn't read, such as `settings_mp.yaml` when it isn't run with `-s`
- constants that the formulas don't use, because a coefficient for each purpose is used in their place
- inputs that no formula uses
- more processes at once than the machine has cores, and too few runs for the inputs

**4. Do the runs**:

```bash
what_if run my_test.yaml
```

This writes a folder, `my_test_runs`, with `report.html`, `results.csv` and `explore.ipynb`. If it
stops part way, or you add inputs, ranges or runs, the same command does only what's left. If a file
in the model's folders changed since, it does every run again. It can't see changes to the model's
code: after those, give a new output folder with `-o`.

If the model fails with one input changed, `run` stops before it varies them all, and the report has
what was done so far.

## The file

[examples/mtc.yaml](examples/mtc.yaml) (ActivitySim 1.x) and [examples/mwcog.yaml](examples/mwcog.yaml)
(asim_core) are complete ones.

```yaml
scope:
    name: Parking and fuel
model:
    command: activitysim run -c configs -d data   # or asim_core run; folders are relative to this file
    settings: {households_sample_size: 10000}     # optional: settings for these runs only
runs:
    one_at_a_time: 4      # values to try for each input, with the others as they are today
    together: 20          # runs with every input varied at once (without this line: 10 for each input)
    checks: 6             # more runs, to check what those say
    at_once: 2            # runs at the same time: each needs the memory of one model run
    keep_outputs: False   # True keeps every run's tables, so outputs added later need no new runs
inputs:
    parking cost:
        ptype: lever      # something policy sets; or uncertainty
        min: 0
        max: 3
        address: {file: land_use.csv, column: PRKCST}
    driving cost:
        ptype: uncertainty
        min: 10
        max: 40
        dist: {name: pert, peak: 20}      # optional: values near 20 are more likely
        corr: {parking cost: 0.5}         # optional: goes up when parking cost does (-1 to 1)
        address: {file: constants.yaml, setting: costPerMile}
outputs:
    drive-alone tours:
        kind: info
        address: (tours.tour_mode == "DRIVEALONE").mean()
what_leads_to:            # optional: results to find the causes of
    - drive-alone tours < 0.1
```

An input's `address` says where it is in the model:

| What | Address | Without `change` |
|---|---|---|
| A setting | `{file: constants.yaml, setting: costPerMile}`, or `CONSTANTS.costPerMile` for one inside another | set to the value |
| A coefficient, or any cell of a configs CSV | `{file: auto_ownership_coefficients.csv, row: coef_cars2_asc}`; `row` is the text in the first column, and `column` is `value` unless given | set to the value |
| A column of an input table | `{file: land_use.csv, column: PRKCST}`; add `where: "TAZ < 50"` for some rows only | multiplied by it |
| Travel times, costs or fares | `{file: skims.omx, matrix: "WLK_TRN_WLK_IWAIT__*"}`; `*` is any text, and a list is fine | multiplied by it |

`change: set`, `multiply`, `divide` or `add` says otherwise. A list of addresses changes them
together.

`dtype` can be `float`, `int`, `bool` or `cat`, with `values` for `cat`. `default` can be left
out: it is what the model has today, and a different one is an error. `dist` and `corr` shape only the
runs with every input varied.

An output's `address` is a pandas expression over the model's output tables, as in ActivitySim's
calibration files. One that gives several numbers, such as
`trips.trip_mode.value_counts(normalize=True)`, becomes one output for each.
`skim("SOV_DIST__MD", trips.origin, trips.destination)` looks up distances or times in that
run's skims. Zone columns have the real zone numbers here, also in a model that numbers zones by position
while it runs. In a model with small zones (MAZ), it looks up the larger ones (TAZ) they are in.

## The report

The top says how many runs there are, and how many of the model's households each one had. Then:

- **Worth a look**: for each input, the outputs that at least double or halve, or end with nearly
  everyone or no one; those that turn around part way (rise, then fall); and inputs that changed
  nothing. Groups with less than 1% of the total are left out of this list.
- **What leads to the results you asked about**: for each line of `what_leads_to`, how often it
  happens and which inputs, in which ranges, lead to it.
- **The meta-model**: how much each input matters to each output, and how close the meta-model is to
  the real one.
- **One input at a time**: a chart for each input and output, on a shared scale in each row.
- **All inputs varied at once**: how far each output goes.
- **Every run**, with its inputs, its outputs and any error.

The sentences are fixed ones, filled in with the runs' numbers when a rule is met (`report.py`). No AI
writes them, and nothing needs the internet. They say what happened, not why.

`explore.ipynb` opens the same runs in EMAT's interactive viewer, in Jupyter.

### The meta-model

EMAT makes a meta-model from the runs with every input varied: a formula that gives nearly the
model's outputs at once. Which inputs matter, and what leads to a result, come from thousands of its
estimates, because a few dozen runs are too few: an input can seem to matter by chance.

It can be wrong too. The report compares it with real runs it never saw, those that change one input
and the `checks`, and says **weak** where it usually misses by more than 10% of an output's range.
More runs `together` make it better. It says nothing about values outside the ranges.

EMAT's draws can have two inputs high in the same runs by chance, and then one looks like the other.
The tool takes the best of 300 draws, and says so if two inputs still move together.

Runs use the same random numbers, so a difference comes from the inputs. A small sample of
households still makes small shares jumpy.

## TMIP-EMAT's own files

The `scope`, `inputs` and `outputs` sections are EMAT's scope file. EMAT leaves `address` to each
model and ignores `model`, `runs` and `what_leads_to`, so EMAT can read the same file. Two things
differ: without `dtype`, an input is a `float` here, and in EMAT a whole number if `min` and `max` are;
and EMAT wants a `default` for each input.

## When a result looks wrong

The report shows how strongly each output responds. If that isn't believable, the number behind it is
in the model's files, and ActivitySim's own calibration brings today's level back afterwards. The
model's own folders stay as they are:

**1. Find the number.** `what_if add my_test.yaml density` lists the settings and coefficients whose
names or formulas mention a word, with the file each is in and its value today.

**2. Change it in a folder of its own.** Copy that one file to a new folder, `my_fix`, and change the
number there.

**3. Calibrate.** Changing a response also moves today's level. In another folder, `calibrate`, put a
`calibration.yaml` and a file of targets (today's shares), and put a copy of the coefficients file it
may change in `my_fix`. Then run the model once:

```bash
activitysim run -c my_fix -c calibrate -c configs -d data -o output
```

`asim_core run` takes the same line and gives the same coefficients. ActivitySim's calibration guide
(`docs/users-guide/calibration.rst`; a version after 1.6) describes both files.

**4. Test again**, with `-c my_fix` first in the scope file's command and without `-c calibrate`.
Compare the two reports: today's level should be the same, and only the response different.

- For today's shares as targets, run step 3 once with the model as it is and `hold_fast` True in every
  row: nothing moves, and `output/calibration/calibration_iteration_records.csv` has them as
  `model_value`.
- Where the choices are in nests, as modes usually are, start with a `damping` of about 0.3. With 1,
  each correction can overshoot, and the shares swing further from the targets with every run.
- Calibration matches the targets it is given and nothing else. With shares by distance as targets, for
  example, the average distance can still end up a little different.

## Limits

- A model that has calibration switched on (`calibration.yaml` with `enable: True`) can't be tested, as
  every run would calibrate it again. Leave that folder out of the command.
- Zones, households and networks stay as they are: only numbers change. New travel times need
  new skims; here they can only be scaled.
- A run that changes skims makes its own copy of the .omx file, and removes it when it ends.
- Tables have to be CSV files, not HDF5.
