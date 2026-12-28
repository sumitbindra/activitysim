# Calibrate a model and test it, in one run

Calibration makes a model match today's numbers. It doesn't show how the model
responds when something changes, and a calibrated model can still respond the
wrong way: more cars where homes are built closer together, or fewer cars when
people earn more.

So a run that calibrates the model also tests it, by itself:

1. **Test**: change one input at a time (income, fares, ...), and see whether
   the outputs go the way you said they should.
2. **Calibrate**: move the coefficients until the model meets its targets, and
   then run the whole model once more with them, from its input files.
3. **Test again**, with the new coefficients.
4. **One report** of it all: which targets are met, which responses are as
   expected, before the calibration and after it, and which coefficients to
   look at if one isn't.

The tests always come with a calibration: there is no setting that turns them
off. The other way round, you can run the tests by themselves, without a
calibration ([part 4](#4-test-without-calibrating)).

The report is written twice with the same content: `calibration_report.html`
for people, and `calibration_report.md` as plain text, for an AI agent or a
terminal.

Contents: [Install](#1-install) · [Try it](#2-try-it) ·
[See it catch a mistake](#3-see-it-catch-a-mistake) ·
[Test without calibrating](#4-test-without-calibrating) ·
[Ordinary runs](#5-what-an-ordinary-run-says) ·
[Your own model](#6-use-it-with-your-own-model) ·
[What the results mean](#7-what-the-results-mean) ·
[For an AI agent](#8-for-an-ai-agent) ·
[Messages](#9-messages-and-what-to-do) · [Limits](#10-limits) ·
[Run its own tests](#11-run-its-own-tests) ·
[With each household's day](#12-with-each-households-day)

## 1. Install

You need Git, and either [uv](https://docs.astral.sh/uv/getting-started/installation/)
0.13.4 or newer (`uv --version` says which you have) or Python 3.11 or 3.12
with pip. ActivitySim itself isn't needed for this example.

Get the branch, and go to its folder. **Every command on this page is run from
this folder.**

```bash
git clone --depth 1 --branch household-day https://github.com/sumitbindra/activitysim.git
```

```bash
cd activitysim
```

Make an environment in `asim_env`, and install asim_core in it. With uv:

```bash
uv venv --python 3.11 asim_env
```

```bash
uv pip install --python asim_env -e "./asim_core[omx,sensitivity,calibration]"
```

Or with pip:

```bash
python -m venv asim_env
```

```bash
asim_env/bin/python -m pip install -e "./asim_core[omx,sensitivity,calibration]"
```

Switch the environment on:

```bash
source asim_env/bin/activate
```

On Windows, that is `asim_env\Scripts\activate`, and the pip command starts
with `asim_env\Scripts\python`.

To see that you have the right version, this has to print a line with
`--sensitivity`:

```bash
asim_core run --help
```

To install it next to ActivitySim, in the environment that your own model
runs in, see [the README](../README.md#1-install-it-into-your-models-environment),
with `@household-day` in place of `@asim_core`.

## 2. Try it

The example calibrates how many cars the homes of the MTC example own, with
1,000 of its homes. Its settings are in
[`asim_core/configs/calibrate_and_test`](../configs/calibrate_and_test). Copy
them to a folder to work in:

```bash
mkdir try
```

```bash
cp -r asim_core/configs/calibrate_and_test try/configs
```

**A calibration writes the new coefficients into the first configs folder that
has the file.** So copy the coefficients there too, and the example itself
stays as it is:

```bash
cp activitysim/examples/prototype_mtc/configs/auto_ownership_coefficients.csv try/configs/
```

Look for mistakes first. It takes a few seconds, and doesn't run the model:

```bash
asim_core check -c try/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data
```

A model on this branch needs a `day_state.yaml`. The example's turns nothing
on, so that this page's results are the same as without it.
[Part 12](#12-with-each-households-day) turns it on.

After the list of the model's steps, the check says what a run will do:

```text
Calibration (calibration.yaml) is on: a run changes the coefficients of auto_ownership_simulate in the configs folders, and ends with the whole model once more

Sensitivity tests (sensitivity.yaml) are on: 12 runs of the model before the calibration, and up to 12 runs of the model after the calibration
```

Below that, `no problems` and `Input checks: 0 errors` mean that the model is
ready to run.

Then run it. This is the ordinary run command, and it takes about a minute and
a half on a machine with 4 cores:

```bash
asim_core run -c try/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data -o try/output
```

Among the lines that it prints:

```text
sensitivity tests: before the calibration
sensitivity tests: 4 of 4 responses are as expected
calibration: auto_ownership_simulate: round 1, run 1: 0 of 2 targets met; furthest off: coef_cars1_asc, by 0.104
calibration: auto_ownership_simulate: round 1, run 2: 2 of 2 targets met; furthest off: coef_cars2_asc, by 0.015
calibration: the final run: the whole model from its input files, with the last coefficients
calibration: auto_ownership_simulate: final run: 2 of 2 targets met; furthest off: coef_cars2_asc, by 0.015
calibration: done after round 1 of 1: every target met
calibration and sensitivity tests: 2 of 2 targets are met, and 4 of 4 responses are as expected (before the calibration: 4 of 4)
```

Open `try/output/calibration_report.html` in a browser, or print the same as
text:

```bash
cat try/output/calibration_report.md
```

It starts like this:

```text
- **It matches its targets.** 2 of 2 targets are met. That is in the final run: the whole model, from its input files, with the new coefficients.
- **It responds as expected.** 4 of 4 responses are as expected. Before the calibration it was 4 of 4.
```

Two tables follow. The first has each target, and the coefficient that was
moved for it:

```text
| Homes with 1 car | auto_ownership_simulate | 0.284, give or take 0.02 | 0.388 | 0.291 | met | `coef_cars1_asc` | 1.19 to 0.874 |
```

The second has each response, with half of today's income to twice of it, and
so on:

```text
| income up | cars per household goes up | 0.356 to 0.437 (as expected) | rises: 0.367 to 0.477 | as expected |
```

So with half the income a household has 0.367 cars, and with twice the income
0.477. That is up, as the rule says.

The same command again does nothing new: the calibration is done, and so are
the tests. To start over, delete `try` and go from the top of this part.

## 3. See it catch a mistake

This makes a second folder, in which the income coefficients of car ownership
have the wrong sign, as after an estimation that went wrong:

```bash
mkdir mistake
```

```bash
cp -r asim_core/configs/calibrate_and_test mistake/configs
```

```bash
python -c "import pandas as pd; f = 'auto_ownership_coefficients.csv'; t = pd.read_csv('activitysim/examples/prototype_mtc/configs/' + f, comment='#'); t.loc[t.coefficient_name.str.contains('hh_income'), 'value'] *= -1; t.to_csv('mistake/configs/' + f, index=False)"
```

```bash
asim_core run -c mistake/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data -o mistake/output
```

The calibration still meets every target, and the tests still find the
mistake, both before it and after:

```text
sensitivity tests: as income goes up, expected: cars per household goes up. Wrong way (0.159 to 0.123)
calibration: done after round 1 of 1: every target met
sensitivity tests: as income goes up, expected: cars per household goes up. Wrong way (0.457 to 0.355)
calibration and sensitivity tests: 2 of 2 targets are met, and 3 of 4 responses are as expected (before the calibration: 3 of 4)
```

`mistake/output/calibration_report.md` says where it comes from, and lists the
coefficients to look at, with their values:

```text
- **income up, cars per household goes up: wrong way.** It was so before the calibration too, so the calibration isn't the cause. Adjusting constants to meet targets doesn't repair it: look at the coefficients under Where to look.
```

To have such a run stop before it calibrates, add a line `stop_if_wrong: True`
to `sensitivity.yaml`.

## 4. Test without calibrating

With `--sensitivity`, the run command only tests the model as it is now.
Nothing is calibrated, and no coefficient is changed. Use it right after an
estimation, or after changing a coefficient by hand:

```bash
asim_core run --sensitivity -c try/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data -o try/output_test
```

The report is `try/output_test/sensitivity/report.html`, and `report.md` next
to it has the same as text.

asim_core doesn't estimate. New coefficients from ActivitySim's estimation are
CSV files: put them in a folder, and name it first (`-c new_coefficients -c
...`).

## 5. What an ordinary run says

Each time, the result is written to `sensitivity_record.yaml`, next to
`sensitivity.yaml`. Later, a run that doesn't test anything says in its first
lines what came of the last tests, and what changed since. To see that, turn
the calibration of the example off, change a coefficient, and run it:

```bash
python -c "p = 'try/configs/calibration.yaml'; t = open(p).read(); open(p, 'w').write(t.replace('enable: True', 'enable: False'))"
```

```bash
python -c "import pandas as pd; p = 'try/configs/auto_ownership_coefficients.csv'; t = pd.read_csv(p); t.loc[t.coefficient_name == 'coef_cars3_asc', 'value'] += 1; t.to_csv(p, index=False)"
```

```bash
asim_core run -c try/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data -o try/output_ordinary
```

```text
4 of 4 were as expected when last tested
expected responses: changed since: auto_ownership_coefficients.csv. To test it: the same command with --sensitivity
```

Keep `sensitivity_record.yaml` with the model's configs, in version control
too, so that everyone who runs the model sees what was tested. A model without
a `sensitivity.yaml` runs as always, and says nothing of this.

## 6. Use it with your own model

Put these files in a folder of their own, and name it first: `-c calibrate -c
configs`. An ordinary run leaves that folder out.

| File | What it is |
|---|---|
| `calibration.yaml` | Which steps to calibrate. The same file as ActivitySim 1.x's ([its guide](../../docs/users-guide/calibration.rst)). |
| the targets (CSV) | For each target: the coefficient to move, the model's value as a formula, the value it should have, limits and tolerance. The same file as 1.x's. |
| copies of the coefficient files to calibrate | The calibration writes to these. Without copies, it writes to the model's own. |
| `sensitivity.yaml` | How the model should respond. |
| `settings.yaml` | Optional: `inherit_settings: True` and a smaller `households_sample_size`. |

Without a `sensitivity.yaml` that has inputs, there is nothing to test. The
calibration still runs, as ActivitySim 1.x's does, but the log warns at the start
and at the end that nothing was tested, and so does the report.

**Check the option that has no constant.** In a choice such as the tour's mode,
one option has no constant, so no coefficient can move it. It gets what the
others leave. Each of them can be within its tolerance while this one is well
off, and nothing says so. Give it a row in the targets too, and leave
`coefficient` empty:

```
description,coefficient,model_value,target_value,hold_fast,min,max,damping,method,tolerance
bus share,coef_bus,tours.tour_mode.eq('BUS').mean(),0.12,False,-5,5,1,log_ratio,0.005
walk share,coef_walk,tours.tour_mode.eq('WALK').mean(),0.10,False,-5,5,1,log_ratio,0.005
drive share,,tours.tour_mode.eq('DRIVE').mean(),0.78,,,,,,0.005
```

The row needs a description, the two values and a tolerance. It counts as a
target. In a file with such a row, every coefficient goes on moving until all
the rows are met, so allow more runs of the step (`submodel_max_iterations`),
and give every option but this one a row with a coefficient. If the shares
swing from one run to the next, lower `damping`, for example to 0.5.
ActivitySim 1.x doesn't have such rows.

**Steps with files for each segment.** The settings of some steps, such as
`mandatory_tour_scheduling` and `stop_frequency`, name a `SPEC` and a
`COEFFICIENTS` file for each segment, and none for the whole step. Put those of
the segment to calibrate in a small settings file of their own, for example
`work_departures.yaml`:

```yaml
SPEC: tour_scheduling_work.csv
COEFFICIENTS: tour_scheduling_work_coefficients.csv
```

and name it in `calibration.yaml`. The step's own settings stay as they are:

```yaml
model_settings:
  mandatory_tour_scheduling:
    model_settings_file: work_departures.yaml
    calibration_spec: work_departure_targets.csv
```

One calibration can have one segment of a step. ActivitySim 1.x has this setting
too.

A `sensitivity.yaml` with one rule:

```yaml
runs:
  one_at_a_time: 3      # values of each input, from its min to its max
  together: 0           # no runs with every input varied at once
  at_once: 1            # runs at the same time. Each needs the memory of a normal run

inputs:
  income:
    ptype: uncertainty  # or lever: something that policy sets
    desc: Times today's household income
    min: 0.5
    max: 2
    address: {file: households.csv, column: income}

outputs:
  cars per household:
    step: auto_ownership_simulate
    address: households.auto_ownership.mean()

expect:
  - {when: income, then: cars per household, goes: up}
```

- An **input** is one of these, by its exact name in your files:
  - a column of a data table: `{file: land_use.csv, column: PRKCST}`, as the
    CSV file names it. It is multiplied, so `min: 0.5` is half of today's;
  - matrices of an OMX file: `{file: skims.omx, matrix: "*_FAR__*"}`, also
    multiplied. `*` stands for any text;
  - a setting: `{file: constants.yaml, setting: costPerMile}`. It is set to
    the value;
  - a coefficient: `{file: coefficients.csv, row: coef_name}`. It is set to
    the value.

  `change: multiply`, `divide`, `add` or `set` says it if that isn't what you
  want. The range has to include today's value: 1 for what is multiplied.
- An **output** is a [pandas](https://pandas.pydata.org) formula with the
  model's final tables (`households`, `persons`, `tours`, `trips`,
  `land_use`), which `output_tables` in `settings.yaml` has to write as CSV or
  Parquet. `step` is the step that it comes from, by its name in `models` in
  `settings.yaml`. If every output has one, the test runs end after the last
  of those steps. That saves most of the time.
- A **rule** has the name of an input after `when` and of an output after
  `then`. `goes` is `up`, `down`, `not up` or `not down`: what the output does
  when only that input goes up. If there is evidence for how large the
  response should be, add `elasticity: [-0.35, -0.15]` and `source:`.

Nothing is guessed. `asim_core check` looks up every name in the model's files
before anything runs, and says which one it can't find.

**Find the names.** `asim_core find` lists what the model has for a word: by its
name in the files, or by what a formula says it is for. With the example:

```bash
mkdir mine
```

```bash
mkdir mine/configs
```

```bash
asim_core find parking cost -c mine/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data
```

```text
Inputs
  1  {file: land_use.csv, column: PRKCST}  today: average 181.6, from 82 to 318.9  (used for: _dest_hourly_peak_parking_cost)
  2  {file: land_use.csv, column: OPRKCST}  today: average 560.2, from 225 to 1,085  (used for: _dest_hourly_offpeak_parking_cost)
  3  {file: tour_mode_choice.yaml, setting: CONSTANTS.costShareSr2}  today: 1.75  (used for: SHARED2FREE - Parking cost)
     and in trip_mode_choice.yaml: CONSTANTS.costShareSr2
```

The part in braces is the `address`. Write it into the file yourself, or have
the command do it: with `--add`, the numbers from the list (`1 2`, or `1-2`), and
the range. This
makes one input that changes both parking costs, from half to three times
today's:

```bash
asim_core find parking cost -c mine/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data --add 1 2 --min 0.5 --max 3
```

It writes to `sensitivity.yaml` in the first of the folders that has one, or
makes one in the first folder, and leaves the rest of the file as it is.
Without `--name "..."`, the input is called what you searched for. The usual
outputs are found in the same way:

```bash
asim_core find tours mode -c mine/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data --add 1
```

One word is best to start with. `find` only knows the words that the model's
own files use: "gasoline" finds nothing in a model that calls it
`costPerMile`.

A run also needs a `day_state.yaml` on this branch. This one turns nothing on:

```bash
cp asim_core/configs/calibrate_and_test/day_state.yaml mine/configs/
```

**Look for mistakes before the long runs.** An input can do nothing without any
error, and all its runs then look like a model that doesn't respond. `asim_core
check` reads the model's files, and warns when

- the formulas don't use a constant, because a coefficient file has the same
  name with a value for each purpose (`COEFFICIENT_TEMPLATE`), which is used in
  its place. It says which coefficients to list instead;
- another file has the same constant or coefficient, which stays as it is;
- no formula uses it at all, or this run doesn't read that settings file;
- it is 0 today and multiplied, or the range looks like values where it is
  times today's;
- there are few runs for so many inputs.

With `--trial`, it also runs the model with each input at its lowest and its
highest, with 1,000 households (`--trial 5000` for another number):

```bash
asim_core check --trial -c mine/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data -o mine/output
```

```text
Trial: each input at its lowest and highest, with 1,000 households
  the model runs with all of them, and every input changes an output
```

Otherwise it says which value the model stops with, which input gives the same
tours and trips as today, which one changes them but none of the outputs, and
which output has no number. That is two runs for each input and one more, so it
takes minutes where the tests take hours. It finds what is broken. It doesn't
show how large a response is, and with so few households a small effect can be
missing. The exit code is 1 if a value stops the model.

`check` looks at the tests if a run would make them: with `enable: True` or a
calibration. For a file with `enable: False`, add `--sensitivity`, as for `run`.
`--trial` does so by itself.

Good rules to start with, whatever the model: more income, more cars; more
homes and people on the same land, fewer cars; a higher parking cost, less
driving alone; a higher fare, fewer transit tours. A rule about each calibrated
step is best: the report names the calibrated steps that no rule is about.

How many runs: one, plus the values of each input, before the calibration and
again after it. With 4 inputs and 3 values, that is 12 and 12. A run is as long
as an ordinary run up to the last `step`, so use a smaller
`households_sample_size`, such as a few thousand homes. To test with another
number than the calibration has, put it in `sensitivity.yaml`:

```yaml
settings:
  households_sample_size: 5000
```

These settings are for the test runs only, and win over the command line there:
with `--households_sample_size 20000` or `-m 8` on it, the calibration uses
those, and the tests use what `sensitivity.yaml` says. The log says so.

Other settings of `sensitivity.yaml`:

| Setting | What it does |
|---|---|
| `stop_if_wrong: True` | A response that isn't as expected is an error, not a warning. The run ends with exit code 1, and a wrong response before the calibration stops it before any coefficient is changed. |
| `enable: True` | Every run is these tests, as with `--sensitivity`. A run that calibrates makes them either way. |
| `runs: together`, `checks` | Runs with every input varied at once, after the calibration, for the meta-model: how much each input matters. Without `together`, 10 for each input. |

`-m 4` runs the model in 4 processes, as in any other run, with the same
results.

**More rounds.** Some of the steps before a calibrated one use its coefficients
too: where people work depends on how they can get there. While the step is
calibrated, they aren't run again. With `global_iterations: 3` under `run`,
every round after the first begins with the first of these steps, so the
coefficients are matched to the workplaces that they lead to. It stops earlier,
once every target is met in a round where nothing had to move. The log names the
steps, which are found from the files that each step reads. Ask for 3 rounds
when you calibrate tour or trip modes. With 1, the final run says if a target
was lost.

**The final run.** A calibration ends with the whole model, from its input
files, with the last coefficients. All the output tables, and the tables kept
after each step, are of that run. They are the ones that an ordinary run with
the new coefficients gives. The targets are looked at again in it, and if one
that was met isn't any more, the log and the report say which. It takes as long
as an ordinary run.

ActivitySim 1.x has no final run, and its rounds don't run earlier steps again.
For its order, to compare with it, put this in `calibration.yaml` (1.x itself
refuses a file with this line):

```yaml
run:
  final_run: False
```

**Start the calibration partway.** An ordinary run keeps the model's tables
after every step in its output folder. A later run with the same output folder
can start after one of them, and a calibration can too: with `-r STEP`, or
`resume_after: STEP` in `settings.yaml`. To try it with the example, after part
5, turn its calibration on again, and start it after `compute_accessibility`:

```bash
python -c "p = 'try/configs/calibration.yaml'; t = open(p).read(); open(p, 'w').write(t.replace('enable: False', 'enable: True'))"
```

```bash
asim_core run -c try/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data -o try/output_ordinary -r compute_accessibility
```

- The coefficients come out the same as from the beginning, as long as nothing
  that the earlier steps use changed since the ordinary run.
- Name a step that comes before all that are calibrated. With a later one, the
  run stops at once and says so.
- Only the calibration starts there. Its final run, and the tests before and
  after it, always run the model from the beginning.

## 7. What the results mean

| Result | Meaning |
|---|---|
| as expected | The output goes the way of the rule. |
| wrong way | It goes the other way. |
| both ways | It goes up in one part of the range, and down in another. |
| no response | It changes by less than 1% of today's value. Often the step doesn't use the input, or a unit is wrong, such as cents for dollars. |
| not known | Some of the runs failed, or gave no number. |
| met, not met | Whether the model is within the target's tolerance. |

What to do with them:

| Targets | Responses | What it means |
|---|---|---|
| met | as expected | The model matches today and responds as you said it should. |
| met | not tested | Only half of the answer. Add a `sensitivity.yaml`, and run with `--sensitivity`. |
| met | wrong before and after | Something was wrong before the calibration: an estimated coefficient, a unit, the data. Calibrating again doesn't repair it. Look at the coefficients under *Where to look*. |
| met | as expected before, wrong after | The calibration did it. Look at the coefficients that moved most, and at their limits in the targets file. |
| met, but not in the final run | any | The steps before the calibrated one changed with the new coefficients. Ask for more rounds (`global_iterations`), and run it again in the same output folder: it goes on from there. |
| not met | any | See the report: more runs of the step can help, or a coefficient is at its limit and the target may not fit the model. |

The rules are yours. A wrong response can also mean that the rule is wrong.

## 8. For an AI agent

1. Run part 1, then part 2 or your own model's folders. For your own model, take
   the names from `asim_core find`, and run `asim_core check --trial` before the
   tests ([part 6](#6-use-it-with-your-own-model)). Its exit code is 1 if
   something would stop them. Read its warnings too.
2. Exit code 0 means that the run finished, not that all is well. Exit code 1
   means that it didn't finish, or that a response is wrong with
   `stop_if_wrong: True`. The last lines say why.
3. Read `<output>/calibration_report.md`, and start with *In short*. It is the
   whole result, and needs no other file. After `--sensitivity`, read
   `<output>/sensitivity/report.md`.
4. For the numbers, unrounded, in the output folder:

   | File | What is in it |
   |---|---|
   | `sensitivity/expectations.csv` | Each rule: `when`, `then`, `goes`, `result`, and the output at the input's lowest and highest value |
   | `sensitivity/expectations_before_calibration.csv` | The same, before the calibration |
   | `sensitivity/results.csv` | The inputs and outputs of every test run, run 0 as the model is |
   | `calibration/calibration_iteration_records.csv` | Each target after each run of its step. The last `global_iter` is the final run |
   | `calibration/final_calibrated_coefficients.csv` | The coefficients at the end |

5. Don't change a rule to make a result pass. Report the wrong response, with
   the coefficients under *Where to look*.
6. To calibrate again from the start, put the first coefficient files back and
   use a new output folder. The output folder remembers how far the calibration
   is.

## 9. Messages, and what to do

| Message | What to do |
|---|---|
| `they need sklearn` (or `scipy`) | Install the `sensitivity` extra: `uv pip install "./asim_core[sensitivity]"`. |
| `OMX files need PyTables` | Install the `omx` extra in the same way. |
| `how the model responds won't be tested` | A calibration without tests. Add a `sensitivity.yaml` ([part 6](#6-use-it-with-your-own-model)). |
| `there is no sensitivity.yaml in the configs folders` | `--sensitivity` needs one. Name its folder with `-c`. |
| `input ...: no column ... (there are ...)` | The name isn't in the file. Take one from the list in the message. |
| `output ...: the model's settings have no step ... in models` | `step` has to be a name in `models` in `settings.yaml`. |
| `the formulas don't use the ... of ...` | List the coefficients that the message names, in place of the constant. |
| `... is also in ..., and stays as it is there` | List each address, or leave it if only this step should change. |
| `no formula in the model's files uses ...` | Look for the right name with `asim_core find`. If your own step's code uses it, it can be right. |
| `the same tours and trips as today` | As above: the model may not use it. If it should have a small effect, try more households: `--trial 10000`. |
| `today's value, 1, is outside ...` | Widen `min` or `max`, so that the range has today's value in it. |
| `the model wrote no final tables` | `output_tables` in `settings.yaml` has to write CSV or Parquet, with `h5_store: False`. |
| `the model as it is today: it stopped with an error: ...` | The model itself doesn't run. The log is at the path in the message. |
| `calibration: already done` | The output folder has a finished calibration. Use a new one, and put the first coefficient files back. |
| `every target met then, but not in the final run` | See [the final run](#6-use-it-with-your-own-model). More rounds can bring them back. |
| `steps before the calibrated one use the coefficients that moved too` | Nothing: the next round runs them again, with the new coefficients. |
| `steps before the checkpoint use the coefficients too` | Rounds can't go back to before the checkpoint. If the final run then misses a target, calibrate without `-r`. |
| `the step's settings name no COEFFICIENTS file` | The step has files for each segment: see [part 6](#6-use-it-with-your-own-model). |
| `can't resume after ...: the calibration changes ...` | Name a step before the first one that is calibrated. |
| `can't resume after ...: there are no checkpoints` | `-r` starts from the tables that an ordinary run left in the same output folder. Do that run first, or leave `-r` out. |
| `sensitivity tests can't start partway` | `--sensitivity` runs the whole model each time: leave out `-r` and `resume_after`. |
| `calibration: an earlier run stopped in round ...` | It goes on from there by itself. The report keeps the test from before the calibration. |

## 10. Limits

- It tests what you write rules for, and nothing else.
- With few homes, a small response can be chance. Use more homes, or a wider
  range of the input.
- One input changes at a time. In real life, some change together: more homes
  per acre come with more people. Put both addresses in one input, as `homes
  per acre` in the example does.
- The targets and rules of the example are there to show how it works. They
  aren't advice for a real model.

## 11. Run its own tests

```bash
uv pip install --python asim_env -e "./asim_core[test]"
```

```bash
python -m pytest -o addopts= -q asim_core/tests/test_calibrate_and_test.py
```

It takes two to three minutes, and ends with `25 passed`.

## 12. With each household's day

[Each household's day](day_state.md) keeps people and cars from being in two
places at once. To calibrate and test the example with it, make another folder,
with the MTC example's day settings. That model has a number of cars for each
household and no vehicle models, so switch those off:

```bash
mkdir day
```

```bash
cp -r asim_core/configs/calibrate_and_test day/configs
```

```bash
cp activitysim/examples/prototype_mtc/configs/auto_ownership_coefficients.csv day/configs/
```

```bash
python -c "t = open('asim_core/docs/day_state.yaml', encoding='utf-8').read(); open('day/configs/day_state.yaml', 'w', encoding='utf-8').write(t.replace('USE_VEHICLE_MODELS: True', 'USE_VEHICLE_MODELS: False'))"
```

Then add the two car steps to the list of steps, each right after its mode
choice:

```bash
python -c "import yaml; m = yaml.safe_load(open('activitysim/examples/prototype_mtc/configs/settings.yaml'))['models']; m.insert(m.index('tour_mode_choice_simulate') + 1, 'household_vehicle_tracking'); m.insert(m.index('trip_mode_choice') + 1, 'household_vehicle_tracking_trips'); open('day/configs/settings.yaml', 'a').write(yaml.safe_dump({'models': m}))"
```

Check it, and run it as before:

```bash
asim_core check -c day/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data
```

```bash
asim_core run -c day/configs -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data -o day/output
```

It ends with the same line:

```text
calibration and sensitivity tests: 2 of 2 targets are met, and 4 of 4 responses are as expected (before the calibration: 4 of 4)
```

The car steps choose the mode of some tours and trips again. So the targets of
`tour_mode_choice_simulate` and `trip_mode_choice`, and the outputs with one of
them as their `step`, are looked at after the car step that follows. That is
what the model's final tables have.

A model calibrated without its day settings has to be calibrated again with
them: some tours change their mode.
