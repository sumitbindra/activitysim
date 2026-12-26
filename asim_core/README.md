# asim_core

asim_core runs an ActivitySim 1.x model, from the model's own configs, data
and extensions, and writes the same output files. It is the same model,
computed the same way: the same formulas, the same random number streams,
the same choice rules, so on the models it has been checked against, every
output file is 1.x's, value for value. It is built for speed and memory:

- each model's formulas are translated once, when the model loads, into
  NumPy code;
- skims are imported from the OMX files into one memory-mapped file that
  every process shares (one copy in memory, however many processes run);
- mode choice logsums shared by many choosers are computed once;
- steps work through their rows in batches, so there is nothing to tune
  (1.x's chunk settings are accepted and ignored).

It needs only NumPy, pandas, PyArrow, Pydantic and PyYAML (and PyTables to
read OMX skims). It doesn't use sharrow, numba, xarray or dask, and never
imports numexpr (pandas uses numexpr inside `pandas.eval` when it is
installed; asim_core calls `pandas.eval` for 1.x-style arithmetic formulas,
as 1.x does, so the arithmetic matches).

The rest of this page is for an agency that runs an ActivitySim 1.x model
and wants to run it with asim_core.

## 1. Install it into your model's environment

asim_core is installed with [uv](https://docs.astral.sh/uv/), as ActivitySim
is (uv 0.13.4 or newer: ActivitySim's install guide says how to install and
update it). It lives in the `asim_core` folder of this repository and is
installed from there. Everything it needs (NumPy, pandas, PyArrow, Pydantic,
PyYAML, and PyTables for OMX files) comes with ActivitySim, so installing it
changes nothing else in your environment.

**In the uv project your model runs ActivitySim from** (the folder with its
`pyproject.toml` and `uv.lock`, set up with `uv init` and `uv add
activitysim`), add it as you added ActivitySim:

```bash
uv add "asim-core @ git+https://github.com/sumitbindra/activitysim.git@asim_core#subdirectory=asim_core"
```

**In any other environment your model runs ActivitySim in** (a virtual
environment or a conda environment, including one with your own build of
ActivitySim), activate it, then:

```bash
uv pip install --no-deps "asim-core @ git+https://github.com/sumitbindra/activitysim.git@asim_core#subdirectory=asim_core"
```

(`--python <that environment's python>` instead of activating it does the
same.) `--no-deps` leaves every other package as it is. In an environment
that `uv sync` manages (a clone of ActivitySim's repository), a later
`uv sync` removes what its lockfile doesn't list: install asim_core again
after it.

**In a new environment**, set up as ActivitySim's install guide sets one up:

```bash
uv init --python 3.11 asim_project
cd asim_project
uv add activitysim
uv add "asim-core @ git+https://github.com/sumitbindra/activitysim.git@asim_core#subdirectory=asim_core"
```

Name the Python version, as here: uv fetches that Python if the machine
doesn't have it. Otherwise uv uses whichever Python it finds first, and on
Python 3.9 `uv add activitysim` quietly installs ActivitySim 1.2.2, the last
release for 3.9. asim_core itself needs Python 3.11 or newer, as ActivitySim
does, and on an older one uv says so at once.

From a local clone of this repository, `uv pip install --no-deps -e asim_core`
installs it from the clone instead. It runs on Windows, Linux and macOS.

## 2. Run your model

`asim_core run` takes `activitysim run`'s arguments:

```bash
asim_core run -w path/to/model -c configs -d data -o output -e extensions
```

(`python -m asim_core run ...` does the same.) In a uv project, put
`uv run` in front of this and the other commands on this page
(`uv run asim_core run ...`, `uv run python ...`), or activate its `.venv`
first. The settings are your
model's own: `models`, `households_sample_size`, `rng_base_seed`,
`multiprocess`, `num_processes` and `multiprocess_steps`. `-m N` sets the
number of processes, as 1.x's does; `--households_sample_size N` the sample;
`-s settings_mp.yaml` takes the settings from another file, as 1.x's `-s` does.
`hh_ids: my_households.csv` in `settings.yaml` runs the households listed in
that file (a `household_id` column; in a data or configs folder) instead of a
sample, as in 1.x.
Settings that only tune 1.x (chunking, sharrow and its cache) are accepted
and ignored. Where the settings ask for something else asim_core doesn't
have (`trace_hh_id`'s trace files, for one), the run and `asim_core check`
say so.

The run writes 1.x's output files to the output folder: the final tables,
trip matrices, summaries, the data dictionary, `activitysim.log` (as your
`logging.yaml` asks), `timing_log.csv`, and for multiprocess runs each
worker's log. Progress also goes to the console.

**A launcher script.** If your model starts 1.x from its own Python
program (`from activitysim.cli.run import add_run_args, run`), change that
one line to

```python
from asim_core.cli import add_run_args, run
```

Extension steps the program imported itself are used without `-e`, as 1.x
uses them. As with 1.x on Windows, the program's code must sit under
`if __name__ == "__main__":`, since worker processes import it again.

**Skims.** At the start of a run asim_core builds its skim file from your
OMX files, as 1.x's `network_los.yaml` describes them. Where
`network_los.yaml` asks 1.x for a skim cache (`read_skim_cache`,
`write_skim_cache`), the file is kept and reused by the next run while the
OMX files are unchanged; otherwise it is removed at the end of the run.

**Explicit error terms.** `use_explicit_error_terms: True` in
`settings.yaml` (off by default, as in 1.x) gives every alternative of a
choice its own random term and takes the one with the largest sum, instead
of working out probabilities and drawing one random number. Totals come out
the same. What changes is the comparison of two scenarios: a person's random
terms stay the same in both, so a choice changes only where the scenario
changes it. In the full-zone Bay Area example with 20,000 households, driving
made 10% dearer changed some trip in 6% of households with error terms and in
24% without, for about the same change in mode shares. It takes about 6%
longer there, and no more memory.

The settings that go with it work as in 1.x, with or without error terms:
`sample_method` (`inverse_cdf`, `eet` or `poisson`, also per model under
`compute_settings`), `bias_location_choice_logsums_for_poisson_sampling` and
`disable_destination_sampling`. Everything 1.x still does by probability with
error terms on (trip purposes, probabilistic trip scheduling, the last members
of large households in CDAP and a few more) asim_core does too.

**Start partway.** As in 1.x, a run keeps the tables after every step
(`checkpoints` in `settings.yaml`: `True`, the default; `False`; or the steps
to keep), and a later run with the same output folder can start after one of
them: `-r STEP`, or `resume_after: STEP` in `settings.yaml`, with `_` for the
last step done. It runs the steps after that one, with today's settings and
coefficients, and gives what the whole run would have given, value for value.
The steps before aren't run again, so a change to one of them has no effect.
The checkpoints are in `asim_core/checkpoints` in the output folder; each
holds only the columns its step added or changed (`cleanup_pipeline_after_run:
True` removes them once a run has succeeded). In a multiprocess run, the
steps that run together in several processes leave one, after the last of
them, unless `checkpoints` names a step between them.

**Before a run**, to see which steps run in asim_core and which with 1.x's
code, to check every step's formulas against the run's columns, and to check
the input data and skims, all without running anything:

```bash
asim_core check -w path/to/model -c configs -d data -e extensions
```

The input checks compare the input tables with their definitions
(`src/asim_core/inputs/standard_tables.yaml` for the columns every region
has, and an `input_tables.yaml` in the model's configs folder for the
region's own: types, ranges, allowed values, missing values, unique IDs,
references between tables, household sizes against their persons), the size
terms with the land use, and the skims with the model files and the zones
(missing or infinite values, a skim a model uses that isn't there for one of
its time periods, the zone order). Each problem is listed once, with how many
rows have it, examples and the config files that use the column. Errors make
the check fail; warnings don't. Reading every skim takes a while at full
scale: `--no-skim-checks` checks the tables only, and `--no-input-checks`
skips these checks. `python -m asim_core.inputs -c configs -d data` runs the
input checks on their own and also lists the columns that have no
definition.

## 3. What runs where

asim_core has 50 of 1.x's 54 steps. A step asim_core has runs in asim_core.
Any other step runs with ActivitySim 1.x's own code inside the same run
(`bridge.py`): your region's own steps in its `extensions` folder, the four
1.x steps asim_core doesn't have (`initialize_tours`, `tour_od_choice` and
`tour_scheduling_probabilistic`, used by visitor and cross-border models,
and `coalesce_estimation_data_bundles`), and any setting of a step that
asim_core doesn't support yet. A bridged step's results are 1.x's own; it
needs 1.x in the environment and runs at 1.x's speed. `--bridge STEP` sends
a step to 1.x even where asim_core has it, e.g. a step your own build of
1.x changes.

A formula asim_core doesn't recognise is evaluated as 1.x evaluates it, for
that formula only (`spec/fallback.py`); each run lists these in
`formula_fallbacks.csv`.

As with 1.x's `skip_failed_choices` (on by default), a household whose
choice fails is set aside (`households_skipped`) instead of stopping the
run, up to 1.x's `fraction_of_failed_choices_allowed`.

Your region's own steps can also be rewritten for asim_core, in your own
`extensions` folder, to run at asim_core's speed and memory:
[docs/region_steps.md](docs/region_steps.md).

## 4. Compare with 1.x

To check a run against 1.x's on the same inputs, file by file:

```bash
python asim_core/harness/compare_outputs.py path/to/asim_core/output path/to/1.x/output
```

Results are exact against 1.x run with sharrow off, with one thread per
process, and with pandas' numexpr arithmetic off. `harness/run_asim1.py`
runs 1.x that way (`--patch no_numexpr`), with every step saved, from the
same folders and settings; see `tests/README.md` for examples. Against 1.x
with sharrow on, results are close but not identical: sharrow computes in
32-bit floats.

With explicit error terms, one case differs: a chooser with a missing (NaN)
utility gets that alternative in 1.x, while asim_core counts the choice as
failed, as both do without error terms.

One output is meant to differ. In a two-zone model whose settings renumber
the zones (`recode_pipeline_columns: True`), 1.x looks trips up by the wrong
zone numbers when it writes the trip matrices, so trips are left out, often
all of them (38 in the [1.x findings](../asim1_findings/README.md)). asim_core
writes the same matrices as with the original numbers.

A two-zone model with `disable_destination_sampling: True` is another: in 1.x
some trips fail there (40 in the same list), in asim_core they don't.

## 5. Test how the model responds

A run whose configs hold a `sensitivity.yaml` with `enable: True` doesn't run
the model once: it runs it many times with some inputs changed, and reports
what the outputs did. The file names the inputs, their ranges and the outputs:

```yaml
enable: True

inputs:
  auto operating cost:
    ptype: uncertainty
    min: 10
    max: 40
    address: {file: constants.yaml, setting: costPerMile}

outputs:
  drive-alone tours:
    address: tours.tour_mode.str.startswith("DRIVEALONE").mean()
```

```bash
uv pip install 'asim_core[sensitivity]'
asim_core check -c sensitivity -c configs -d data   # the number of runs, and what would stop them
asim_core run -c sensitivity -c configs -d data -o output
```

Each input is changed by itself first, then all of them together. A
meta-model, a quick stand-in for the model learned from those runs, then says
which inputs matter and what leads to an outcome you ask about. The results
are `report.html` and `results.csv` in `output/sensitivity/`. The model's own
files aren't changed, and the same command again does only the runs that are
left.

With `use_explicit_error_terms: True` the runs differ only where the inputs
make them, so small effects show with fewer households.

**Say how it should respond** (optional). A rule names an input, an output and
the way the output should go when only that input goes up:

```yaml
expect:
  - when: auto operating cost
    then: drive-alone tours
    goes: down                   # or up, not up, not down
    elasticity: [-0.35, -0.15]   # optional, where there is evidence for a size
    source: where the range is from
```

The report starts with what came of each rule, and `expectations.csv` has the
same: `as expected`, `wrong way`, `both ways` or `no response` (a change of
less than 1%). Where a rule fails, the report lists the coefficients between
that input and that output, with their values. It finds them by name, through
the annotate files and the utilities of the step that makes the output. An
elasticity is measured with one more run, with the input 10% above today's.
One outside the range is worth a look, but isn't a failure: it can have a good
reason, such as very short trips.

`src/asim_core/sensitivity/settings.py` describes every setting. 1.x's own
sensitivity testing (proposed, not in a release yet) reads the same file, and
makes the same runs, with the same results and report. What is different here:

- **`expect`** isn't in 1.x's.
- **Travel times** are converted from OMX once for all the runs that don't
  change them. A run that does change them converts its own.
- `asim_core check` reads the file too, and finds a wrong address, a range
  without today's value and the like before anything runs.

## 6. Calibrate a model

A run whose configs hold a `calibration.yaml` with `enable: True` calibrates
the model first, as 1.x's does (a version after 1.6; its
[calibration guide](../docs/users-guide/calibration.rst) describes the
files). A calibrated step runs until the model's values are within the
tolerance of the targets in its `calibration_spec`, or as often as asked,
with its coefficients moved after each run; then the rest of the model runs.
Nothing else changes: the same `calibration.yaml`, targets and helper modules,
the same command, and the same coefficients, records and reports
(`output/calibration/`).

```bash
asim_core run -c calibrate -c configs -d data -o output
```

**A calibration changes the model's own files**: each coefficients file is
written back to the configs folder it was read from. To keep the model as it
is, put copies of the coefficients files to be calibrated in a folder of
their own, named before `configs`, as here in `calibrate`.

`asim_core check` finds what would stop a calibration before anything runs: a
misspelt setting, a target for a coefficient no formula uses, a step that
isn't in the models list. A run that stopped goes on with the round it was in
when it is started again; one that is done runs nothing more until
`global_iterations` asks for more rounds.

**Test the calibrated model.** Calibration only looks at today, and a model
that matches today can still respond the wrong way. With a `sensitivity.yaml`
that is on too, the same command calibrates the model and then runs the
sensitivity tests with the calibrated coefficients, so its `expect` rules say
whether the two agree. (1.x's stops when both are on.)

What to know next to 1.x:

- **Repeated runs in one process.** Run in one process, 1.x keeps the
  schedules of the round (or the run of the step) before, so steps that read
  people's schedules see them already full (39 in the
  [1.x findings](../asim1_findings/README.md)). asim_core starts each from the
  schedules as they were, as 1.x does in several processes.
- **Helper modules** see the run's tables, `skim_dict`, `np` and `pd` as in
  1.x. One that uses 1.x's own `state` or `network_los` needs 1.x in the
  environment.
- **The plots** need matplotlib (the `calibration` extra); without it a run
  says so and leaves them out.
- **`resume_after`** starts a calibration from a checkpoint of an earlier run
  too, if none of the steps it changes come before it. The steps it runs
  leave no checkpoints: it keeps its own place.

## 7. Search for coefficients

Calibration sets one constant for each number that the model has to match
today. It can't say whether the other coefficients are right, such as how much
a minute or a dollar counts: with many values of those, the model matches
today and then responds differently to a change. A `search.yaml` with
`enable: True` looks for the values that make it respond as it should:

```yaml
enable: True
runs:
  rounds: 3
  combinations: 24                     # in each round; 8 for each coefficient if not given
  at_once: 3
  start_after: compute_accessibility   # optional: a step before all that the coefficients and constants change

coefficients:                          # what to look for: times what the model has, from min to max
  travel time:
    min: 0.3
    max: 3
    address: {file: tour_mode_choice_coefficients.csv, row: coef_ivt_*}

constants:                             # reset for every combination, so that it matches today
  transit:
    moves: transit tours
    address: {file: tour_mode_choice_coefficients.csv, row: walk_transit_ASC_*}

today:
  transit tours: {value: 0.091, within: 0.006}

changes:                               # what the rules are about; each is raised by 10%, or multiplied by `times`
  transit fare:
    address: {file: constants.yaml, setting: fare_factor}

outputs:
  transit tours:
    address: tours.tour_mode.str.contains("TRANSIT|WALK_L").mean()

expect:
  - when: transit fare
    then: transit tours
    goes: down
    elasticity: [-0.9, -0.2]
```

For each combination of coefficients, the constants are reset until the model
matches today. Then each change is made alone, and the size of the response is
compared with the rule. An output under `today` that no constant moves, such as
transit's share of long trips, is something to judge by too. After each round a
meta-model rules out the values that can't do all of it, and the next round
tries what is left. The results are in `output/search/`:

- `left.csv`: the range that is left of each coefficient, and of each two
  multiplied or divided. Rules often say more about those.
- `versions.csv`: the combinations that did all that was asked, the closest to
  the model's own values first. The coefficient files of each are in
  `runs/<folder>/configs`.
- `combinations.csv`: every combination that was run.

With `start_after`, the model runs up to that step once, and once more for each
of the changes, and every run starts there. The search first checks that it can:
it runs up to the step with every coefficient and constant moved, and compares
the model's tables. If anything is different, the runs would miss it, so the
search stops, and says which step it is in. Coefficients of tour mode choice, for
one, already matter in school and workplace choice.

Three things for other models than this one:

- A coefficient that may have to change sign can't be multiplied. With
  `change: set` in its address, `min` and `max` are the coefficient itself.
- Constants whose outputs are shares of different wholes, such as households with
  and without workers, need a `group` each.
- A rule that has to hold for a large change, such as three times the people, has
  `times: 3` under `changes`.

A wide range that is left means that the rules don't say more than that: other
evidence is needed to choose. After each round the log says how much each rule
and each output of today rules out by itself. One that rules out nothing isn't
helping to choose. When nothing is left, the log says which rules
were met and which weren't. It needs the `sensitivity` extra, and as with
sensitivity tests the model's own files aren't changed, and the same command
again does only the runs that are left.

## 8. Not supported yet

Annotations of tours and trips outside mode choice,
Parquet skim files, three-zone (TAP) systems, estimation, and peak-memory
measurement on macOS. The loader names any unsupported setting it finds
instead of running a partial model, and `asim_core check` lists them before a
run.

## Layout

| Path | What it is |
|---|---|
| `src/asim_core/inputs/` | Input tables: definitions (`standard_tables.yaml`), the reader, and checks before the run (`asim_core check`, or on their own `python -m asim_core.inputs`). |
| `src/asim_core/store.py` | The tables: each an ID index plus NumPy columns, held once; saved as Parquet. |
| `src/asim_core/spec/` | Reading 1.x's settings, specs and coefficients (`legacy.py`) into checked model definitions (`definition.py`), and translating their formulas to NumPy code (`translate.py`, with `fallback.py`). |
| `src/asim_core/skims.py`, `two_zone.py`, `omx.py` | Skims: OMX files imported into one memory-mapped file shared by every process; two-zone (MAZ) lookups. |
| `src/asim_core/logit.py`, `random.py`, `seams.py` | Utilities, probabilities and choices with 1.x's arithmetic; 1.x's random number streams; the registry of these pieces (`seams.py`). |
| `src/asim_core/choices.py`, `sampling.py` | Choosing by probabilities or with explicit error terms; the three ways of sampling destinations. |
| `src/asim_core/components/` | The model steps. |
| `src/asim_core/cli.py`, `runner.py`, `multiprocess.py`, `bridge.py`, `extension.py` | The run command, running steps in order or in processes, 1.x's code for the steps asim_core doesn't have, and a region's own steps. |
| `src/asim_core/sensitivity/` | Sensitivity testing: which runs to make, each run's own files, the runs, the meta-model and the report. The same modules as 1.x's `core/sensitivity`. |
| `src/asim_core/checkpoints.py` | The tables kept after each step, and starting a run from them. |
| `src/asim_core/search/` | The search for coefficients that make the model respond as it should, with the sensitivity tests' runs. |
| `src/asim_core/model_run.py`, `calibration/` | Running a stretch of the steps from any point of a run, and calibration, which is built on it. |
| `example_extensions/` | Example models' own steps written for asim_core (SANDAG's, SEMCOG's). |
| `harness/` | Scripts that run 1.x and compare its outputs with asim_core's (these import 1.x). |
| `tests/` | The tests (`tests/README.md`). |

The issues found in ActivitySim 1.6 while building and checking asim_core
are written up in [../asim1_findings/README.md](../asim1_findings/README.md).
