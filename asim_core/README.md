# asim_core

A minimal, component-based core for ActivitySim, built to be checked step by
step against ActivitySim 1.x and to measure runtime and memory for every step.

The core knows how to hold data, run steps, save results, compare against
1.x and measure. It knows nothing about travel models: every model (auto
ownership, mode choice, park-and-ride, ...) is a **component** that plugs in.
A region chooses its components; the runner checks before starting that
every input each component needs is provided by an earlier step.

Inside a step, the pieces are swappable too (**seams**): turning formulas into
utilities, probabilities, choosing, random numbers, lookups. Each has a plain
NumPy reference implementation that matches 1.x exactly; alternatives are
picked by a setting and tested with the experiment harness. Speed-ups come
from those experiments. Sharrow is not used; 1.x with sharrow is only a
baseline in the reports.

Status: 58 components are ported and match 1.x exactly:
`initialize_landuse` and `initialize_households` (reading, household
sampling, annotations, size tables), `compute_accessibility` (with skims),
`school_location` and `workplace_location` (sampling, logsums, annotations
after the model, shadow pricing by all three of 1.x's methods, in one process or several), `auto_ownership` (multinomial or nested logit),
`free_parking`, `cdap_simulate` (the joint household day pattern),
`mandatory_tour_frequency` (and the tours, with 1.x's tour IDs),
`mandatory_tour_scheduling` and `non_mandatory_tour_scheduling`
(timetables, rounds of tours, one utility per tour × departure-return
option, mode choice logsums computed once per distinct input),
`non_mandatory_tour_destination` (sampling of alternatives, size terms),
`tour_mode_choice_simulate` (nested logit, purpose segments, preprocessor,
time-of-day skims), `park_and_ride_lot_choice` (lots inside the logsums of
location, destination and scheduling too, and lot capacity inside tour mode
choice, in one process or several), the five joint tour steps (frequency, composition,
participation in rounds, destination, scheduling across participants),
`non_mandatory_tour_frequency` (with the extension draws), the four
at-work subtour steps (frequency, destination, scheduling within the work
tour, mode choice from the workplace), and the trip steps: stop frequency
(and the trips, with 1.x's trip IDs), trip purpose, trip destination (two
mode choice logsums per sampled zone), trip purpose and destination, trip
scheduling (MTC, MWCOG) or trip scheduling choice and trip departure choice
(ARC), and trip mode choice; and MWCOG's own four: work from home, transit
pass subsidy and ownership, telecommute frequency; and the output steps:
trip matrices (OMX), the final tables, the data dictionary, skim usage and
summaries, every file exactly 1.x's. They were checked on three regions' example
models: MTC, MWCOG and ARC (all 24,061 households), and on MTC's full zone
system. **Every model step of the three regions runs in asim_core**, and
each region's whole model runs from the input files alone
([docs/block1.md](docs/block1.md), [docs/block2.md](docs/block2.md),
[docs/block3.md](docs/block3.md), [docs/block4.md](docs/block4.md)), from the
input files to the output files, with nothing taken from 1.x. An
out-of-sample region, SANDAG's one-zone example (MTC's model files on
SANDAG's data, 48,769 households; nothing in asim_core was checked against
it before), was exactly 1.x's on the first run: every step, all 16 output
files, 4.1 times faster than 1.x legacy and 2.3 times faster than 1.x with
sharrow (after sharrow's 34-minute compile), with less than half of either's
memory ([docs/sandag.md](docs/sandag.md)); since trip scheduling's rewrite
(about 1 s instead of 15 to 18 s, the same departures), 5.4 to 5.7 times
and about 3 times ([docs/experiments.md](docs/experiments.md)).
**MTC's extended example** (38 steps, with disaggregate accessibility from
template proto tables, school escorting, vehicle type choice and
allocation) runs every step in asim_core: on 2,000 households, all 914
table columns and all 18 output files are exactly 1.x's.
**SANDAG's two-zone model** (ABM3: 874 MAZs in 385 TAZs, 52 steps, 17 of
them steps the other examples don't have: disaggregate accessibility,
vehicles, external travel, school escorting, joint tour frequency and
composition, parking location) runs from the input files and matches 1.x
exactly: every step, 1,977 columns and all 39 output files, its steps 8.3
times faster than 1.x's ([docs/sandag_two_zone.md](docs/sandag_two_zone.md)).
Every other step can be
**replayed** from a 1.x run, so the model runs end to end today. Results: [docs/milestone1.md](docs/milestone1.md),
[docs/block1.md](docs/block1.md), [docs/block2.md](docs/block2.md), [docs/block3.md](docs/block3.md),
[docs/skims_and_accessibility.md](docs/skims_and_accessibility.md),
[docs/mwcog.md](docs/mwcog.md), [docs/arc.md](docs/arc.md),
[docs/sandag.md](docs/sandag.md), [docs/sandag_two_zone.md](docs/sandag_two_zone.md),
[docs/tour_mode_choice.md](docs/tour_mode_choice.md),
[docs/non_mandatory_scheduling.md](docs/non_mandatory_scheduling.md),
[docs/mandatory_scheduling.md](docs/mandatory_scheduling.md),
[docs/destination_choice.md](docs/destination_choice.md),
[docs/location_choice.md](docs/location_choice.md),
[docs/park_and_ride.md](docs/park_and_ride.md).

Inputs are checked before the first step
([docs/input_checks.md](docs/input_checks.md)): every table and column is
defined (standard columns in asim_core, a region's own in its
`input_tables.yaml`), and bad data (negative employment, unknown zones,
household sizes that don't match their persons, missing skim values,
segments with no size) stops the run with one report. 6.7 million
persons are read and checked in about 2 s.

Models can also be written in asim_core's own model files
([docs/model_files.md](docs/model_files.md)): one YAML file per model, CSV
tables, and one formula language in which every column names its table
(`person.age`, `land_use.TOPOLOGY[d]`, `skim.SOV_TIME[o, d, out_period]`).
A converter writes them from today's files; all six ported steps,
converted, give exactly 1.x's results on all three regions.

The harness can also test changes to 1.x itself
([docs/scheduling.md](docs/scheduling.md)): a run-time patch that computes
tour scheduling's mode choice logsums once per distinct input leaves every
ARC result identical, halves peak memory, and lets 1.x run all ARC
households on a 15 GB machine. Swappable
pieces and the first experiments: [docs/experiments.md](docs/experiments.md); ideas measured but
not tried yet: [docs/future_experiments.md](docs/future_experiments.md).

On the **full MTC zone system** (1,475 zones, 826 skims, 7.2 GB; 10,000
households) asim_core matches 1.x bit for bit once 1.x's numexpr switch is
off, and its 8 steps take 18 s in one process against 71 s in 1.x
([docs/mtc_full.md](docs/mtc_full.md)). The whole model and its output steps run
from the input files in 166 s against 603 s in 1.x at 50,000 households (1.x
without a resume, numexpr off), 53 s against 249 s at 10,000; step by step,
time and memory, for full MTC and SANDAG:
[docs/profiles_by_step.md](docs/profiles_by_step.md). The first experiment there, on how
steps hold and look up skims, found that reading skim pages, not the
lookups, is most of the cost
([docs/skim_experiments.md](docs/skim_experiments.md)).

Problems and possible improvements found in 1.x itself are kept separately,
written so they can be reported to the ActivitySim project:
[../asim1_findings/README.md](../asim1_findings/README.md).

## Using it in place of ActivitySim

asim_core runs a model from the same folders and settings as ActivitySim
1.x's `activitysim run`, and writes the same output files:

```bash
pip install "asim-core[omx,asim1] @ git+https://github.com/sumitbindra/activitysim.git@claude/friendly-carson-cmkzsr#subdirectory=asim_core"
```

```bash
asim_core run -w path/to/model -c configs -d data -o output -e extensions
```

The arguments are 1.x's (`-w`, `-c`, `-d`, `-o`, `-e`, `-m [N]`,
`--households_sample_size`); the settings are the model's own (`models`,
`multiprocess` and `multiprocess_steps`, `households_sample_size`,
`rng_base_seed`). 1.x's options that only tune 1.x (chunking, sharrow's
cache) are accepted and ignored: asim_core doesn't chunk, and runs without
sharrow.

**Every step of the model runs, ported or not.** A step asim_core has runs
in asim_core. Any other step runs with ActivitySim 1.x's own code inside the
same run, through the bridge (`bridge.py`): a region's own steps from its
extensions folder, 1.x steps asim_core doesn't have, and options asim_core
doesn't support yet. The run's tables go to 1.x, 1.x runs the step with its
own random streams, and the tables it wrote come back, so a bridged step's
results are exactly 1.x's (on MTC's example, every step but the three that
describe the whole run bridged at once: all 40 output files 1.x's). Bridged
steps need 1.x installed (the `asim1` extra, or the region's own build) and
run at 1.x's speed. `--bridge STEP` runs a step in 1.x even where asim_core
has it, e.g. a step a region's own build of 1.x changes.

**Every formula runs too.** asim_core translates a model's formulas (the
spec files' expressions) to NumPy when the model loads. A formula it doesn't
recognise is evaluated as 1.x evaluates it instead, with Python over pandas,
for that formula only and at about 1.x's speed (`spec/fallback.py`). What it
reads is still worked out when the model loads, so the startup check stays
exact. Each run lists these formulas in `formula_fallbacks.csv` (with 1.x's logs): the ones
worth translating. Not this way: random draws (they follow 1.x's streams, so
only the translator makes them), and operations across rows (a column's total,
`groupby`) where a step evaluates its rows in batches.

**Households whose choices fail are skipped, as 1.x.** With 1.x's
`skip_failed_choices` (on by default), a chooser with no usable
probabilities doesn't stop the run: its household is recorded, and after
the step every row of that household leaves every table and the household
goes to `households_skipped` (`skipped.py`). The run stops, with 1.x's
message, once more than `fraction_of_failed_choices_allowed` of the
households (0.1% by default; weighted by `sample_rate` where the households
have it) have been skipped, and the trip matrices' weights allow for them as
1.x's do. With the setting off, the step stops and names the choosers. On
MTC with made-up rows that make some choices impossible, the same households
are skipped and every output file is 1.x's, in one process and in two
(`tests/test_skipped.py`). Where 1.x records the wrong household, asim_core
skips the one whose choice failed ([1.x findings](../asim1_findings/README.md),
#34).

To see which steps asim_core runs and which run with 1.x's code, and to bind
every step's formulas to the run's columns (problems, and formulas evaluated
as 1.x does), without running anything:

```bash
asim_core check -w path/to/model -c configs -d data -e extensions
```

**A program that runs 1.x in its own process runs asim_core the same way.**
`asim_core.cli` has 1.x's `add_run_args(parser)` and `run(args)` (from
`activitysim.cli.run`), so a model's launcher script that does

```python
from activitysim.cli.run import add_run_args, run
```

runs asim_core with that one line changed to
`from asim_core.cli import add_run_args, run`. As with 1.x, extension
steps the program imported itself (`importlib.import_module("extensions")`)
are used without `-e`: asim_core finds the package from the steps it added to
1.x, and uses its `asim_core_steps` (or 1.x's code for the rest). As with 1.x
on Windows, the program's own code must sit under
`if __name__ == "__main__":`, since worker processes import it again.

To check a run against 1.x's on the same inputs (sharrow off), file by file:

```bash
python asim_core/harness/compare_outputs.py path/to/asim_core/output path/to/1x/output
```

How a region's own steps fit in: run as they are through the bridge, or
rewritten for asim_core in the region's own `extensions` folder
(`asim_core_steps.py`), where they run at asim_core's speed and memory:
[docs/extensions.md](docs/extensions.md).

## Rules

* **Dependencies:** only widely used libraries maintained by large
  communities: NumPy, pandas, PyArrow, Pydantic, PyYAML. Importing skims from
  OMX also needs PyTables, once per skim file, and so does writing OMX trip
  matrices (`write_trip_matrices`); the model steps themselves don't.
  Anything else needs checking against this rule first. The package never imports ActivitySim
  1.x; only the scripts in `harness/` do, to run 1.x for comparison.
* **Every component declares what it reads and writes.** Reading or writing
  anything else is an error.
* **Every step is profiled** (runtime and peak memory) and can be compared
  with 1.x.
* **Region-neutral.** asim_core changes only to do what 1.x does: a 1.x
  setting, formula feature or behaviour it doesn't support yet, or a bug.
  Each is named in 1.x's terms and tested on 1.x's examples or made-up
  data, never on a region's files. A test's formulas and constants are
  made up too, not a region's formula with its names changed. A region's
  own steps and logic stay in its `extensions` folder, run with 1.x's code
  through the bridge
  ([docs/extensions.md](docs/extensions.md)); no region's names, columns or
  special cases go into asim_core.
* **The same numbers at any size.** asim_core computes formulas by NumPy's
  rules whatever the number of rows, households or processes. It doesn't
  copy pandas' switch to numexpr above 1,000,000 rows, under which 1.x
  computes a 32-bit skim times a constant in 64-bit, so 1.x's last digits
  depend on table size, chunking and the number of processes
  ([1.x findings, #3](../asim1_findings/README.md)). Exactness is checked
  against 1.x with that switch off (`harness/run_asim1.py --patch
  no_numexpr`, one process).

## Layout

| Path | What it is |
|---|---|
| `src/asim_core/store.py` | Data store: each table is an ID index plus NumPy columns, held once. Joins are index lookups, not merged copies. |
| `src/asim_core/component.py` | The component contract (`needs`, `provides`, `run`) and what a component sees while running. |
| `src/asim_core/runner.py` | Runs steps in order: computed by a component, or replayed from 1.x. Startup check, saving, profiling. |
| `src/asim_core/asim1.py` | Reads the state 1.x saves after every step, so a run can start at any step. |
| `src/asim_core/compare.py` | Compares results with 1.x, by row ID: exact, within tolerance, or different. |
| `src/asim_core/profiler.py` | Per-step runtime and peak memory, standard library only. |
| `src/asim_core/seams.py` | The swappable pieces: registry, reference implementations, and `Engine`, which picks an implementation per piece. |
| `src/asim_core/skims.py` | Skims: OMX files imported into a memory-mapped cache shared by every process, following 1.x's `network_los.yaml` settings; reused only while the OMX files are unchanged. |
| `src/asim_core/two_zone.py` | Two-zone skims: lookups by MAZ (TAZ skims through each MAZ's TAZ, the MAZ-to-MAZ walk and bike tables), as 1.x's `MazSkimDict`. |
| `src/asim_core/lookups.py` | Reference implementations of table and skim lookups. |
| `src/asim_core/timetable.py` | Each person's day as time periods (1.x's `person_windows`): which departure-return options still fit, booking a tour, and the functions scheduling formulas call. |
| `src/asim_core/random.py` | Random numbers. Reference: 1.x's per-row streams, reproduced exactly. Alternative: `counter`. |
| `src/asim_core/logit.py` | Reference implementations of utilities, probabilities (multinomial and nested logit) and choices, with 1.x's arithmetic. |
| `src/asim_core/alternatives.py` | Alternative implementations for experiments (e.g. `accumulate` utilities). |
| `src/asim_core/inputs/` | Input tables: definitions (`standard_tables.yaml`, checked by Pydantic), the reader (PyArrow, following `input_table_list`), and the checks before the run. `python -m asim_core.inputs` checks a region. |
| `src/asim_core/spec/language.py` | asim_core's formula language: checked and compiled to NumPy code. |
| `src/asim_core/spec/convert.py`, `src/asim_core/converter.py` | Converting 1.x's formulas and files to asim_core's language and model files (`python -m asim_core.converter`). |
| `src/asim_core/spec/model_file.py` | Reading model files (YAML with `extends`, CSV term, coefficient and derived-value tables). |
| `configs/<example>/` | asim_core's additions to the 1.x examples' configs: each region's `input_tables.yaml`, and the six ported steps converted to model files. |
| `src/asim_core/spec/` | Model definitions (Pydantic): choice models and assignment specs; the loader for today's YAML/CSV files; the formula translator. |
| `src/asim_core/components/` | Components. `simple_choice.py` runs any simple choice model from its definition; `initialize.py`, `auto_ownership.py`, `accessibility.py`, `location_choice.py`, `free_parking.py`, `cdap.py`, `mandatory_tour_frequency.py` (with `tours.py`: making tours and 1.x's tour IDs), `tour_mode_choice.py`, `tour_scheduling.py` and `tour_destination.py` are ported models; `annotate.py` runs annotations after a model. |
| `harness/` | Scripts that run 1.x and compare (these import 1.x). |
| `tests/` | Unit tests, plus an exact-match test against a saved 1.x run. |

## Running it

From the repository root, with ActivitySim 1.x's environment installed
(`uv sync`) and this package installed in it:

```bash
uv pip install -e asim_core
```

Run 1.x once with every step saved and profiled (legacy engine):

```bash
python asim_core/harness/run_asim1.py --out asim_core/work/asim1_legacy
```

Optionally, the same with sharrow. The first command compiles sharrow's code (slow, once); the second is the timed run:

```bash
python asim_core/harness/run_asim1.py --configs configs_sh_compile configs --out asim_core/work/asim1_sharrow_compile
```

```bash
python asim_core/harness/run_asim1.py --configs configs_sh configs --out asim_core/work/asim1_sharrow
```

Then run the checks, the end-to-end run and the profiles (skims are imported
from the example's OMX file the first time):

```bash
python asim_core/harness/run_milestone1.py
```

Profiles are cached: a step is measured again for an engine only when that
engine's code, the profiling harness, the configs, the saved 1.x run or
the machine changed. So 1.x is measured once, and asim_core again after
its code changes. With everything cached, the whole run takes seconds.
`--profiles all` measures everything again; `--profiles none` skips
profiling, for a quick correctness check after a change:

```bash
python asim_core/harness/run_milestone1.py --profiles none
```

To run the ported steps on their own, from the input files, with nothing
taken from 1.x (then compared with 1.x's tables after the last step):

```bash
python asim_core/harness/run_standalone.py --through trip_mode_choice
```

To see which of a region's steps asim_core can run today, from its configs
alone (ready, can't build and why, or not ported):

```bash
python asim_core/harness/check_region.py --example-dir path/to/model --configs configs_mp configs --data data
```

The milestone run checks the example's inputs first and stops on errors.
To check a region's inputs on their own:

```bash
python -m asim_core.inputs -c asim_core/configs/prototype_mtc -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data
```

To run the ported steps from the converted model files instead, add
`--model-files`. To convert an example's ported steps and compare each with
today's files and 1.x:

```bash
python asim_core/harness/check_model_files.py --example prototype_mtc
```

Results land in `asim_core/work/milestone1/` (`summary.md`, `comparisons.csv`,
`utility_check.csv`, `profile_comparison.csv`, `asim1_profiles.csv`, traces,
and the generated NumPy code for each model).

Experiments with alternative pieces, listed in `harness/experiments.yaml`
(see [docs/experiments.md](docs/experiments.md)):

```bash
python asim_core/harness/run_experiments.py
```

Tests:

```bash
python -m pytest asim_core/tests
```

The property tests (`tests/test_properties.py`) check rules that must hold for
any input, over inputs [Hypothesis](https://hypothesis.readthedocs.io) makes up:
a trip gets one of its own sampled zones or none, whatever the batch size; the
probabilities and choices are 1.x's; the table files put back after a
multiprocess run keep their types; and so on. They need asim_core's `test`
extra (`pip install -e "asim_core[test]"`), and are skipped without it. Everyday
runs try 100 inputs per test; before a big run, try 3,000:

```bash
python -m pytest asim_core/tests/test_properties.py --hypothesis-profile=thorough
```

When a rule fails, Hypothesis prints the smallest input it found that breaks
it, and tries that input first next time (`tests/.hypothesis`, not committed).

### The progress log

A run says what it is doing on standard error, as 1.x does (`log.py`):
each step as it starts and as it ends, with its time, CPU, peak memory and
the rows of the tables it wrote; each multiprocess group as it starts and
ends; and each worker process's steps, under 1.x's names for the processes
(`mp_households_3`). Times are since the run started, the same clock in
every process:

```
[00:16.48] main INFO: group mp_households: av_ownership .. parking_location (43 steps) in 2 processes
[00:32.11] mp_households_1 INFO: av_ownership: done in 0.0 s (cpu 0.0 s), peak 548 MB (own 477 MB); households 150 rows
[00:48.15] main INFO: group mp_households: done in 31.7 s; processes 28.9 to 30.0 s, own memory 962 MB together
```

A failing step is named, with its error, before the error goes on.
`ASIM_CORE_LOG` sets the level (`DEBUG`, `INFO`, the default, `WARNING`);
`off` turns the log off.

The log also goes to the file the model's `logging.yaml` asks 1.x for
(usually `activitysim.log`, in its format and mode), and each worker
process's to its own (`mp_households_3-activitysim.log`), as 1.x's. As
1.x's, log files go in the output folder's `log` folder if it has one, else
in the output folder.
In a multiprocess run the main log also has 1.x's own progress lines, so
programs that follow a 1.x run's log (a memory monitor, a performance
report) follow asim_core's:

```
13/12/2026 04:40:58 - INFO - activitysim.core.mp_tasks - run_sub_simulations step mp_households models resume_after None
13/12/2026 04:40:58 - INFO - activitysim.core.mp_tasks - start process mp_households_0
13/12/2026 04:41:04 - INFO - activitysim.core.mp_tasks - mp_households_1 school_location : 0.064 seconds (0.0 minutes)
```

`timing_log.csv` is 1.x's too, added to by each run: in a multiprocess
run, `MainProcess`'s `mp_setup_skims` first (asim_core: making the skims
ready), then each group's steps under the group's name (a step run in
processes, by its slowest process; 1.x: by its first).

### The output steps' helpers

The last steps run in the main process after the workers are done, so
they may use the run's other CPUs (`cpus.py`). `write_trip_matrices` groups
the trips once for all its tables, then hands each OMX file to a worker
process; `write_tables` makes a large CSV's pieces in threads and writes
them in order. Both use as many helpers as the run has processes
(`num_processes`, at most 8), and none in a one-process run. The helpers
only format and compress what the main process computed, so the files are
the same with any number of them. `ASIM_CORE_MATRIX_WRITERS` and
`ASIM_CORE_CSV_THREADS` set the numbers instead (0: none).

## How a model is read

Today's files are read unchanged. For `auto_ownership` the loader reads
`auto_ownership.yaml`, `auto_ownership.csv` and
`auto_ownership_coefficients.csv` into a checked `ChoiceModelDefinition`.
Loading fails with a list of every problem found: unknown coefficients or
alternatives, or formulas that use something unsupported.

Models with purpose segments (a coefficient template) and preprocessors,
like tour mode choice, are read the same way, unchanged.

Formulas are parsed with Python's `ast` module, not executed, and turned
into plain NumPy code you can read. For example,
`@(df.num_workers==0)*df.density_index.clip(0, 10)` becomes
`((c['num_workers'] == 0) * _clip(c['density_index'], 0, 10))`. The
milestone script writes each model's generated code to
`work/milestone1/step_check/<step>/generated/`.

Preprocessor rows that test what data exists, such as
`df.number_of_participants if 'tour_type' in df.columns else 1`, are worked
out in the startup check, once the step's columns are known; only the branch
that applies is written into the generated code.

## Adding a component

A component is a name, a function, and what it reads and writes:

```python
from asim_core.component import Component

def work_from_home_run(ctx):
    workers = ctx.column("persons", "is_worker")
    ...
    return {"persons": {"work_from_home": choices}}

work_from_home = Component(
    name="work_from_home",            # use the 1.x step name to match 1.x random numbers
    run=work_from_home_run,
    needs={"persons": ["is_worker", "workplace_zone_id"]},
    provides={"persons": ["work_from_home"]},
)
```

Simple choice models, multinomial or nested logit, need no code: build them with
`simple_choice_component(definition, step, view, output_column)`, as
`components/auto_ownership.py` does; optionally only some rows choose, a
preprocessor adds columns first, and the choices are mapped to the values
written (`components/free_parking.py`).

## Not supported yet

`override_hh_ids`, annotations of tours and trips outside mode choice,
Parquet skim files, two-zone models with renumbered zones, three-zone systems (TAP), starting a run from asim_core's own saved
state (`--resume`), estimation, and
peak-memory measurement on macOS. The loader names any unsupported setting
it finds instead of running a partial model, and `asim_core check` lists
them, the skims' settings included, before a run.

asim_core has 50 of 1.x's 54 steps; every step the example models run is
among them, so they run with no 1.x code. Not yet: `initialize_tours`,
`tour_od_choice` and `tour_scheduling_probabilistic` (tour-based models such
as visitor and cross-border travel) and `coalesce_estimation_data_bundles`
(estimation); a model that uses them runs them with 1.x's code. Every step
asim_core has is one of 1.x's (a test keeps it so).

`input_checker` runs the region's checks (its `data_model` folder) on the
tables as asim_core reads them and writes 1.x's `input_checker.log`, byte
for byte. The check file imports 1.x's module, so 1.x has to be installed
for it; nothing of 1.x's pipeline or skims is loaded.

Multiprocessing works as 1.x's, from the same settings: every output file
1.x's in as many processes (MTC, SANDAG one-zone, and SANDAG two-zone with
its disaggregate accessibility in processes); full MTC at 50,000 households
2.2 to 2.3 times faster in 4 processes on this 4-CPU machine
([docs/multiprocess.md](docs/multiprocess.md)). It is built for Windows
(worker processes started fresh, as Windows must) and checked there.
