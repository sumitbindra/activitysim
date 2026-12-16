# Testing asim_core on a region's model

How to run a region's own model with asim_core in place of ActivitySim 1.x,
inside the region's full model loop (with its network assignment and other
components), and compare it with the model as it runs today. It is written
for a coding agent (e.g. Claude Code in VS Code) on the machine that runs the
model, working in phases and stopping after each one for a review. The
prompt to give the agent is at the end.

asim_core runs the model as it is: the same folders, the same command-line
arguments, and the region's own steps from its `extensions` folder,
unchanged ("Using it in place of ActivitySim" in the [README](../README.md),
and [region_steps.md](region_steps.md)). Nothing is ported first.

## What stays where

- **The region's files** (configs, data, extensions, outputs, logs) stay on
  the region's machine. None of them goes into this repository, which is
  public, and none is quoted in its tests or docs.
- **asim_core changes only to do what 1.x does** (the README's
  "Region-neutral" rule): a 1.x setting, formula feature or behaviour it
  doesn't support yet, or a bug. Each change is named in 1.x's terms and
  tested on 1.x's examples or on made-up data of the same shape. A region's
  own steps and logic stay in its extensions, run with 1.x's code through
  the bridge.
- **The region's own build of 1.x**, if it has one, is what the bridge runs
  and what asim_core is compared with. Where that build changes a step
  asim_core runs, the step is named with `--bridge STEP`.

## How each step runs

`asim_core check` (the same arguments as `activitysim run`) lists every step
of the model and who runs it:

- **asim_core:** the steps it has, for these configs;
- **1.x's code (the bridge):** the region's own steps, any 1.x step or
  setting asim_core doesn't support yet (with the reason in full), and steps
  named with `--bridge`;
- **can't run:** a bridged step that 1.x runs across worker processes
  together (shadow-priced location choice, park-and-ride lot capacity in
  tour mode choice). In worker processes the bridge would see one process's
  households only, so such a step must run in asim_core, or the model in
  one process.

A step on the bridge list for a missing 1.x feature is a gap in asim_core
to close (in 1.x's terms, with tests on made-up data), not something to
port for the region. Bridged steps run at 1.x's speed with sharrow off, and
in worker processes each process opens 1.x's skims for them.

**Results:** asim_core and the bridge reproduce 1.x **with sharrow off**
exactly. Sharrow computes in 32-bit, so a run with sharrow on differs
slightly from both: exactness is checked against the region's 1.x with
sharrow off, and the comparison with today's run is on time, memory and the
usual summaries.

One more thing decides 1.x's last digits: above 1,000,000 rows, pandas
computes 1.x's formulas with numexpr, under which a 32-bit skim times a
constant comes out in 64-bit. A model with a few thousand zones passes that
in accessibility (every zone pair at once) even on a sample, and most steps
pass it at full scale; it is also one reason 1.x's runs in one and in two
processes differ slightly. asim_core keeps NumPy's rules at any size, on purpose
([1.x findings, #3](../../asim1_findings/README.md)), so the exact check
runs 1.x with that switch off as well, in one process:

    PY activitysim/asim_core/harness/run_asim1.py --example-dir <model folder> \
       --configs <the same config folders> --data <data folder> --ext extensions \
       --out <output folder> --patch no_numexpr

Against 1.x as it runs by default, values differ in the 7th or 8th
significant digit and a near tie can occasionally go the other way.

## Setting up (the person running the test)

1. **A separate copy of the model**, so the setup used today stays
   untouched, with an ActivitySim environment of its own that has the
   region's own 1.x build (the one today's runs use).
2. **Today's run's logs** next to it, for the comparison (timings, memory,
   the loop's own performance reports).
3. **The agent:** open the folder that holds the copy and the logs, start
   the agent there, and give it the prompt below with the placeholders
   filled in. It clones asim_core and installs it (phase 0), asks before it
   runs commands, and stops after each phase.

## The prompt for the agent

```text
You are testing asim_core (a reimplementation of ActivitySim 1.x's model steps) on
<REGION>'s model, in this folder: <MODEL COPY> is a copy of the model made for this test,
<LOGS> has the logs of today's runs. asim_core is meant to be a drop-in replacement:
`asim_core run` takes the same arguments as `activitysim run`, runs the steps it has itself,
and runs every other step (the region's extensions, anything named with --bridge) with the
installed ActivitySim 1.x's own code.

Goal: the model's full loop with asim_core in place of ActivitySim, as many iterations as
today's run, compared with today's run.

Rules:
- Never change today's setup or its environments; work only in this folder.
- Don't change the region's configs or extensions to suit asim_core. Settings for a test go
  in an extra configs folder placed first (a settings.yaml with inherit_settings: True).
- Don't change asim_core's code, not even to get past an error to see the next one. When
  asim_core stops or its results differ from 1.x's, stop and report it in full: the step,
  the complete message and traceback, the command and settings used, and the exact formulas
  or settings of the region's files involved (quoted, in a report outside the repository).
  The fixes are made in the repository, by its maintainers, in 1.x's terms and tested there.
- Never commit the region's configs, data, extensions or outputs: the repository is public.
- Match the region's 1.x exactly (sharrow off). Where asim_core and 1.x differ, asim_core
  will change, never 1.x.
- Run asim_core as `PY -m asim_core ...`, where PY is the Python found in phase 0.
- Stop at the end of each phase and report: what you did, what you found, what's next.
  Wait for me before the next phase.

Phase 0, set up (no model runs).
a) Clone the code next to the model copy (or, if activitysim\ is there, check the branch
   and pull):
     git clone --branch claude/friendly-carson-cmkzsr https://github.com/sumitbindra/activitysim.git activitysim
   Read activitysim/asim_core/README.md ("Using it in place of ActivitySim", "Rules"),
   docs/region_steps.md and docs/region_test.md (this plan).
b) Find PY: the Python the model's loop uses to run ActivitySim. Check it belongs to this
   copy and has the region's 1.x build:
     PY -c "import sys, activitysim, numpy, pandas; print(sys.version, sys.prefix, activitysim.__file__, activitysim.__version__, numpy.__version__, pandas.__version__)"
   If its paths are outside this folder, stop: never install into today's environment.
c) PY -m pip install --dry-run -e "activitysim/asim_core[omx]". If it only adds packages,
   install it; if it would change activitysim, numpy or pandas, stop and report.
d) PY -m asim_core --help, and
     PY -c "from asim_core.bridge import asim1_available; print(asim1_available())"  (True)
Report, then stop.

Phase 1, the check (no code changes).
a) Where the loop runs ActivitySim: the script, the command and its arguments, and which of
   ActivitySim's output files the rest of the loop reads.
b) PY -m asim_core check <the same arguments> --out check.txt: who runs each step, and why.
c) If the region has its own build of 1.x: the upstream version it's based on, and every
   step asim_core runs whose 1.x code the region changed (those get --bridge STEP unless
   the change can't affect results).
d) Settings asim_core must honour (shadow pricing, park-and-ride capacity, sample size,
   processes, output file type), and any output the loop reads that asim_core doesn't write.
For each step bridged because of a missing 1.x feature: the full reason and the exact
formulas or settings involved, in a file outside the repository, for review.
Report, then stop.

Phase 2, exactness on a sample, one iteration.
a) An extra configs folder first: sharrow: False, households_sample_size: 10000,
   multiprocess: False. Run the region's 1.x and asim_core on the same inputs, each to its
   own output folder, timing both and recording peak memory. Compare:
     PY activitysim/asim_core/harness/compare_outputs.py <asim_core's output> <1.x's output>
   For each difference, find the first step whose results differ, and report it (no code
   changes).
b) The same with multiprocess: True and num_processes: 2, both runs.
Report, then stop.

Phase 3, into the loop. Change only the command that runs ActivitySim to
`PY -m asim_core run` with the same arguments (plus any --bridge list). Keep the loop's own
timing and memory monitoring around it. If the loop reads something asim_core doesn't
write, say what and propose the smallest fix. Set the loop's iterations as today's run.
Dry run first: one iteration, 10,000 households. Report, then stop.

Phase 4, the full run and the comparison with today's run: each component's time and memory
per iteration and the loop's total; asim_core's time per step against 1.x's timing log
(bridged steps separately); households, persons, tours and trips by purpose and mode per
iteration, and the assignment's and other components' summaries. Write the comparison as a
markdown file (no region data beyond these summaries) and report.
```

## Notes

- `asim_core check` builds every step from the configs and binds their
  formulas to the run's columns, as `run` does at startup, but runs nothing:
  seconds. Steps after one run with 1.x's code are checked when the run gets
  there (what that step writes is only known then).
- A formula asim_core doesn't recognise is evaluated as 1.x does (slower),
  not an error; `log/formula_fallbacks.csv` lists them after a run (in the
  output folder itself if it has no `log` folder, as 1.x's logs). Report
  that list: the common ones are worth translating.
- asim_core's skim cache (in the output folder's `cache`) is keyed by a
  fingerprint of the OMX files, so each iteration's new skims are imported
  again; nothing from an earlier iteration is reused by mistake. As 1.x
  leaves no skim cache unless `network_los.yaml` asks for one
  (`write_skim_cache` or `read_skim_cache`), asim_core removes its own when
  the run ends in that case, so a loop that archives the whole output folder
  after each run doesn't archive a copy of the skims.
- asim_core needs no chunking: it works in batches of a fixed number of rows
  internally, and their size doesn't change results. 1.x's chunking
  arguments are accepted and ignored.
- `asim_core run` writes the files 1.x's output steps write (`final_*`
  tables as CSV or parquet, the trip matrices, `skim_usage.txt`, the data
  dictionary), `log/timing_log.csv`, and the log file `logging.yaml` asks
  for (with 1.x's multiprocess progress lines), at the same paths. It
  doesn't write 1.x's pipeline (checkpoint) file, and it can't resume a run
  part way.
- A launcher script that runs 1.x in its own process
  (`from activitysim.cli.run import add_run_args, run`) runs asim_core with
  that import changed to `from asim_core.cli import add_run_args, run`; the
  extensions it imports itself are found without `-e`.
- Compare memory as the loop's monitor reports it (the whole machine), not
  process memory, if that is how today's numbers were measured.
