# A region's own steps: run them as they are, port them for speed

Most of a travel model is ActivitySim's core steps: location and destination
choice, scheduling, mode choice, the trip models. asim_core has those
(46 of 1.x's 50; the other four are SANDAG's cross-border and visitor models'
and 1.x's input checker), validated against 1.x on MTC, MWCOG, ARC and
SANDAG. What a region adds is usually smaller: its own steps in its
`extensions` folder (in ActivitySim's own examples, SEMCOG's university
parking, for instance), and settings or formulas the core steps read. Some regions also run their own build of 1.x.

The standard is that **none of that needs porting for a model to run in
asim_core**.

## 1. Run as is (the default)

A region's extension steps stay what they are: Python written against 1.x's
API (`@workflow.step` functions reading and writing the pipeline's tables),
in the region's `extensions` folder. `asim_core run -e extensions` imports
them as `activitysim run -e extensions` does, and runs each with 1.x's own
code through the bridge (`src/asim_core/bridge.py`):

1. the run's tables (households, persons, tours, trips, land use, ...) go to
   a 1.x `State`, one per process, kept between steps;
2. 1.x's random channels are set up for them, as when 1.x resumes from a
   checkpoint, so the step draws exactly the numbers it draws in a 1.x run;
3. 1.x runs the step;
4. the tables it added or changed come back into the run, and the next
   steps, in asim_core, read them.

The same goes for a 1.x step asim_core doesn't have, and for a core step
whose settings use an option asim_core doesn't support yet: the step runs in
1.x, and the run goes on. `asim_core check` lists which steps run where, and
why.

**Results:** a bridged step's results are 1.x's own. On MTC's example, with
every step but three bridged at once, all 40 output files were 1.x's; with a
made-up extension step (skims, a new land use column, random draws per
household), the whole run's files were those of 1.x running the same
extension. In worker processes, a bridged step runs on that process's share
of the households, as 1.x's workers do.

**Costs:** a bridged step runs at 1.x's speed, plus handing the tables over
both ways. Each process that runs a bridged step reading skims loads 1.x's
skims itself (in a 16-process run, 16 copies: small for a model with a few
GB of skims, large for SANDAG's 163 GB).

**Limits:**
- 1.x must be installed in the same environment (the `asim1` extra, or the
  region's own build of 1.x).
- 1.x runs with sharrow off, as asim_core reproduces 1.x without sharrow.
- `write_tables`, `write_data_dictionary` and `track_skim_usage` describe the
  whole run from its history: they are always asim_core's.
- A step that adds up values across worker processes in 1.x (shadow
  pricing, park-and-ride lot capacity) runs in 1.x only in one process;
  asim_core has both natively, in one process or several.

## 2. A region's own build of 1.x

asim_core reproduces upstream ActivitySim 1.x. Where a region's build changes
a core step's results, name that step with `--bridge STEP`: it then runs with
the region's own code (whatever 1.x is installed), and the rest of the model
in asim_core. Comparing a run with and without `--bridge STEP` shows whether
the build's change matters for the region's settings.

## 3. Port a step for speed (optional)

Port a step to asim_core when it takes a noticeable share of the run, or
when a bridged step's memory matters. A ported step is a `Component`
(`src/asim_core/component.py`): its name (1.x's step name, so its random
streams are 1.x's), what it reads and writes, and a function; see "Adding a
component" in the README, and `components/park_and_ride.py` for a
lot choice with skims. It is done when:

- its results are the bridged step's, exactly (run the model with the step
  bridged and ported, and compare the output files; `harness/compare_outputs.py`);
- its tests use small made-up data (`harness/make_pnr_example.py` shows how),
  never a region's files;
- `asim_core check` lists it as asim_core's.

Until it is ported, the model still runs: the bridge is the fallback, never
a blocker.
