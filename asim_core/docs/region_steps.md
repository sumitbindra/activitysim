# A region's own steps: run them as they are, port them for speed

Most of a travel model is ActivitySim's core steps: location and destination
choice, scheduling, mode choice, the trip models. asim_core has those (50 of
1.x's 54 steps; the other four are used by visitor and cross-border models
and by estimation), checked against 1.x on MTC, MWCOG, ARC, SEMCOG and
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

A program that imports the extensions itself and runs 1.x in its own
process (`importlib.import_module("extensions")`, then 1.x's
`activitysim.cli.run.run(args)`) does the same with asim_core's `run`
(`from asim_core.cli import add_run_args, run`), without `-e`: asim_core
takes as extensions folders the packages that added steps to 1.x, as 1.x
uses the steps already imported.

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
skims itself (in a 16-process run, 16 copies: 3.5 GB each for a model with
a few GB of skims, far more for SANDAG's 163 GB). Where that matters, write
the step for asim_core, in the region's own folder (section 3).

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

## 3. Write a step for asim_core, in the region's own folder

A bridged step runs at 1.x's speed and memory. To run at asim_core's, the
region rewrites the step for asim_core and keeps it in its own `extensions`
folder, next to the 1.x version: nothing of the region's goes into asim_core.

```
extensions/
    __init__.py            1.x's steps: activitysim run, and asim_core's bridge
    lot_choice.py
    asim_core_steps.py     steps written for asim_core (or a folder asim_core_steps/)
```

`asim_core run -e extensions` (the same arguments as `activitysim run`)
finds `asim_core_steps` and runs the steps it defines in asim_core instead of
through the bridge, in the main process and in worker processes alike. It
loads the file by itself, without importing the extensions package, so it
needs no 1.x and worker processes don't start 1.x for it. 1.x never imports
it, so the folder still runs in `activitysim run` as before.

A step is registered with `@step`: a function that gets the model's folders
and returns a `Component` (`src/asim_core/component.py`), as asim_core's own
steps do:

```python
import numpy as np

from asim_core.component import SKIMS, Component
from asim_core.extension import ExtensionModel, step


@step("lot_connectivity_check")              # 1.x's step name: its random streams are 1.x's
def lot_connectivity_check(model: ExtensionModel) -> Component:
    settings = model.settings("lot_connectivity_check.yaml", mandatory=False)  # read as 1.x reads it

    def run(ctx):
        zones = ctx.ids("land_use")
        lots = zones[:5]
        lot_pos, zone_pos = ctx.skim_positions(lots), ctx.skim_positions(zones)
        dist = ctx.skim("DIST", np.repeat(lot_pos, len(zones)), np.tile(zone_pos, len(lots)))
        households = ctx.ids("households")
        return {"land_use": {"lot_min_dist": dist.reshape(len(lots), len(zones)).min(axis=0)},
                "households": {"lot_draw": ctx.random.uniform("households", households).ravel()}}

    return Component(name="lot_connectivity_check", run=run,
                     needs={"land_use": [], "households": [], SKIMS: ["DIST"]},
                     provides={"land_use": ["lot_min_dist"], "households": ["lot_draw"]})
```

Written this way, the step gets what asim_core's own steps get:

- **the run's skims**, one copy shared by every process (`ctx.skim`), not
  a copy of 1.x's per process;
- **the run's columns** as they are, without handing whole tables to 1.x and
  back;
- **1.x's random numbers**: `ctx.random` draws each row's numbers from the
  stream 1.x uses for that step and table, so the results can be 1.x's
  exactly;
- **the checks before the run**: what it reads and writes is declared, so a
  missing column stops the run at the start, not halfway;
- **profiling**: its time and memory are reported like every other step's.

For a choice model, asim_core's builders and spec readers do most of the
work (`simple_choice_component` and `asim_core.spec`, as
`src/asim_core/components/auto_ownership.py` uses them), and asim_core's own steps can do it outright: SANDAG's
external destination steps are asim_core's tour destination choice with
SANDAG's settings files. `ExtensionModel` gives the configs and data folders,
`settings(file)` and `find(file)`.

**A 1.x model under another name.** Region steps often call one of 1.x's
models with their own settings file and write their own column (e.g. a
drop-off lot choice that calls 1.x's `run_park_and_ride_lot_choice` with
`dropoff_lot_choice.yaml` and writes `dropoff_zone_id`). asim_core's
step builders take the step's name, which decides its random numbers as the
name does in 1.x, and where the result goes:

```python
from asim_core.components.park_and_ride import LotChoice, park_and_ride_lot_choice


@step("dropoff_lot_choice")
def dropoff_lot_choice(model: ExtensionModel) -> Component:
    return park_and_ride_lot_choice(model.configs, "dropoff_lot_choice.yaml",
                                    name="dropoff_lot_choice", column="dropoff_zone_id")
```

The pieces of a model are there too: `LotChoice(configs, settings_file)`
reads a lot choice settings file, and `lot_choice.transit_reachable(ctx,
zones)` says which zones transit reaches from a lot (the test that sets
`LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST`), for a step that writes that land use
column. `tests/test_park_and_ride.py` has a made-up region step of each
kind, checked with `verify_steps` against its 1.x version.

**Memory.** Region code often batches its choosers by `explicit_chunk` to
keep 1.x's memory down. asim_core's models bound their own memory (lot
choice, for example, takes its choosers a block at a time), so a step built
on them needs no batching of its own; a step written from scratch should
work through very large tables in pieces the same way.

A step that reshapes a whole table (adds rows, renumbers IDs) can keep the
region's pandas code as it is: read the table with `ctx.table_frame(t)`,
return `Table.from_pandas(t, df)`, and name the table in `replaces`, so the
columns it leaves out are gone for later steps. Run once per model run, such
code costs little; what makes the bridge slow (1.x's start-up, every table
handed over and back, 1.x's own skims) is gone either way.

**Worked examples:** [`example_extensions/`](../example_extensions) has the
example models' own steps written this way: SEMCOG's four (university zones
and parking, parking trips) and SANDAG's nine (AV and transponder ownership,
operating costs, external travel).

**Which runs where:** a step in `asim_core_steps` runs instead of the
bridge; one named like an asim_core step replaces asim_core's (the region's
own version of a core step); `--bridge STEP` still sends it to 1.x, which is
how to compare the two. `asim_core check` lists it as asim_core's, "the
region's own".

**Check it with `asim_core verify`**, built in: the same arguments as `run`;
it runs the model with the region's steps from `asim_core_steps`, again with
those steps run by 1.x's code, and compares every output file, naming the
table and columns that differ (the checkpoint table's timestamps, each run's
own, aside):

```bash
asim_core verify -w path/to/model -c configs -d data -e extensions --households_sample_size 2000
```

From the region's own tests, `asim_core.extension.verify_steps(...)` does
the same and returns the comparison (`tests/test_example_extensions.py` does
this for the examples).

**The standard**, for each rewritten step:

- registered with `@step` under 1.x's step name (its random numbers are
  1.x's), in the region's `extensions/asim_core_steps`;
- settings read from the model's configs (`model.settings`), not hard-coded;
- what it reads and writes declared (`needs`/`provides`, or
  `resolve_needs`/`resolve_provides` when it depends on earlier steps;
  `replaces` for tables returned whole);
- random numbers from `ctx.random` (one draw per row of the table it chooses
  for, as 1.x's `make_choices`), skims from `ctx.skim`;
- choosers with no usable probabilities passed to `ctx.failed_choices`
  (with their table or household IDs), which skips their households as 1.x's
  `skip_failed_choices` does, or stops the run when that setting is off;
- `asim_core check` lists it as "the region's own";
- `asim_core verify` gives every output file the same as the 1.x version;
- the region's own test runs `verify_steps` on a sample of households.

Until a step is rewritten, the model still runs: the bridge is the fallback,
never a blocker.
