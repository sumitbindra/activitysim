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
operating costs, external travel). Section 4 walks through one of them,
from the 1.x code to asim_core's, change by change.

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
- a choice 1.x makes from utilities (`simulate.simple_simulate` and the
  like) made with `ctx.choose(utilities, table, ids)`, which uses explicit
  error terms when the model's settings do;
- choosers with no usable probabilities passed to `ctx.failed_choices`
  (with their table or household IDs), which skips their households as 1.x's
  `skip_failed_choices` does, or stops the run when that setting is off;
- `asim_core check` lists it as "the region's own";
- `asim_core verify` gives every output file the same as the 1.x version;
- the region's own test runs `verify_steps` on a sample of households.

Until a step is rewritten, the model still runs: the bridge is the fallback,
never a blocker.

## 4. Converting a step, start to finish: SEMCOG's university parking

This section converts one real step: SEMCOG's
`parking_location_choice_at_university`, from ActivitySim's own example
(`activitysim/examples/production_semcog/extensions/parking_location_choice_at_university.py`,
192 lines). The result is in
[`example_extensions/production_semcog/asim_core_steps/parking_location_choice_at_university.py`](../example_extensions/production_semcog/asim_core_steps/parking_location_choice_at_university.py)
(94 lines). A region converts its own steps the same way.

**What the step does.** Tours by car with a trip to a university's zones get
a parking zone (`tours.univ_parking_zone_id`), drawn in proportion to the
university's parking spaces; for the tour purposes in
`TOUR_PURPOSES_TO_NEAREST_LOT`, the lot nearest the destination instead. Their
trips on campus are marked `parked_at_university`.

**The approach.** Keep the model's logic, the pandas code that decides who
parks where, as it is. Change only how the step gets its settings, tables,
skims and random numbers, and how it hands its results back. Convert one step
at a time: the steps not yet converted keep running through the bridge.

### Step 1: the folder

The 1.x files stay as they are, so `activitysim run` works as before. The
converted step goes in a new `asim_core_steps` folder next to them:

```
extensions/
    __init__.py                                 1.x's steps, unchanged
    parking_location_choice_at_university.py    unchanged
    stop_frequency_university_parking.py        unchanged
    university_location_zone_override.py        unchanged
    asim_core_steps/
        __init__.py                             from . import parking_location_choice_at_university
        _common.py                              small helpers (copied from the example)
        parking_location_choice_at_university.py
```

### Step 2: register the step under the same name

1.x passes the tables to the step as arguments, and the step does its work
when called:

```python
@workflow.step
def parking_location_choice_at_university(
    state: workflow.State, trips: pd.DataFrame, tours: pd.DataFrame,
    land_use: pd.DataFrame, network_los: los.Network_LOS,
):
    ...
```

For asim_core, the function takes the model's folders and returns a
`Component`. Its body runs when the model is put together, before any step
runs. The work moves into an inner `run(ctx)`, which runs when the model
reaches the step:

```python
from asim_core.component import SKIMS, Component
from asim_core.extension import ExtensionModel, step
from asim_core.store import Table


@step("parking_location_choice_at_university")
def parking_location_choice_at_university(model: ExtensionModel) -> Component:
    ...                      # settings, read before the run (step 3)

    def run(ctx):            # the step's work (steps 4 to 7)
        ...

    return Component(...)    # what it reads and writes (step 8)
```

The name must be 1.x's step name: asim_core then runs this step in place of
the 1.x version, and gives it the random numbers 1.x uses for that step.

### Step 3: settings

1.x:

```python
model_settings = state.filesystem.read_model_settings("parking_location_choice_at_university.yaml")
univ_codes_col = model_settings["LANDUSE_UNIV_CODE_COL_NAME"]
```

asim_core:

```python
s = model.settings("parking_location_choice_at_university.yaml")
univ_codes_col = s["LANDUSE_UNIV_CODE_COL_NAME"]
```

The same file, found in the configs folders in the same order. Because it is
read before the run, a missing file or setting stops the run at the start,
not halfway through.

### Step 4: tables

1.x gets `trips`, `tours` and `land_use` as arguments. asim_core reads them in
`run`:

```python
def run(ctx):
    trips = ctx.table_frame("trips")
    tours = ctx.table_frame("tours")
    land_use = ctx.table_frame("land_use")
```

These are the same pandas DataFrames 1.x passes, with the same index
(`trip_id`, `tour_id`, `zone_id`) and columns. From here on, the model's
pandas code is copied unchanged, for example:

```python
trips["parked_at_university"] = False
tours["univ_parking_zone_id"] = pd.NA
all_univ_zones = land_use[land_use[univ_codes_col].isin(univ_codes)].index
all_parking_zones = land_use[land_use[parking_spaces_col] > 0].index
trip_choosers = trips[trips["destination"].isin(all_univ_zones)]
```

### Step 5: skims

1.x looks up distances one university zone at a time:

```python
skim_dict = network_los.get_default_skim_dict()
for univ_zone in univ_zones.to_numpy():
    ...
    parking_zone_idx = np.argmin(skim_dict.lookup(univ_zone, parking_zones.to_numpy(), "DIST"))
```

asim_core reads the run's skims with `ctx.skim`, for every pair at once.
`ctx.skim_positions` turns zone IDs into positions in the skims:

```python
univ, lots = univ_zones.to_numpy(), parking_zones.to_numpy()
o = np.repeat(ctx.skim_positions(univ), len(lots))
d = np.tile(ctx.skim_positions(lots), len(univ))
dist = np.asarray(ctx.skim("DIST", o, d)).reshape(len(univ), len(lots))
nearest = lots[np.argmin(dist, axis=1)]
closest = np.where(np.isin(univ, lots), univ, nearest)
```

`np.argmin` picks the first of equally near lots, as 1.x's code does, so
ties go the same way. The skims are the run's own, one copy shared by every
process, so the step loads none of its own.

### Step 6: random numbers

1.x draws each tour's choice with `logit.make_choices`, which takes the
random stream from the rows' index (`tour_id`: the tours' stream):

```python
choices, rands = logit.make_choices(state, probs)
```

asim_core names the table whose stream to use. `_common.py` in the example
has a short helper that does what `make_choices` does:

```python
def make_choices(ctx, channel, probs):
    rands = ctx.random.uniform(channel, probs.index.to_numpy()).ravel()
    return pd.Series(choose(probs.to_numpy(dtype=np.float64), rands), index=probs.index)

choices = make_choices(ctx, "tours", probs)
```

`ctx.random` gives each tour the number 1.x draws for that tour in this step,
so each tour gets the parking zone it gets in 1.x.

### Step 7: results

1.x writes the tables back:

```python
state.add_table("trips", trips)
state.add_table("tours", tours)
```

asim_core's `run` returns them:

```python
return {"trips": Table.from_pandas("trips", trips), "tours": Table.from_pandas("tours", tours)}
```

A step that only adds columns can return just those (as section 3's example
does). The summary print and trace lines at the end of the 1.x step are left
out: they don't change results, and asim_core's log reports each step.

### Step 8: declare what the step reads and writes

This part has no 1.x counterpart. It lets asim_core check, when the run
starts, that the land use columns and the `DIST` skim are there (`ctx.skim`
reads only the skims declared here):

```python
def needs(available):
    return {"trips": sorted(available["trips"]), "tours": sorted(available["tours"]),
            "land_use": sorted({univ_codes_col, parking_spaces_col, parking_univ_code_col}),
            SKIMS: ["DIST"]}

return Component(name="parking_location_choice_at_university", run=run,
                 resolve_needs=needs,
                 resolve_provides=adding({"trips": ["parked_at_university"],
                                          "tours": ["univ_parking_zone_id"]}),
                 replaces=("trips", "tours"))
```

- `resolve_needs` and `resolve_provides` are functions, not lists, because
  the step reads whole `trips` and `tours` tables, whose columns depend on
  the steps before it; `adding` (in `_common.py`) says it keeps those columns
  and adds two.
- `replaces` says the step returns those tables whole.

### Step 9: check where it runs

```bash
asim_core check -c configs -d data -e extensions
```

The converted step now runs in asim_core, and the two not yet converted still
run through the bridge:

```
university_location_zone_override      1.x (bridge)  not in asim_core
...
parking_location_choice_at_university  asim_core     the region's own, from .../extensions/asim_core_steps
...
stop_frequency_university_parking      1.x (bridge)  not in asim_core

42 steps: 39 in asim_core (1 the region's own, from its extensions), 3 with 1.x's code
```

### Step 10: verify it gives 1.x's results

```bash
asim_core verify -c configs -d data -e extensions --households_sample_size 2000
```

`verify` runs the model twice: once with the converted step
(`output/verify/asim_core_steps`), once with the same step run by its 1.x
code through the bridge (`output/verify/with_1x_code`). It then compares
every output file. On SEMCOG's example (2,000 households: 853 tours given a
university parking zone, 1,942 trips parked) it takes about a minute:

```
Steps checked (asim_core_steps against 1.x's code): parking_location_choice_at_university

final_tours.csv                    exact      byte for byte (713,263 bytes)
final_trips.csv                    exact      byte for byte (1,924,527 bytes)
...
trips_am.omx                       exact      24 matrices, every cell (total 22,686.89), mapping ['TAZ']
...
16 of 16 files the same: the steps give 1.x's results
```

If a file differs, `verify` names the table and the columns that differ. The
usual causes are a different random stream (step 6: the table named in
`make_choices`), a different tie rule, or a column type (an integer column
written as floats, for one).

Then do the same with the next step. SEMCOG's other three are in the same
folder of `example_extensions`, and SANDAG's nine in `sandag_abm3`.
