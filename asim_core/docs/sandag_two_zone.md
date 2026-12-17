# SANDAG's two-zone model (ABM3)

ActivitySim's SANDAG ABM3 example
([ActivitySim/sandag-abm3-example](https://github.com/ActivitySim/sandag-abm3-example),
checked at commit `68b23d4`) is ActivitySim's prototype two-zone model:
households live in 874 small zones (MAZs), which sit in 385 larger ones
(TAZs). Travel times and costs come from 1,755 TAZ skims (10 OMX files:
road and transit, five periods), and from tables of walk and bike distances
between nearby MAZs (624,904 and 413,766 pairs). Its 52 steps include 17
that the examples asim_core already ran (MTC, ARC, MWCOG) don't have:
disaggregate accessibility, vehicles, external travel, school escorting,
joint tours chosen together with their party, and parking location.
SANDAG's own Python steps live in the example's `extensions/`.

asim_core now runs the whole model, and matches 1.x exactly.

## Summary

- **Exactly 1.x's**, with the 5,000 households 1.x samples:
  - every one of the 52 steps, each run from 1.x's saved state before it
    (2,583 of 2,583 columns);
  - the whole model from the input files alone (`run_standalone.py`):
    1,977 of 1,977 columns (30.3 million values) and all 39 output files
    (25 OMX trip matrix files by TAZ, 11 final tables, the checkpoints
    among them, the data dictionary in two files, skim usage).
- **Speed** (one process, one thread): the steps take **60 s against 522 s
  in 1.x**, 8.7 times faster. The largest differences: disaggregate
  accessibility 24 s against 149 s, trip destination 10 s against 119 s,
  non-mandatory tour scheduling 5 s against 72 s.
- **Reading the skims is slower in asim_core.** Before the first step,
  asim_core imports the OMX files into its memory-mapped skim cache: 30 s,
  on every run, because SANDAG's settings turn skim caching off
  (`read_skim_cache: False`). 1.x reads them into memory in about 6 s,
  inside its first step. The cache pays off only when a run reuses it.
  With the skims and everything else the harness does (saving every
  step's tables), 103 s against 499 s, 4.8 times faster.
- **Memory**: asim_core's own peak 1.2 GB, in disaggregate accessibility
  (1.5 GB for the process, with the skims mapped); 1.x 6.4 GB, in the same
  step. Both were measured the same way, by the harness. 1.x's own memory
  log reports 2.5 GB at most: it reads memory only at the points it logs,
  so it can miss a peak inside a step.
- **All 55,269 households, exactly 1.x's too**: 1,977 of 1,977 columns
  (166 million values) and 39 of 39 output files. The steps take 272 s
  against 1,592 s, 5.9 times faster. asim_core's process peaks at 2.4 GB
  (its own memory 1.7 GB, in trip destination and the trip matrices alike);
  1.x's at 11.0 GB (below).
- MTC, ARC, MWCOG and SANDAG's one-zone model still match 1.x exactly.

## All households, and what limits a larger sample

The whole model from the input files with every household of the example
(55,269), one process, one thread, the skim cache reused:

| | 5,000 households | 55,269 households |
|---|---|---|
| asim_core, steps | 60 s | 272 s |
| asim_core with `skim_access: flipped`, steps | 58 s | 275 s |
| 1.x, steps (numexpr off) | 522 s | 1,592 s |
| asim_core's own memory, highest model step | 1.2 GB (disaggregate accessibility) | 1.7 GB (trip destination) |
| asim_core's own memory, highest output step | 0.7 GB | 1.7 GB (`write_trip_matrices`) |
| asim_core's process, highest | 1.5 GB | 2.4 GB |
| asim_core's process with flipped skims, highest | 2.0 GB | 2.9 GB |
| 1.x's process, highest | 6.4 GB (disaggregate accessibility) | 11.0 GB (mandatory tour scheduling) |

- **Flipped skims change nothing here**: the same time and the same own
  memory; the process holds about 0.5 GB more (the flipped blocks). The
  example's TAZ skims (385 zones, about 1 GB) fit in memory either way.
  Whether flipped helps where they don't (SANDAG's full-scale 172 GB) is
  still to be measured ([skim_experiments.md](skim_experiments.md),
  follow-up 6).
- **The output steps are no higher than the model steps.** They were (5.1
  GB at all households), for three reasons, now fixed with the files
  unchanged, byte for byte:
  - `write_tables` made each table whole in pandas and PyArrow. A model
    table's CSV is now written a piece at a time (about 64 MB of values),
    sorted by its ID columns alone; Parquet files and `checkpoints` are
    still made whole.
  - The runner kept a copy of a table's row IDs for every column a step
    wrote: 246 copies for the trip matrices (0.65 GB), kept to the end of
    the run. Now one per table and step.
  - Saving a step's state merged its columns into one copy first (1.6 GB
    for the trip matrices); now pandas writes the table's own arrays
    (`to_pandas(copy=False)`).

  What's left in `write_trip_matrices` is the 246 trip columns that
  SANDAG's `SAVE_TRIPS_TABLE` keeps, as 1.x does. 1.x's output steps take
  5.6 and 5.2 GB.
- **A step's own memory includes what earlier steps freed** and the C
  library keeps for reuse: at 5,000 households, most steps after
  disaggregate accessibility read 725 MB for that reason. Handing it back
  after every step (`malloc_trim`) was tried: it cost 50 s at all
  households and lowered the process peak by nothing, so asim_core doesn't.
- **The trips table is most of the data.** SANDAG keeps trip mode choice's
  chooser columns and the trip matrices' columns on the trips: 361 columns,
  830 MB for 331,254 trips at the end, of 1.1 GB for all tables.
- **Memory grows with the households**: the process peak by about 17 KB per
  household between these two samples. The full region has 1.28 million
  households, 23 times the example's. A straight line from here, which the
  full region's 4,947 TAZs and its many more MAZs could bend, gives about
  24 GB in one process.
- **The first full-scale run** (a 32 GB laptop, `probes/sandag_full`)
  stopped in \`compute_accessibility\`: with SANDAG's 1.x-format file it
  evaluated every origin at once, 24,333 x 24,333 MAZs (592 million pairs,
  2 to 5 GB an array). It now takes about 1 million pairs at a time by
  default (\`origins_per_batch\` still chooses). Each origin's total is its
  own row, so the values are the same: SANDAG's example in 16 and in 110
  batches matches 1.x.

## What it took

### Stage 1: a 1.x run to compare with

`run_asim1.py` gained `--ext` (an example's own steps) and `--set KEY=VALUE`
(settings overrides). The reference run:
- 5,000 households, one process;
- every step's tables saved;
- shadow pricing off. SANDAG turns it on; asim_core didn't have it then. It
  has it now, checked against 1.x on this example separately
  ([location choice](location_choice.md#shadow-pricing)).

The run uses the `no_numexpr` patch, as the full-size references do. The
disaggregate accessibility step evaluates arrays of 3.7 million rows. Above
1 million rows, pandas computes 32-bit values in 64-bit
([finding 3](../../asim1_findings/README.md)), and that changed every
accessibility in the last digits (up to 3.4e-7). No choice changed: the
final persons, tours, trips and vehicles of the two 1.x runs are
identical. asim_core follows NumPy's rules at any size, so it matches the
run with the patch.

The patch has to stay on for the whole run. SANDAG's joint and
non-mandatory tour scheduling turn numexpr on for their step
(`compute_settings: use_numexpr: true`), and leaving that step turned it on
for the rest of the run. With all households, non-mandatory tour
destination's arrays then pass 1 million elements, and 53,526 of its
73,799 logsums came out of 1.x in other last digits. The patch now keeps
numexpr off whatever the option says, and both references were rerun with
it.

The step checks run the numeric libraries on one thread, as 1.x's command
line does: with four threads, four trips' logsums differed from 1.x's in the
last digit ([finding 24](../../asim1_findings/README.md)).

### Stage 2: skims by MAZ

`two_zone.py` looks skims up by MAZ:
- ordinary skims through each MAZ's TAZ;
- the walk and bike tables' measures for the MAZ pairs they list;
- for any other pair, the TAZ skim of the same name, or 0.

This is what 1.x's `MazSkimDict` does without blending. With
`maz_to_maz.max_blend_distance` above 0 for a measure, a listed pair blends
the two as 1.x does: the TAZ value's share is the pair's distance
(`blend_distance_skim_name`) over that distance, at most 1 (a single number
for the setting blends nothing in 1.x, as it's read per measure; asim_core
does the same). It was checked
against 1.x itself (`harness/check_two_zone_skims.py`): all 1,758 skims and
measures, at 825,766 MAZ pairs, are 1.x's. Steps can also read the TAZ skims
directly (`StepContext.taz_skim`), as 1.x's presampling does.

### Stage 3: the two-zone parts of the steps

- **Destination presampling**, in every location and destination step
  (school and workplace location, the tour destination steps, trip
  destination). As 1.x's `location_presample` and `destination_presample`:
  - the sizes are summed by TAZ;
  - the sample is drawn by TAZ, on the TAZ skims from the origin's TAZ;
  - each TAZ drawn gets one of its MAZs, drawn by size with the chooser's
    next random numbers.
  
  It is on for two-zone models unless `want_dest_choice_presampling` is off.
- **Accessibility**: `land_use_columns_orig`.
- **Trip matrices**: by TAZ, with parking location's parking zones and the
  trips table SANDAG saves alongside (`SAVE_TRIPS_TABLE`).
- **`land_use_taz`**: made when the land use is first read, as 1.x makes it
  when it loads the zone system: from its own file if `input_table_list` has
  one (renames, kept columns, recodes, sorted by TAZ; the land use's TAZ
  column recoded through it), else the TAZs the land use has. 1.x's PSRC
  example, which reads `taz.csv`, gives every output file 1.x's
  (`test_psrc_example_as_1x`).
- **SANDAG's settings in steps asim_core already had**:
  - annotations after tour and trip mode choice;
  - CDAP's joint tour option;
  - transit pass subsidy's skim lookups;
  - auto ownership's preprocessor;
  - `CHOOSER_COLS_TO_KEEP` in trip mode choice;
  - relative trip scheduling;
  - school escorting's effects on later steps (escorted children's modes,
    escort trips merged into the trips, tour counts renumbered);
  - sorted output tables.
- **SANDAG's 17 steps that the other examples don't have**:
  - `initialize_proto_population` and `compute_disaggregate_accessibility`:
    a made-up population in every origin zone, and its destination choice
    logsums (workplace, school, non-mandatory tours), computed without the
    choice. The origin zones are all of them in the example (874 MAZs,
    fewer than `ORIGIN_SAMPLE_SIZE`, 5,000). With more MAZs than that, as at
    full scale, they are 1.x's default sample, ported literally (pandas'
    seeded samples: a MAZ in every TAZ by population, then TAZs and a MAZ
    in each); it is checked against 1.x's own `zone_sampler`;
  - `av_ownership` (run towards a target share of households, as 1.x does),
    `transponder_ownership`, `adjust_auto_operating_cost` (SANDAG's own
    steps: since moved out of asim_core into SANDAG's `asim_core_steps`,
    `example_extensions/sandag_abm3`, as a region's own steps belong in its
    own folder; the same for the external travel steps below);
  - `vehicle_type_choice` (the vehicles table, about 900 body, age and fuel
    alternatives) and `vehicle_allocation` (a vehicle per tour and
    occupancy);
  - `telecommute_status`;
  - the external travel steps: `external_worker_identification`,
    `external_workplace_location`, `external_non_mandatory_identification`,
    `external_non_mandatory_destination`,
    `external_joint_tour_identification`, `external_joint_tour_destination`;
  - `school_escorting`: three interaction choices, then the escort bundles,
    tours and trips. 1.x's pandas functions are ported literally, so the
    tables come out row for row the same;
  - `joint_tour_frequency_composition` (150 alternatives);
  - `parking_location`.
- **Formulas**: SANDAG's files use more of pandas than the other examples,
  and the translator now handles it. This includes `df.get(column,
  default)`, groupby aggregations, shifts and transforms, `str.split`,
  `str.contains`, `Series.apply` with a checked lambda, and conditions on
  whole columns. It also includes pandas' own behaviour for `&`, `|` and `+`
  when a side is text, and its random draws as 1.x's `assign_variables`
  makes them.

## 1.x's behaviour, reproduced

Exactness meant reproducing some of 1.x's behaviour that a model author
might not expect. Each is in [the findings](../../asim1_findings/README.md):

- **Writing a column a table already has** follows pandas' `update`, as
  1.x's `assign_in_place` does:
  - integers written into a float column stay float (SANDAG's proto
    persons' `time_factor_work = 1`);
  - tour times are 8-bit integers until a step adds tours without times.

  School escorting's pandas code gives other results on float tour times,
  so dtypes matter here as well as values.
- Joint tour frequency and composition writes `households_merged` back as
  the households table: every household gets the land use and accessibility
  columns (#27).
- SANDAG's trip matrices preprocessor prefixes every escort participant
  value with `_` (#26).
- A formula's random draws depend on what it calls the table (#25).
- The proto tables' `filter_rows` setting does nothing (#28).
- Non-mandatory tour destination puts the school escort tours back by
  position, which is right only while they come first (#9).

## Not supported yet

- **Three-zone models** (TAPs).
- **Disaggregate accessibility options** (proto tables from templates,
  `FROM_TEMPLATES`, and sample sizes given as a share of the zones, e.g.
  `DESTINATION_SAMPLE_SIZE: 0.5`, are supported, as MTC extended uses them):
  - origin sample methods other than 1.x's default (`uniform` and
    `uniform-taz` draw unseeded random numbers in 1.x; `kmeans` needs
    scikit-learn);
  - unsampled destinations (`DESTINATION_SAMPLE_SIZE: 0`);
  - postprocessing tables other than the step's own.
- **Two-zone models with renumbered zones** (`recode_pipeline_columns` with
  the land use's zones `zero-based`, as the SANDAG placeholder's two-zone
  configs do): `asim_core check` says so before a run.
- **SANDAG's full-scale data**: 172 GB of skims; the probe and the skim
  layout experiments are in [future_experiments.md](future_experiments.md).

The loader names an unsupported setting instead of running a partial model.

## Time and memory by step

One process, one thread, 5,000 households (1.x with numexpr off, as
exactness needs). The time is wall time per step. Memory is the peak during
the step: asim_core's own memory, the whole asim_core process, and 1.x's
process.

| Step | asim_core s | 1.x s | asim_core own MB | asim_core process MB | 1.x MB |
|---|---|---|---|---|---|
| initialize_proto_population | 0.53 | 8.71 | 445 | 524 | 1,475 |
| compute_disaggregate_accessibility | 24.12 | 149.01 | 1,163 | 1,481 | 6,380 |
| initialize_landuse | 0.04 | 0.16 | 742 | 1,060 | 2,157 |
| initialize_households | 0.49 | 0.87 | 742 | 1,061 | 2,157 |
| compute_accessibility | 0.13 | 0.71 | 742 | 1,063 | 2,157 |
| av_ownership | 0.01 | 0.83 | 742 | 1,063 | 2,158 |
| auto_ownership_simulate | 0.03 | 0.26 | 742 | 1,063 | 2,158 |
| work_from_home | 0.01 | 0.12 | 742 | 1,063 | 2,158 |
| external_worker_identification | 0.01 | 1.03 | 742 | 1,063 | 2,158 |
| external_workplace_location | 0.05 | 1.66 | 742 | 1,064 | 2,158 |
| school_location | 0.29 | 7.30 | 742 | 1,064 | 2,158 |
| workplace_location | 1.67 | 18.81 | 881 | 1,202 | 2,158 |
| transit_pass_subsidy | 0.01 | 0.17 | 742 | 1,064 | 2,158 |
| transit_pass_ownership | 0.01 | 0.17 | 742 | 1,064 | 2,158 |
| vehicle_type_choice | 1.27 | 4.04 | 838 | 1,161 | 2,158 |
| adjust_auto_operating_cost | 0.00 | 0.05 | 725 | 1,047 | 2,158 |
| transponder_ownership | 0.02 | 0.15 | 725 | 1,047 | 2,158 |
| free_parking | 0.01 | 0.13 | 725 | 1,047 | 2,158 |
| telecommute_frequency | 0.01 | 0.13 | 725 | 1,047 | 2,158 |
| telecommute_status | 0.01 | 0.13 | 725 | 1,047 | 2,158 |
| cdap_simulate | 0.13 | 16.16 | 726 | 1,048 | 2,160 |
| mandatory_tour_frequency | 0.03 | 0.23 | 726 | 1,048 | 2,160 |
| mandatory_tour_scheduling | 2.14 | 18.68 | 829 | 1,491 | 2,460 |
| school_escorting | 1.52 | 2.63 | 726 | 1,389 | 2,181 |
| joint_tour_frequency_composition | 0.19 | 0.78 | 726 | 1,389 | 2,181 |
| external_joint_tour_identification | 0.01 | 0.40 | 726 | 1,389 | 2,181 |
| joint_tour_participation | 0.12 | 0.34 | 726 | 1,389 | 2,181 |
| joint_tour_destination | 0.40 | 8.83 | 726 | 1,389 | 2,181 |
| external_joint_tour_destination | 0.20 | 7.74 | 726 | 1,389 | 2,181 |
| joint_tour_scheduling | 0.19 | 1.24 | 726 | 1,389 | 2,181 |
| non_mandatory_tour_frequency | 0.67 | 2.28 | 726 | 1,389 | 2,182 |
| external_non_mandatory_identification | 0.01 | 1.00 | 725 | 1,388 | 2,182 |
| non_mandatory_tour_destination | 1.80 | 19.53 | 725 | 1,388 | 2,183 |
| external_non_mandatory_destination | 0.25 | 8.57 | 725 | 1,388 | 2,178 |
| non_mandatory_tour_scheduling | 5.20 | 72.15 | 828 | 1,492 | 2,197 |
| vehicle_allocation | 0.41 | 1.05 | 725 | 1,388 | 2,181 |
| tour_mode_choice_simulate | 0.66 | 14.34 | 725 | 1,388 | 2,181 |
| atwork_subtour_frequency | 0.05 | 0.17 | 725 | 1,388 | 2,181 |
| atwork_subtour_destination | 0.27 | 2.93 | 725 | 1,388 | 2,181 |
| atwork_subtour_scheduling | 0.09 | 0.67 | 725 | 1,388 | 2,181 |
| atwork_subtour_mode_choice | 0.09 | 1.55 | 725 | 1,388 | 2,181 |
| stop_frequency | 0.25 | 0.82 | 725 | 1,388 | 2,183 |
| trip_purpose | 0.03 | 0.19 | 725 | 1,388 | 2,183 |
| trip_destination | 9.96 | 119.44 | 725 | 1,394 | 2,183 |
| trip_purpose_and_destination | 0.02 | 0.06 | 725 | 1,394 | 2,183 |
| trip_scheduling | 0.19 | 0.48 | 725 | 1,394 | 2,183 |
| trip_mode_choice | 1.68 | 18.19 | 725 | 1,394 | 2,183 |
| parking_location | 0.83 | 1.25 | 725 | 1,394 | 2,183 |
| write_data_dictionary | 0.06 | 0.58 | 725 | 1,394 | 2,239 |
| track_skim_usage | 0.00 | 0.03 | 725 | 1,394 | 2,239 |
| write_trip_matrices | 3.01 | 4.26 | 725 | 1,409 | 2,239 |
| write_tables | 0.87 | 0.86 | 725 | 1,409 | 2,316 |
| **All steps** | **60.0** | **521.9** | **1,163** | **1,492** | **6,380** |

## Reproducing

The example isn't part of this repository. Clone it next to it, then set
`EX` to its folder:

```bash
git clone https://github.com/ActivitySim/sandag-abm3-example
```

```bash
EX=$PWD/sandag-abm3-example
```

The 1.x reference run (about 8 minutes):

```bash
python asim_core/harness/run_asim1.py --example-dir $EX --configs configs/common configs/resident --data data --ext extensions --households 5000 --set use_shadow_pricing=False cleanup_pipeline_after_run=False --patch no_numexpr --out asim_core/work/sandag_abm3/asim1_5k
```

Every step from 1.x's saved state, then end to end:

```bash
python asim_core/harness/run_milestone1.py --example-dir $EX --configs $PWD/asim_core/work/sandag_abm3/asim1_5k/_overlay_configs configs/common configs/resident --data data --asim1-out asim_core/work/sandag_abm3/asim1_5k --asim1-sharrow-out none --profiles none --skip-utility-check --out asim_core/work/sandag_abm3/check
```

The whole model from the input files, with the time and memory table:

```bash
python asim_core/harness/run_standalone.py --example-dir $EX --configs $PWD/asim_core/work/sandag_abm3/asim1_5k/_overlay_configs configs/common configs/resident --data data --asim1-out asim_core/work/sandag_abm3/asim1_5k --through write_tables --out asim_core/work/sandag_abm3/standalone
```

All households: the same 1.x run with `--households 0 --out
asim_core/work/sandag_abm3/asim1_all` (about 27 minutes, 11 GB), then:

```bash
python asim_core/harness/run_standalone.py --example-dir $EX --configs $PWD/asim_core/work/sandag_abm3/asim1_5k/_overlay_configs configs/common configs/resident --data data --asim1-out asim_core/work/sandag_abm3/asim1_all --through write_tables --read-skim-cache true --out asim_core/work/sandag_abm3/standalone_all
```

With flipped skims, add `--seams '{"skim_access": "flipped"}'`.

The two-zone skims against 1.x's, and the tests, which use the example
when it is in `/home/user/sandag/sandag-abm3-example` (otherwise they're
skipped):

```bash
python asim_core/harness/check_two_zone_skims.py --example-dir $EX
```

```bash
python -m pytest asim_core/tests -k "sandag or two_zone"
```
