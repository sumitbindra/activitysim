# Park-and-ride

asim_core runs ActivitySim 1.x's park-and-ride (1.x pull request 1001) from the
same files and matches it exactly: the `park_and_ride_lot_choice` step, lot
capacity inside tour mode choice, lots for at-work subtours, and lots inside
the mode choice logsums of location, destination and scheduling, in one
process or several.

No 1.x example uses park-and-ride, so asim_core has a test model on the MTC
example (`configs/park_and_ride/`, built by `harness/make_pnr_example.py`):
six lots (20 to 36 spaces), a lot choice model, and a `DRIVE_LOC` mode in tour
mode choice that drives to the chosen lot and takes local transit from there.

## What 1.x does, and where it is in asim_core

| 1.x | asim_core |
|---|---|
| `run_park_and_ride_lot_choice` (abm/models/park_and_ride_lot_choice.py): a multinomial logit over every lot (land use zones with `LANDUSE_PNR_SPACES_COLUMN` > 0), for choosers whose destination transit reaches from a lot (`LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST`, or `TRANSIT_SKIMS_FOR_ELIGIBILITY`) and that pass `CHOOSER_FILTER_EXPR`; -1 for the others, and with `ALLOW_ZERO_PROBS` for choosers whose lots all have zero probability | `LotChoice` in `components/park_and_ride.py` |
| the step `park_and_ride_lot_choice`: a lot for every tour, from home to the tour's destination (`tours.pnr_zone_id`) | `park_and_ride_lot_choice` (same file) |
| the lot skims of `setup_skims(include_pnr_skims=True)`: `olt_skims`, `ldt_skims`, `dlt_skims`, `lot_skims`, `ol_skims`, `ld_skims`; NaN for rows with no lot | `LOT_WRAPPERS` and `SkimLookup(missing=...)` in `components/tour_mode_choice.py` |
| `ParkAndRideCapacity` (abm/models/util/park_and_ride_capacity.py): lot occupancy, the lots at least `ACCEPTED_TOLERANCE` full, which tours choose again (`RESAMPLE_STRATEGY`: `latest` departures, or `random` with chance (occupancy - capacity) / occupancy), its capacity snapshot trace files | `ParkAndRideCapacity` in `components/park_and_ride.py` |
| `tour_mode_choice_simulate` with `ITERATE_WITH_TOUR_MODE_CHOICE`: up to `MAX_ITERATIONS` runs, the tours at lots over capacity choosing a lot again (full lots flagged `pnr_lot_full`) and a mode again; the final lots written to the tours | `_with_capacity` in `components/tour_mode_choice.py` |
| `atwork_subtour_mode_choice` with `run_atwork_pnr_lot_choice`: a lot for each subtour from the workplace, written to the tours | `atwork_subtour_mode_choice` |
| `include_pnr_for_logsums` (tour_mode_choice.yaml): lot choice for every row of the mode choice logsums of school and workplace location, the tour destinations and tour scheduling | `TourModeChoiceModel.bind(lots=...)` and `choose_lots`, called by `_logsums` (tour_destination.py) and `_option_logsums` (tour_scheduling.py) |
| capacity across processes: shared arrays of every process's park-and-ride tours | `ctx.processes.gather` (processes.py) |

### Random draws

Lot choice draws one random number per chooser that gets to the choice. When
the choosers' IDs repeat (a logsum calculation has a row per person or tour
and sampled zone, or per tour and departure-return periods), 1.x draws from a
channel made for the call, `pnr_lot_choice`, with row IDs `ID × multiplier +
the row's number among its ID's rows` (the multiplier: the most rows of one ID
in the call, rounded up to tens), then drops the channel. asim_core does the
same (`draw_ids`), with the call as 1.x's: the whole sample of a location or
destination segment; for scheduling, a round of tours in a segment, with each
tour's rows in the order its options first have them, though asim_core
computes the logsums in batches. So the multiplier is worked out for the
round and segment before the batches, from the options that fit each tour.
With park-and-ride in the logsums, scheduling uses 1.x's logsum rows (the
`logsum_keys` piece's `asim1`), since the lots' draws depend on them.

When the IDs are all different (the step, tour mode choice's runs, at-work
subtours), lot choice draws from the tours' own stream, as do the `random`
strategy's draws, so they move the tours' later draws on, as in 1.x.

## Results

The 1.x runs and asim_core's checks, all on the test model's 5,000
households (commands below):

| check | `latest` | `random` |
|---|---|---|
| each step from 1.x's saved state before it, and the whole model with every ported step computed and the rest replayed (`run_milestone1.py`) | 916 of 916 comparisons exact | 916 of 916 exact |
| tour mode choice's capacity snapshot trace files (one per iteration) | 3 of 3 byte for byte | 2 of 2 byte for byte |
| asim_core's whole model from the input files (`run_standalone.py`) | 222 of 222 columns, 40 of 40 output files exact | 222 of 222, 40 of 40 exact |
| 2 processes (`run_multiprocess.py`) against 1.x in 2 processes | 39 of 39 output files exact | 39 of 39 exact |

In the `latest` run, 161 tours choose `DRIVE_LOC` at first; four lots are
over capacity by 30 in all, and the 30 tours that leave home last at those
lots choose a lot and a mode again. 5 choose `DRIVE_LOC` again, which puts
one lot one over; its last tour chooses again, another mode, and tour mode
choice stops after its third run. In the `random` run (lots chosen by transit reach,
`TRANSIT_SKIMS_FOR_ELIGIBILITY`, for persons 16 or over), 197 choose
`DRIVE_LOC`; every lot is full after the first run, so the tours drawn to
choose again get no lot (-1). The whole model takes 10.6 s in asim_core
against 89.6 s in 1.x.

Compared by ID with 1.x in one process, the 2-process runs have 179 of 180
columns exact: a few persons' `school_location_logsum` differ in the last
bits (8 in the saved tables; 7 in the CSV files, at most 3.6e-15). 1.x's own
runs in 1 and 2 processes differ in the same 7, and asim_core's 2-process
files are exactly 1.x's 2-process files.

A check that the lots inside the logsums matter: with a wrong random draw ID
rule (the multiplier 10 higher), school and workplace location, mandatory
tour scheduling and both destination steps no longer match 1.x.

## Memory, no lots, and the same model under other names

- **Blocks of choosers.** Lot choice evaluates every chooser with every lot,
  each pair through the whole spec. It now does so a block of choosers at a
  time (about 500,000 chooser and lot pairs, `LOT_ROWS`), so its memory stays
  bounded however many choosers there are, e.g. a region's every tour at a
  hundred lots, or the location logsums' millions of rows. Each chooser's choice is
  the same: with blocks of one or two choosers, the step and location
  choice's logsums still match 1.x exactly
  (`test_lot_choice_in_small_blocks_matches_1x`).
- **No lots.** With no zone having spaces and no `ALLOW_ZERO_PROBS`, 1.x
  doesn't stop: no destination is reached from a lot, so every chooser gets
  -1 (it stops only if the land use column says some destinations are
  eligible after all). asim_core stopped there; it now does as 1.x, and looks
  the eligibility skims up all the same, so `skim_usage.txt` is 1.x's too.
- **Under another name.** `park_and_ride_lot_choice(configs, settings_file,
  name=, column=)` is the same model as another step, with that step's random
  numbers and its own output column (a region's drop-off lot choice that
  calls 1.x's `run_park_and_ride_lot_choice` with its own settings), and
  `LotChoice.transit_reachable(ctx, zones)` is the test of which zones transit
  reaches from a lot, for a step that writes it to land use. A made-up region
  step of each kind gives 1.x's results exactly, with lots and with none
  (`test_region_lot_choice_under_its_own_name`).

## What 1.x requires, found while building the test model

- **Lot skims need the period columns.** 1.x's lot choice drops chooser
  columns its spec doesn't name (`compute_settings: drop_unused_columns`,
  on by default), `out_period` and `in_period` among them, which the
  time-of-day lot skims (`olt_skims`, ...) look up. The test model sets
  `drop_unused_columns: False`, as 1.x's own lot choice tests do.
- **Rows with no lot are NaN in the lot skims.** Tour mode choice formulas
  that use them must guard them (`np.where(df.pnr_zone_id >= 0, ..., 0)`),
  or every tour without a lot gets a missing utility.
- **Zone 0 is lost across processes.** 1.x's shared arrays take 0 as an empty
  slot, so a lot in a zone numbered 0 drops out of the occupancy in a
  multiprocess run. asim_core does the same (to match); the test model's
  lots are not in zone 0.
- **`fail_fast: True` in every multiprocess run**, with or without
  park-and-ride or shadow pricing: 1.x's shadow pricing setup requires it.
- **`random` in several processes.** A process whose tours are all settled
  makes only the `set_choices` calls of the remaining iterations, while the
  others also synchronise the `random` strategy's draws, so the processes'
  barriers can pair up the wrong calls. Our runs didn't reach it (every
  process stopped together). asim_core's processes make the same calls in
  every remaining iteration, so they always pair up.

## Not supported yet

Park-and-ride in asim_core's own model files (the lot skims have no
`skim.NAME[...]` form yet), estimation, and park-and-ride in trip mode
choice (1.x has none either).

## Commands

```bash
python asim_core/harness/make_pnr_example.py
```

1.x, one process and two (`mtc_random` first for the `random` strategy):

```bash
python asim_core/harness/run_asim1.py --configs $PWD/asim_core/work/pnr/configs configs --data $PWD/asim_core/work/pnr/data --households 0 --out asim_core/work/pnr/asim1_latest
```

```bash
python asim_core/harness/run_asim1.py --configs $PWD/asim_core/work/pnr/configs_mp $PWD/asim_core/work/pnr/configs configs --data $PWD/asim_core/work/pnr/data --households 0 --out asim_core/work/pnr/asim1_mp2_latest
```

asim_core:

```bash
python asim_core/harness/run_milestone1.py --configs $PWD/asim_core/work/pnr/configs configs --data $PWD/asim_core/work/pnr/data --asim1-out asim_core/work/pnr/asim1_latest --profiles none --out asim_core/work/pnr/m1_latest
```

```bash
python asim_core/harness/run_standalone.py --configs $PWD/asim_core/work/pnr/configs configs --data $PWD/asim_core/work/pnr/data --asim1-out asim_core/work/pnr/asim1_latest --through summarize --out asim_core/work/pnr/core_latest
```

```bash
python asim_core/harness/run_multiprocess.py --configs $PWD/asim_core/work/pnr/configs_mp $PWD/asim_core/work/pnr/configs configs --data $PWD/asim_core/work/pnr/data --asim1-out asim_core/work/pnr/asim1_mp2_latest --asim1-single asim_core/work/pnr/asim1_latest --out asim_core/work/pnr/core_mp2_latest
```

For `random`, put `$PWD/asim_core/configs/park_and_ride/mtc_random` first in
`--configs` and use the `_random` runs. `tests/test_park_and_ride.py` checks
the steps against the saved 1.x runs.
