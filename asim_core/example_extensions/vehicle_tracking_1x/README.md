# Household vehicle tracking for ActivitySim 1.x

The two car steps of [docs/day_state.md](../../docs/day_state.md) as an
ActivitySim 1.x extension, for a region that runs 1.x. ActivitySim's own code
and the region's spec files stay as they are.

In 1.x nothing checks that a household's car is free for a tour, or that it is
where a trip drives it from. These steps do:

| Step | Runs right after | What it does |
|---|---|---|
| `household_vehicle_tracking` | `tour_mode_choice_simulate` | Gives each tour that uses a car a household car that is free. A tour that needs one and finds none chooses its mode again without the car modes |
| `household_vehicle_tracking_trips` | `trip_mode_choice` | Follows each car trip by trip. A trip that drives it from where it isn't, or would leave it at a stop, chooses its mode again |

They choose again with 1.x's own mode choice: the region's preprocessor, spec
and coefficients, with the changed modes' utilities set after they are
computed.

## To use it

1. Install asim_core beside ActivitySim. The extension takes the rules from it;
   the model still runs in 1.x.
2. Put a `day_state.yaml` in the first configs folder. Start from
   [docs/day_state.yaml](../../docs/day_state.yaml) (MTC's modes),
   [day_state_arc.yaml](../../docs/day_state_arc.yaml) or
   [day_state_mwcog.yaml](../../docs/day_state_mwcog.yaml), set the region's own
   mode and skim names, and set `FEASIBLE_ONLY: False`, `CHECKS: False` and
   `USE_VEHICLE_MODELS: False`.
3. Add the two steps to `models` in `settings.yaml`, where the table says.
4. Run with the extension:

   ```
   activitysim run -c configs -d data -o output -e <this folder>
   ```

Without the two steps in `models`, the extension does nothing.

## What it writes

The columns asim_core's steps write: `tours.vehicle_id`, `vehicle_tracking`,
`tour_mode_before_tracking` and `vehicle_back_home`; `trips.vehicle_id`,
`vehicle_tracking` and `trip_mode_before_tracking`; and new modes and logsums for
the tours and trips that chose again. The counts are in the log. Traced
households' re-choices are in 1.x's trace files.

## Checked

The same households, persons, tours and trips as asim_core with the same
settings, every row and column:

| Example | Households | Tours that chose again | Trips that chose again |
|---|---|---|---|
| SANDAG one-zone, every household, three processes | 48,769 | 2,269 | 31,579 |
| SANDAG one-zone | 3,000 | 140 | 1,926 |
| ARC | 3,000 | 67 | 56 |
| MTC extended (school escorting), 25 zones | 2,000 | 6 | 89 |
| MWCOG | 3,000 | 9 | 6 |

On SANDAG's 48,769 households the tour step took about 5 seconds and the trip
step about 26 in each of the three processes. Most of the trip step's time is a
fixed cost: it took 20 seconds on 3,000.

`tests/test_vehicle_tracking_1x.py` repeats the check on 400 of SANDAG's
households, also with penalties and with tours left with no mode.

## What it doesn't do

- **The people's timeline.** `FEASIBLE_ONLY` changes tour scheduling, trip
  destination, trip scheduling and trip mode choice from the inside, so in 1.x
  it needs changes to ActivitySim itself.
- **Vehicle models, `TIMES: hours`, `CHOOSE_MODE_AGAIN: False`, explicit error
  terms.** The run stops with a message if one is set.
- **`CHECKS`.** Ignored: the day checks run in asim_core only.
- **Sharrow.** Not tested.
- **Estimation.** As in asim_core, 1.x's estimation tools can't see the rules.

1.x's school escorting stops with NumPy 2 (`np.NaN` in `school_escorting.py`),
with or without this extension. MTC extended was checked with that name put
back from outside, and with its escortee count corrected (as shipped, its trip
mode choice never offers drive alone).
