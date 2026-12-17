# Household vehicle tracking: an example of steps 1.x doesn't have

ActivitySim 1.x keeps each person consistent in time: a person's tours can't
overlap. It doesn't do the same for cars. `vehicle_allocation` picks a car for
each tour on its own, by vehicle type, and nothing checks that the car is at
home: two members of a household can drive its only car at the same time. Trip
mode choice then chooses each trip's mode on its own, so a drive-alone tour's
car can be left at a stop the person walked away from, or driven from a stop it
never went to.

This folder adds two steps that follow each household car through the day:

- **`household_vehicle_tracking`**, after tour mode choice, gives each tour
  that uses a household car a specific car that is free for the whole tour, and
  sends a tour that needs one to drive but finds none free back to choose its
  mode again.
- **`household_vehicle_tracking_trips`**, after trip mode choice, follows each
  tour's car trip by trip: a trip whose mode needs the car where it isn't
  chooses its mode again, and so does a trip that would leave the car away from
  home, so that the car is driven only from where it is and comes back.

Both are written for asim_core, as a region's own steps (see
[docs/region_steps.md](../../docs/region_steps.md)), and run only in asim_core.
Each can take the car modes away when it sends a choice back, or add a utility
penalty to them instead.

## The problem, measured

MTC extended's example (2,000 households; about 25 zones of downtown San
Francisco, where few households have cars):

- **Tours:** 258 households use their own cars on their tours. In 1.x's
  allocation, **23 of them have a car on two tours at once** at some point in
  the day, counting household shared-ride tours that leave together as one car
  trip (they may be one person driving the other).
- **Trips:** of the 344 tours that have a household car once the tours are
  tracked, trip mode choice's own trip modes **drive the car from where it
  isn't on 29** (a drive-alone trip from a stop the person walked to) and
  **leave it away from home on 38** (the person drives out and walks back).

After both steps: **none** of either.

The full MTC region (all 1,454 zones, 50,000 households): in 1.x's allocation,
8,098 of the 41,619 households that use their own cars (19.5%) have more car
trips out at once than cars. Of the 118,500 tours with a household car after
tracking, trip mode choice's trip modes drive it from where it isn't on 8,516
and leave it away from home on 5,808. After both steps: none drive it from
where it isn't, and 21 leave it away from home (below).

## The rules: tours

The tour step runs right after `tour_mode_choice_simulate`, so everything
after it (at-work subtours, stops, trips) sees the tours' new modes and cars.
Household by household:

- A car is away from home from the period its tour leaves to the period it
  comes back. A tour can take a car that comes back in the period it leaves.
- Tours are taken in the order they leave; at the same period, mandatory tours
  first, then joint, then the rest. The tour that leaves first keeps its car.
- A tour gets a car of the type 1.x chose for it if one is free (`kept`);
  otherwise another household car that is free (`other_car`); otherwise none is
  free.
- Shared-ride tours of the household that leave in the same period can be one
  car trip (`carpool`): the car stays away until the later one is back.
  `SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR: False` turns this off.
- **A tour that needs a household car to drive** (a mode in
  `MODES_NEEDING_A_HOUSEHOLD_CAR`: drive alone, drive to transit) **and finds
  none free chooses its mode again** (`chose_again`): tour mode choice's own
  model, settings and coefficients, with this step's random numbers, as a 1.x
  step would draw them. `CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR` says how those
  modes are treated: `unavailable` (taken away, the default) or a number added
  to their utility, a penalty (say -2.0: a borrowed or rented car is possible
  but costly); a tour that still chooses one of them drives a car from outside
  the household. `CHOOSE_MODE_AGAIN: False` turns choosing again off.
- A shared-ride tour that finds no household car free keeps its mode, riding
  in a car from outside the household (1.x's own `non_hh_veh` alternative;
  `no_car`).
- **A school-escorted child's tour takes no car from home** (school
  escorting's `escort_bundles`): the child rides in the chauffeur's car
  (`with_chauffeur`; its `selected_vehicle` is the chauffeur tour's), and takes
  the chauffeur's new mode if the chauffeur chose again, as tour mode choice
  makes it. Without this, a child's school tour, a shared ride, would hold the
  family car all school day, and the parent's afternoon pick-up would find none.

## The rules: trips

The trip step runs right after `trip_mode_choice`. For each tour that has a
household car, its at-work subtours inside it (the car is wherever the tour
left it), trips in order, the car starting at home:

- A drive-alone trip (`TRIP_MODES_DRIVING_THE_CAR`) takes the car from where
  the trip starts to where it goes. A drive-to-transit trip
  (`TRIP_MODES_DRIVING_TO_TRANSIT`) going out leaves it at a park-and-ride lot;
  coming back, it brings it back from the lot. A shared-ride trip takes the car
  if it is where the trip starts (a household member drives it); otherwise it
  rides in someone else's car. Other modes leave the car where it is.
- **Rule 1, the car isn't there:** a trip whose mode needs the car where it
  isn't chooses its mode again (`chose_again`), those modes taken away or
  penalised (`TRIP_CAR_NOT_THERE`). A trip that still chooses one drives a car
  from outside the household (`other_car`).
- **Rule 2, the car would be left behind:** a trip that would leave the car
  where it is, when no later trip of the tour starts there (or, for a car at a
  park-and-ride lot, the tour's last trip), chooses its mode again, the modes
  that leave it taken away or penalised (`TRIP_CAR_LEFT_BEHIND`). A trip that
  still leaves it, or has no mode left that takes it, leaves the car there
  (`left_behind`). A car at home isn't left behind: it simply isn't used.
- A trip both rules apply to (a drive-to-transit trip home whose car is at the
  stop it starts from, not at a lot) chooses again once, with both rules' modes
  changed; if no mode is left, with rule 1's alone (it doesn't drive a car that
  isn't there, and the car stays at the stop).
- Otherwise the trip keeps its mode: `drove` (it moves the car), `rode` (a
  shared ride in someone else's car), or nothing.
- Each re-choice moves the car, so trips choose again in rounds, one trip
  position of the tours at a time.
- **A school-escorted child's trip takes the mode of the chauffeur's trip it
  rides on** (same origin, destination, departure and escort participants;
  `with_chauffeur`). 1.x's trip mode choice means to do the same, but its
  matching works the other way round (below): it gives the chauffeur's trip the
  child's mode, so a parent who drove to the school walks home with the child
  and leaves the car there. This step matches as 1.x means to.

A household is never split between worker processes, so both steps give the
same results in one process or several.

## What they write

| Column | |
|---|---|
| `tours.vehicle_id` | the household car the tour takes from home (-1: none; an escorted child's tour rides in its chauffeur's) |
| `tours.vehicle_tracking` | `kept`, `carpool`, `other_car`, `no_car`, `chose_again` or `with_chauffeur` (empty for tours without a household car) |
| `tours.selected_vehicle` | that car's type, `non_hh_veh`, or none; the trips use it (in MTC extended, its operating cost in trip mode choice) |
| `tours.selected_vehicle_allocated` | 1.x's allocation, before tracking |
| `tours.tour_mode`, `tours.mode_choice_logsum` | new for the tours that chose again |
| `tours.tour_mode_before_tracking` | tour mode choice's choice |
| `tours.vehicle_occup_*` | 1.x's vehicle allocation: set to the tour's car, for the tours tracked here (1.x's annotations at at-work subtour mode choice set `selected_vehicle` again for the whole tours table, from these) |
| `tours.vehicle_back_home` | trip step: 1 if the tour's car is home after its last trip, 0 if not, -1 for tours it doesn't follow |
| `vehicles.vehicle_uses` | how many times the car leaves home |
| `trips.vehicle_id` | trip step: the household car the trip drives (-1: none) |
| `trips.vehicle_tracking` | trip step: `drove`, `rode`, `chose_again`, `other_car`, `left_behind` or `with_chauffeur` |
| `trips.trip_mode`, `trips.mode_choice_logsum` | new for the trips that chose again |
| `trips.trip_mode_before_tracking` | trip mode choice's choice |

## Using it

1. Copy `asim_core_steps/` into the model's `extensions` folder, and
   `configs/household_vehicle_tracking.yaml` (both steps' settings) into a
   configs folder.
2. Add the steps to `models`, right after tour mode choice and trip mode
   choice:

   ```yaml
     - tour_mode_choice_simulate
     - household_vehicle_tracking
     - atwork_subtour_frequency
     ...
     - trip_mode_choice
     - household_vehicle_tracking_trips
   ```

3. Run with asim_core as usual:

   ```bash
   asim_core run -c configs -d data -o output -e extensions
   ```

`asim_core check` lists them as "the region's own". The tour step needs the
`vehicles` table and `tours.selected_vehicle` (MTC extended's vehicle type
choice and vehicle allocation); the trip step needs the tour step.

**MTC extended's example, as shipped, never offers a drive-alone trip**: its
trip mode choice preprocessor counts escortees with
`apply(lambda x: len(x.split('_')))`, which counts an empty string as one, so
every trip looks like it carries a child (finding 37). The runs below, and the
tests, correct that line to
`apply(lambda x: len(x.split('_')) if x else 0)` in an overlay configs folder.

**What they use from asim_core.** Choosing again uses the mode choice models
themselves: the tour step builds asim_core's tour mode choice component and
calls its `choose_again(ctx, tour_ids, unavailable=..., penalties=...,
trace=...)`; the trip step does the same with trip mode choice's
(`choose_again(ctx, trip_ids, ...)`, with one set of changes per trip). Each
runs its model for those tours or trips only, with the given modes taken away
or penalised, and writes the traced ones' values to the trace files. Those
functions, and the `with_annotations=False` switch for a component used only
that way, are a small addition to asim_core's tour and trip mode choice
(`src/asim_core/components/tour_mode_choice.py` and `trip_mode_choice.py`);
nothing calls them in a model without these steps, whose results are
unchanged.

## Where the rule is written down

The steps change tour and trip mode choice's outcome for some tours and trips
without changing their model files, so the rule is written down where a
modeller looks:

- **The settings file** (`configs/household_vehicle_tracking.yaml`), next to
  `tour_mode_choice.yaml` and `trip_mode_choice.yaml` in the configs, says at
  the top of each part that the step changes mode choice for some tours or
  trips, and which modes, and how.
- **The run's log** states each rule when the step runs, e.g.
  `household_vehicle_tracking: tours with no household car free that need one
  (DRIVEALONEFREE, ...) choose their tour mode again with tour mode choice's own
  model and spec, without DRIVEALONEFREE, ...`, and
  `household_vehicle_tracking_trips: trips of tours with a household car follow
  the car: a trip whose mode needs the car where it isn't (...) chooses its mode
  again with trip mode choice's own model and spec, those modes taken away; a
  trip that would leave the car where no later trip of the tour starts chooses
  again, the modes that leave it taken away`. Each step also logs its counts
  and, for the trip step, how many tours' cars are home at the end.
- **`asim_core check`** prints the same rules for the steps, before any run.
- **The trace files.** With 1.x's `trace_hh_id` in the settings, the steps
  write, in `output/asim_core/trace/`:
  - `household_vehicle_tracking.tracking.csv`: each of the household's tours,
    its mode before and after, the car 1.x allocated and the car it has, and
    what happened;
  - `household_vehicle_tracking_trips.trips.csv`: each of its trips, the mode
    before and after, the car it drives and what happened;
  - `household_vehicle_tracking.choose_again.<purpose>.preprocessor.csv` and
    `.choices.csv`, and `household_vehicle_tracking_trips.choose_again.round<n>.<purpose>.*`
    (one round per trip position): the mode choice model's preprocessor values,
    every mode's utility after the change (-999 for the modes taken away), the
    probabilities, the random draw and the choice.

## Results on MTC extended (2,000 households)

**Tours:**

| | tours |
|---|---|
| kept their car | 338 |
| escorted children, riding in their chauffeur's car (`with_chauffeur`) | 31 |
| shared ride, no household car free: a car from outside the household (`no_car`) | 10 |
| needed a household car to drive, none free: **chose their mode again** (`chose_again`) | 6 |
| shared a car with a household tour leaving together (`carpool`) | 4 |
| took another household car (`other_car`) | 2 |

The 6 that chose again were 5 drive-alone tours and 1 drive-to-transit tour;
they now walk (5) and take a TNC (1). Before escorted children rode with their
chauffeur, 8 tours chose again and 23 found no car: the children's school tours
held the family car all day.

**Trips:** 119 trips drove a household car where it was (`drove`), 24 rode in
someone else's (`rode`), and 88 chose their mode again:

- **Rule 1** (34 trips): drive-alone trips from where the car wasn't. They now
  walk (24), share a ride (5), or take a taxi or TNC (5).
- **Rule 2** (54 trips): walk or transit trips that would have left the car
  away from home. They now drive it, alone (29) or sharing a ride (25).

9 escorted children's trips took the mode of their chauffeur's: 5 now ride in
the car with the chauffeur (1.x's matching had given the chauffeur the child's
walk or transit mode), 4 walk with them. **All 344 tours' cars are home at the
end.**

What changes against the same run without either step:

- **Choices:** the 6 tours' modes; 104 trips' modes (the 97 above, and 7 trips
  of the tours that chose again); one tour's stops change (10,777 trips against
  10,778). Shared-ride trips rise from 118
  to 153, drive-alone trips fall from 96 to 88, walk trips from 7,177 to 7,155.
- **Nothing else:** households, persons and every tour before the tour step
  are the same as without it.
- **Processes:** one process and two give every table the same, column by
  column (to 1e-12).
- **Time:** the tour step takes 0.1 s, the trip step 0.4 s.

## Results on the full MTC region (50,000 households)

All 1,454 zones, 50,000 households, two processes; 309 s for the whole run.

- **Tours:** 92,140 kept their car, 21,688 took another household car, 11,766
  escorted children rode with their chauffeur, 7,273 shared rides found none
  free and rode in a car from outside the household, 4,672 left together in one
  car, and **4,379 (2.3% of tours) chose their mode again**: mostly shared rides
  (3,434, about 4 in 5), then walk to transit (347), TNC (263), walk (196) and
  bike (125).
- **Trips:** 324,421 drove the car where it was, 3,104 rode in someone else's,
  **21,938 (4.1% of trips) chose their mode again**:
  - **Rule 1** (9,560 trips): drive-alone trips from where the car wasn't. They
    now take a TNC (7,151), walk (1,120), take a taxi (682) or share a ride
    (607), trip mode choice's own second choices on these tours.
  - **Rule 2** (12,378 trips): walk, TNC and taxi trips that would have left
    the car away from home. They now drive it, alone (8,997) or sharing a ride
    (3,359).

  1,741 escorted children's trips took their chauffeur's trip mode.
- **Consistency:** no trip drives a household car from where it isn't. 118,479
  of 118,500 tours' cars are home at the end. The other 21 are drive-to-transit
  tours whose last trip, from a stop the car was driven to, has no mode in trip
  mode choice that drives, so the car stays at the stop (`left_behind`;
  `vehicle_back_home = 0`).
- **Against the run without either step:** 4,508 tours have a different mode
  (drive alone falls from 32.7% of tours to 30.5%; shared rides rise by 1.9
  points), 34,097 trips have a different mode, and household vehicle miles fall
  by 1.4% (2,113,895 to 2,084,085; shared rides divided by occupancy).
  Households and persons are identical.
- **Time:** about 1 s for the tour step and 3 s for the trip step, in each
  process.

## Two households

`vehicle_days.py` shows where each car is, period by period, and, with the
trip step, each trip:

```bash
python vehicle_days.py output --household 431929
```

**One van, a school run** (household 431929). 1.x had the van on four tours
that overlap. Now the morning escort tour, leaving at 5, takes it to drive the
child to school and is home at 6; the child's school tour rides along and
takes no car of its own (`with_chauffeur`). So the van is home for the 8
o'clock shopping tour (`kept`; before escorted children rode along, it chose
again and walked), and for the 13 o'clock pick-up:

```
tour_id   tour_type start end mode         allocated   vehicle_id selected_vehicle tracking
40615330  escort      5    6  SHARED2FREE  Van_14_Gas  4319291    Van_14_Gas       kept
40615472  school      5   14  SHARED2FREE  Van_14_Gas  -1         Van_14_Gas       with_chauffeur
40615384  shopping    8    8  DRIVEALONEFREE Van_14_Gas 4319291   Van_14_Gas       kept
40615331  escort     13   14  SHARED3FREE  Van_14_Gas  4319291    Van_14_Gas       kept
```

Trip by trip, the pick-up shows both trip-level fixes. The parent drives to
the school at 13; trip mode choice had both parent and child walking home at
14 (1.x's matching gave the parent the child's walk). The car would be left at
the school, so the parent's trip chooses again without the modes that leave
it, and drives home; the child rides along:

```
trip_id    tour_id   depart origin destination before       after        vehicle_id tracking
406153311  40615331  13     8      21          SHARED3FREE  SHARED3FREE  4319291    drove
406153316  40615331  14     21     8           WALK         SHARED3FREE  4319291    chose_again
406154726  40615472  14     21     8           WALK         SHARED3FREE  -1         with_chauffeur
```

**A car reserved but never driven** (household 2408905). Both workers leave
at 8 on car tours; with tracking, the first keeps the diesel car, the second
takes the other car, and the child's escorted school tour rides with the
second. But trip mode choice has all their trips walking (in this example's
downtown zones, walking wins on most short trips), so neither car leaves home:
tour by tour each car is away all day, trip by trip it is at home.

`python vehicle_days.py output` writes `vehicle_days.csv`: every car, every
period, at home, away (with the zone and the tour that has it) or at a
park-and-ride lot.

## Compared with doing it in 1.x

What this way does better:

- **The mode choice models aren't edited.** In 1.x, making the car modes
  unavailable for some tours or trips means adding rows to
  `tour_mode_choice.csv` and `trip_mode_choice.csv` (a flag times -999) and a
  default for that flag, so the estimated, calibrated models' files change.
  Here they don't, and everything before the steps, and every other tour and
  trip, is as it was without them.
- **The rule lives with the feature,** in its own settings file; removing the
  steps from `models` turns them off, with nothing to revert.
- **No copying of 1.x's internals.** 1.x has no public "run tour (or trip) mode
  choice for these tours (or trips)" entry point: a region would copy 40 to 60
  lines of 1.x's own step (joining tours to persons, skims, purposes, the loop
  over them, the escort rule) and keep them in step with 1.x's changes. Here it
  is one call.
- **Checked and quick to try.** The steps' inputs are checked before the run;
  a test run of MTC extended's 2,000 households takes about 30 s, against 124 s
  in 1.x.
- **The same hooks serve other rules** of the same kind, again without spec
  edits: a closed toll road, a transit strike, park-and-ride removed.

What it costs:

- **The rule isn't in the spec.** A modeller reading the mode choice specs
  won't see it; it's in the settings file, the log, the check report and the
  trace files instead (above).
- **Estimation doesn't see it.** Re-estimating mode choice from survey data
  with 1.x's estimation tools uses the spec; a rule outside it isn't in the
  estimation data. A spec row with a flag could be.
- **The hook exists for tour and trip mode choice only** (and at-work subtour
  mode choice, built by the same code as tour mode choice). The simple choice
  models, destination choice and scheduling don't have it yet.
- **It runs only in asim_core.** A model with these steps can't fall back to
  1.x for them (the bridge can't run a step 1.x has no version of); the spec
  route would also run in 1.x.
- **It depends on MTC extended's quirks.** The steps hide the columns mode
  choice makes when it chooses again (a preprocessor row reads
  `selected_vehicle` if it is there), and the tour step sets 1.x's
  `vehicle_occup_*` columns to the tracked car (1.x's at-work subtour mode
  choice sets `selected_vehicle` again from them, for every tour). Another
  region's specs and annotations may need the same care.

## Limits, and next steps

- **A car is reserved for the whole tour, even if no trip drives it.** The tour
  step runs before trips exist, so it can't know. On the full region, 7,489 of
  the 118,500 tours with a household car (6.3%) have no trip that drives it,
  5,173 of them drive-alone tours; trip mode choice's own modes alone give 2.6%
  of drive-alone tours no drive-alone trip, and rule 1 adds to these. A tour
  denied a car that one of these held could have had it. Releasing unused cars
  and letting denied tours choose again would need a second pass of the steps
  after trip mode choice.
- **Choosing again works forward.** A trip that needs the car where it isn't
  chooses another mode; the step doesn't go back and have an earlier trip
  bring the car (a drive-alone tour whose first trip walks and second drives
  ends with the second taking a TNC, not the first driving). Looking ahead is a
  possible refinement; which is more realistic is a modelling choice.
- **Who drives whom isn't known.** Shared-ride tours leaving together are
  treated as possibly one car trip, a shared-ride trip takes the car if it is
  there, and a shared ride with no household car rides with someone from
  outside the household. Linking them properly needs a driver and passenger
  model (1.x does this only for school escorting).
- **Choosing again is one round per tour, and only the mode.** A tour that
  chooses again takes no household car, so it can't take one from another tour.
  Someone who loses the car might also change destination or time; only the
  mode is chosen again.
- **Who keeps the car is a rule** (whoever leaves first), not a household's
  decision.
- **Checked for consistency, not validated.** The results are consistent (no
  car in two places, no car driven from where it isn't, cars home); a
  comparison with observed data is needed before relying on them.
- **Tracing in asim_core.** These steps write trace files for `trace_hh_id`;
  asim_core's own steps don't yet (asim_core uses `trace_hh_id` only to keep
  that household in the sample).

## A 1.x finding: escorted children's trip modes are matched the wrong way

1.x's `force_escortee_trip_modes_to_match_chauffeur`
(`activitysim/abm/models/util/school_escort_tours_trips.py`), run at the end of
trip mode choice, is meant to give each escorted child's trip the mode of the
chauffeur's trip on the same leg ("only want to change mode for escortees").
It merges school escorting's trips with themselves on the leg and the trip's
own `tour_id` against `chauf_tour_id`. Only a chauffeur's trip has its own tour
as the chauffeur tour, so it is the chauffeur's trip that matches, against
itself and the child's trip on that leg, and takes the child's mode; a child's
trip never matches and keeps its own. On MTC extended's 2,000 households, the
matching changes 46 trips' modes, all of them chauffeurs' and none a
child's (found by running trip mode choice with
`FORCE_ESCORTEE_CHAUFFEUR_MODE_MATCH: False` and comparing). asim_core's trip
mode choice does as 1.x does, so that its results match 1.x's; this example's
trip step matches as 1.x means to. The fix in 1.x is to merge the children's
trips (`tour_id != chauf_tour_id`) on `chauf_tour_id` against the chauffeurs'
trips on their `tour_id`. The tour-level matching
(`force_escortee_tour_modes_to_match_chauffeur`) is right.
