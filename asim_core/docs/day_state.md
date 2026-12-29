# Each household's day: people and cars (a prototype)

1.x chooses a household's day in pieces, and nothing checks that the pieces fit
together, for its people or for its cars:

- tour scheduling picks start and end hours before any stop or mode is known;
- stop frequency and trip destination add stops without asking whether the tour
  has time for them;
- trip scheduling draws departure hours from a table of shares;
- trip mode choice then picks each trip's mode, after every time is fixed;
- vehicle allocation picks a car type for each tour on its own, and trip mode
  choice picks each trip's mode on its own: two household members can drive the
  family's only car at once, and a car can be driven from a stop it never went
  to, or left at one.

In the MTC example's full region (50,000 households), 16,933 trips (3%) can't
leave in their hour: the person is still travelling from the trip before. And
cars are double-booked or left behind (below).

This prototype keeps each household's day, people and cars, on one timeline,
in minutes:

- **People** (`src/asim_core/day_state.py`): when each person can leave and be
  back for each tour, after their earlier tours, with the travel between.
- **Cars** (`VEHICLES`; the steps `household_vehicle_tracking` and
  `household_vehicle_tracking_trips`, `src/asim_core/components/`): which car
  each tour takes, on the same timeline. A car is free for a tour if it is back
  home by the latest minute the tour can leave, as the people's timeline says.
  - **By default:** the household's cars come from auto ownership, which every
    region has. They're interchangeable, and a tour uses one if its mode drives
    one (drive alone, drive to transit, shared ride).
  - **`USE_VEHICLE_MODELS: True`:** uses the region's own vehicle models instead
    (vehicle type choice's cars, vehicle allocation's car per tour), for the
    regions that have them (MTC extended does).

Times are in the region's own periods (`network_los.yaml`'s
`skim_time_periods`): hours for MTC, half hours for MWCOG and ARC.

## The file is required

One settings file, `day_state.yaml` in one of the model's configs folders, turns
each part on. asim_core can't fill it in: it names the region's own modes and
skims. Without it a run stops before its first step, and `asim_core check` fails,
saying what to add:

1. **`day_state.yaml`.** Start from the example closest to your model:
   `docs/day_state.yaml` (the MTC examples), `docs/day_state_mwcog.yaml` or
   `docs/day_state_arc.yaml`. Put in your own modes and skims.
2. **The two car steps**, in the `models` list of `settings.yaml`:
   `household_vehicle_tracking` right after `tour_mode_choice_simulate`, and
   `household_vehicle_tracking_trips` right after `trip_mode_choice`. A run whose
   file has `VEHICLES` stops if a mode choice step is without its car step: no
   car would be followed.

To run without any of it on purpose, for example to compare with 1.x, put in a
`day_state.yaml` with one line, and leave the car steps out:

```yaml
FEASIBLE_ONLY: False
```

The results are then 1.x's exactly, and the run's log says that the file turns
nothing on.

To calibrate the model and test how it responds with these settings on, see
[the guide](calibrate_and_test.md#12-with-each-households-day): its targets and
its tests look at tour and trip modes after the car steps.

The example files choose a tour's trip modes together (`TRIP_MODES_TOGETHER`),
offer only the numbers of stops that fit (`MINUTES_PER_STOP`) and let late trips
leave later (`LATE_TRIPS_LEAVE_LATER`). All three are off in the code unless a
settings file sets them. MTC's file also turns on `SCHOOL_DROP_OFFS_BY_CAR`, as MTC
extended has school escorting. Every table before "Late trips leave later" is
without `LATE_TRIPS_LEAVE_LATER`.

With `FEASIBLE_ONLY` on, the trips table also has the second each trip leaves and
arrives ("A time of day for every trip", below).

## Mistakes in the settings file

`src/asim_core/day_state_settings.py` lists every setting, its type, its default
and the rules between them. `asim_core check` reports what is wrong, and a run
stops before its first step instead of giving different results:

- no file, or `VEHICLES` without its steps (above);
- a setting that is misspelled or doesn't exist, or a value of the wrong type;
- a setting that must be given and isn't. The lists of modes that use a car have
  no defaults: each region names its own;
- a mode the region's own tour or trip mode choice doesn't have;
- a setting that needs another one.

```
asim_core: day_state.yaml:
  VEHICLES.TRIP_MODES_DRIVING_THE_CAR: missing: the trip modes in which the person drives the household car: drive alone
  VEHICLES.TRIP_MODES_DRIVING_THE_CARS: not a setting; did you mean TRIP_MODES_DRIVING_THE_CAR?
```

`check` also notes modes with no `TRAVEL_TIME` (`DEFAULT_MODE`'s minutes stand
in), and tour modes that need a car but whose trips aren't said to drive one.

## What it does

`CHECKS: True` checks every person's day after each step that changes tours or
trips, logs the counts, and writes them to `day_checks.csv` in the run's
`asim_core` folder. In a run in several processes, the log has each process's
counts, and the file has their sums. Each check takes about 0.3 s on the full
region. Results are unchanged. The checks:

- tours that overlap;
- subtours outside their work tour;
- trips outside their tour's hours;
- trips that leave before the trip before them;
- trips that can't leave in their hour after the travel before them;
- with `VEHICLES`, the household's cars:
  - households short of cars: a car tour finds no car free when the car tours
    are laid on the timeline as the vehicle step does;
  - trips that drive a household car from where it isn't;
  - cars left away from home at the end of their tour.

`FEASIBLE_ONLY: True` changes results. These steps offer only the options the
person's day has time for:

| Step | Only offers | Travel time by |
|---|---|---|
| stop frequency (with `MINUTES_PER_STOP`, below) | numbers of stops the tour's hours have time for | the tour's mode |
| tour scheduling (all four) | start and end hours whose round trip fits between the person's other tours (joint tours: every participant's; subtours: inside the work tour) | the fastest of `FASTEST_MODES` (the mode isn't chosen yet) |
| tour mode choice (all tours, and those that choose again for want of a car) | modes that do the round trip in the tour's hours, between the person's other tours (joint tours: every participant's; subtours: inside the work tour) | the mode offered; the person's other tours by the fastest |
| trip destination | stops whose detour fits in the tour's hours, with the stops already chosen | the tour's mode |
| trip scheduling | departure hours the trip can leave in after the trips before it, leaving time for those after it | the tour's mode |
| trip scheduling choice (ARC) | splits of the tour's time that leave time for the trips of each leg, and keep the person at work during an at-work subtour | the tour's mode |
| trip departure choice (ARC) | departures at which each trip of the leg leaves after the one before it arrives | the tour's mode |
| trip mode choice (after trip scheduling) | modes that get the person to their next trip's departure hour in time, leaving when the trip before arrives; trips choose in the order of each person's day | the mode offered |

If nothing fits, or nothing that fits has a usable probability, the step
offers 1.x's options and counts the case in the log.

Two steps don't do it in every model, and say so in the log: trip destination
with two zone systems and presampling (PSRC's example), and trip scheduling with
`scheduling_mode: relative` (SANDAG's).

Trip mode choice keeps 1.x's utilities and random draws; choosing in day order
only changes which modes are offered, so a trip with every mode fitting gets
1.x's choice. Run before trip scheduling (mode before time, below), it offers
every mode, and trip scheduling fits the departures to the modes chosen.

All of this works the same with explicit error terms (`use_explicit_error_terms:
True`): each step takes away the options that don't fit, then chooses as the rest
of the model does. A tour or trip that chooses again among fewer options keeps the
random numbers it had, so with error terms it changes only if its first choice was
taken away. A tour's trips that choose again as a set draw new ones.

Travel times come from the skims, as `TRAVEL_TIME` in the settings file says.
Each mode's time is a scale, times the sum of its skims, plus a fixed number
of minutes.

`VEHICLES` (with its two steps in `settings.yaml`'s models) changes mode choice
for the tours and trips that find no household car where they need one:

- **`household_vehicle_tracking`**, right after `tour_mode_choice_simulate`,
  takes the household's car tours in the order they leave. Each gets a free car
  of the type 1.x chose, else another free car, else none. A tour whose mode
  needs a household car (drive alone, drive to transit) and finds none chooses
  its mode again, with tour mode choice's own model and the car modes taken away
  (or penalised, as set).
  - Each tour has its car to itself. `SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR: True`
    (off by default) lets shared rides of the household leaving in the same hour
    take one car, even to two places at once, and the checks count that as one use of
    it. With `SHARED_CAR_DETOUR_MINUTES`, only if going by way of one's destination
    makes the drive to the other's at most that much longer.
  - A shared ride no one on it is old enough to drive (`MINIMUM_DRIVING_AGE`, 16)
    is a passenger's, and holds no household car: a child's ride to school
    doesn't keep the car away all school day. A joint tour goes by everyone on
    it. The drop-off and pick-up themselves aren't given a car, and an adult's
    shared ride still takes one, since mode choice doesn't say who drives.
  - A school-escorted child rides in the chauffeur's car.
  - At-work subtours use their work tour's car.
  - `TIMES: hours` keeps 1.x's hours instead of the timeline: a car back in the
    hour a tour leaves is free for it.
- **`TRIP_MODES_TOGETHER: True`**: trip mode choice chooses each car tour's trip
  modes as one set that works for the car ("A tour's trip modes chosen together",
  below).
- **`household_vehicle_tracking_trips`**, right after `trip_mode_choice`,
  follows each tour's car trip by trip. A trip whose mode needs the car where
  it isn't chooses its mode again; so does a trip that would leave the car
  where no later trip of the tour starts. A car is driven only from where it
  is, and comes back home. With `FEASIBLE_ONLY`, a trip choosing again is
  offered only the modes that fit too, counting the modes the step has changed
  so far; if none of the modes the car's rule leaves fits, the car's rule wins.

They write `tours.vehicle_id` and `tours.vehicle_tracking` (`kept`,
`other_car`, `carpool`, `no_car`, `chose_again`, `with_chauffeur`,
`parent_car`, `passenger`), `tours.selected_vehicle`, and the modes before
tracking.
They also write `trips.vehicle_id` and `trips.vehicle_tracking` (`drove`,
`rode`, `chose_again`, `other_car`, `left_behind`, `with_chauffeur`).

Two more columns of `trips` say who drives, where the model knows:
**`driver_trip_id`**, the trip of the person at the wheel, and
**`driver_person_id`**, that person.

- A trip that drives a household car (`vehicle_id`) has its own ID and person.
- A child a parent takes to or from school has the parent's trip and the parent.
  Both leave at the same time, except the few whose days can't both fit it: go by
  the driver's. The child's own `vehicle_id` stays -1, so that the car is on the
  road once.
- A joint tour's trip is one row for the whole party. The model doesn't say which
  of them drives, so it's the row's person, or the oldest of the party if that
  person is under `MINIMUM_DRIVING_AGE`. The others, in
  `final_joint_tour_participants.csv`, are the passengers.
- Everyone else has -1: people on foot, by bike or by transit, and passengers whose
  driver the model doesn't know (most other shared rides, and rides in a car from
  outside the household).

For a simulation: one car for each trip with a `vehicle_id`, and its passengers are
the trips with its `driver_trip_id` and, on a joint tour, the rest of the party.

Traced households' re-choices go in the trace files, and the rules go in the
run's log. `harness/vehicle_days.py` shows a household's cars hour by hour
from a run's outputs.

## Comparing with 1.x

With `FEASIBLE_ONLY`, people choose among fewer options, so results can't
match 1.x value for value. A run is judged in two ways instead:

- **Realism:** how many checks fail.
- **Patterns:** how close it stays to the patterns the model was calibrated to.
  These are tour start and duration shares, mode shares, departure-hour shares
  and stops per tour.

## Results: MTC example, full region, 50,000 households

These are two runs on the same inputs, two processes each. They're from the
first version of `FEASIBLE_ONLY`. Since then trip scheduling keeps two more 1.x
bounds, and trip mode choice offers only the modes that fit, which takes late
trips to 7,494 (see "People and cars together").

| | 1.x | `FEASIBLE_ONLY` |
|---|---|---|
| trips that can't leave in their hour | 16,933 | 12,546 (−26%) |
| ... measured by the tour's mode, as the steps plan | 11,778 | 7,059 (−40%) |
| people with such a trip | 7,433 | 5,483 |
| tours that overlap | 53 | 66 |
| trips outside their tour's hours | 4,203 | 4,213 |

Patterns stay close to 1.x's. Start-hour shares move at most 0.15 points
(joint tours 1.0). Duration shares move at most 1.2 points (joint tours 1.75),
and tour and trip mode shares less than 0.05. Departure-hour shares move at
most 0.17 points, and stops-per-tour shares at most 0.01.

On step times, trip destination goes from 33 s to 55 s per process: it reads
the travel time to every zone a stop could go to. The scheduling steps add
about a second each, and peak memory is unchanged.

Most of what remains comes from the order of 1.x's steps, not from any one
step:

- **6,005 trips are late only because of their trip mode.** Trip mode choice
  comes after every time is fixed and picks a slower mode than the tour's
  (most often walking for one trip of a car tour). See "Mode before time".
- **Tour times are fixed before stops are known.** A tour whose stops don't fit
  its hours can only be squeezed: in trip scheduling, 8,272 trips had to take
  the edge of their window.
- **Tours are scheduled with the fastest mode,** since the tour's mode isn't
  chosen yet. Lateness carried from one tour into the next accounts for 2,259
  trips.

School escorting, which `FEASIBLE_ONLY` doesn't touch, accounts for the rest
of the failed checks. It sets each tour's times from one child but each trip's
time from all of them. Every trip outside its tour's hours is a school-escort
trip, and 44 of the 53 overlapping tours (51 of 66) involve a school-escort
tour.

## People and cars together

The tables in this section are without `TRIP_MODES_TOGETHER` and
`MINUTES_PER_STOP`, which the example files now set. "A tour's trip modes chosen
together" and "Numbers of stops that fit", below, give each region with them.

In these tables, "households with a tour that finds no household car free" is
counted the same way in every column. After the car steps, the tours left in it
are adults' shared rides: they keep their mode and ride in a car from outside
the household. The run's own check (`households_short_of_cars`) leaves those out
once the car steps have run, so it shows 0 there.

### MTC, full region

50,000 households, two processes, 1.x's step order (no mode before time). Each
run's own checks after its last step:

| | 1.x | people (`FEASIBLE_ONLY`) | both, MTC's vehicle models | both, car counts (the default) |
|---|---|---|---|---|
| households with a tour that finds no household car free | 4,809 | 4,668 | 2,701 | 3,342 (1.x by car counts: 5,477) |
| tours that chose another mode for it | | | 3,626 | 3,697 |
| trips driving a car that is elsewhere | 18,499 | 18,558 | 0 | 0 |
| cars left away from home | 9,807 | 9,947 | 33 | 33 |
| trips that can't leave in their hour | 16,936 | 7,494 (−56%) | 7,428 (−56%) | 7,422 (−56%) |
| trips that leave before the trip before them | 359 | 200 | 200 | 200 |
| tours that overlap | 53 | 66 | 66 | 66 |

- **Car counts do as well as the vehicle models.** Tours that chose again:
  3,697 against 3,626. Late trips: 7,422 against 7,428. Drive alone's share of
  tours is within 0.04 points.
- **Children's rides.** School escorting puts 11,772 children's tours in their
  chauffeur's car; `MINIMUM_DRIVING_AGE` keeps another 10,084 from holding a car
  of their own. With it off, 4,300 tours chose again and drive alone dropped 2.2
  points.
- **Tracking cars by 1.x's hours isn't enough.** An earlier run with `TIMES:
  hours`, as the vehicle tracking example did, left 492 households where a car
  is booked for a tour before it is actually back. On the people's timeline,
  none.
- **Fixing the cars helps the people too.** Cars alone cut late trips by 6% (a
  run from before `MINIMUM_DRIVING_AGE`):
  trips that had walked away from the car, or taken one that wasn't there,
  choose again, often driving, which is faster.
- **The two parts don't get in each other's way.** The cars change modes and
  leave times alone; the people change times, and trip modes only where a mode
  can't make it in time (0.6% of trips, mostly walks that become rides):

  | Change against 1.x, in points | people | both |
  |---|---|---|
  | start-hour shares (largest) | 0.97 (joint) | 0.97 (joint) |
  | duration shares (largest) | 1.75 (joint) | 1.75 (joint) |
  | tour mode shares (largest) | 0.02 | 1.86 (drive alone) |
  | trip mode shares (largest) | 0.25 (walk) | 1.32 (shared ride 2) |
  | departure-hour shares (largest) | 0.17 | 0.16 |

- **Drive alone drops 1.9 points** among tours: those that found no
  household car free choose again without it. That's the correction the car
  steps exist for. 1.x's mode constants were calibrated with the double-booked
  cars in, so a region would recalibrate them. Auto miles barely change
  (+0.7%), because trips that walked away from the car now drive it home.
- **Cost:** about 1 s for the tour step and 2.5 s for the trip step per
  process. Laying the cars on the timeline adds about 0.2 s.

### MWCOG, the example region

A second, different model: MWCOG's own specs, modes and skims, half-hour time
periods, and no vehicle models, so its cars come from auto ownership.

- **The example:** 29,969 households on 53 zones of central Washington. Half
  the households have no car, drives take 5 minutes on average, and transit
  takes 20 to 40.
- **The settings:** `docs/day_state_mwcog.yaml` names MWCOG's modes and skims
  (total transit time skims, park-and-ride and kiss-and-ride by direction).
- **The run:** one process, about 45 s.

| | 1.x | people | cars | both |
|---|---|---|---|---|
| households with a tour that finds no household car free | 276 | 276 | 152 | 152 |
| tours that chose another mode for it | | | 134 | 134 |
| trips driving a car that is elsewhere | 9 | 8 | 0 | 0 |
| cars left away from home | 103 | 105 | 0 | 0 |
| trips that can't leave in their hour | 3,425 | 1,058 (−69%) | 3,421 | 1,065 (−69%) |
| trips that leave before the trip before them | 44 | 13 | 44 | 13 |
| tours that overlap | 3 | 3 | 3 | 3 |

- **Patterns barely move.** Start-hour and duration shares change at most 0.05
  points, and departure-period shares 0.19. Drive alone drops 0.26 points
  among tours and 0.25 among trips. Trip mode choice changes 0.23% of trips' modes to fit
  (mostly walks that become shared rides or Metrorail).
- **The 134 tours that chose another mode** mostly walk (71) or take Metrorail
  (32), where the other regions' mostly take a shared ride.
- **Tour scheduling cuts nothing here.** In 53 zones every round trip fits its
  hours. The gain comes from trip destination and trip scheduling.
- **Without `day_state.yaml`,** MWCOG's results match 1.x's file for file.

### ARC, the example region

A third model: ARC's own specs and modes, half-hour periods, no vehicle models,
and its own trip scheduling (`trip_scheduling_choice` and
`trip_departure_choice` instead of `trip_scheduling`).

- **The example:** 24,061 households on 36 zones of Atlanta. Unlike MWCOG's,
  it has as many cars as MTC's sample: 1.83 a household, 3% with none, and
  three tours in four use a household car. Drives take up to 37 minutes.
- **The settings:** `docs/day_state_arc.yaml` (ARC's transit time is the sum
  of its riding, waiting and walking skims, plus driving to the lot).
- **The run:** one process, about 2 minutes.

| | 1.x | people | cars | both |
|---|---|---|---|---|
| households with a tour that finds no household car free | 1,165 | 1,077 | 867 | 809 |
| tours that chose another mode for it | | | 471 | 431 |
| trips driving a car that is elsewhere | 203 | 186 | 0 | 0 |
| cars left away from home | 347 | 316 | 0 | 0 |
| trips that can't leave in their period | 7,860 | 6,559 (−17%) | 7,799 | 6,541 (−17%) |
| trips that leave before the trip before them | 485 | 483 | 482 | 480 |
| tours that overlap | 4 | 3 | 4 | 3 |

- **The cars.** The 431 tours that chose another mode mostly take a shared ride
  (358); 45 walk and 18 bike. Drive alone drops 0.56 points among tours and 0.39
  among trips.
- **Children's rides made most of it before.** With `MINIMUM_DRIVING_AGE: 0`,
  1,334 tours chose again and drive alone dropped 1.9 points: a child's ride to
  school held a car for 8.5 hours (the median). ARC has no school escorting
  model to say who drives the child.
- **Adults' shared rides with no car** (1,170 tours) ride in a car from outside
  the household. 1,218 drive-alone trips are on those tours: they drive a car
  that isn't the household's either.
- **Patterns otherwise barely move.** Start and duration shares change at most
  0.51 points (joint tours' durations), departure-period shares 0.06. Trip
  mode choice changes 0.11% of trips' modes to fit.
- **Fewer late trips are fixed here than in MTC or MWCOG,** because these runs are
  from before `FEASIBLE_ONLY` covered ARC's two trip scheduling steps ("Fewer
  late trips to begin with", below).
- **ARC's 485 trips out of order** are all between a work tour and its at-work
  subtour: the trip home leaving before the subtour's trips (306), or a subtour
  trip leaving before the trip to work (169). It is the first of the two
  things below, in ARC's steps. `FEASIBLE_ONLY` has since taken them to 28.
- **One thing it found in the trip step,** now fixed: a car driven back to the
  home zone by an at-work subtour, whose trip back to work walks, counted as
  home, so the drive home from work found no car (3 trips). The walk back now
  chooses again, as for a car left at any stop. MWCOG's results don't change;
  in MTC about 480 of 535,000 trips change mode (the MTC numbers above include
  the fix).
- **Without `day_state.yaml`,** ARC's results match 1.x's file for file.

### SANDAG's one-zone example

The SANDAG examples here run other regions' specs on San Diego's data: the
one-zone example MTC's model, the two-zone one PSRC's. This is the one-zone
example, so it's MTC's model and settings (`docs/day_state.yaml`, with
`USE_VEHICLE_MODELS: False`, since `prototype_mtc` has no vehicle models) on a
different place. SANDAG's own model is too large for this machine.

- **The example:** 48,769 households on 90 zones, 1.7 cars a household, two
  tours in three with a household car. Half its drive-alone tours have a leg
  that isn't driven (14% of their trips walk, 8% take a taxi).
- **The run:** one process, about 90 s.

| | 1.x | people | cars | both |
|---|---|---|---|---|
| households with a tour that finds no household car free | 3,323 | 3,324 | 1,782 | 1,783 |
| tours that chose another mode for it | | | 2,269 | 2,269 |
| trips driving a car that is elsewhere | 20,780 | 20,780 | 0 | 0 |
| cars left away from home | 16,707 | 16,688 | 11 | 11 |
| trips that can't leave in their hour | 979 | 312 (−68%) | 1,175 (+20%) | 432 (−56%) |
| trips that leave before the trip before them | 179 | 38 | 179 | 38 |
| tours that overlap | 7 | 8 | 7 | 8 |

- **Many cars left behind:** nearly one car tour in five leaves the car away
  from home in 1.x. After the steps, 11 do: trips with no mode that
  takes the car.
- **Children's rides made half of the re-choices before.** With
  `MINIMUM_DRIVING_AGE: 0`, 4,296 tours chose again and drive alone dropped 2.6
  points.
- **Modes chosen after the times made trips late here.** Before trip mode
  choice offered only the modes that fit, people alone had 722 late trips and
  both 892 (with `MINIMUM_DRIVING_AGE: 0`): trip mode choice gave legs of drive tours slower modes after their
  departures were fixed, and the car step's re-choices did the same. With it,
  312 and 432. The car step still adds about 120: where the car's rule leaves
  no mode that fits, the car's rule wins.
- **Cars alone add late trips** (1,175): without `FEASIBLE_ONLY` nothing checks
  the times of the modes the car steps choose.
- **Patterns barely move.** With people alone, start and duration shares change
  at most 0.02 points and trip mode shares 0.06; 0.09% of trips change mode.
  With both, drive alone drops 1.4 points among tours (2,269 tours chose
  another mode; most take a shared ride).
- **Without `day_state.yaml`,** its results match 1.x's file for file.

### PSRC's example, two zone systems

`placeholder_psrc`: 14,871 households on 487 small zones (MAZs) over PSRC's
larger skim zones, 1.8 cars a household, with the MTC settings
(`USE_VEHICLE_MODELS: False`). It runs as it is on two zone
systems, in about 50 s.

| | 1.x | people | cars | both |
|---|---|---|---|---|
| households with a tour that finds no household car free | 468 | 467 | 240 | 239 |
| tours that chose another mode for it | | | 301 | 301 |
| trips driving a car that is elsewhere | 7,257 | 7,259 | 0 | 0 |
| cars left away from home | 5,128 | 5,128 | 6 | 6 |
| trips that can't leave in their hour | 358 | 184 (−49%) | 434 (+21%) | 238 (−34%) |
| trips that leave before the trip before them | 62 | 14 | 62 | 14 |
| tours that overlap | 1 | 1 | 1 | 1 |

Drive alone drops 0.73 points among tours. With `MINIMUM_DRIVING_AGE: 0`, 472
tours chose again.

### Two things in 1.x's trip scheduling, kept as they are unless `FEASIBLE_ONLY`

- **The trip home after lunch.** For a work tour with an at-work subtour,
  `set_tour_hour` makes the trips home leave after the subtour ends. Then
  `update_tour_earliest` replaces that bound with "after the last trip to
  work". So 1.x can send someone home before their lunch trip is back: 29 trips
  in MWCOG's example.
- **Retries forget the trips out.** When only the trips home are retried, their
  earliest departure is the tour's start, not the last trip out. That's 10 more
  trips out of order in MWCOG's example.

With `FEASIBLE_ONLY`, trip scheduling keeps both bounds, which takes MWCOG's 44
trips out of order to 13 and MTC's 359 to 200.

Separately, on the MTC full region 1.x has 4,098 mandatory tours whose duration
isn't their end minus their start, possibly after school escorting rewrites the
children's school tour times.

## A tour's trip modes chosen together

`VEHICLES: TRIP_MODES_TOGETHER: True` (off by default, on in the example files)
removes the main cause of the cars' problems, instead of repairing the trips
afterwards.

1.x chooses each trip's mode on its own. A tour that drives to work can walk to
its first stop, drive away from it, and take a taxi home. The car step then has
to change the trips that can't work, and it can only take modes away: a tour
whose first trip walked ends up never using the car it holds.

With the setting, trip mode choice chooses the modes of a tour with a car as
one set. Each trip still gets its own mode, and the odds are 1.x's own: of all
the sets that work for the car, each is as likely, relative to the others, as
1.x's odds for its trips make it. A set works if:

- a trip that drives alone starts where the car is, and takes it along;
- a shared ride takes the car if it is there, and otherwise rides in another;
- drive to transit leaves the car at the lot and fetches it on the way home;
- the car leaves home with the tour and comes back with it.

So walking from work to lunch while the car stays at work is fine; driving away
from a stop the tour walked to isn't. The at-work subtours' trips are part of
their work tour's set. `src/asim_core/car_chains.py` has the method. It never
lists the sets, so it adds under a second to SANDAG's 416,342 trips.

- A tour whose trips work as 1.x chose them keeps them. Only the others choose
  again, whole.
- The trips of a tour without a car aren't offered the modes that drive one. A
  tour whose own mode drives a car from outside the household (1.x's vehicle
  models give some) counts as having it.
- With `FEASIBLE_ONLY`, the modes that reach the next trip in time are offered,
  as before. Where none of them works for the car, the car's rule wins.
- A school-escorted child gets their chauffeur's mode. 1.x does it the other way
  round, giving the chauffeur's trip the child's mode.
- `household_vehicle_tracking` must run before trip mode choice, and
  `household_vehicle_tracking_trips` stays after it to record which car each
  trip drives. In the five regions it had no trip left to change.

Each region with people and cars, before and after the setting:

| | MTC | SANDAG | ARC | MWCOG | PSRC |
|---|---|---|---|---|---|
| tours with a car | 112,867 | 84,246 | 45,450 | 7,625 | 23,223 |
| ... whose trips chose again | 18,426 | 33,018 | 912 | 257 | 9,906 |
| drive-alone tours where nobody drives | 5,220 → 0 | 11,301 → 0 | 0 → 0 | 0 → 0 | 3,354 → 0 |
| cars held by a tour that never uses them | 6,073 → 137 | 12,913 → 38 | 7 → 0 | 87 → 0 | 3,758 → 0 |
| drive-alone trips on tours without a car | 5,528 → 0 | 2,289 → 0 | 1,218 → 0 | 136 → 0 | 360 → 0 |
| trips that can't leave in their period | 7,430 → 6,113 | 432 → 191 | 6,541 → 6,534 | 1,065 → 1,064 | 238 → 124 |
| walks over an hour | 562 → 163 | 555 → 85 | 0 → 0 | 0 → 0 | 26 → 1 |
| trips that drive alone, % | 38.2 → 40.8 | 30.3 → 38.0 | 44.9 → 44.5 | 13.7 → 13.6 | 35.7 → 45.9 |
| trips by taxi or ride-hail, % | 6.1 → 3.2 | 9.0 → 4.2 | 0 → 0 | 3.2 → 3.2 | 6.3 → 2.6 |

MTC's 137 are park-and-ride work tours that take a child to school on the way:
their escort trips can't be made by park and ride, so no set works for the car.
`SCHOOL_DROP_OFFS_BY_CAR` (below) removes them.
SANDAG's 38 are drive-to-transit school tours whose trips can only go by taxi.

**The driving share goes up, so mode choice may need calibrating again.** Tours
that said they drove and then didn't are now driven. The size depends on how far
a region's trip modes were from its tour modes: in ARC and MWCOG nearly every
tour already worked, and the shares hardly move. SANDAG's and PSRC's examples
are placeholder models, not calibrated ones, and theirs move most.

## School drop-offs on the way to park and ride

`VEHICLES: SCHOOL_DROP_OFFS_BY_CAR: {2: SHARED2FREE, 3: SHARED3FREE}` (off by
default, on in MTC's example file; needs `TRIP_MODES_TOGETHER`). It only matters
in a region with school escorting: without it, nothing changes.

A parent drives a child to school, goes on to the park-and-ride lot, and takes
the train to work. 1.x's rules can't make that day, for two reasons:

- Every trip of a park-and-ride tour is by park and ride or by taxi. So the
  child is taken to school in a taxi, or on park and ride.
- The child's school tour is given the parent's tour mode. So a five-year-old
  has a park-and-ride tour, and with park and ride not open to children under
  16, the trip home without the parent can only be by taxi.

With the setting:

- **The trips with a child aboard** are shared rides, for the parent and the
  child, in the car the parent's tour takes. They are chosen as the trips of a
  shared-ride tour are, with 1.x's own utilities. The setting is the shared-ride
  tour mode to go by, by the people in the car (3: three or more).
- **The parent then goes on** by park and ride: a drive from the school to a lot,
  then transit. They fetch the car on the way back. The trips are one set
  (above), so the car's day works.
- **Where there is no park and ride on from the school**, or the tour only goes
  to the school and back, the parent drives all the way: the other trips are
  chosen as a shared-ride tour's are too, which can drive alone. The tour keeps
  its tour mode.
- **The child's school tour** is a shared ride. The way they go without the
  parent is chosen as for other children who are driven: a ride, or a walk.

MTC, full region, 50,000 households, with people and cars, `TRIP_MODES_TOGETHER`
and `MINUTES_PER_STOP`, before and after the setting. It concerns the 373
adults' park-and-ride tours that take a child, and the 426 children's:

| | before | after |
|---|---|---|
| adults' trips with a child aboard: shared ride | 0 of 534 | 534 |
| ... taxi or ride-hail | 281 | 0 |
| ... park and ride | 253 | 0 |
| adults' other trips by park and ride | 199 of 735 | 686 |
| escorted children with a park-and-ride tour | 426 | 0 |
| children's trips without the adult: taxi or ride-hail | 260 of 260 | 0 of 349 |
| ... a ride, or a walk | 0 | 303, 46 |
| cars held by a tour that never uses them, all of MTC | 137 | 0 |
| trips that can't leave in their period, all of MTC | 3,234 | 3,241 |
| trips by taxi or ride-hail, all of MTC, % | 3.21 | 2.94 |

27 of the adults' tours are driven all the way. For 18 work tours, the skims have
no path by driving to transit from the school to the workplace, at that hour and
with the kind of transit the tour uses; the other 9 only go to the school and
back. No trip outside these households changed. The children have more trips without the adult because park-and-ride
tours get no ordinary stops, and shared-ride tours do.

11 trips of these children with an adult are still by taxi: another adult takes
them the other way, on a tour that goes by taxi or on foot.

Two limits:

- **Five of the 534 shared rides aren't in the family's car.** In three, the
  adult reaches the school by taxi and rides home with the child in someone
  else's car: a car left at a lot on the way out isn't at the school for the ride
  home. In two, the adult's tour has no household car.
- **The lot isn't known.** The skims give a drive time to a lot, not which one.
  The path from the school in the morning and the path home in the evening can use
  different lots, and the car steps treat them as one. 1.x has the same gap. How
  often it matters hasn't been measured.

## Numbers of stops that fit

`MINUTES_PER_STOP` (off unless set, as the example files do; needs
`FEASIBLE_ONLY`) stops the late trips that begin at stop frequency.

1.x chooses how many stops a tour makes before any stop has a place, and hardly
looks at the tour's hours. In the MTC example, tours that start and end in the
same hour make 2.74 trips on average, against 2.89 for the others. Every step
after it has to fit those stops in: `FEASIBLE_ONLY` can choose nearer stops and
better hours, but not fewer stops.

With the setting, stop frequency offers each tour only the numbers of stops it
has time for, with 1.x's own odds among them. A number of stops takes the direct
way there and back by the tour's mode, plus `MINUTES_PER_STOP` for each stop. It
must not make any of these later than making no stops would:

- the tour's last trip, which leaves in its end hour;
- getting home for the person's next tour, and the rest of their day after it
  (for a joint tour, every participant's);
- reaching work in time for a lunch trip.

For example, a shopping trip 10 minutes away that leaves and comes home in the
8 o'clock hour, at 10 minutes a stop, can make up to four stops, not six.

Tours choose in the order of the person's day, so a tour leaves when the one
before it is back, with the stops that one chose. No stops is always offered. A
way escorted to or from school keeps its escort trips' stops.
`src/asim_core/stop_counts.py` has the method.

The minutes are one number, or one by tour mode (a mode not listed takes
`DEFAULT_MODE`'s). They are the travel a stop adds; `DWELL_MINUTES` comes on
top. The values in the example files are the medians in each region's run
without the setting: the travel of a tour's trips by the tour's mode, less the
direct way, for each stop. By car that is 3 minutes in SANDAG's example, 6 in
MTC's and 11 in ARC's; on foot or by bus, two to three times as long in MTC's.

Each region, on top of `TRIP_MODES_TOGETHER`:

| | MTC | SANDAG | ARC | MWCOG | PSRC |
|---|---|---|---|---|---|
| tours that change their number of stops | 1,955 | 181 | 3,453 | 906 | 95 |
| stops in all | 145,024 → 138,695 | 80,686 → 80,518 | 60,648 → 56,899 | 25,680 → 24,745 | 20,786 → 20,701 |
| ... fewer, % | 4.4 | 0.2 | 6.2 | 3.6 | 0.4 |
| trips that can't leave in their period | 6,113 → 3,234 | 191 → 150 | 6,534 → 3,510 | 1,064 → 833 | 124 → 81 |
| ... with neither setting | 7,430 | 432 | 6,541 | 1,065 | 238 |
| ... in 1.x | 16,936 | 979 | 7,860 | 3,425 | 358 |

What is still late, mostly:

- work tours with a lunch trip, whose own hours leave no time to get there and
  back;
- in MTC, tours that take children to school (704 of the 3,234), whose stops and
  times come from the school escorting model;
- a tour's first trip, late from the tour before. Tour times are chosen before
  the mode is known, by the fastest mode, and a slower one doesn't get back;
- trips between two stops whose own hour is too early (1,628 of ARC's 3,510:
  `FEASIBLE_ONLY` didn't cover its trip scheduling steps then).

Car shares move by less than 0.2 points: the option takes stops away, not modes.

## Mode before time

1.x chooses trip modes after every time is fixed, so trip scheduling can only
plan with the tour's mode. asim_core can run trip mode choice first: move
`trip_mode_choice` above `trip_scheduling` in `settings.yaml` (1.x can't run
that order).

- **Trip mode choice** then uses each trip's tour's start period (outbound)
  or end period (inbound) for its skims, as trip destination already does.
  School-escort trips keep the departures school escorting gave them.
- **Trip scheduling** with `FEASIBLE_ONLY` plans with each trip's own mode.

On the MTC full region:

| | 1.x | `FEASIBLE_ONLY` | mode before time | both |
|---|---|---|---|---|
| trips that can't leave in their hour | 16,933 | 12,546 | 16,944 | 11,042 (−35%) |
| people with such a trip | 7,433 | 5,483 | 7,436 | 4,768 (−36%) |

These runs predate trip mode choice offering only the modes that fit (in
1.x's order, with `FEASIBLE_ONLY`). With it, 1.x's order does better than mode
before time: 7,494 late trips on the MTC full region, and 312 against 664 in
SANDAG's one-zone example. Run first, trip mode choice offers every mode, and
trip scheduling can only fit the departures around them.

Mode before time costs almost nothing in the modes: 173 of 536,061 trips get
a different mode from 1.x's order. On its own it changes nothing else, since
trip scheduling only uses the modes with `FEASIBLE_ONLY`.

With the cars as well (`VEHICLES`; the trip step after trip scheduling, since
it needs each trip's departure), mode before time takes late trips from 11,375
to 10,415, against 16,933 in 1.x. That's about 960 trips, under 0.2% of all
trips, and the cars' checks are the same either way. It stays an option: 1.x's
order is the default, since 1.x can't run the other one.

Of the 11,042 trips still late with both (without the cars):

| Cause | Trips |
|---|---|
| on tours whose trips can't fit the tour's hours at all (1,717 tours, under 1%) | 5,359 |
| a tour's first trip, late from the tour before | 2,213 |
| on school-escort tours | 800 |
| other trips inside a tour | 2,670 |

Of those 1,717 tours, 1,568 fit their direct trip but not the stops added
later, and 1,469 start and end in the same hour. Tour scheduling gives them
less than an hour before stop frequency adds their stops. Stop frequency reads
the tour's duration, so it can't simply come first.

## Late trips leave later

`LATE_TRIPS_LEAVE_LATER: True` (off unless set, as the example files do) moves the
trips that still can't leave in their hour (`src/asim_core/leave_later.py`). It
runs once, after the run's last trip step, and follows each person through their
day:

- A trip whose person is still travelling leaves in the first hour it can. The
  trips after it follow only if they have to.
- A tour starts and ends when its first and last trips now do.
- People who travel together leave together, when the last of them can: a joint
  tour's people, and escorted children with their parent.
- Nothing is chosen again. Only `depart` in the trips and `start`, `end`,
  `duration` and `tdd` in the tours change.

For example, someone gets home from work at 17:40, and their shopping trip was to
leave between 17:00 and 17:29: it leaves between 17:30 and 17:59 instead.

It works alone or with the other settings, for any order of the trip steps, ARC's
own trip scheduling steps, school escorting and several processes. It takes 0.2 s
on MWCOG and 1.5 s on MTC.

Late trips, the example files without it and as they are:

| | tours | late trips without | with | trips moved | tours with other hours |
|---|---|---|---|---|---|
| MWCOG | 51,736 | 833 | 9 | 819 | 559 (1.1%) |
| MWCOG, 1.x's steps and nothing else | 51,736 | 3,425 | 37 | 3,356 | 2,231 (4.3%) |
| PSRC | 42,630 | 81 | 0 | 81 | 47 (0.1%) |
| SANDAG | 167,828 | 150 | 0 | 150 | 86 (0.1%) |
| ARC | 76,007 | 3,510 | 5 | 3,199 | 968 (1.3%) |
| MTC, 50,000 households | 189,631 | 3,243 | 61 | 3,612 | 1,936 (1.0%) |

- No tours overlap any more in any of them, and trips leave in order (but for one
  person in ARC, whose two lunch trips now start in the same half hour: the check
  can't tell which is first).
- **Most moves are one period** (96% of MWCOG's, 84% of ARC's, 92% of MTC's). 86
  people, 46 of them in MTC and 33 in ARC, have a trip that moves 3 hours or more:
  plans that needed far more time than they had, such as a lunch at 7:30 by someone
  who gets to work at 10:30 (ARC), two lunch tours at once, or hours of walking
  between stops planned for one hour.
- **Work and school starts move too:** 111 of MWCOG's tours, 226 of MTC's.
- **What is left** can't leave by the last hour of 1.x's scheduling options (and
  two trips of the person in ARC above, whose order the check can't tell).
- **Modes were chosen for the hour before.** None of the 42 transit trips moved in
  MWCOG, SANDAG and PSRC is without service in its new hour.
- **Cars:** where two tours share a car, a few can't both have it in time, no more
  than before (ARC 124 against 132, MTC 201 against 210, SANDAG 7 and 7). The run's
  own check, which gives cars to tours in the order they leave, finds six households
  short of a car that weren't (two in ARC, four in MTC).

## A time of day for every trip

1.x gives a trip the hour, or half hour, it leaves in. With `FEASIBLE_ONLY`, the
trips table (`final_trips.csv`) also has two columns, in whole seconds after midnight,
the unit most traffic simulations read (`src/asim_core/trip_times.py`):

- **`depart_seconds`**: when the trip leaves, within its `depart` period. 29840 is
  8:17:20 am.
- **`arrive_seconds`**: when it arrives, with the travel time of its own mode
  (`TRAVEL_TIME`). An assignment or a simulation that works out its own travel times
  should use `depart_seconds` and leave this one out.

Past midnight they go on from 86400: 87000 is 12:10 am the next day. They are an
approximation: the model chooses the period, and the time within it is a random draw.

`TRIP_TIMES: False` leaves them out. A file without `FEASIBLE_ONLY` doesn't give
them, as many people's trips overlap then.

They are worked out once, after the run's last trip step and after late trips have
moved. Nothing the model chose changes: `depart`, the modes, the tours and the trip
matrices are the same with and without them.

- A trip leaves at a random time in its period, among those that work for everyone.
  Trips with the same spare time share it evenly.
- A person leaves only after arriving from the trip before, and in time for the
  trips after.
- People who travel together leave together: a joint tour's people, an escorted child
  and the parent, and two shared rides in one household car.
- With `VEHICLES`, a car leaves on its next tour after it is back from the last.
- Each trip has its own random number. A household that a scenario doesn't touch
  leaves at the same times in both runs, in one process or several.

Where no time does all of this, the car's rules give way first and the period next:
nobody is ever in two places at once. The run's log says how often. With every
household of the examples, and 50,000 of MTC's:

| | MTC | SANDAG | ARC | MWCOG | PSRC |
|---|---|---|---|---|---|
| trips | 529,833 | 416,215 | 209,111 | 128,355 | 105,970 |
| that leave before the person has arrived | 0 | 0 | 0 | 0 | 0 |
| that leave after their period | 219 | 0 | 5 | 6 | 2 |
| children leaving without their parent | 170 | | | | |
| times a car isn't back for its next tour | 886 | 40 | 112 | 0 | 8 |
| shared rides in one car leaving at two times | 76 | 18 | 5 | 0 | 2 |
| seconds it takes | 1.5 | 1.4 | 0.7 | 0.4 | 0.3 |

- **Time:** about 1% of a run, or less (MTC in two processes, the others in one).
- **Cars:** nearly all of these can't work at any time within the hours the model
  chose (MTC: 2% of the times a car goes from one tour to the next).
- **Children:** a drop-off and a pick-up in the same hour, which the parent's day and
  the child's list in opposite orders (51 of 9,443 households with escorting).

**What time the periods are.** 1.x's settings say how long the periods are, not what
time of day they start. They are taken as ActivitySim's models number them:

- **Hours** by the clock: 8 is 8:00 to 8:59 (MTC, SANDAG's example, PSRC).
- **Any other length** from 3 am: with half hours 1 is 3:00 to 3:29, and 11 is 8:00 to
  8:29 (ARC, MWCOG, SEMCOG, SANDAG ABM3).

The run's log and `asim_core check` say what period 8 is taken to be. A model that
numbers its periods another way says when the first one starts:

```yaml
PERIOD_1_STARTS: "04:00"
```

## Fewer late trips to begin with

`LATE_TRIPS_LEAVE_LATER` moves the trips that can't leave in time. Most of ARC's
came from three places that didn't check:

- **How a tour's time is split** (`trip_scheduling_choice`, `trip_departure_choice`):
  a stop 20 minutes away could be left in the half hour it was driven to, and a
  person could go home before their lunch trip was over. `FEASIBLE_ONLY` now
  covers both steps.
- **Tour mode choice** could give a tour a mode that can't do it in its hours: a
  walk of 50 minutes each way for a one-hour tour, or a school bus that gets a
  child home after their swimming starts. `FEASIBLE_ONLY` now covers it too, for
  every region.
- **A formula in ARC's example** (`trip_departure_choice.csv`, the first row): a
  stop can't last longer than its leg, but the row compares it with
  `outbound_duration` on the way home as well. On a tour with no stops on the way
  out, every stop on the way home but the last is left in the half hour it is
  reached. 1.x does the same with the file. It isn't changed here: the last
  column shows the run with `inbound_duration` for the inbound trips.

ARC, the example file:

| | before | splits that fit | and modes that fit | and the formula |
|---|---|---|---|---|
| late trips, without `LATE_TRIPS_LEAVE_LATER` | 3,510 | 2,325 | 2,013 | 804 |
| trips that leave before the trip before them | 403 | 28 | 28 | 28 |
| trips `LATE_TRIPS_LEAVE_LATER` moves | 3,199 | | 1,787 | 761 |

- **MWCOG,** with modes that fit: 833 late trips become 488.
- **MTC** (50,000 households): 3,243 become 2,870, and the trips
  `LATE_TRIPS_LEAVE_LATER` moves 3,612 become 3,233. School drop-offs are as
  before. No tour mode's share moves by more than 0.14 points.
- **SEMCOG** (`production_semcog`, a region none of these rules was built on, run
  with a settings file from its own modes and skims): 2,009 become 1,995. Four in
  five are on tours that park at the university: SEMCOG's own step adds the walks
  between the car and the campus after trip scheduling, so no step left time for
  them. Just after trip scheduling, 632 become 462. No tour mode's share moves by
  more than 0.17 points.
- **Modes move a little.** ARC: school bus -0.19 points of tours and walking
  -0.13, shared rides +0.29. MWCOG: walking -0.54, driving alone +0.22. The bus
  loses 148 children, about 110 of whom have something else starting within half an hour
  of school. A region would check its mode shares before using this.
- **Departures otherwise barely move:** no half hour's share by more than 0.02
  points in ARC (0.09 with the formula).
- **What is left** mostly begins in the person's tour before: its stops take
  longer than planned, and the next tour starts late.

**A thing the checks found in SEMCOG's own step:** `stop_frequency_university_parking`
compares each trip with the next row even where that row is another tour's, so some
trips home to a campus zone become parking trips. 841 of its 45,865 tours don't end
where they began (825 with `day_state.yaml`). It isn't changed here.

**One car in two places.** In ARC, 502 shared-ride tours took a car another tour
was leaving in, but only one in five of the pairs went to the same place. With
`SHARED_CAR_DETOUR_MINUTES: 5` 151 do; the others mostly take the household's
other car. Mode shares move by 0.05 points at most. In MTC, shared-ride tours in
another tour's car go from 2,921 to 1,430; in SEMCOG, a small area, from 100 to 94.

That still leaves cars in two places, so sharing is now off by default and in the
example files. In MTC with 50,000 households, two people drove one car at the same
second 2,499 times with sharing, 1,259 with the 5 minutes, and never without it. Of
the 2,954 tours that had shared a car, 2,412 have one of the household's to themselves
and 542 ride in someone else's; 84 more tours choose their mode again. Mode shares move
by 0.14 points at most. The other results on this page were made with sharing on.

## What a full redesign would add

- **Derive a tour's end from its trips:** let trip scheduling move a tour's
  end later when its stops need it, up to the person's next commitment (the
  time `free_time` already works out). The tour's end then follows from its
  trips instead of being chosen first. This targets the 5,359 trips above but
  changes tour durations, so it needs checking against calibration.
- **Stops that fit:** stop frequency offers only the number of stops the
  tour's hours can hold, given a least time at each stop (`DWELL_MINUTES`).
- **Choose a tour's stops and times together.**
- **Make household-level checks part of each choice:** children not left
  alone, and a car for each car tour.

The time-space extension instead re-times trips after mode choice, as a
repair step, and leaves 2,425 late trips.
