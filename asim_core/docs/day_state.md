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

One settings file, `day_state.yaml`, turns each part on. Without it, runs give
1.x's results exactly. The MTC examples' file is `docs/day_state.yaml`.

## What it does

`CHECKS: True` checks every person's day after each step that changes tours or
trips, logs the counts, and writes them to `day_checks.csv` in the run's
`asim_core` folder. Each check takes about 0.3 s on the full region. Results
are unchanged. The checks:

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

`FEASIBLE_ONLY: True` changes results. Three steps offer only the options the
person's day has time for:

| Step | Only offers | Travel time by |
|---|---|---|
| tour scheduling (all four) | start and end hours whose round trip fits between the person's other tours (joint tours: every participant's; subtours: inside the work tour) | the fastest of `FASTEST_MODES` (the mode isn't chosen yet) |
| trip destination | stops whose detour fits in the tour's hours, with the stops already chosen | the tour's mode |
| trip scheduling | departure hours the trip can leave in after the trips before it, leaving time for those after it | the tour's mode |

If nothing fits, or nothing that fits has a usable probability, the step
offers 1.x's options and counts the case in the log.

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
  - Shared rides of the household leaving in the same hour can share a car.
  - A school-escorted child rides in the chauffeur's car.
  - At-work subtours use their work tour's car.
  - `TIMES: hours` keeps 1.x's hours instead of the timeline: a car back in the
    hour a tour leaves is free for it.
- **`household_vehicle_tracking_trips`**, right after `trip_mode_choice`,
  follows each tour's car trip by trip. A trip whose mode needs the car where
  it isn't chooses its mode again; so does a trip that would leave the car
  where no later trip of the tour starts. A car is driven only from where it
  is, and comes back home.

They write `tours.vehicle_id` and `tours.vehicle_tracking` (`kept`,
`other_car`, `carpool`, `no_car`, `chose_again`, `with_chauffeur`,
`parent_car`), `tours.selected_vehicle`, and the modes before tracking.
They also write `trips.vehicle_id` and `trips.vehicle_tracking` (`drove`,
`rode`, `chose_again`, `other_car`, `left_behind`, `with_chauffeur`).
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
first version of `FEASIBLE_ONLY`; trip scheduling has since kept two more 1.x
bounds, which takes late trips to 12,073 (see "People and cars together").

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

### MTC, full region

50,000 households, two processes, 1.x's step order (no mode before time, no
giving way). Each run's own checks after its last step:

| | 1.x | people (`FEASIBLE_ONLY`) | both, MTC's vehicle models | both, car counts (the default) |
|---|---|---|---|---|
| households short of cars | 6,914 | 6,782 | 0 | 1 |
| trips driving a car that is elsewhere | 18,499 | 18,505 | 0 | 0 |
| cars left away from home | 10,841 | 10,826 | 22 | 22 |
| trips that can't leave in their hour | 16,933 | 12,073 (−29%) | 10,869 (−36%) | 10,845 (−36%) |
| trips that leave before the trip before them | 359 | 200 | 200 | 200 |
| tours that overlap | 53 | 66 | 66 | 66 |

- **Car counts do as well as the vehicle models.** Tours that chose again:
  4,370 against 4,300. Late trips: 10,845 against 10,869. Mode shares are
  within 0.05 points of each other.
- **Tracking cars by 1.x's hours isn't enough.** An earlier run with `TIMES:
  hours`, as the vehicle tracking example did, left 492 households where a car
  is booked for a tour before it is actually back. On the people's timeline,
  none.
- **Fixing the cars helps the people too.** Cars alone cut late trips by 6%:
  trips that had walked away from the car, or taken one that wasn't there,
  choose again, often driving, which is faster.
- **The two parts don't get in each other's way.** The cars change modes and
  leave times alone; the people change times and leave modes alone:

  | Change against 1.x, in points | people | both |
  |---|---|---|
  | start-hour shares (largest) | 0.97 (joint) | 0.97 (joint) |
  | duration shares (largest) | 1.75 (joint) | 1.75 (joint) |
  | tour mode shares (largest) | 0.02 | 2.21 (drive alone) |
  | trip mode shares (largest) | 0.03 | 1.38 (shared ride 2) |
  | departure-hour shares (largest) | 0.17 | 0.16 |

- **Drive alone drops about 2 points** among tours: those that found no
  household car free choose again without it. That's the correction the car
  steps exist for. 1.x's mode constants were calibrated with the double-booked
  cars in, so a region would recalibrate them. Auto miles barely change
  (+0.4%), because trips that walked away from the car now drive it home.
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
| households short of cars | 299 | 299 | 0 | 0 |
| trips driving a car that is elsewhere | 9 | 9 | 0 | 0 |
| cars left away from home | 109 | 109 | 0 | 0 |
| trips that can't leave in their hour | 3,425 | 1,392 (−59%) | 3,421 | 1,387 (−60%) |
| trips that leave before the trip before them | 44 | 13 | 44 | 13 |
| tours that overlap | 3 | 3 | 3 | 3 |

- **Patterns barely move.** Start-hour and duration shares change at most 0.05
  points, and departure-period shares 0.19. Drive alone drops 0.28 points
  among tours and trips.
- **The 143 tours with no car free** mostly walk (78) or take Metrorail (33),
  where MTC's mostly took a shared ride.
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
| households short of cars | 4,011 | 3,954 | 0 | 0 |
| trips driving a car that is elsewhere | 203 | 204 | 0 | 0 |
| cars left away from home | 683 | 683 | 0 | 0 |
| trips that can't leave in their period | 7,860 | 6,812 (−13%) | 7,752 | 6,705 (−15%) |
| trips that leave before the trip before them | 485 | 483 | 469 | 468 |
| tours that overlap | 4 | 3 | 4 | 3 |

- **The cars, as in MTC.** The 1,334 tours with no car free mostly take a
  shared ride (1,177); 77 walk and 52 bike. Drive alone drops 1.9 points among
  tours and 1.3 among trips.
- **Patterns otherwise barely move.** Start and duration shares change at most
  0.51 points (joint tours' durations), departure-period shares 0.06.
- **Fewer late trips are fixed than in MTC or MWCOG,** because `FEASIBLE_ONLY`
  covers 1.x's `trip_scheduling`, not ARC's two trip scheduling steps. The gain
  here is from tour scheduling and trip destination alone.
- **ARC's 485 trips out of order** are all between a work tour and its at-work
  subtour: the trip home leaving before the subtour's trips (306), or a subtour
  trip leaving before the trip to work (169). It is the first of the two
  things below, in ARC's steps, and `FEASIBLE_ONLY` doesn't fix it there.
- **One thing it found in the trip step,** now fixed: a car driven back to the
  home zone by an at-work subtour, whose trip back to work walks, counted as
  home, so the drive home from work found no car (3 trips). The walk back now
  chooses again, as for a car left at any stop. MWCOG's results don't change;
  in MTC about 480 of 535,000 trips change mode (the MTC numbers above include
  the fix).
- **Without `day_state.yaml`,** ARC's results match 1.x's file for file.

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

## The flexible tour gives way

People plan around fixed commitments. Someone whose child's lesson starts at
4:30 leaves work early to make it; they don't skip the lesson or arrive late.
1.x can't do this: each tour is scheduled around the ones already booked, so
a work tour booked first always wins.

`GIVE_WAY` in `day_state.yaml` turns it on (with `FEASIBLE_ONLY`):

- **Fixed and flexible.** Fixed tours are joint tours, plus the tour types
  and categories in `FIXED`; the MTC file sets escort tours. Flexible tours
  are the types in `FLEXIBLE`: work and most non-mandatory types. School
  tours aren't in it, and they don't change.
- **The option is offered anyway.** Some tour times don't fit only because
  of the person's earlier flexible tour. When scheduling a fixed tour, such a
  time is still offered if that earlier tour could end 1 to
  `MAX_HOURS_EARLIER` hours earlier, and still last `MIN_HOURS`.
- **It has a cost.** Each hour earlier adds `UTILITY_PER_HOUR` to the fixed
  tour's utility.
- **If chosen, the earlier tour ends earlier.** Its end, duration and
  departure-return option change, and the freed hours are free again in the
  person's timetable.

The time a person needs between tours is worked out backward from what
follows, as `free_time` already does: lesson at 4:30, 45 minutes from work,
so leave work by 3:45. In 1.x's hours, the work tour then ends in hour 15.

On the MTC full region, with mode before time and `FEASIBLE_ONLY`, and a
placeholder cost of −1 per hour:

- 1,774 times became possible by an earlier tour giving way.
- In 48 cases the person took one: 21 to keep a joint tour's time, 27 to
  keep an escort tour's. The earlier tours ended 50 hours earlier in total.
- Late trips don't change (11,067 against 11,042): without giving way, those
  times weren't offered at all.

An example: someone commutes by BART and works 8:00 to 18:00, and their
household has a joint outing at 18:00. Without giving way, the outing can't
start at 18:00, because the commute home takes too long, so it moves to
19:00–21:00. With it, the outing keeps 18:00 and the work tour ends in hour 17.

What it doesn't settle:

- **The cost per hour is a placeholder.** It should be estimated from survey
  data, for example how much earlier people leave work on days they escort a
  child.
- **The choice of what's fixed is an assumption.** Each region would set or
  estimate it.
- **Only "end earlier" is built.** The mirror case isn't: a later flexible
  tour starting later.
- **1.x's hours make it coarse.** "Leave at 3:45" becomes "work ends in hour
  15".

Separately, in 1.x itself, 4,098 mandatory tours have a duration that isn't
their end minus their start, possibly after school escorting rewrites the
children's school tour times.

## What a full redesign would add

- **Derive a tour's end from its trips:** let trip scheduling move a tour's
  end later when its stops need it, up to the person's next commitment (the
  time `free_time` already works out). The tour's end then follows from its
  trips instead of being chosen first. This targets the 5,359 trips above but
  changes tour durations, so it needs checking against calibration.
- **Stops that fit:** stop frequency offers only the number of stops the
  tour's hours can hold, given a least time at each stop (`DWELL_MINUTES`).
- **Choose a tour's stops and times together.**
- **Give way in both directions:** a later flexible tour starting later, as
  well as an earlier one ending earlier.
- **Make household-level checks part of each choice:** children not left
  alone, and a car for each car tour.

The time-space extension instead re-times trips after mode choice, as a
repair step, and leaves 2,425 late trips.
