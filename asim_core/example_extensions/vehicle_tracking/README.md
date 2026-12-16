# Household vehicle tracking: an example of a step 1.x doesn't have

ActivitySim 1.x keeps each person consistent in time: a person's tours can't
overlap. It doesn't do the same for cars. `vehicle_allocation` picks a car for
each tour on its own, by vehicle type, and nothing checks that the car is at
home: two members of a household can drive its only car at the same time.

This folder adds a step, `household_vehicle_tracking`, that follows each
household car through the day, gives each tour that uses one a specific car
that is free for the whole tour, and sends a tour that needs a household car
to drive but finds none free back to choose its mode again. It is written for
asim_core, as a region's own step (see
[docs/region_steps.md](../../docs/region_steps.md)), and runs only in asim_core.

## The problem, measured

On MTC extended's example (2,000 households; about 25 zones of downtown San
Francisco, where few households have cars), 258 households use their own cars
on their tours. In 1.x's allocation, **23 of them have a car on two tours at
once** at some point in the day, counting household shared-ride tours that
leave together as one car trip (they may be one person driving the other).
After tracking: **none**.

## The rules

The step runs right after `tour_mode_choice_simulate`, so everything after it
(at-work subtours, stops, trips) sees the tours' new modes and cars. Household
by household:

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
  none free chooses its mode again** with those modes taken away
  (`chose_again`): tour mode choice's own model, settings and coefficients,
  with this step's random numbers, as a 1.x step would draw them.
  `CHOOSE_MODE_AGAIN: False` turns this off.
- A shared-ride tour that finds no household car free keeps its mode, riding
  in a car from outside the household (1.x's own `non_hh_veh` alternative;
  `no_car`).
- A school-escorted child's tour takes its chauffeur's mode, as tour mode
  choice makes it (`with_chauffeur`).

A household is never split between worker processes, so the results are the
same in one process or several.

## What it writes

| Column | |
|---|---|
| `tours.vehicle_id` | the household car the tour uses (-1: none) |
| `tours.vehicle_tracking` | `kept`, `carpool`, `other_car`, `no_car`, `chose_again` or `with_chauffeur` (empty for tours without a household car) |
| `tours.selected_vehicle` | that car's type, `non_hh_veh`, or none; the trips use it (in MTC extended, its operating cost in trip mode choice) |
| `tours.selected_vehicle_allocated` | 1.x's allocation, before tracking |
| `tours.tour_mode`, `tours.mode_choice_logsum` | new for the tours that chose again |
| `tours.tour_mode_before_tracking` | tour mode choice's choice |
| `tours.vehicle_occup_*` | 1.x's vehicle allocation: set to the tour's car, for the tours tracked here (1.x's annotations at at-work subtour mode choice set `selected_vehicle` again for the whole tours table, from these) |
| `vehicles.vehicle_uses` | how many times the car leaves home |

## Using it

1. Copy `asim_core_steps/` into the model's `extensions` folder, and
   `configs/household_vehicle_tracking.yaml` into a configs folder.
2. Add the step to `models` right after tour mode choice:

   ```yaml
     - tour_mode_choice_simulate
     - household_vehicle_tracking
     - atwork_subtour_frequency
   ```

3. Run with asim_core as usual:

   ```bash
   asim_core run -c configs -d data -o output -e extensions
   ```

`asim_core check` lists it as "the region's own". It needs the `vehicles`
table and `tours.selected_vehicle` (MTC extended's vehicle type choice and
vehicle allocation).

**What it uses from asim_core.** Choosing again uses tour mode choice itself:
the step builds asim_core's tour mode choice component and calls its
`choose_again(ctx, tour_ids, unavailable=...)`, which runs the model for those
tours only, with the given modes taken away. That function, and the
`with_annotations=False` switch for a component used only that way, are a small
addition to asim_core's tour mode choice
(`src/asim_core/components/tour_mode_choice.py`); nothing calls them in a model
without this step, whose results are unchanged.

## Results on MTC extended (2,000 households)

| | tours |
|---|---|
| kept their car | 322 |
| shared a car with a household tour leaving together (`carpool`) | 33 |
| took another household car (`other_car`) | 4 |
| shared ride, no household car free: a car from outside the household (`no_car`) | 23 |
| needed a household car to drive, none free: **chose their mode again** (`chose_again`) | 8 |

The 8 that chose again were 7 drive-alone tours and 1 drive-to-transit tour.
They now walk (6), share a ride in a car from outside the household (1) and
take a TNC (1).

What changes after the step, against the same run without it:

- **Choices:** those 8 tours' modes; 8 of their trips change mode (drive to
  transit, taxi and TNC trips become walk trips; 2 walk trips take transit), 3
  trip destinations change, and one tour has one trip fewer (10,777 trips
  against 10,778).
- **Consistency:** no household car is on two car trips at once. At-work
  subtours have their parent tour's car (or, for a driving subtour whose
  parent tour has none, 1.x's `non_hh_veh`).
- **Nothing else:** households, persons and every tour before the step are
  the same as without it.
- **Processes:** one process and two give every table the same, column by
  column, apart from 2 logsums that differ at about 1e-15, as they do without
  the step.
- **Time:** the step takes 0.1 s.

`tests/test_vehicle_tracking.py` checks each rule on made-up households, and
runs MTC extended (500 households) with the step: the tours that chose again
have no car mode and no car, every tracked tour ends the run with its tracked
car, and no car is on two car trips at once.

## Two households

`vehicle_days.py` shows where each car is, period by period:

```bash
python vehicle_days.py output --household 431929
```

**One van, four tours** (household 431929). 1.x had the van on four tours that
overlap. The school tour leaving at 5 keeps it until 14, with the escort tour
leaving at 5 riding along. The 8 o'clock shopping tour, by car on its own,
finds the van away and chooses again: it walks. The 13 o'clock escort tour, a
shared ride, rides in a car from outside the household:

```
tour_id   tour_type start end mode before     mode now     allocated   vehicle_id selected_vehicle tracking
40615330  escort      5    6  SHARED2FREE     SHARED2FREE  Van_14_Gas  4319291    Van_14_Gas       carpool
40615472  school      5   14  SHARED2FREE     SHARED2FREE  Van_14_Gas  4319291    Van_14_Gas       kept
40615384  shopping    8    8  DRIVEALONEFREE  WALK         Van_14_Gas  -1                          chose_again
40615331  escort     13   14  SHARED3FREE     SHARED3FREE  Van_14_Gas  -1         non_hh_veh       no_car
```

**Two cars, three tours leaving at 8** (household 2408905). 1.x gave the
diesel car to both workers. With tracking, the first worker keeps it; the
second takes the other car, and the child's school tour, a shared ride leaving
at the same time, rides in it:

```
tour_id    tour_type start end mode            allocated     vehicle_id  selected_vehicle tracking
282678958  work        8   18  DRIVEALONEFREE  Car_5_Diesel  24089051    Car_5_Diesel     kept
282679006  work        8   16  SHARED2FREE     Car_5_Diesel  24089052    Car_1_Gas        other_car
282679040  school      8   16  SHARED2FREE     Car_1_Gas     24089052    Car_1_Gas        carpool
```

`python vehicle_days.py output` writes `vehicle_days.csv`: every car, every
period, at home or away (with the zone and the tour that has it).

## Limits, and next steps

- **Who drives whom isn't known.** Shared-ride tours leaving together are
  treated as possibly one car trip, and a shared ride with no household car
  free rides with someone from outside the household. Linking them properly
  needs a driver and passenger model (1.x does this only for school
  escorting).
- **Tour level.** The car is followed tour by tour, at the tour's destination
  while away. Following it stop by stop, once trips are scheduled, is the
  next refinement.
- **Choosing again is one round.** A tour that chooses again takes no
  household car, so it can't take one from another tour; nothing has to be
  checked again.
