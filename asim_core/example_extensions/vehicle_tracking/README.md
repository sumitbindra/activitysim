# Household vehicle tracking: an example of a step 1.x doesn't have

ActivitySim 1.x keeps each person consistent in time: a person's tours can't
overlap. It doesn't do the same for cars. `vehicle_allocation` picks a car for
each tour on its own, by vehicle type, and nothing checks that the car is at
home: two members of a household can drive its only car at the same time.

This folder adds a step, `household_vehicle_tracking`, that follows each
household car through the day and gives each tour that uses one a specific
car that is free for the whole tour. It is written for asim_core, as a region's
own step (see [docs/region_steps.md](../../docs/region_steps.md)), and runs
only in asim_core.

## The problem, measured

On MTC extended's example (2,000 households; about 25 zones of downtown San
Francisco, where few households have cars), 258 households use their own cars
on their tours. In 1.x's allocation, **23 of them have a car on two tours at
once** at some point in the day, counting household shared-ride tours that
leave together as one car trip (they may be one person driving the other).
After tracking: **none**.

## The rules

Household by household:

- A car is away from home from the period its tour leaves to the period it
  comes back. A tour can take a car that comes back in the period it leaves.
- Tours are taken in the order they leave; at the same period, mandatory tours
  first, then joint, then the rest. The tour that leaves first keeps its car.
- A tour gets a car of the type 1.x chose for it if one is free (`kept`);
  otherwise another household car that is free (`other_car`); otherwise none is
  free and it uses a car from outside the household, 1.x's own `non_hh_veh`
  alternative (`no_car`).
- Shared-ride tours of the household that leave in the same period can be one
  car trip (`carpool`): the car stays away until the later one is back.
  `SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR: False` turns this off.
- At-work subtours use the car their parent tour has (`parent_car`).

No random numbers are drawn, and a household is never split between worker
processes, so the results are the same in one process or several.

## What it writes

| Column | |
|---|---|
| `tours.vehicle_id` | the household car the tour uses (-1: none) |
| `tours.vehicle_tracking` | `kept`, `carpool`, `other_car`, `no_car` or `parent_car` (empty for tours without a household car) |
| `tours.selected_vehicle` | that car's type, or `non_hh_veh`; the trips that follow use it (in MTC extended, its operating cost in trip mode choice) |
| `tours.selected_vehicle_allocated` | 1.x's choice, before tracking |
| `vehicles.vehicle_uses` | how many times the car leaves home |

## Using it

1. Copy `asim_core_steps/` into the model's `extensions` folder, and
   `configs/household_vehicle_tracking.yaml` into a configs folder.
2. Add the step to `models` after the tours have their modes and before the
   trips are made:

   ```yaml
     - atwork_subtour_mode_choice
     - household_vehicle_tracking
     - stop_frequency
   ```

3. Run with asim_core as usual:

   ```bash
   asim_core run -c configs -d data -o output -e extensions
   ```

`asim_core check` lists it as "the region's own". It needs the `vehicles`
table and `tours.selected_vehicle` (MTC extended's vehicle type choice and
vehicle allocation).

## Results on MTC extended (2,000 households)

| | tours |
|---|---|
| kept their car | 322 |
| shared a car with a household tour leaving together (`carpool`) | 33 |
| took another household car (`other_car`) | 4 |
| no household car free, so a car from outside the household (`no_car`) | 31 |
| at-work subtours, with their parent tour's car | 20 |

- The step takes under 0.1 s.
- One process and two give every table the same, column by column, the new
  columns included.
- Everything before the step is unchanged: households and persons are byte for
  byte the run without it.
- In this small, mostly car-free example no trip changes mode: a tour given
  another car only changes its trips' operating cost (70 trip mode choice
  logsums and 8 trip destination logsums change; no trip's destination or
  mode).
- `tests/test_vehicle_tracking.py` checks each rule on made-up households.

## Three households

`vehicle_days.py` shows where each car is, period by period:

```bash
python vehicle_days.py output --household 2408905
```

**Two cars, three tours leaving at 8** (household 2408905). 1.x gave the
diesel car to both workers. With tracking, the first worker keeps it; the
second worker takes the other car, and the child's school tour, a shared ride
leaving at the same time, rides in it:

```
tour_id    tour_type start end tour_mode      allocated     vehicle_id  selected_vehicle vehicle_tracking
282678958  work        8   18  DRIVEALONEFREE Car_5_Diesel  24089051    Car_5_Diesel     kept
282679006  work        8   16  SHARED2FREE    Car_5_Diesel  24089052    Car_1_Gas        other_car
282679040  school      8   16  SHARED2FREE    Car_1_Gas     24089052    Car_1_Gas        carpool
282678916  eat        11   11  DRIVEALONEFREE Car_5_Diesel  24089051    Car_5_Diesel     parent_car
```

**One van, four tours** (household 431929). 1.x had the van on four tours that
overlap. The school tour leaving at 5 keeps it until 14, with the escort tour
leaving at 5 riding along; the 8 o'clock shopping tour and the 13 o'clock
escort tour find it away and use a car from outside the household:

```
tour_id   tour_type start end tour_mode      allocated   vehicle_id  selected_vehicle vehicle_tracking
40615330  escort      5    6  SHARED2FREE    Van_14_Gas  4319291     Van_14_Gas       carpool
40615472  school      5   14  SHARED2FREE    Van_14_Gas  4319291     Van_14_Gas       kept
40615384  shopping    8    8  DRIVEALONEFREE Van_14_Gas  -1          non_hh_veh       no_car
40615331  escort     13   14  SHARED3FREE    Van_14_Gas  -1          non_hh_veh       no_car
```

**A parent and child leaving together** (household 303923): a work tour and a
school tour, both shared rides at 7 in the household's only car, are one car
trip; the car is back at 15.

`python vehicle_days.py output` writes `vehicle_days.csv`: every car, every
period, at home or away (with the zone and the tour that has it).

## Limits, and the next steps

- **A tour without a free car keeps its mode,** with a car from outside the
  household, as 1.x's own fallback does. The behavioural fix is to have it
  choose its mode again with the car modes taken away, as 1.x already does for
  tours whose park-and-ride lot is full. asim_core would need a small hook for
  a region's step to rerun mode choice for some tours.
- **Who drives whom isn't known.** Shared-ride tours leaving together are
  treated as possibly one car trip; linking them properly needs a driver and
  passenger model (1.x does this only for school escorting).
- **Tour level.** The car is followed tour by tour, at the tour's destination
  while away. Following it stop by stop, once trips are scheduled, is the
  next refinement.
