# Time-space feasibility: each person's trips fit the time their day has

ActivitySim 1.x schedules by the hour. Tour scheduling picks each tour's start
and end hours, and trip scheduling picks each trip's departure hour, and
neither looks at how long the trips take. A tour can start and end in the
same hour with an hour of travel in it; nine trips can all leave in one hour;
a person can leave work for an errand at 9 and take a lunch subtour from work
at 11. This folder adds two steps that look at each person's day as a
sequence of trips, and make every trip leave only after the person has
arrived from the one before it.

They are written for asim_core, as a region's own steps (see
[docs/region_steps.md](../../docs/region_steps.md)), and run only in
asim_core. Nothing in asim_core itself changes.

## The problem, measured

A trip is **late** when the earliest the person can leave on it (not before
its hour, and not before arriving from their previous trip) falls after the
end of its hour. On the full MTC region (all 1,454 zones, 50,000 households,
MTC extended's model), with each trip's own mode and the skims' travel times:

- **15,491 of 536,061 trips (2.9%) are late, for 7,003 people (6%)**; by 20
  minutes at the median, 76 at the 90th percentile, 494 at most.
- Where it comes from (the tours with a late trip): trips packed into too few
  hours, that fit if spread over the tour's hours (3,317 tours); tours late
  because the person's previous tour came back late (3,194); tours that fit if
  they end later, in the person's free time (1,639); too much travel for any
  free time (118).
- The worst day: one shopping tour starting and ending at 3pm with nine trips,
  about 70 miles of transit and walking, all leaving in that hour.

## The rules

**`time_space_check`** (read only; anywhere after `trip_scheduling`) works
out, trip by trip through each person's day, the earliest departure, and
writes `trips.time_space_late`: the minutes by which it falls after the
trip's hour (0: it fits).

**`time_space_feasibility`** (after `trip_scheduling`; see *Where to put it*):

- A person's day is their tours in order of start; at-work subtours inside
  their work tour (its outbound trips, the subtours, its inbound trips); joint
  tours in every participant's day.
- Each trip leaves at the earliest of its hour and its people's arrival from
  their previous trip (plus `DWELL_MINUTES` at a stop; 0 by default: only what
  travel itself takes).
- **A trip that can't leave in its hour moves to the first hour it can.**
  Every departure that already fits is kept. A move carries on through the
  rest of the day: a later trip, or the person's next tour, moves only if it
  then can't leave in its own hour; for a joint tour, through every
  participant's day.
- **Tours start and end with their trips**, later only: `start`, `end`,
  `duration` and `tdd` follow.
- **School-escort trips stay where they are** (chauffeur and children leave
  together: `KEEP_SCHOOL_ESCORT_TRIPS`); the person's other trips fit around
  them and never move past one.
- Nothing leaves after `LAST_HOUR` (23). A trip that can't fit before it, or
  before a school-escort trip, keeps the latest hour it can take
  (`no_time`); a school-escort trip that is late is `kept_late`.
- No random numbers are drawn, and a household is never split between worker
  processes: one process and several give the same results.

**Travel time** comes from the skims by mode, as `TRAVEL_TIME` in
`configs/time_space.yaml` says (minutes = scale × the sum of the skims +
plus): drive times for car modes; the in-vehicle, wait and auxiliary walk
times for transit (plus 10 minutes to walk to and from the stops); distance at
3 mph walking and 12 mph cycling; drive time plus a wait for ride-hail. Each
trip's own mode when the step runs after trip mode choice; before it, its
tour's mode, or walking where that is faster.

## Where to put it

| | Late trips after trip mode choice | People | Trip modes |
|---|---|---|---|
| No repair | 15,491 (2.89%) | 7,003 | as chosen |
| Repair right after `trip_scheduling` | 6,856 (1.28%) | 3,434 | trip mode choice sees the new hours (128 trips choose differently) |
| **Repair right after `trip_mode_choice`** | **1,571 (0.29%)** | **918** | each trip's own; a moved trip's mode was chosen for its old hour (3,794 trips moved across a skim period) |

(Full MTC region, 50,000 households.) Before trip mode choice a trip's mode
isn't known, and many trips end up slower than their tour's mode (a walk on a
drive-alone tour, a walk leg on a transit tour), so the estimate misses half
of the late trips. **After trip mode choice is the recommended place**: the
travel times are the trips' own, and the 1,571 left late are exactly the ones
the step reports: school-escort trips it leaves alone (1,022, `kept_late`) and
trips with no time before the end of the day or a school-escort trip (549,
`no_time`).

## What it writes

| Column | |
|---|---|
| `trips.depart` | new for moved trips |
| `trips.depart_before_time_space` | trip scheduling's hour |
| `trips.time_space` | `moved`, `no_time`, `kept_late`, or empty |
| `trips.time_space_late` | `time_space_check`: minutes late (0: fits) |
| `tours.start`, `tours.end`, `tours.duration`, `tours.tdd` | new for tours with a moved trip |
| `tours.start_before_time_space`, `tours.end_before_time_space` | as scheduled |
| `tours.time_space` | `moved`, `no_time`, or empty |

## Using it

1. Copy `asim_core_steps/` into the model's `extensions` folder and
   `configs/time_space.yaml` into a configs folder.
2. Add the steps to `models`:

   ```yaml
     - trip_scheduling
     - trip_mode_choice
     - time_space_feasibility
     - time_space_check
   ```

3. Run with asim_core as usual (`asim_core run -c configs -d data -o output -e extensions`).

`asim_core check` lists both steps as the region's own, with their rules.
`TRAVEL_TIME` names MTC's skims; another region lists its own.

## Where the rule is written down

The repair changes scheduling's outcome without changing its model files, so
the rule is written where a modeller looks: at the top of
`configs/time_space.yaml`; in the run's log, where both steps state their
rule and counts (e.g. `time_space_feasibility: trips moved 13,912, ...`); in
`asim_core check`; and, for 1.x's `trace_hh_id`, in
`output/asim_core/trace/time_space_feasibility.trips.csv`: each of the
household's trips, its scheduled and new hour, travel minutes, minutes late
and status. (The steps log under asim_core's own logger: a step module's own
logger, `logging.getLogger(__name__)`, isn't written by worker processes.)

## Results on the full MTC region (repair after trip mode choice)

- **Late trips: 15,491 → 1,571; people with a late trip: 7,003 → 918.**
- **Moved:** 13,912 trips (2.6%); 11,848 by one hour, 1,626 by two, 438 by
  three or more. 7,559 tours (4.0%) start or end later: 2,378 start later,
  4,910 end later.
- **Things 1.x left inconsistent, now consistent:** tours of one person that
  overlap, 53 → 0 (e.g. two work tours both from 5am, when school escorting
  moved one: the second now starts when the first is over); at-work subtours
  taken after the person left work (the work tour's trip out of work moves to
  after the subtour comes back).
- **The few long moves** (73 trips move five hours or more) come from those
  two (27 and 25 trips) and from days packed with travel (21): e.g. a tour
  starting and ending at 3pm with nine transit trips spreads over 3pm to 8pm,
  and the person's next tour, scheduled at 3pm too, now leaves at 9pm.
- **Time of day:** small: the share of trips leaving at 7pm rises by 0.23
  points and at 10pm by 0.13; at 3pm it falls by 0.13 and at 6pm by 0.10.
- **Unchanged:** households, persons, vehicles, every trip's mode and
  destination, and every tour's mode and destination. No trip is out of
  order that wasn't before (11 were, from school escorting; 20 before the
  step), no tour ends after hour 23, and `duration` and `tdd` match the new
  hours.
- **Time:** 14–17 s per process for the repair, 1–2 s for the check (pure
  Python, trip by trip).

On MTC extended's 2,000-household example, late trips fall from 233 to 11
(one `no_time`, ten school-escort trips), people from 98 to 6, with 222 trips
moved; one process and two give the same tables.

`tests/test_time_space.py` checks each rule on made-up households and runs
MTC extended (500 households) with both steps: moved trips only move later,
the only late trips left are the ones the step reports, trips stay in
order, moved tours start and end with their trips, and nobody is on two
tours at once.

## Limits, and next steps

1. **Too much travel for the free time** (118 tours on the full region, and
   the `no_time` trips): moving isn't enough. Dropping a stop, or choosing a
   faster trip mode (trip mode choice again, slow modes penalised), would fit
   them.
2. **Tour scheduling doesn't know** a tour needs time for its travel. Taking
   away the start-end windows that can't hold even the fastest round trip,
   in tour scheduling itself, would prevent most cases at their source; it
   needs a re-choice hook on tour scheduling, as tour and trip mode choice
   have on the vehicle tracking branch.
3. **The minimal move is a rule, not a choice.** Re-drawing a moved trip's
   hour from trip scheduling's own probabilities, among the feasible hours,
   would keep the model's time-of-day pattern; it needs a hook on trip
   scheduling.
4. **A moved trip's mode was chosen for its old hour** (after trip mode
   choice). Choosing it again for trips that change skim period needs trip
   mode choice's re-choice hook.
5. **Minimum time at stops** is 0 by default: only physics. A minimum by
   purpose (`DWELL_MINUTES` per purpose), checked against survey data, would
   make the check stricter.
6. **School escorting is left as it is**: chauffeur and children would have
   to move together.
7. **Composes with vehicle tracking**: run it after
   `household_vehicle_tracking_trips`; moving departures doesn't move cars.
