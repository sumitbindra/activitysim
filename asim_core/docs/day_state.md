# Each person's day (a prototype)

1.x chooses a person's day in pieces, and nothing checks that the pieces fit
together in time:

- tour scheduling picks start and end hours before any stop or mode is known;
- stop frequency and trip destination add stops without asking whether the tour
  has time for them;
- trip scheduling draws departure hours from a table of shares;
- trip mode choice then picks each trip's mode, after every time is fixed.

In the MTC example's full region (50,000 households), 16,933 trips (3%) can't
leave in their hour: the person is still travelling from the trip before.

This prototype (`src/asim_core/day_state.py`) keeps each person's day as the
steps choose it. Its settings file, `day_state.yaml`, is off unless present
in a configs folder, so runs without it give 1.x's results exactly. The MTC
examples' file is `docs/day_state.yaml`.

## What it does

`CHECKS: True` checks every person's day after each step that changes tours or
trips, logs the counts, and writes them to `day_checks.csv` in the run's
`asim_core` folder. Each check takes about 0.3 s on the full region. Results
are unchanged. The checks:

- tours that overlap;
- subtours outside their work tour;
- trips outside their tour's hours;
- trips that leave before the trip before them;
- trips that can't leave in their hour after the travel before them.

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

## Comparing with 1.x

With `FEASIBLE_ONLY`, people choose among fewer options, so results can't
match 1.x value for value. A run is judged in two ways instead:

- **Realism:** how many checks fail.
- **Patterns:** how close it stays to the patterns the model was calibrated to.
  These are tour start and duration shares, mode shares, departure-hour shares
  and stops per tour.

## Results: MTC example, full region, 50,000 households

These are two runs on the same inputs, two processes each.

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

Of the 11,042 trips still late with both:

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
