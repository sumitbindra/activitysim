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
  (most often walking for one trip of a car tour).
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

## What a full redesign would add

- Choose trip modes before, or together with, times, or time each trip after
  its mode is known. The time-space extension does the latter as a repair step
  and leaves 2,425 late trips.
- Derive times from activity durations and travel, rather than choosing hours
  first.
- Choose a tour's stops and times together.
- Make household-level checks part of each choice: children not left alone,
  and a car for each car tour.
