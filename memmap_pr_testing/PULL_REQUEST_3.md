**Title:** Tour scheduling: one mode choice logsum for all durations when the logsums don't read duration

**Branch:** `sumitbindra:pr-logsum-dedupe` into `ActivitySim:main`

---

## Summary

Tour scheduling computes a tour mode choice logsum for each tour and each of
its departure-and-duration alternatives. Without a
`tour_departure_and_duration_segments.csv` file, `dedupe_alt_tdd` cuts this
to one logsum per tour and distinct (`out_period`, `in_period`, `duration`).

The logsum choosers carry an alternative's two time periods and its
duration, not its start or end. So when the logsum model never reads
`duration`, every duration with the same two periods gets the same logsum.
This PR computes one logsum for each tour and (`out_period`, `in_period`)
in that case, and uses it for every duration. The logsums are the same
numbers, computed fewer times.

A new tour scheduling setting turns it off:

```yaml
SHARE_LOGSUMS_ACROSS_DURATIONS: True   # the default; False for the previous behavior
```

Models with a `tour_departure_and_duration_segments.csv` file, and models
whose logsums read `duration`, are unchanged.

## Why

`prototype_arc`, which has no segments file and whose tour mode choice
never reads `duration`, one process, Linux, 4 CPUs, 15 GB of memory:

| | Before | This PR |
|---|---|---|
| 4,000 households: mandatory tour scheduling | 51.4 s | **15.6 s** |
| 4,000 households: the step's added memory | 2.3 GB | **0.66 GB** |
| 4,000 households: all steps | 141.6 s | **104.5 s** |
| 4,000 households: the run's memory peak | 2.9 GB | **1.4 GB** |
| all 24,061 households | ran out of memory (about 14 GB) | **333 s, 5.8 GB peak** |

At 4,000 households, mandatory tour scheduling computed 81,759 logsums
instead of 1,245,334, 15 times fewer: a tour has up to 273
departure-and-duration alternatives, and far fewer combinations of
departure and return time periods. The
all-households figure without this change is from an earlier run of 1.x on
the same machine.

## Which models it applies to

`logsums_use_duration` decides. The logsums count as reading duration if:

- `duration` appears in an expression or target of the logsum model's
  `SPEC` or of its preprocessor (`LOGSUM_PREPROCESSOR`), found the way
  `util.drop_unused_columns` finds the columns a spec uses;
- `duration` is in `compute_settings.protect_columns`, or
  `drop_unused_columns` is off (the spec's functions could then see every
  column);
- or the logsums include park-and-ride lot choice
  (`include_pnr_for_logsums`), whose choices depend on the rows chosen
  together.

Among the examples:

| Example | Segments file | Logsums read `duration` | Changed |
|---|---|---|---|
| `prototype_arc` | no | no | **yes** (mandatory tour scheduling) |
| `prototype_mtc` (and `prototype_mtc_extended`) | yes | yes (parking cost) | no |
| `prototype_mwcog` | yes | yes | no |
| `production_semcog` | yes | yes | no |
| `placeholder_psrc` | no | yes | no |
| SANDAG's ABM3 example | yes | yes | no |

## Changes

- `activitysim/abm/models/util/vectorize_tour_scheduling.py`:
  - `TourSchedulingSettings.SHARE_LOGSUMS_ACROSS_DURATIONS: bool = True`,
    with its description.
  - `logsums_use_duration(state, model_settings)`: the check above.
  - `dedupe_alt_tdd` takes `share_across_durations=False`. Without a
    segments file and with it set, it keeps each tour's first alternative of
    each (`out_period`, `in_period`), with that alternative's duration (which
    the logsums don't read), so the logsum choosers have the same columns as
    before.
  - `compute_tour_scheduling_logsums` passes it when the setting is on,
    there is no segments file and `logsums_use_duration` is False. The
    logsums are joined back to every alternative on the tour and the two
    periods, with the existing join.
- `activitysim/abm/models/util/test/test_vectorize_tour_scheduling.py`:
  tests of `dedupe_alt_tdd` both ways and of `logsums_use_duration` (each
  of the cases above, with small configs).
- `docs/dev-guide/components/mandatory_scheduling.md`: a paragraph after
  the one on representative logsums.
- `docs/dev-guide/changes.md`: an entry under Upcoming Changes.

## Testing

- ActivitySim's CI checks, run as its workflow runs them (`uv sync --locked`,
  Python 3.12): `black --check`, and pytest of `activitysim.core`,
  `activitysim.abm.models`, `activitysim.abm.test`, `activitysim.cli` and
  the tests under `test/`: all passed (`activitysim.core` 276 and 9 expected
  failures, `activitysim.abm.models` 105, `activitysim.abm.test` 78,
  `activitysim.cli` 25, `test/` 8).
- `prototype_arc`, 4,000 households, run with the setting on and off:
  every table and column identical (accessibility, households, persons,
  tours, trips, joint tour participants, land use, person windows and the
  shadow pricing tables).
- The logsums themselves: in the same run, every call of
  `compute_tour_scheduling_logsums` computed both ways and compared bit for
  bit: all 6,360,778 (every alternative of every tour, in 6 calls)
  identical.
- `prototype_arc`, all 24,061 households: completes (above).
- The other examples don't take the new path (table above). The `abm.test`
  suite's MTC runs pass unchanged.

## For reviewers

- **A function called from the logsum preprocessor** could read `duration`
  without its expressions naming it. The check can't see that; such a model
  would need `SHARE_LOGSUMS_ACROSS_DURATIONS: False`. The spec itself is
  safe: `drop_unused_columns` removes the columns its expressions don't
  name before it is evaluated. This is the same assumption the existing
  dedupe makes about `start` and `end` (the `FIXME` in `dedupe_alt_tdd`).
- **Trace files** of the scheduling logsums have fewer rows for a traced
  tour, one per (`out_period`, `in_period`).
- **The default.** The results are the same, so the new behavior is on by
  default. To make it opt-in instead, change one word (`= False`) and the
  change log entry.
