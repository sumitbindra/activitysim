# Findings for ActivitySim 1.x

Problems and possible improvements in ActivitySim 1.x found while building
asim_core and comparing it with 1.x step by step. This file is about 1.x
only: each entry stands on its own, so it can be turned into an issue (or
a pull request) for the ActivitySim project. Nothing here has been
reported yet.

Each entry says how solid the evidence is:

- **Reproduced**: seen in a 1.x run, with a command to see it again.
- **Measured**: numbers from a 1.x run or from 1.x's own functions.
- **From reading the code**: not yet seen in a run.

All runs used this repository's 1.x code and its example models
(`activitysim/examples/prototype_mtc`, `prototype_mwcog`, `prototype_arc`),
on a 4-CPU, 15 GB Linux machine. The scripts referred to are in
`asim_core/harness/`; they import 1.x and work on 1.x's saved state.

## Summary

| # | Finding | Kind | Evidence | Status |
|---|---|---|---|---|
| 1 | `mandatory_tour_frequency` crashes when a household's choice fails | Bug | Reproduced (MWCOG, all households) | Not reported |
| 2 | Tour scheduling computes the same mode choice logsums many times | Speed and memory | Measured; patch tested (results identical); pull request drafted | Not reported |
| 3 | Results depend on how many rows are evaluated at once (numexpr above 1M elements; padding width per chunk) | Reproducibility | Measured (ARC, MTC full zones, SANDAG, a region's model); one-line fix tested; asim_core uses NumPy's rules at any size and is checked against 1.x with the switch off | Not reported |
| 4 | Tour mode choice's choice draw reuses random numbers already used | Random numbers | Measured | Not reported |
| 5 | Building every tour × time option at once uses gigabytes | Memory | Measured | Not reported |
| 6 | Numba functions are compiled again in every run | Speed | Measured | Not reported |
| 7 | Time-of-day skim lookups call Python once per row: a third of tour mode choice's time, and of destination choice's on full MTC | Speed | Measured; change tested (results identical, also on Windows; full MTC 31% faster); pull request drafted, ready | Not reported |
| 8 | Tours of a type with no spec segment are silently left unscheduled | Bug (configuration) | From reading the code | Not reported |
| 9 | Smaller items (9) | Various | From reading the code, one measured | Not reported |
| 10 | Bad input data runs silently: negative employment changed results across the model with no error or warning | Data checking | Reproduced (MTC) | Not reported |
| 11 | Numbers in CSV files are read inexactly (pandas' default parser): up to 1e-12 relative error, in inputs and in coefficients | Accuracy | Measured (all three examples) | Not reported |
| 12 | ARC's destination terms for CBD and urban area read the person's home zone, not the destination, so they never change a choice | Model specification | Reproduced (ARC, all households) | Not reported |
| 13 | With zones renumbered, the skims' zone lookup is not used or checked: a lookup in another order gives every zone another zone's skims, silently | Zone numbering | From reading the code | Not reported |
| 14 | 8-bit integer formulas overflow when evaluated without numexpr (7 tours × start 22 = −102), changing one person's schedule in 50,000 households | Arithmetic | Reproduced (MTC full zones, 50,000 households) | Not reported |
| 15 | CDAP ranks children by person type, not youngest first as its comments and CTRAMP say: in larger households, preschoolers are left out of the joint choice | Model behavior | Measured (MTC full zones, 50,000 households: 616 preschoolers) | Not reported |
| 16 | Joint tour and non-mandatory frequency specs test tour types that don't exist ('eat', 'disc', 'maint' for eatout, othdiscr, othmaint): 13 terms with coefficients never apply | Model specification | Measured (MTC full zones, 50,000 households: 1.7% of joint tours change party type when corrected) | Not reported |
| 17 | MTC's at-work subtour scheduling spec: four 'eating out' terms test business subtours, and the '2 to 3 hours' term covers 1 to 4 hours | Model specification | Measured (MTC full zones, 50,000 households: 70% of at-work subtours get another schedule when the eating-out terms are corrected) | Not reported |
| 18 | Trip scheduling's default logic (`logic_version` 1) retries a tour's inbound trips without its outbound ones, so they can never be scheduled and are all forced to the window's edge after 100 attempts | Bug (default setting) | Measured (MTC full zones, 50,000 households: 11,289 trips forced, 474 with `logic_version: 2`) | Not reported |
| 19 | MTC's stop frequency counts the household's shopping and maintenance tours, then looks them up by person ID | Model specification | Measured (MTC full zones, 50,000 households: 2,735 tours get another stop frequency when corrected) | Not reported |
| 20 | ARC's trip scheduling specs: stop counts one too low, terms for a tour type that doesn't exist ('at_work'), inbound stop times checked against the outbound leg | Model specification | Measured (ARC example: 51 of 157 tours with stops get another split; 27 departures change) | Not reported |
| 21 | Random numbers: a generator reseeded per row in a Python loop; the same numbers can be worked out for all rows at once | Speed | Measured (bit for bit against `random_for_df`) | Not reported |
| 22 | skim_usage.txt: used and unused skims not separated; skims read for a fixed period also listed as unused | Diagnostics | Reproduced (MTC) | Not reported |
| 23 | Results depend on the number of processes: finding 19's lookup by person ID finds another household only if it runs in the same process, and some logsums differ in the last digits | Reproducibility | Measured (SANDAG one-zone: 1 tour's stop frequency and 2 trips change between 1 and 4 processes) | Not reported |
| 24 | Results depend on how many threads the BLAS library uses: some matrix products' last digits change with the thread count, so 1.x's results depend on the machine's cores and on its own thread setting (`--fast`) | Reproducibility | Measured (BLAS alone; MTC example in 2 processes on a 24-CPU Windows PC) | Not reported |
| 25 | A formula's random draws depend on what it calls the table (`df` or another name) | Random numbers | Measured (SANDAG annotate_persons) | Not reported |
| 26 | SANDAG two-zone: the trip matrices preprocessor prefixes every escort participants value with '_' (operator precedence); two smaller items in two-zone trip matrices and relative trip scheduling | Model specification; from reading the code | Measured (SANDAG example: all 965 escort trips) | Not reported |
| 27 | Joint tour frequency and composition writes `households_merged` back as the households table: every household gets ~110 land use and accessibility columns, which then go to the output | Bug | Measured (SANDAG example: 115 columns added to households) | Not reported |
| 28 | Disaggregate accessibility: the proto tables' `filter_rows` setting has no effect (the filtered table is thrown away) | Bug | Measured (SANDAG example: 10,488 work tours kept that SANDAG's filter matches) | Not reported |
| 29 | Trips chosen again in `trip_purpose_and_destination` keep the destination logsum of their first destination (or none); school escort trips are not set apart there | Bug | Measured (MTC 100 and SANDAG 5,000 households with `testing_fail_trip_destination`: 217 and 65 trips) | Not reported |
| 30 | SANDAG's `adjust_auto_operating_cost` scales vehicle operating costs to the target mean over each process's vehicles, so in a multiprocess run every trip's operating cost depends on the number of processes; `tour_id_temp` (a per-process counter) goes to the output | Reproducibility; model extension | Measured (SANDAG example, 5,000 households, 1 and 2 processes: every vehicle's cost ±0.18%, 12,335 trips' costs, 8,636 tour logsums, 2 trip modes) | Not reported |
| 31 | Memory-mapped skims (`MemMapSkimFactory`): the default order takes a sixth of the memory for 30% more time; the other order (`ROW_MAJOR_LAYOUT = False`) makes the run three times slower, uses as much memory as skims in memory, and its cache file takes over 30 minutes to build | Speed and memory | Measured (MTC full zones, 10,000 households, whole model; results identical) | Not reported |
| 32 | Memory-mapped skims: mapping the cache file once (1.x's own unused `JIT = False` branch) runs as fast as skims in memory with a seventh of the memory; with memory short, files by time period and zone pair keep that speed, where 1.x's order reads the file 30 times over and takes 2.2 times as long | Speed and memory | Measured (MTC full zones, 10,000 households, whole model, prototype; results identical, also on the shipped examples, two-zone and in two processes; SANDAG full scale on a 30 GB laptop: mapped once 4.8 h against 7.0 h, flipped files 1.09 h, identical, once skims looked up for every zone pair were read whole (before, accessibility alone took 3.8 h)); pull requests drafted, both ready; a third commit builds the files before a multiprocess run's workers start; a separate pull request 5, off by default, shares the skims read whole among the processes (SANDAG on the laptop: identical, no faster; 3 processes still the most that fit) | Not reported |
| 33 | Location choice logsums: the join with the persons table and the logsum preprocessor run on every sampled (chooser, destination) row at once; `explicit_chunk` reaches only the utilities after them | Memory | From reading the code; seen at SANDAG's full scale (disaggregate accessibility: 5.5 million rows at once; on a 30 GB laptop, three runs ran out of memory there); patch tested (SANDAG example: results identical, that step's memory 6.0 to 2.2 GB; with it, SANDAG's full scale runs on the laptop) | Not reported |
| 34 | `skip_failed_choices`: failed choices are put down to the wrong households (person IDs recorded as household IDs), so some failing households are never skipped and keep a made-up choice; a failure in nested-logit mode choice, or among joint tour participants, stops the run instead of skipping | Bug | Reproduced (MTC, 2,000 households, made-up rows that make some choices impossible: 43 of 112 recorded IDs not households; run stops in tour mode choice; participation stops after 5,001 rounds) | Fix drafted ([sumitbindra/activitysim#6](https://github.com/sumitbindra/activitysim/pull/6)); not reported |
| 35 | School escorting uses `np.NaN`, which NumPy 2.0 removed: it runs only where another package (pandera, in some versions) puts the name back | Bug | Reproduced (MTC extended, 287,500 households, Windows, NumPy 2.4: every worker stops in school escorting; on Linux with pandera 0.30.1 it runs) | Not reported |
| 36 | With `memory_profile` on, a single-process run that fails never exits: 1.x stops the memory profiler's process only after a run succeeds, and Python waits for that process at exit | Bug | Reproduced (MTC, 100 households, a misspelled step: error logged after 6 seconds, still running at 180; SANDAG example, which ships with the setting on: still running 1 h 42 min after its error); two-line fix tested | Not reported |
| 37 | MTC extended's trip mode choice counts every trip as escorting a school child (`len(''.split('_'))` is 1), so no trip can be drive-alone | Model specification | Reproduced (MTC extended example as shipped, 100 households: 0 drive-alone trips of 541; MTC extended's settings on the full MTC zones, 50,000 households: drive alone 0% of trips against 39.2% with the line corrected, TNC and taxi 26.5% against 6.2%) | Fix drafted ([sumitbindra/activitysim#13](https://github.com/sumitbindra/activitysim/pull/13)); not reported |
| 38 | Trip matrices of two-zone models with renumbered zones (`recode_pipeline_columns: True`): the renumbered TAZs are looked up among the original numbers, so trips are left out, often all of them | Bug | Reproduced (SANDAG two-zone example, whose settings renumber zones, and PSRC with zones renumbered: 0 of 115 matrices written; PSRC with its TAZs numbered 1 to 27: every matrix lacks the first TAZ's trips and is shifted by one row, with nothing in the log). A one-line change tested: all 115 matrices right | Not reported |
| 39 | Calibration in one process keeps the people's schedules of the run before: a scheduling step run again, with nothing changed, finds the day already full, and every later step that reads schedules is off from the second round on | Bug | Reproduced (MTC, 1,000 households: the mean non-mandatory tour lasts 2.75, 1.01, 0.53, then 0.29 hours in four runs of the same step with the same coefficients; MTC's own calibration example: 8,456 tours instead of 9,495). Two-line change tested: the same results as in several processes | Not reported |
| 40 | Two-zone models with `disable_destination_sampling`: trip destination divides by zero for TAZs without anything for a trip's purpose, and trips lose their destination | Bug | Reproduced (PSRC example, 60 households: the run stops; with explicit error terms, 18 trips end up with no destination of their own) | Not reported |

---

## 1. `mandatory_tour_frequency` crashes when a household's choice fails

**Evidence: reproduced.** MWCOG, all 29,972 households.

**What happens.** Three households (11310, 14815, 18648) get probability
zero for every alternative in `mandatory_tour_frequency`. With
`skip_failed_choices` on (the default), 1.x marks their choices as -99 and
reports them as skipped. The same step then turns choice positions into
alternative names with `model_spec.columns[choices.values]`
(`activitysim/abm/models/mandatory_tour_frequency.py`, line 136). -99 isn't
a valid position, so the run stops:
`IndexError: index -99 is out of bounds`.

The example's default 100-household sample doesn't include these
households, which is likely why it hasn't been seen.

**To reproduce:**

```bash
python asim_core/harness/run_asim1.py --example-dir activitysim/examples/prototype_mwcog --households 0 --out asim_core/work/mwcog/asim1_legacy_all
```

**Suggested change.** Drop or flag the skipped choosers before mapping
positions to names, as other steps do. Separately, why these three
households have no usable alternative may be worth a look (a data or spec
issue in the MWCOG example).

---

## 2. Tour scheduling computes the same mode choice logsums many times

**Evidence: measured; a patch was tested.**

**What happens.** Mandatory tour scheduling computes a tour mode choice
logsum for every tour × (departure period, return period, duration)
combination (`compute_tour_scheduling_logsums`, with `dedupe_alt_tdd` in
`activitysim/abm/models/util/vectorize_tour_scheduling.py`). On ARC, the
mode choice formulas never use duration, so only the (departure period,
return period) pairs give different results: 21 per tour instead of up to
273. About 13 times more logsums are computed than needed.

**Measured on ARC, 4,000 households:**

| | 1.x | 1.x with the patch |
|---|---|---|
| Mandatory tour scheduling | 44.8 s, +2,322 MB | 13.0 s, +660 MB |
| Whole run | 137 s, peak 2,929 MB | 102 s, peak 1,480 MB |

Logsums computed both ways in the same run (1,000 households): all
1,585,229 bit-for-bit identical. Complete 4,000-household runs with and
without the patch: every table and column identical.

Without the patch, 1.x ran out of memory (about 14 GB) on all 24,061 ARC
households. With it, all 34 steps finished in 347 s with a 5.8 GB peak.

**The patch** (`asim_core/harness/asim1_patches.py`, `logsum_dedupe`)
computes one logsum per (tour, departure period, return period) and joins
it back with 1.x's existing join. It applies only when there is no
`tour_departure_and_duration_segments.csv` and no file of the logsum model
mentions `duration`; otherwise it leaves 1.x alone.

**To reproduce:**

```bash
python asim_core/harness/run_asim1.py --example-dir activitysim/examples/prototype_arc --households 4000 --out asim_core/work/arc/full4000_base
```

```bash
python asim_core/harness/run_asim1.py --example-dir activitysim/examples/prototype_arc --households 4000 --patch logsum_dedupe --out asim_core/work/arc/full4000_patched
```

```bash
python asim_core/harness/compare_outputs.py asim_core/work/arc/full4000_base asim_core/work/arc/full4000_patched
```

**Suggested change.** Deduplicate logsum inputs on the columns the logsum
model actually reads, rather than on a fixed set. A general version: find
the chooser columns used by the mode choice spec and preprocessor, and
compute one logsum per distinct combination (asim_core's
`components/tour_scheduling.py` does this).

**The change, as a pull request to 1.x.** On the fork's branch
`logsum-dedupe`, one commit on ActivitySim's `main`, ready to open.
`dedupe_alt_tdd` keeps one option per (tour, departure period, return
period) when a new function, `logsums_use_duration`, finds that the
logsums can't read `duration`: `duration` in no expression or target of the
logsum spec or its preprocessor (found as `drop_unused_columns` finds a
spec's columns), not in `protect_columns`, `drop_unused_columns` on, and no
park-and-ride lot choice for the logsums. A new setting,
`SHARE_LOGSUMS_ACROSS_DURATIONS` (default on), turns it off. With tests,
docs and a change log entry. Of the shipped examples only ARC takes it:
MTC, MWCOG, SEMCOG, PSRC and SANDAG have the segments file or read
`duration`. Checked as the patch above (ARC, 4,000 households: every table
identical, all 6,360,778 logsums bit for bit; 15.6 s against 51.4 s, peak
1.4 against 2.9 GB; all households in 333 s, 5.8 GB), and ActivitySim's CI
suites pass. The description is on the branch `memmap-pr-testing`
(`memmap_pr_testing/PULL_REQUEST_3.md`).

**Also shown in asim_core**, which implements this rule generally (it
knows which columns every formula reads): on ARC at 4,000 households it
computes 81,759 logsums instead of 1,245,334, and all 6,360,778 (tour,
option) logsums are bit-for-bit identical to 1.x's
(`asim_core/tests/test_against_asim1.py`).

---

## 3. Results depend on how many rows are evaluated at once

**Evidence: measured; a one-line fix was tested.**

**What happens.** pandas evaluates Series arithmetic with NumPy, except for
arrays with more than 1,000,000 elements, where it switches to numexpr
(`pandas.core.computation.expressions`, `_MIN_ELEMENTS`). numexpr's type
rules differ from NumPy's. For example:

| Operation | Under 1M elements | Over 1M elements |
|---|---|---|
| float32 Series × 0.3 | computed in float32 | computed in float64 |
| float32 Series × int64 Series | computed in float64 | computed in float32 |

1.x evaluates `@` formulas on pandas Series. So when the number of rows
evaluated at once crosses 1M, the same formula gives slightly different
values. That number depends on the household sample, on the chunk
settings, and on how many choosers a step processes together.

**Measured** on ARC's non-mandatory tour scheduling, first round, 4,000
households (3,069,657 tour × time-option rows), with 1.x's own
`eval_interaction_utilities`:

| Comparison | Bit-identical utilities |
|---|---|
| Whole round at once (1.x's default) vs the same rows in slices of 500,000 | 264,769 of 3,069,657 (largest difference 1.7e-7) |
| Whole round with `pd.set_option("compute.use_numexpr", False)` vs slices | 3,069,657 of 3,069,657 |

Differences of 1e-7 rarely change a choice: none of ARC's 30,851
non-mandatory tours changed with all households. But results aren't
strictly independent of chunk size, and changing the sample size changes
utilities for everyone.

A related inconsistency: plain-style formulas (no `@`) go through
`pandas.eval`, which always uses numexpr. So the same arithmetic gives
different last bits depending on whether a formula is written with `@`.

**To reproduce:** compute a scheduling round's utilities with 1.x's
functions (`interaction_sample_simulate` on the round's choosers), once
whole and once in slices of rows, and compare.

**Suggested change.** Turn off numexpr for pandas' arithmetic only
(`pandas.core.computation.expressions.set_use_numexpr(False)`), so Series
arithmetic follows NumPy's rules at any size, while `pandas.eval` keeps
numexpr. Careful: pandas ties the two together (with numexpr off for
arithmetic, `pandas.eval` switches to plain pandas too, and the
`compute.use_numexpr` option does both), and plain pandas lets 8-bit
integer formulas overflow (#14); the engine for `pandas.eval` has to be kept
at numexpr explicitly (`harness/asim1_patches.py`, `no_numexpr`). Possible
cost: numexpr is multi-threaded, so very large arithmetic may be slower; not
measured.

And the change has to hold for the whole run. A model's `compute_settings`
can turn numexpr on for its step (SANDAG's ABM3 example: `use_numexpr: true`
in joint and non-mandatory tour scheduling), which 1.x does with
`pd.option_context("compute.use_numexpr", ...)`. Leaving the context sets
the option back to its previous value, `True` by default, and pandas'
callback for the option then turns numexpr on for arithmetic again: off
only through `set_use_numexpr(False)`, it stays on for the rest of the run.
On SANDAG's example with all 55,269 households, that made the
non-mandatory tour destination logsums of 53,526 of 73,799 tours differ in
the last digits (about 1e-8), and one destination, from the same step run
from its checkpoint with numexpr off. `no_numexpr` now keeps it off
whatever the option says.

**Seen on full-size zones.** MTC's full zone system (1,454 zones, 10,000
sampled households, 1.x run to tour mode choice): arrays pass 1M elements
everywhere (accessibility evaluates 1,454 × 1,454 zone pairs at once;
location and destination sampling evaluate choosers × 1,454 zones). 1.x's
accessibility differs in all 1,454 zones (up to 6e-7) from the same run
with numexpr off (first tested with `pd.set_option("compute.use_numexpr",
False)`, which has the side effect described in #14), and the location and
destination choice logsums of 4,749 students, 14,134 workers and 14,670
tours differ (about 1e-7). No choice changed. asim_core, which uses NumPy's
rules at any size, matches the numexpr-off run exactly (all 279 compared
columns); against the default run, those 36 columns differ. On the small
example data nothing reaches 1M elements, so this never shows there.

**Seen on example data too: SANDAG's disaggregate accessibility.** Its
made-up population has a household of every type in every zone, whatever
the household sample: in SANDAG's example 10,488 workers, each sampled
against 352 TAZs (3.7M rows), and 20,976 non-mandatory tours. Run
with numexpr (the default), 1.x's distance terms are computed in float64,
and every workplace and destination accessibility differs in the last
digits (about 1e-8) from the same step with numexpr off; asim_core
matches the numexpr-off run exactly (all three tables). The households
inherit these accessibilities (up to 3.4e-7 apart between the two 1.x
runs, 5,000 households); in this example no choice changed: the final
persons, tours, trips and vehicles are identical.

**Seen on a region's own model** (about 1,800 zones, 10,000 households, one
process, sharrow off). Accessibility evaluates every zone pair at once (3.4
million rows), so a formula such as `exp(_auPkTime * dispersion)` (a float32
skim time times a constant) is computed in float64 by 1.x and in float32 by
NumPy's rules: the decay of one zone pair differs by 6e-8 (relative), the
accessibility columns by up to 1.4e-6, and the logsums that read them by
about 1e-7. A recomputation from the skims with float32 times and float64
arithmetic after them gives 1.x's values to every digit. The same 1.x model
run in two processes doesn't match its one-process run either; one reason is
that splitting the households changes which tables pass 1M rows (#23).

**asim_core's choice: NumPy's rules at any size.** asim_core doesn't copy
this switch. It would make asim_core's results depend on the household
sample, the number of processes and, to match 1.x, 1.x's chunk settings,
for differences in the 7th or 8th significant digit. So asim_core gives the
same values whatever its batch size or number of processes, and exactness
against 1.x is checked with the switch off in 1.x
(`asim_core/harness/run_asim1.py --patch no_numexpr`, one process).
Against 1.x as it runs by default, compare statistically: values differ in
the last digits, and a near tie can occasionally go the other way. Runs with
sharrow on differ from both anyway (it computes in float32).

**A second way chunking changes results: the padding width.** When the
alternatives differ per chooser (sampled destinations, a tour's departure
options), `interaction_sample_simulate` pads every chooser's utilities to
the widest chooser *in the chunk* with -999 before adding up the
exponentials (`max_sample_count`). The padding adds zeros, but NumPy adds
each row in pairs, so the row's length changes how the sum is rounded.
With a different chunk size, a chooser gets a different width, and its
logsum and probabilities can change in the last bits.

**Measured** with asim_core, which reproduces 1.x's arithmetic exactly:
padding each batch of 3,000 rows to its own widest chooser, instead of the
whole segment's, changed 12 of 8,212 MTC school location logsums (by up to
3.6e-15). asim_core now pads to the widest chooser of the segment (1.x's
unchunked call), so its results don't depend on its batch size.

**Suggested change.** Pad to a width that doesn't depend on the chunk:
the sample size for destination choice, the number of alternatives for
scheduling.

---

## 4. Tour mode choice's choice draw reuses random numbers already used

**Evidence: measured.**

**What happens.** MTC's and MWCOG's tour mode choice preprocessors draw
six lognormal wait times per tour (`rng.lognormal_for_df`). 1.x draws all
six with `normal_for_df(..., size=6)` (`activitysim/core/random.py`), then
moves each tour's random stream position on by 6. But NumPy's legacy
normal generator (polar method) uses two uniform numbers per pair of
normals and throws pairs away about 21% of the time, so six normals use 6,
8, 10, ... uniform numbers. The mode choice draw that follows takes the
7th uniform number of the stream, which has often already been used to
make a wait time.

Measured over 100,000 random seeds: **in 51.4% of rows the choice draw is
a uniform number the wait-time draws already used** (theory:
1 − (π/4)³ ≈ 51.6%).

**Also in mandatory tour scheduling.** The same preprocessor runs inside
the scheduling logsums (MTC, MWCOG), once per tour, before the scheduling
choice draw; that draw then has the same overlap.

**Effect today:** none in these examples, because their wait-time
standard deviations are all zero, so the wait times don't depend on the
draws. In a model with non-zero standard deviations, a tour's wait time and
its mode choice draw (or its scheduling draw) would be correlated.

**Suggested change.** Move the stream position by the number of uniform
numbers actually used; or make each normal from exactly one uniform
(inverse normal CDF); or draw wait times from a separate channel.

---

## 5. Building every tour × time option at once uses gigabytes

**Evidence: measured.**

**What happens.** With default settings, tour scheduling builds one round's
whole table of tour × departure-return options at once
(`tdd_interaction_dataset`, then `interaction_sample_simulate`). On ARC
with all households, non-mandatory scheduling's first round is 18.6
million rows; the step needs **+5.2 GB** (151 s, measured in a fresh
process from 1.x's saved state).

Processing the same rounds in batches of at most 1M rows (each tour's rows
depend only on its own person's timetable) gives identical results with
**+144 MB** (37.5 s), as asim_core shows.

1.x has an `explicit_chunk` setting that should do something similar.
Whether it gives the same saving wasn't tested. Note that because of
finding 3, chunking currently changes 1.x's results in the last bits.

**Suggested change.** Batch scheduling rounds by default (after fixing
finding 3, so batching doesn't change results).

---

## 6. Numba functions are compiled again in every run

**Evidence: measured.**

**What happens.** 1.x's Numba functions (the timetable functions in
`activitysim/core/timetable.py`, `choice_maker` in `choosing.py`,
accessibility's accumulator) use `@nb.njit` without `cache=True`, so
they're compiled in every run, and in every worker process of a
multiprocess run. On MTC, the first scheduling step in a fresh process
took 5.8 s with compiling and 1.9 s without. The timetable functions
alone compile in about 4 s. The compiled code also depends on argument
types and array layout (e.g. a timetable read from a saved run is
column-major), so a function can be compiled more than once per run.

**Suggested change.** `@nb.njit(cache=True)` where possible (check how the
cache folder behaves on read-only installs and shared file systems).

---

## 7. Time-of-day skim lookups call Python once per row: a third of tour mode choice's time, and of destination choice's on full MTC

**Evidence: measured** (Python's profiler, MTC, legacy engine).

**What happens.** Tour mode choice's formulas look up time-of-day skims
(`odt_skims['SOV_TIME']`, ...) 2,853 times on MTC. Each lookup maps every
row's period label to a skim with `np.vectorize(dict.get)`
(`Skim3dWrapper` → `SkimDict.lookup_3d`,
`activitysim/core/skim_dictionary.py`) and builds a new pandas Series.
Under the profiler these lookups took 2.8 s of the step's 8.0 s;
`np.vectorize` alone took 0.56 s. Overall, evaluating the formulas one by
one as pandas operations is about 60% of the step.

**On full MTC** (1,475 zones, 826 skims, 50,000 households, shipped
settings), Python's profiler on 1.x's `main`: `np.vectorize(dict.get)` was
37.5 s of workplace location's 96 s, all in time-of-day skim lookups (10.3 s
of it turning the categorical period column into Python strings), and
77.5 s of trip destination's 248 s: 58 s in skim lookups and 19 s in its
size terms (`DataFrameMatrix.get` maps each row's purpose to a column the
same way).

**Suggested change.** Map period labels to skim positions once per set of
choosers (e.g. categorical codes) and reuse them for every lookup.

**The change, as a pull request to 1.x.** A smaller step than the
suggestion: on the fork's branch `skim-label-lookups`, one commit on
ActivitySim's `main`, ready to open. A new function, `map_with_dict`, looks
up each distinct label once (`pd.factorize`; a categorical column through
its codes) and spreads the results back, giving the same array and dtype
as `np.vectorize(mapping.get)`; empty input, missing values and unknown
labels go to `np.vectorize` as before. `SkimDict.lookup_3d` (so
`MazSkimDict` too), `DataFrameMatrix.get` and `get_cols` use it. With tests
and a change log entry. On full MTC at 50,000 households the whole model
took 454 s against 658 s (trip destination 119 s against 185 s, workplace
location 50 s against 89 s, mandatory tour scheduling 54 s against 85 s),
every table, `final_*.csv` and trip matrix identical, memory unchanged; the
shipped examples (MTC in one process and two, ARC, SEMCOG, MWCOG, MTC
extended) identical and 4 to 17% faster; ActivitySim's CI suites pass. The
description is on the branch `memmap-pr-testing`
(`memmap_pr_testing/PULL_REQUEST_4.md`). On the Windows laptop
(`labels_windows_check.py`): the skim tests passed, and MTC (one process
and two), ARC and SEMCOG were identical to `main`. SANDAG at full scale on the
laptop (10,000 households, flipped skims), merged with pull requests 1 to 3:
identical, and the steps took 3,511 s against 3,879 s with pull request 2
alone (9%; trip destination 400 s against 432 s, disaggregate accessibility
2,167 s against 2,473 s), while steps without time-of-day lookups took the
same time. Not changed: sharrow's lookups
(`skim_dataset.py`), which do the same once per table. What is left of the
suggestion: trip destination still spends about 13 s turning origin and
destination zones into positions again for each skim.

---

## 8. Tours of a type with no spec segment are silently left unscheduled

**Evidence: from reading the code** (not seen in the example models).

**What happens.** With `TOUR_SPEC_SEGMENTS` (e.g. MWCOG's non-mandatory
scheduling), `vectorize_tour_scheduling` schedules only tours whose
`tour_type` is listed. Tours of any other type get no choice, and nothing
checks that every tour was scheduled. `assign_in_place` then leaves their
start and end empty, and later steps receive tours without times.

**Suggested change.** Check after scheduling that every chooser has a
choice, and name the unlisted tour types if not.

---

## 9. Smaller items

From reading the code; low priority.

- **Preprocessor results can't overwrite with a missing value.**
  `assign_in_place` updates existing columns with `DataFrame.update`, which
  skips missing values. A preprocessor row that recomputes an existing
  column keeps the old value wherever the new one is missing.
- **`reindex_i` returns 8-bit integers by default**
  (`activitysim/core/util.py`). Counts above 127 would not fit.
- **Tour mode choice re-reads its spec, coefficients and coefficient
  template for every segment** (`run_tour_mode_choice_simulate`). Measured
  at about 2% of the step on MTC.
- **A per-segment `ALTS_PREPROCESSOR` is skipped when there are no
  logsums.** Tour scheduling looks it up by the logsum purpose
  (`_schedule_tours`, marked "FIXME this is not always right" in the
  code), which is empty without `LOGSUM_SETTINGS`, so the preprocessor
  silently doesn't run. The examples all have logsums, so it doesn't
  affect them.
- **A per-segment `ALTS_PREPROCESSOR`'s columns carry over to later
  segments.** `_schedule_tours` assigns the preprocessed options back to
  `alts` inside the loop over tour segments, so a segment without a
  preprocessor of its own gets the columns of those run before it. SANDAG
  relies on this: only `work` has one, and the `school` and `univ` specs
  read its `departureRefBin_school`. If a round of tours had school tours
  but no work tours (an empty segment is skipped before its preprocessor
  runs), the school segment would fail with a KeyError. asim_core does the
  same as 1.x.
- **Non-mandatory tour destination puts the school escort tours back by
  position.** It sets school escorting's pure escort tours aside (their
  destination is the school), chooses the others, then puts the two back
  together with `pd.concat([pure_escort_tours, others]).set_index(index)`:
  `set_index` gives the rows the original tour IDs in order, it doesn't
  reorder them. That is right only while the escort tours come first among
  the non-mandatory tours, which they do today (school escorting adds them
  before non-mandatory tour frequency adds the others). Run in another
  order, tours would get each other's destinations without an error.
  asim_core keeps the escort tours' destinations by tour ID.
- **With school escorting, trip purpose turns `purpose` and
  `primary_purpose` into plain text.** It sets the escort trips aside,
  models the others (adding 'home' to their primary purpose's categories),
  then puts the two parts back together with `pd.concat`. The parts'
  categories differ, so both columns come back as text, not categoricals.
  Harmless; asim_core gives the same types.
- **A quoted comment line in ARC's `destination_choice_size_terms.csv`
  is read as a size term row.** The line starts with `"#ctramp ...`, in
  quotes, so `read_csv(comment="#")` doesn't skip it: the table gets a
  row with an empty segment and all-zero terms. Harmless today (no model
  selects it), but it would surprise a check that every segment has a
  positive size.
- **At-work subtour mode choice loses `household_id`.** It merges the
  subtours with `persons_merged` with pandas' default suffixes, so a column
  both have (`household_id`) becomes `household_id_x` and `household_id_y`;
  tour mode choice merges the same tables with `suffixes=("", "_r")` and
  keeps the tour's. Harmless today (the spec doesn't use it), but the same
  spec can read a column in one step and fail in the other.
- **Trip destination's sample spec and its spec disagree on one term.**
  MTC's "stop proximity to home (inbound)" uses the distance from the
  trip's origin to the stop in `trip_destination_sample.csv` but from the
  stop to the leg's destination (home, inbound) in `trip_destination.csv`.
  It only changes which zones are sampled for work tours' inbound stops.
- **Trip departure choice sets `MAX_TOUR_ID` on the step function, not the
  module** (`trip_departure_choice.MAX_TOUR_ID = ...`), so tour leg IDs
  always use 10**9. Harmless until a tour ID passes 10**9, when outbound and
  inbound legs of different tours would share IDs (and random streams).
- **Every run's log has an ERROR that isn't one.** Making at-work subtours'
  IDs logs `ERROR - parent_tour_num.dtype: int8` (`canonical_ids.py`)
  whenever the parent tour number isn't 64-bit, which it never is, then
  converts it and carries on. A real error is easy to miss among them.

---

## 10. Bad input data runs silently

**Evidence: reproduced** (MTC, 2,000 households, first 17 steps).

**What happens.** The employment columns of one zone (zone 8) were made
negative, as a paste with a flipped sign would. 1.x ran all 17 steps with
no error and no warning about it, and the results changed across the
model:

| | Clean data | Negative employment in zone 8 |
|---|---|---|
| Zones whose accessibility changed | | 25 of 25 |
| Workers with a workplace in zone 8 | 25 | 0 |
| Workers whose workplace changed | | 1,620 of 1,779 |
| Households whose car ownership changed | | 119 of 2,000 |
| Non-mandatory tours to zone 8 | 49 | 5 |

1.x has an optional `input_checker` step (pandera classes written in
Python per region, in a `data_model` folder), but the MTC, MWCOG and ARC
examples don't turn it on, and its row-by-row Pydantic option is marked as
still in development.

**To reproduce:** copy `activitysim/examples/prototype_mtc`, negate the
employment columns of `TAZ` 8 in `data/land_use.csv`, and run both copies
with `run_asim1.py --households 2000 --stop-after non_mandatory_tour_destination`.

**Suggested change.** Basic input checks by default: non-negative
employment and sizes, valid zone references, unique IDs, household size
matching persons. Also checks derived from how models use columns (size
terms can't be negative, log inputs must be positive), all reported before
the first step.

Measured since: asim_core's column-at-a-time checks (NumPy) read and
check 2.4 million households and 6.7 million persons in 2.1 s and 2.8 GB
at peak; reading the same files with pandas, as 1.x does, takes 8.2 s and
4.0 GB without any checks.
So checks by default need not slow a run down.

---

## 11. Numbers in CSV files are read inexactly

**Evidence: measured** (all three examples; inputs and configs).

**What happens.** 1.x reads CSV files with `pandas.read_csv` and its
default float parser, which is fast but not exact: it keeps about 16
significant digits and doesn't round the last one correctly. Reading
with `float_precision="round_trip"` gives the closest float to the text
(the same value as Python's `float()` and PyArrow).

| Example | File | Numbers | Read differently | Largest difference |
|---|---|---|---|---|
| MTC | land_use.csv | 250 | 22 | 1 unit in the last place |
| MTC | config CSVs (9 files) | 31,377 | 29 | 1 unit in the last place |
| MWCOG | land use | 265 | 9 | 6 units in the last place |
| MWCOG | config CSVs (4 files) | 181,687 | 9,488 | 7,214 units in the last place (relative 1e-12) |
| ARC | households.csv (`hhincAdj`) | 24,061 | 364 | 1 unit in the last place |

For example, MWCOG's `trip_scheduling_probs_purpose_stops.csv` has
`0.00010113064033479776`, read as `0.0001011306403347`. The MWCOG
files affected include `tour_mode_choice_coeffs.csv` (42 coefficients)
and `trip_mode_choice_coefficients.csv` (34).

The differences are tiny, but they mean 1.x's results depend on which
CSV parser reads the files, and any other tool (PyArrow, Polars, a
database) reading the same inputs starts from slightly different numbers.

**To reproduce:** compare `pd.read_csv(f)` with
`pd.read_csv(f, float_precision="round_trip")` column by column.

**Suggested change.** Pass `float_precision="round_trip"` wherever 1.x
reads CSV (inputs, specs, coefficients, probability tables). Results
would change in the last bits once, on adoption.

---

## 12. ARC's CBD and urban destination terms never change a choice

**Evidence: reproduced** (ARC, all 24,061 households, 30,851 non-mandatory tours).

**What happens.** `prototype_arc/configs/non_mandatory_tour_destination.csv`
has two terms meant to describe the candidate destination:

```
CBD area type,@df['is_CBD'],0,0,0,coef_shopping_cbd,coef_eatout_cbd,coef_othmaint_cbd,coef_social_cbd,0
Urban high area type,@df['is_urban'],0,0,0,coef_shopping_urban,...
```

The rows this spec sees hold the sampled zone (`alt_dest`), its sampling
probability and logsum, plus the tour's own columns: the tour, the person,
the household and the *home* zone. Land use columns of the candidate zone
are not there. `is_CBD` and `is_urban` exist on the persons table
(`annotate_persons_after_hh.csv`: the household's home zone area type), so
`df['is_CBD']` silently reads the person's home zone. That value is the
same for every candidate zone of a tour, so it adds the same amount to
every alternative's utility and cancels out of the choice.

Setting the nine CBD and urban coefficients to zero (asim_core, ARC
saved state of all households): **every tour gets the same destination**;
only the destination logsums of 7,056 tours change (by up to 0.714, the
urban coefficient for social tours). The coefficients (e.g. −0.57 for
shopping in the CBD) suggest a destination effect was intended.

Found while converting the models to asim_core's model files, where every
column is written with its table: the converted term reads
`person.is_CBD`, which makes the problem visible.

**To reproduce:** run non-mandatory tour destination twice on the same
saved state, once with those coefficients set to 0, and compare the
destinations (or, in 1.x, add a column test: the term's value is constant
within each tour).

**Suggested change.** In the example: use the destination zone's land use
(e.g. a size-term-like column joined to the alternatives, or a skim-based
measure). In 1.x: warn when an interaction term doesn't vary across a
chooser's alternatives, and/or make the alternatives' columns and the
chooser's columns distinguishable in formulas.

---

## 13. With zones renumbered, the skims' zone lookup is not used or checked

**Evidence: from reading the code** (not reproduced; none of the three
examples has a lookup out of order).

**What happens.** With `recode_pipeline_columns: True` and
`recode_columns: {zone_id: zero-based}` (as in MTC), 1.x renumbers the land
use zones 0, 1, 2, ... in ascending order of their original numbers
(`core/input.py`) and sets `offset_preprocessing`. The skim lookup then uses
a fixed offset of 0 (`core/los.py`, `_override_offset_int = 0`), and
`OffsetMapper.set_offset_int` drops any zone list read from the OMX file's
lookup (`core/skim_dictionary.py`). So zone i is always read from skim row
i. If the OMX file's lookup lists zones in another order (or with zones
missing), every zone reads another zone's skims, with no error: the only
check compares the number of zones (`los.py`, and only for `land_use_taz`).

Without renumbering the lookup is used, in any order. Without renumbering
and without a lookup, zone z is read from row z − 1 ("assume this is a
one-based skim map").

**Found while** checking that asim_core finds skim rows the way 1.x does
(asim_core had the no-lookup case off by one; fixed). asim_core now checks
before the run: with renumbered zones and a lookup, the lookup must list
the zones in ascending order (error otherwise, naming the zones affected);
without a lookup, original zone numbers must be within 1 to the number of
skim zones (error), and renumbered zones with gaps get a warning that the
row order can't be checked.

**To reproduce:** reorder the rows and columns of a small example's skims
and their lookup consistently (the same skims, listed in another order),
then run with renumbering on: results change.

**Suggested change.** When renumbering, map the original zone numbers
through the OMX lookup if there is one (or at least check that it matches
the renumbering, and stop if not).

---

## 14. 8-bit integer formulas can overflow, depending on how they are evaluated

**Evidence: reproduced** (MTC full zones, 50,000 households, one person).

**What happens.** Some columns are 8-bit integers (values up to 127), such
as a person's count of non-mandatory tours and a tour option's start hour.
MTC's non-mandatory scheduling has the plain-style formula
`num_non_escort_tours * start`. 1.x evaluates plain-style formulas with
`pandas.eval`; with numexpr (installed with 1.x, through sharrow) the
integers are widened first, so 7 tours × start 22 = 154. Without numexpr
(not installed, or turned off with pandas' `compute.use_numexpr` option) the
product stays 8-bit and wraps around: 7 × 22 = −102. One person in 50,000
households has 7 non-mandatory tours; the term's coefficient (0.039) then
adds −4.0 instead of +6.0 to the late options of their first tour, which
changes its departure and, through the timetable, their six later tours.

Formulas written with `@` are evaluated with NumPy, which never widens
8-bit integers: the same product written as `@df.num_non_escort_tours *
df.start` would overflow in every 1.x run. (Not checked whether any of the
examples' `@` formulas do.)

**Found while** running asim_core against 1.x with numexpr turned off for
arithmetic (#3): the first version of that patch used pandas' option, which
also switched `pandas.eval` off numexpr. asim_core matches 1.x as installed
(154).

A model can switch numexpr off without meaning to. The data model of MTC's
extended example makes pandera load dask's dataframes when `input_checker`
reads a table, and dask sets `compute.use_numexpr` to False as it loads. So
after that step the formulas are evaluated without numexpr, and before it
with. In a run resumed after `input_checker` nothing loads dask, so the same
model gives other values (seen in asim_core, which runs the same checker file:
one tour in 3,143 with 1,500 households).

**To reproduce:** `pd.eval("a * b")` with `a`, `b` 8-bit Series of 7 and
22, with and without `pd.set_option("compute.use_numexpr", False)`.

**Suggested change.** Widen 8-bit integer columns before formulas use them
(or keep counts and hours in at least 16 bits), so results don't depend on
the evaluation engine.

---

## 15. CDAP ranks children by person type, not youngest first

**Evidence: measured** (MTC full zones; asim_core's rank code, shown
identical to 1.x's, with the run's own random draws).

**What happens.** CDAP chooses the day patterns of at most five members of
a household jointly; others get a pattern drawn from fixed proportions by
person type, without regard to the household. `assign_cdap_rank`
(`abm/models/util/cdap.py`) decides who the five are. Its comments, quoting
CTRAMP's `reOrderPersonsForCdap`, say: up to two workers, "preferring full
over part, older over younger", then up to three children, "preferring
youngest". The code sorts workers and children by person type only:

```python
children = persons.loc[persons[_ptype_].isin(person_type_map["CHILD"]), [_hh_id_, _ptype_, _age_]]
    .sort_values(by=[_hh_id_, _ptype_], ascending=[True, True]).groupby(_hh_id_).head(3)
```

With MTC's person types (6 driving-age child, 7 school child, 8 preschool)
ascending order puts driving-age children first and preschoolers last: the
opposite of youngest first. Age is selected but not used. Workers of the
same type are taken in table order, not by age.

**How much.** In households of six or more:

| MTC full zones | Persons outside the joint choice | of them children | of them preschoolers | Households where the 3 children differ from youngest-first |
|---|---|---|---|---|
| 5,000 households (example data) | 315 | 54 | 42 | 40 |
| 10,000 households | 1,310 | 222 | 119 | 202 |
| 50,000 households | 6,445 | 1,105 | 616 | 938 |

A preschooler's pattern depends strongly on the household (someone has to
stay home with them, CDAP's interaction terms model exactly that); drawn
from fixed proportions it is not coordinated with anyone.

**Found while** porting CDAP to asim_core (it reproduces 1.x's ranks
exactly, as it must to match 1.x).

**Suggested change.** Either sort children by age (and workers by person
type, then age descending), as documented, or change the comments to say
what the code does. A model change: results change for the affected
households.

---

## 16. Specs test tour types that don't exist ('eat', 'disc', 'maint')

**Evidence: measured** (MTC full zones, 50,000 households; the same steps
run in asim_core from 1.x's saved state, with the specs as shipped and
corrected, the same random numbers).

**What happens.** The joint tour types in all three examples are
`shopping`, `othmaint`, `eatout`, `social` and `othdiscr`
(`joint_tour_frequency_alternatives.csv`). But:

- `joint_tour_composition.csv`: `tour_type=='eat'` and `tour_type=='disc'`
  (4 coefficients, e.g. eating out −0.97 for children-only parties,
  discretionary +0.76 for adults-only);
- `joint_tour_participation_annotate_participants_preprocessor.csv`:
  `tour_type_is_eat` and `tour_type_is_disc` the same way, used in 10
  participation terms (each person type on eating out and discretionary
  tours);
- `non_mandatory_tour_frequency_annotate_persons_preprocessor.csv`:
  `num_hh_joint_maint_tours` counts tours of type `'maint'`, so it is
  always 0, though the spec gives it −1.35 for school-age children.

None of these terms can ever apply, and nothing reports it: comparing a
column with a value it never takes is valid. The same files are in MTC,
MWCOG and ARC.

**How much** (joint tours, as shipped against corrected):

| Joint tours | Tours | Children-only parties | Mixed parties |
|---|---|---|---|
| discretionary (othdiscr) | 979 | 12.2% → 16.1% | 54.3% → 49.6% |
| eating out | 446 | 4.0% → 3.8% | 36.1% → 35.4% |

53 of 3,068 joint tours (1.7%) get another party type; 8,092 participants
become 8,066.

**Found while** porting these steps to asim_core (which reproduces 1.x's
results, so it reproduces this too).

**Suggested change.** Use the tour type names of the alternatives files;
and a check, when a model loads, that each value a spec compares a category
column with is one of the column's categories (asim_core could do this in
its input checks).

---

## 17. At-work subtour scheduling: 'eating out' terms test business subtours (MTC)

**Evidence: measured** (MTC full zones, 50,000 households; asim_core's
`atwork_subtour_scheduling`, which matches 1.x exactly, run from 1.x's
saved state with the spec as shipped and corrected, the same random
numbers).

**What happens.** In MTC's `tour_scheduling_atwork.csv` (the at-work
subtour types are `eat`, `business` and `maint`):

- four terms labelled for eating out test business subtours:
  `util_dummy_for_eating_out_purpose_and_duration_of_1_hour`,
  `..._departure_at_11`, `..._departure_at_12` and `..._departure_at_13`
  are all `(tour_type == 'business') & ...`, with coefficients 0.40, 1.51,
  2.72 and 2.12 (the row before them, labelled business, also tests
  business);
- `util_duration_of_2_to_3_hours` is `(duration >= 1) and (duration <= 4)`,
  so it also applies to 1-hour subtours, whose own term is the reference
  (coefficient fixed at 0), and to 4-hour ones, which the 4-to-5-hours term
  covers too.

MWCOG's and ARC's at-work scheduling specs are different files and test
`'eat'` for their eating-out terms.

**How much** (15,100 at-work subtours):

| Corrected | Subtours with another schedule | Effect |
|---|---|---|
| eating-out terms test `'eat'` | 10,648 (70%) | eat subtours departing in hour 11, 12 or 13: 53% → 91%; business subtours: 85% → 46% |
| 2-to-3-hours term tests 2 to 3 hours | 8,240 (55%) | subtours returning in the hour they left: 53% → 33%; one hour later: 21% → 49% |

As shipped, business subtours get the lunchtime departures and eat
subtours don't.

**Found while** porting these steps to asim_core (which reproduces 1.x's
results, so it reproduces this too).

**Suggested change.** `tour_type == 'eat'` in the four eating-out terms and
`(duration >= 2) and (duration <= 3)` in the 2-to-3-hours term, after
checking against the model's estimation (the labels and coefficients
suggest these were meant; the CTRAMP original wasn't available here).

---

## 18. Trip scheduling's default logic leaves retried inbound trips unschedulable

**Evidence: measured** (MTC full zones, 50,000 households; asim_core's
`trip_scheduling`, which matches 1.x exactly, run from 1.x's saved state
with `logic_version` 1 and 2, the same random numbers).

**What happens.** Trip scheduling draws each intermediate trip's departure
within a window; a trip can fail (its draw lands on the probability left
outside the window), and the trips of the direction where one failed are
scheduled again, up to `MAX_ITERATIONS` (MTC: 100). An inbound trip may not
leave before the tour's last outbound departure: `update_tour_earliest`
sets its earliest period to the largest outbound departure of its tour
among the trips being scheduled. When only a tour's inbound trips are
retried, its outbound trips aren't among them, so that largest departure is
missing and, with `logic_version` 1, the inbound trips' earliest period
becomes missing too. No period is then inside their window: they fail on
every attempt and, on the last, are all given the window's edge
(`choose_most_initial`). `logic_version` 2 keeps the earliest period when
the outbound departure is missing. 1.x uses version 1 unless the settings
say otherwise (it warns that the default may change); none of the examples
sets it.

**How much** (442,682 trips):

| | Trips given the window's edge after 100 attempts | Trips with another departure |
|---|---|---|
| `logic_version: 1` (default) | 11,289 (2.6%) | |
| `logic_version: 2` | 474 | 3,896 |

**Suggested change.** Make `logic_version: 2` the default, or set it in
the examples.

**Two more effects** (measured later with asim_core, which matches 1.x):

- **Most of the step's retry time goes to these trips.** They stay in every
  attempt until the last: about 70% of the trips in each retry (SANDAG
  one-zone: about 9,900 of 14,500; full MTC at 50,000 households: about
  11,300 of 16,300), drawn for and failing every time.
- **Whether they can be scheduled depends on other tours.** The earliest
  period is only reset when the attempt has some outbound trips
  (`run_trip_scheduling` calls `update_tour_earliest` only then). Once no
  tour's outbound trips are left to retry, the same inbound trips keep their
  usual window and can be scheduled. So a trip's outcome depends on whether
  some other tour's outbound trips are still failing. In the examples there
  are always some until the last attempt, so the trips end at their
  window's edge; in a small run there may not be.

asim_core reproduces both, and with its `trip_retries` seam (the default)
these trips sit out the attempts they are certain to fail, their random
streams moved on by the draws they skip, so its departures are still 1.x's.

---

## 19. MTC stop frequency: household tour counts looked up by person ID

**Evidence: measured** (MTC full zones, 50,000 households; asim_core's
`stop_frequency`, which matches 1.x exactly, with the preprocessor as
shipped and corrected, the same random numbers).

**What happens.** In `stop_frequency_annotate_tours_preprocessor.csv`:

```
num_hh_shop_tours  = reindex_i(df[df.tour_type==SHOP_TOUR].groupby('household_id').size(), df.person_id)
num_hh_maint_tours = reindex_i(df[df.tour_type==MAINT_TOUR].groupby('household_id').size(), df.person_id)
```

The counts are per household but looked up with the tour's person ID: each
tour gets the count of whichever household happens to have its person's ID
as household ID. The work, shopping and maintenance specs use them with
nonzero coefficients.

**How much** (175,579 tours): 2,735 tours get another stop frequency when
the lookup uses `df.household_id` (shopping tours: 1,731 of 20,709, 8.4%;
work: 648; maintenance: 356); 1,335 fewer trips (442,682 → 441,347).

**Suggested change.** `df.household_id` in both rows.

---

## 20. ARC's trip scheduling specs

**Evidence: measured** (ARC example, all households; asim_core's
`trip_scheduling_choice` and `trip_departure_choice`, which match 1.x
exactly, with the files as shipped and corrected, the same random numbers).

**What happens.**

- **Stop counts one too low.** `trip_scheduling_choice_preprocessor.csv`
  counts each leg's stops of a purpose as
  `(trips.query(...).groupby('tour_id').size() - 1)`. The `- 1` takes off a
  direction's last trip, which only has the purpose on an outbound leg whose
  tour has that primary purpose: a shopping tour's one work stop counts 0,
  and every inbound count (the last inbound trip goes home) is one short.
  Correcting it (counting the trips before the last) changes the counts of
  144 of 331 tours, and the leg split of 51 of the 157 tours with stops.
- **A tour type that doesn't exist.** Four calibration terms in
  `trip_scheduling_choice.csv` test `tour_type == 'at_work'`; at-work
  subtours have tour types `eat`, `business` and `maint` (tour category
  `atwork`). Testing the category instead changes 4 tours' splits.
- **Inbound stop times checked against the outbound leg.** The first term of
  `trip_departure_choice.csv` ("alternative is invalid if stop time is
  greater than leg time") compares with `outbound_duration` for both
  columns; for inbound legs that makes some feasible stop times invalid
  (-999). Checking inbound legs against `inbound_duration` changes 27 of 915
  trips' departures.

**Suggested change.** Count the stops (trips before a direction's last)
without `- 1`; test the tour category for at-work subtours; split the first
departure term by direction.

---

## 21. Random numbers: reseeded row by row, though all rows can be done at once

**Evidence: measured** (1.x's `SimpleChannel.random_for_df` against
asim_core's `vectorized` draws, a million rows).

**What happens.** Every step's draws reseed NumPy's `RandomState` for each
row in a Python loop (`activitysim/core/random.py`, `_generators_for_df`):
2.42 s for a million rows, one draw each. In simple choice steps this is
most of the step's time (78 to 90% in asim_core's ports of free parking,
auto ownership and MWCOG's person steps, which otherwise do what 1.x does).

**Suggested change.** A freshly seeded Mersenne Twister's first 113 doubles
depend only on seeding words 0 to 2k and 397 to 396 + 2k (k doubles) and
one pass of the twist. The seeding recurrence, that pass, tempering and
`random_sample`'s double assembly can run for all rows at once in NumPy
(about 40 lines; `asim_core/src/asim_core/random.py`, `_first_doubles`),
with rows past 113 draws left on the loop. Same numbers, bit for bit (a
million rows compared); 0.26 s instead of 2.42 s. Results are unchanged, so
no model output moves.

---

## 22. skim_usage.txt: used and unused skims not told apart

**Evidence: reproduced** (MTC, `asim_core/work/asim1_legacy/skim_usage.txt`).

**What happens.** `track_skim_usage` (`activitysim/core/steps/output.py`)
prints one header, then the skims looked up, then the skim file's names
not looked up, with nothing between the two lists; each list is in Python
set order, which changes from run to run. So the file can't tell a reader
which skims are unused. Also, the comparison is made between the file's
names (`WLK_TRN_WLK_XWAIT`) and the lookups, which for a fixed period are
(name, period) tuples (`skim_dictionary.py`: `lookup` records the key it
was given, `lookup_3d` the name): MTC's file lists
`('WLK_TRN_WLK_XWAIT', 'MD')`, `'PM'`, `'AM'` as used and
`WLK_TRN_WLK_XWAIT` again, as not used. With `resume_after`, only lookups
after the resume are recorded (1.x's own FIXME).

**Why it matters: SANDAG.** In ActivitySim's SANDAG ABM3 example (two-zone,
100 households, legacy engine), `skim_usage.txt` lists all 353 skims in the
skim files, so the file reads as if every skim were needed. Wrapping
`SkimDict.lookup` and `lookup_3d` to record every key asked for shows 215
skims looked up, exactly the 215 the model's formula files name; the other
138 (686 of 1,755 matrices, 67 of 172 GB at full scale: truck skims,
several transit access and egress fields, toll and HOV distances) are
never read by the resident model. 1.x loads all 172 GB into memory all the
same, and this diagnostic, meant to "detect loading of un-needed skims"
(its docstring), hides them. (They may still be read by SANDAG's other
models, which share the skim files.)

**Suggested change.** Print a second header before the unused skims, sort
both lists, and compare names with names (a tuple's first item).

---

## 23. Results depend on the number of processes

**Evidence: measured** (SANDAG one-zone, 48,769 households; MTC example,
5,000 households). 1.x run in 4 processes (SANDAG, settings as MTC's
`configs_mp`) and in 2 (MTC's own `configs_mp`), against 1.x in one process.
asim_core reproduces both exactly: run as 1.x's multiprocess settings say,
every output file is 1.x's multiprocess run's (SANDAG 16 of 16, MTC 39 of
39, in 1.x's row order); in one process, 1.x's one-process run's.

**What happens.** 1.x's multiprocessing is meant to leave each household's
results unchanged: households are split among processes, and every row's
random numbers come from its own stream. Two things break that:

- **Finding 19's lookup by person ID.** A tour gets the shopping and
  maintenance tour counts of the household whose ID equals its person's ID.
  In one process that household is there; in 4 processes it is often in
  another process, and the lookup finds nothing. SANDAG, tour 1079856
  (household 10239, in process 1; household 26337, its person's ID, in
  process 3): its stop frequency is 0out_3in in one process and 1out_0in in
  4, so 2 trips fewer, with their own destinations and modes.
- **The last digits of some logsums depend on which rows are computed
  together.** MTC example, 2 processes: 8 school location logsums; SANDAG,
  3 processes: 30 tour destination logsums; 4 processes: 15 joint tour
  destination logsums (largest difference 5e-15). One source is the matrix
  product for utilities: the BLAS library computes small products (up to
  about 100 rows, depending on the shape) another way, and the last bits
  change (measured). It isn't the only one: with asim_core's fixed-order sum
  (`utilities: accumulate`) the SANDAG joint tour differences remain. Not
  traced further yet.
- **pandas' switch to numexpr above 1M rows (#3).** Splitting the
  households changes how many rows a step evaluates at once, so a table that
  passes 1M rows in one process may not in two: its `@` formulas then give
  different last digits. Seen on a region's model at 10,000 households,
  where 1.x's one- and two-process runs differ. asim_core doesn't copy this
  one (see #3), so its results there are the same in any number of
  processes.

**How much.** SANDAG: 4 processes, 1 tour and 2 trips (416,699 → 416,697)
and 20 logsums' last digits; 2 processes, no difference; 3, last digits of
30 logsums. MTC example, 2 processes: last digits of 8 logsums.

**Suggested change.** Fix finding 19 (look up by `df.household_id`), which
removes the choice changes seen here. For the last digits: say in the
documentation that results are reproducible for a given number of
processes, not between numbers of processes.

---

## 24. Results depend on how many threads the BLAS library uses

**Evidence: measured.** NumPy's matrix product goes to the BLAS library
(OpenBLAS in NumPy's wheels), which splits some products among threads and
adds the parts in an order that depends on how many threads there are.
The same 3,000 × 300 by 300 × 1 product gives one result with 1 or 2 threads
and another, in the last bits, with 4 or more (`asim_core` harness, any
machine). 1.x computes utilities as such products (`np.dot` of the formula
values and the coefficients). On a 24-CPU Windows PC, MTC example in 2
processes: asim_core's workers with 12 threads each against 1.x's with 24
(1.x leaves the setting alone when started from Python), 3 of 39 output
files differ in logsums' last digits (37 tour and 66 trip mode choice
logsums); with the same thread count, asim_core's results are 1.x's.

**What it means.** 1.x's command line sets every numeric library to one
thread unless `--fast` is given, so its results can differ in the last
digits between `--fast` runs and others, between machines with different
numbers of cores (with `--fast`), and between a run started from the
command line and one started from Python. As with finding 23, a choice can
change now and then.

**Suggested change.** Say in the documentation that results are
reproducible for a given thread setting; or compute utilities with a
summation whose order doesn't depend on threads.

---

## 25. A formula's random draws depend on what it calls the table

**What happens.** `assign_variables` (`activitysim/core/assign.py`) finds
random draws in preprocessors and annotations by text: an expression
containing `rng.lognormal_for_df(df,` is rewritten to use draws made for
all such rows at once, before the rows run (`normal_for_df(df,
broadcast=True, size=n)`). Written with another name for the same table,
e.g. `rng.lognormal_for_df(persons, ...)` (SANDAG's `annotate_persons.csv`,
with `DF: persons`), the text doesn't match, so the formula calls the random
manager itself: one draw per row per call, as the row runs.

The two give the same first draw for each row but different later ones:
reseeding per call moves each row's stream on by one uniform number, while
the draws made at once take NumPy's second normal from the same pair. For
10,000 persons with two draws each, the second draw differed for every
person, and the two sets of second draws were unrelated (correlation 0.035).

- **Renaming the table in a formula changes the results.** Changing SANDAG's
  `persons` to `df` (the same table) would change every person's
  non-work time factor.
- **`broadcast=False` with `df` fails.** The rewritten call asserts
  `broadcast`, so `rng.lognormal_for_df(df, ..., broadcast=False)` (the
  random manager's default) stops the run, while the same with `persons`
  runs.
- **`rng.random_for_df(...)` is never rewritten**, so uniform draws in
  formulas are always one call at a time (SANDAG's e-bike ownership).

asim_core does the same as 1.x: draws written with `df` are made all at
once; with another name, one call at a time, in the rows' order (each
lognormal through NumPy's own `lognormal`, with C's `exp`).

**Suggested change.** Recognise the draw by the call, not the text (any name
for the table), and choose one way to draw.

## 26. SANDAG two-zone: trip matrices and relative trip scheduling details

**Evidence: measured** (the first item; SANDAG ABM3 example, 5,000
households) **and from reading the code** (the others).

- **Escort participants get a '_' in front, always.** SANDAG's
  `write_trip_matrices_annotate_trips_preprocessor.csv` has
  `np.where(trips.escort_participants.isna() | trips.escort_participants == '',
  trips.escort_participants, '_' + trips.escort_participants)`. Python reads
  `a | b == ''` as `(a | b) == ''`: pandas turns the text into True/False
  (missing as False) for `|`, so the left side is True everywhere and never
  equals `''`. Every escort trip's participants get a leading `'_'` (all 965
  in the example, e.g. `2100963` -> `_2100963`), and with `SAVE_TRIPS_TABLE`
  that is what the trips table keeps. The intent was probably
  `isna() | (x == '')`.
- **Two-zone trip matrices test each table's zones as a whole.**
  `write_matrices` (`abm/models/trip_matrices.py`) keeps a table's origins
  as they are if every one of them is a TAZ ID, else takes them from MAZs
  to TAZs. A table whose trips all start in MAZs whose numbers happen to be
  TAZ numbers too would be counted in the wrong TAZs. Unlikely with real
  numbering, but the test can't tell MAZs from TAZs.
- **Relative trip scheduling: inbound trips constrain trips already
  scheduled.** In `relative` mode inbound trips go in trip number order, but
  the step still sets the *previous* trip's latest departure from each
  choice (as departure mode does when going backwards), so that update does
  nothing. Harmless today; it reads as if it were meant to constrain the
  next trip.

asim_core does all three as 1.x does.

## 27. Joint tour frequency and composition writes the merged households back

**Evidence: measured.** SANDAG ABM3 example, 5,000 households.

**What happens.** `joint_tour_frequency_composition`
(`abm/models/joint_tour_frequency_composition.py`) works on
`households_merged` (the households joined with their home zone's land use
and accessibility), adds its two results to it, and saves it with
`state.add_table("households", households_merged)`. From then on the
households table carries every land use and accessibility column: 115
columns more in the example (`acres`, `emp_*`, `parking_spaces`, the
accessibility measures ...), written to `final_households.csv`, and found
by later steps' formulas as household columns. Other steps add only their
results to `households`.

The tours it makes also keep a working column, `tour_id_temp` (the tour's
place among each household's possible tours), and SANDAG's parking
preprocessor names the *previous* trip's departure `_next_trip_depart`
(`groupby('tour_id')['depart'].shift()`), so its `activity_duration` is
negative or 0 (no term uses it).

asim_core does the same as 1.x.

**Suggested change.** Assign the two results to `households` and save that,
as the other household steps do; drop `tour_id_temp`; use `shift(-1)` for
the next trip.

---

## 28. Disaggregate accessibility: `filter_rows` has no effect

**Evidence: measured.** SANDAG ABM3 example.

**What happens.** `disaggregate_accessibility.yaml` lets each proto table
(the made-up households, persons and tours the accessibilities are
computed for) list `filter_rows`, pandas expressions on the table. 1.x's
`ProtoPop.generate_replicates` (`abm/models/disaggregate_accessibility.py`)
evaluates each one and throws the result away:

```python
for filt in self.params[table_name]["filter"]:
    df[eval(filt)].reset_index(drop=True)
```

so every row is kept. SANDAG's example filters its proto tours with
`~((df.tour_type == "work") & (df.person_num == 1))`, which matches all
10,488 work tours; they stay in `proto_tours`. No model reads them (the
tour destination logsums are for the non-mandatory tours), so SANDAG's
accessibilities don't change, but another filter could matter.

asim_core does the same as 1.x.

**Suggested change.** `df = df[eval(filt)].reset_index(drop=True)`, and
say in the settings' documentation whether a filter keeps or drops the
rows it matches.

---

## 29. Trips chosen again keep their first destination's logsum

**Evidence: measured.** MTC example (100 households) and SANDAG ABM3 example
(5,000 households), each with `testing_fail_trip_destination: True` in
settings.yaml (1.x's own switch to exercise this path):

```
python asim_core/harness/run_asim1.py --set testing_fail_trip_destination=True --out asim_core/work/asim1_legacy_failtest
```

**What happens.** When `trip_destination` (with `CLEANUP: False`) leaves
failed trips, `trip_purpose_and_destination`
(`abm/models/trip_purpose_and_destination.py`) chooses them and their leg
mates again: new purposes, destinations and origins. It copies back only
`TRIP_RESULT_COLUMNS = ["purpose", "destination", "origin", "failed"]`.
`run_trip_destination` does compute the new destination's logsum
(`DEST_CHOICE_LOGSUM_COLUMN_NAME`), but on the retried trips' own frame,
which is then thrown away. So each retried trip keeps `trip_destination`'s
logsum: the logsum of a destination it no longer has, or NaN for a trip that
had failed there. In the two runs, 217 (MTC) and 65 (SANDAG) trips got a new
destination, and none of their `destination_logsum` values changed.

Also from reading the code: `trip_destination` and `trip_purpose` set the
school escort model's trips apart (`split_out_school_escorting_trips`),
but `trip_purpose_and_destination` does not. If a failed trip's leg mates
include escort trips, their purposes and destinations are chosen again
instead of kept. It can't happen in SANDAG's example at 5,000 households:
no tour direction mixes escort trips with others (0 of 21,740; the 965
escort trips fill their directions).

asim_core does the same as 1.x.

**Suggested change.** Add the logsum column to the columns copied back
(when it is wanted), and set the school escort trips apart in
`trip_purpose_and_destination` as the other two steps do.

---

## 30. SANDAG: operating costs are scaled per process

**Evidence: measured** (SANDAG example, 5,000 households, 1.x in one
process and in 2 with SANDAG's `settings_mp.yaml` groups, every group in 2
processes). asim_core reproduces both runs exactly (2 processes: every
output file 1.x's 2-process run's, row order included).

**What happens.** SANDAG's `adjust_auto_operating_cost` (in the example's
`extensions`) scales every vehicle's `auto_operating_cost` so that their
mean is `costPerMile` (32.5): it divides by the mean over the vehicles it is
given. It runs in `mp_households`, so in a multiprocess run each process
scales its own vehicles by its own mean: each process's mean is 32.5, but
a vehicle's cost depends on which other vehicles share its process. The
costs then go into trip mode choice (`auto_op_cost`).

Also, `tour_id_temp`, a working column of joint tour frequency and
composition (a counter over the tours made, from 1), is in SANDAG's
output tours; in a multiprocess run each process counts from 1.

**How much.** 2 processes against one: every vehicle's cost ×1.0018 (2,584
vehicles) or ×0.9982 (2,578); then 12,335 of 29,592 trips' `auto_op_cost`,
10,179 trips' operating and total costs, 11,550 trip and 8,636 tour mode
choice logsums, and 3,320 trip destination logsums (up to 0.018) differ,
and 2 trips choose another mode (with their vehicle and parking). 486
tours' `tour_id_temp` differ. The difference shrinks as each process has
more vehicles, but never goes away: results depend on the number of
processes (as finding 23).

**Suggested change.** Compute the mean over all vehicles: run the
adjustment where every vehicle is seen (in a group in the main process,
after vehicle type choice), or compute the factor once from the inputs.
Drop `tour_id_temp` from the output tables.

---

## 31. Memory-mapped skims: one order saves memory, the other is three times slower

**Evidence: measured** (MTC full zones: 1,475 zones, 826 skims; 10,000
households, the whole model, one process, the harness's `no_numexpr`
patch). Every memory-mapped run gave the in-memory run's results exactly.

**What 1.x offers.** With `skim_dict_factory: MemMapSkimFactory` in
`network_los.yaml`, 1.x writes the skims to a cache file once
(`cache_dir/cached_taz.mmap`) and, for every skim lookup, opens the file as
a NumPy memory map, takes the values and closes it (`JitMemMapSkimData`,
`activitysim/core/skim_dict_factory.py`). The file holds one skim after
another. A module constant with no setting, `ROW_MAJOR_LAYOUT` in
`activitysim/core/skim_dictionary.py`, switches it to each zone pair's
skims together (origin, destination, skim).

**How much** (cloud machine; "capped": a memory limit of 8 GB on the
process that counts the page cache, so the 7.2 GB file can't all stay in
memory with the model):

| 1.x's skims | Time | Process memory, highest | Disk read |
|---|---|---|---|
| in memory (the default) | 279 s | 8.8 GB | 1.1 GB |
| memory-mapped, one skim after another, capped | 361 s | 1.5 GB | 8.8 GB |
| the same, not capped | 367 s | 1.5 GB | 8.2 GB |
| memory-mapped, `ROW_MAJOR_LAYOUT = False`, capped | 827 s | 8.1 GB | 7.0 GB |
| the same, not capped | 914 s | 8.0 GB | 8.1 GB |

- **In the default order**, memory-mapped skims use a sixth of the memory
  for 30% more time, and the cap changes nothing. The in-memory run's
  8.8 GB would not fit under the cap.
- **With `ROW_MAJOR_LAYOUT = False`**, the run is three times slower and
  uses as much memory as skims in memory: trip_destination 68 s in memory,
  89 s memory-mapped in the default order, 289 s in the other order;
  non-mandatory tour destination 24, 23 and 127 s. The steps' CPU time is
  their whole time. 1.x looks up one skim at a time and maps the file again
  for each lookup; with a pair's 826 values together (3.3 KB), one skim's
  values for N pairs are on about N pages, each mapped again at every
  lookup. One skim for 100,000 pairs, the file in memory: 134 page faults
  and 3 ms in the default order, 52,534 faults and 213 ms in the other.
- **Building the cache file**: 80 s in the default order. In the other
  order 1.x writes each skim into every page of the file in turn; that ran
  over 30 minutes without finishing. Writing it from the default-order
  file, by blocks of origins, took 39 s (byte-identical to 1.x's own on
  the small MTC example).

**Suggested change.** Document `MemMapSkimFactory` as the low-memory
option, with its cost. Remove `ROW_MAJOR_LAYOUT`, or keep it off. Most of
the cost of memory-mapped skims is opening the file at every lookup, and
a file of each time period's skims, zone pair after zone pair, mapped
once, does better where memory is short (32).

The probe that measured this (`probes/skim_layout/asim1/run.sh`) was
removed with the other 1.x skim prototypes once the change went to
branches of its own (32); it is in this repository's history.

---

## 32. Memory-mapped skims: map the file once; files by time period keep the speed when memory is short

**Evidence: measured** (MTC full zones: 1,475 zones, 826 skims; 10,000
households, the whole model, one process, the harness's `no_numexpr`
patch; a prototype, 1.x's own files unchanged). Every run gave the
in-memory run's results exactly.

**What was tried.** 1.x's `MemMapSkimFactory` opens its cache file at
every skim lookup (`JitMemMapSkimData`); `get_skim_data` chooses this
with `JIT = True  # FIXME - this should be a network_los setting`. In
its place:

- **mapped once**: the same file mapped once for the run (the `JIT =
  False` branch).
- **flipped**: a file per time period of that period's skims, zone pair
  after zone pair (`SOV_TIME__AM` in the AM file), written once from the
  cache file (99 s) and mapped once. 1.x still looks up one skim at a
  time; with **prefetch**, a batch's first lookup in a file asks the
  operating system for all its zone pairs' pages at once.

**How much** (cloud machine, 15 GB; "capped": a memory limit of 4 GB on
the process that counts the page cache, so the 7.2 GB of skims can't stay
in memory with the model). Time, then disk read:

| 1.x's skims | memory to spare | capped at 4 GB | own memory, highest |
|---|---|---|---|
| in memory (the default) | 337 s; 1.0 GB | | 8.7 GB |
| memory-mapped, as shipped | 313 s; 6.2 GB | 711 s; 220 GB | 1.3 GB |
| mapped once | 256 s; 6.2 GB | 694 s; 204 GB | 1.3 GB |
| flipped | 294 s; 5.7 GB | 316 s; 16.8 GB | 1.3 GB |
| flipped, prefetch | 276 s; 4.6 GB | 316 s; 10.9 GB | 1.6 GB |

- **Mapped once, 1.x runs as fast as with its skims in memory**, step by
  step, with a seventh of the memory, when the file's pages fit in memory
  (the in-memory run's first step loads the skims, 57 s; without it
  267 s). What memory-mapped skims as shipped lose is opening the file at
  every lookup (mandatory tour scheduling 45 s against 32). The pages are
  the operating system's page cache, shared and given up when needed.
- **With memory short, 1.x's order reads the file about 30 times over**
  and the run takes 2.2 times as long; the flipped files don't. A mode
  choice row reads 100 or more skims of one zone pair: in 1.x's order on
  as many pages, in a flipped file on one or two. trip_destination 310 to
  97 s, trip_mode_choice 91 to 12 s, tour mode choice 66 to 10 s.
- **The flipped files' cost**: a step that reads one skim for every zone
  pair (compute_accessibility) takes 16 s instead of 2 (6.5 s with
  prefetch); with memory to spare the flipped runs were 20 to 40 s slower
  than mapped once.
- Times on this machine vary by about 10% from run to run.

**Suggested change.** Make `JIT` a `network_los.yaml` setting, as the
FIXME says, with the file mapped once as `MemMapSkimFactory`'s default.
Where memory is short, offer the cache file written as a file per time
period, zone pair after zone pair. The prototype was under 200 lines and
left how formulas look up skims as it was. Every patch also gave the
in-memory results exactly on the example models that ship with
ActivitySim: MWCOG, ARC, MTC extended, SEMCOG (two zones) and MTC in two
processes (timed on full MTC only).

**The change, as two pull requests to 1.x.** On the fork's branches,
each one commit on ActivitySim's `main`, ready to open:

1. `memmap-map-once`: *mapped once*. `get_skim_data`'s `JIT` becomes a
   `network_los.yaml` setting, `memmap_skim_access` (`map_once`, the new
   default, or `jit`), with its description, a test and a change log
   entry: about 10 lines of code. Full MTC: 278 s mapped once against
   319 s as shipped, results identical.
2. `memmap-flipped-v2`, on top of the first: *flipped files*. A new module,
   `activitysim/core/flipped_skims.py`, writes the files straight from the
   OMX files, so the cache file isn't made and the skims take the disk
   once (172 GB at SANDAG's full scale, not 344); it looks up as 1.x
   indexes its skims and asks for each batch's pages at once (Linux and
   Windows); a third value, `flipped`, for the setting: about 300 lines of
   code. Tests against the cache file (lookups by one period and by each
   row's, a position below zero, one past the end) and of files built from
   OMX files. Full MTC: the six files built from the OMX file (105 s) are
   byte for byte the files built from the cache file; capped at 4 GB,
   315 s against 696 s mapped once.

**SANDAG at full scale** (4,947 zones, 1,755 skims, 172 GB as the cache
file), 10,000 households, one process, on the 30 GB Windows laptop, with
the logsum patch of finding 33: all three ways finished, identical.
Mapped once 4.83 h, as shipped (`jit`) 7.03 h, flipped 4.77 h. Flipped's
other steps took about 1 h against mapped once's 4.7 h (trip destination
434 s against 8,929 s, non-mandatory tour scheduling 64 s against
1,272 s), but `compute_accessibility` took it 3.8 h against 6 minutes:
that step reads a few skims for every zone pair, the order the cache file
suits and the flipped files suit worst. Pull request 1 is ready, with its
Windows and SANDAG results.

**The fix for `compute_accessibility`** (a second commit on pull request
2's branch). Accessibility looks up a skim for every destination of a block
of origins, and the reversed pairs; destination sampling for every
destination of its choosers' zones. From the flipped files each value
brings in its zone pair's row of all the period's skims, and the reversed
pairs are spread over the whole file. Such lookups now read the skim whole
from the OMX files and keep it, up to `memmap_whole_skims_mb` (2 GB by
default; 0 turns it off). A batch of zone pairs counts when it has at
least as many pairs as zones and its distinct pairs fill at least half of
(its origins × its destinations). Full MTC, capped at 4 GB, the same day:
246 s and 3.2 GB read with it, 249 s and 10.9 GB without, mapped once
662 s and 200 GB; `compute_accessibility` 3.0 s against 8.7 s, no step
slower; identical, as are ARC, SEMCOG and MTC in two processes. This
machine's disk is fast, so the reads cost little here. On the laptop,
SANDAG at full scale with `flipped` again: `compute_accessibility` 486 s
instead of 3.8 h (mapped once: 366 s), the whole run 1.09 h against mapped
once's 4.83 h and as shipped 7.03 h, 48 GB read from disk instead of 4.5
to 5.2 TB; identical. Pull request 2 is ready, as two commits.

**In several processes** (a third commit on pull request 2's branch, and
a pull request 5 of its own). On the laptop, with all four pull requests
and 1.x's own multiprocessing, SANDAG at full scale took 0.82 h in 3
processes against 0.98 h in one; in 4 it stopped for memory, in
disaggregate accessibility's sampling. The first steps that read skims
would each have built the flipped files had they been missing: pull
request 2's third commit has a multiprocess run's main process build the
skim files before the worker processes start. Each process also keeps its
own copies of the skims read whole (up to 2 GB), read from the OMX files
once per process: pull request 5, on top of pull request 2, adds
`memmap_whole_skims: shared`, where a skim read whole is written once to a
file of its own beside the flipped files and every process maps it, so the
operating system keeps one copy for all of them (none is written once the
drive would have less than 10 GB free). It's separate, and off by default
(`private`, the old behavior), because it gained nothing measured, so it
can be taken or left on its own. Here: SANDAG's example data in two
processes identical to the run before the change, the main process
building the six flipped files; in one process, and ARC, SEMCOG and MTC
in two processes, identical to skims in memory, with `shared` and with
`private`; the CI suites pass on both branches. On the laptop, SANDAG at
full scale with `shared`: identical to the runs before it, and no faster
or smaller (3 processes 0.82 h, one 0.98 h, as before); 4 processes still
stopped for memory at the start of disaggregate accessibility. Only 14
skims (1.3 GB) were read whole at full scale, so there was little to
share: what limits SANDAG to 3 processes on 30 GB is disaggregate
accessibility's own tables (14 GB in one process), not skims. Sharing
would matter with many processes (SANDAG's settings ask for 10
accessibility processes), which the laptop can't run.

Many processes is also where `shared` first failed. On a regional model
(16 processes, Windows, sharrow off, all five pull requests), the
run stopped after 20 minutes in `mandatory_tour_scheduling`: four workers
raised `PermissionError: [Errno 13] Permission denied` opening a skim's
file in the `whole` folder. The workers go through a step at about the
same pace, so each skim's file was written by 6 or 7 of them at once, and
each put its copy in place with `os.replace`. On Windows that succeeds
while no process has the file mapped yet, and a process opening the file
while it's being replaced is refused. Every worker that failed had just
written the file itself. The SANDAG laptop runs, in 3 processes on
accessibility's 14 skims, never hit it. The fix puts a file in place on
Windows only if none is there (`os.rename`), tries a refused open or
rename again for up to 30 seconds (a new file can also be held by an
antivirus scanner), and leaves a temporary file that can't be deleted
instead of stopping. Pull request 2's flipped files could meet the same
race (two runs sharing a cache folder), so the fix is a fifth commit
there, and pull request 5 merges it and writes and opens its files the same
way. `windows_race_check.py` on `memmap-pr-testing` makes 16 processes
race over 100 skims' files the same way, in about a minute: on the user's
Windows machine, 13 of 1,600 opens were refused before the fix and none
after; here (Linux, where opens aren't refused) 5 or 6 processes wrote
each file, with no errors before or after. MTC's example in two processes
with `shared`: identical to skims in memory.

The pull requests' descriptions and the laptop's reports are on the
branch `memmap-pr-testing`. The prototype and the probes that measured
it (`probes/skim_layout/asim1/`) were removed once the change had
branches of its own; they are in this repository's history.

---

## 33. Location choice logsums: every sampled row at once, whatever the chunk setting

**Evidence: from reading the code; seen at SANDAG's full scale.**

**What happens.** `run_location_choice` (`abm/models/location_choice.py`)
runs each segment in three parts: the sample of destinations, the logsums,
and the choice. The sample and the choice work through the choosers a chunk
at a time (`explicit_chunk`, or 1.x's adaptive chunking). The logsums don't:
`run_location_logsums` joins every sampled (chooser, destination) row with
`persons_merged`, and `compute_location_choice_logsums`
(`abm/models/util/logsums.py`) runs the logsum preprocessor, with its skim
lookups, on all of those rows. Only `simple_simulate_logsums`, after them,
is chunked. So this part's memory grows with the choosers times the sample
size, whatever the chunk setting.

**Where it shows.** SANDAG's disaggregate accessibility runs the location
models for a proto-population: 5,000 origins (`ORIGIN_SAMPLE_SIZE`), 100
destinations sampled for each (`DESTINATION_SAMPLE_SIZE`). At full scale its
workplace logsums for one segment have 5,536,620 rows
(`workplace_location.accessibilities.logsums.mngt_busi_scic_arts`). On a
30 GB Windows laptop, with `chunk_training_mode: explicit` and
`explicit_chunk: 2000` for disaggregate accessibility and the location
models, all three runs of the whole model (its skims memory-mapped three
ways) ran out of memory there within 11 minutes. On SANDAG's example data
the same step has 620,235 rows, and it is where those runs' own memory is
highest (5.0 to 6.1 GB). SANDAG runs its model on a server with 1 TB of
memory, with chunking off.

**Suggested change.** Chunk the logsum part over choosers as the sample and
the choice are: the join and the preprocessor along with the utilities, or
the three parts together for each chunk of choosers.

**Tried** as the harness patch `location_logsum_blocks`
(`asim_core/harness/asim1_patches.py`): `run_location_logsums` and
`run_destination_logsums` run a block of choosers at a time, about 250,000
rows, and the logsums go back in the rows' order. On SANDAG's example data
(2,000 households, skims in memory, explicit chunking), with blocks of
5,000 rows so that every logsum step ran in many blocks, every table was
identical to the unpatched run, and the run's own memory peak, in
disaggregate accessibility both times, went from 6.0 to 2.2 GB. At
SANDAG's full scale (10,000 households, 30 GB laptop) it let all three
memory-mapped runs of finding 32 finish, with own memory at most 14.2 GB.

---

## 34. `skip_failed_choices`: the wrong households, and failures it can't skip

**Evidence: reproduced.** MTC example, 2,000 households, 1.x's defaults
(`skip_failed_choices: True`) with `fraction_of_failed_choices_allowed: 0.5`
so the runs don't stop at the threshold, and made-up rows added to copies of
the specs that make every alternative impossible for some choosers:

| Run | Spec | Row added |
|---|---|---|
| A | `non_mandatory_tour_destination_sample.csv` | `made-up failure (sample),@(df.person_id % 97 == 5),-999,…` (every segment) |
| A | `non_mandatory_tour_destination.csv` | `made-up failure (simulate),@(df.person_id % 89 == 7),-999,…` |
| A | `tour_mode_choice.csv` | `util_made_up_fail,made-up failure,@(df.index % 83 == 2),-999,…` (all 21 modes) |
| B | `joint_tour_participation.csv` | `util_made_up_fail,made-up failure,@(df.person_id % 31 == 4),-999,-999` |

Each run: `activitysim run -c overlay -c configs -d data -o output` from
`prototype_mtc`. With `skip_failed_choices` on, 1.x records the household of
each failed choice (`logit.report_bad_choices` →
`record_skipped_households`), gives the choice -99, and after the step drops
the recorded households from every table (`households_skipped`). Four things
go wrong.

**1. Person IDs are recorded as household IDs.** `report_bad_choices` finds
the household with `tracing.trace_id_for_chooser`, which takes the
choosers' `household_id` column, or, when there isn't one, their `person_id`
(`core/tracing.py:297`). Destination choice's choosers have `person_id` but
no `household_id`, so in run A every ID recorded under
`non_mandatory_tour_destination.*.sample.*` and `*.simulate.*` is a person
ID: 7452224 (a person of household 2760889), 1356259 (of 659146), and so
on. Of the 112 IDs 1.x recorded, 43 are not households of the sample
(42 in non-mandatory tour destination, 1 in joint tour destination). They
count toward the skipped total that the threshold is checked against (112
recorded, 69 households). A person ID that is also another household's ID
would drop that household.

**2. So failures in the simulate stage skip nobody.** For a failure in
destination sampling, 1.x's tour destination code also records the real
household (`non_mandatory_tour_destination.shopping: [2222596, ...]`), so
that household is dropped. A failure in the simulate stage has only the
person ID behind it: the household stays, and the failed choice (-99) is
clipped to 0 (`interaction_sample_simulate.py:438`), so the tour keeps its
first sampled destination as if it had been chosen. In run A, person
3608423's shopping tour fails there; household 1651161 is not skipped, and
the tour keeps destination 0, the first in its sample.

**3. A failure in nested-logit mode choice stops the run.** After
recording the household, `simple_simulate` re-runs one failed household for
tracing (`_resimulate_failed_choice_for_tracing`, `core/simulate.py:2233`).
For tour mode choice (nested logit) that fails: run A stops in
`tour_mode_choice_simulate` with `AssertionError: dim3_key 'out_period' not
in df columns`, because the choosers it re-runs don't have the period
columns the skims need.

**4. A failure among joint tour participants stops the run.** In run B, 1.x
records the three households (226800, 1402915, 701701) after the first
round, but their candidates stay in the rounds. Their tours can never get a
valid party, so 1.x draws again 5,000 more times (46 s) and stops:
`InvalidTravelError: 2 tours could not be satisfied after 5001 iterations`.

asim_core implements what `skip_failed_choices` is meant to do: it skips
the household of the chooser whose choice failed, at every stage, and
leaves skipped households' candidates out of participation's rounds. In run
A it finishes, skipping 103 households, every one of the 67 that 1.x dropped
before it stopped plus the 36 whose failures 1.x put down to person IDs; in
run B it finishes, skipping the same three households as 1.x. Where 1.x
records the right households (location choice, simple choices), every
output file is 1.x's, in one process and in two
(`asim_core/tests/test_skipped.py`).

**Suggested change.** Look up the household through the chooser's
`person_id` (or `tour_id`) when the choosers have no `household_id`, never
use a person ID as a household ID, and skip the household when no ID is
found rather than keep a clipped choice. Make the tracing re-run safe for
nested logit (or skip it when it can't run). In
`joint_tour_participation`, drop the recorded households' candidates
before the next round.

**Fix drafted** on the fork's main
([sumitbindra/activitysim#6](https://github.com/sumitbindra/activitysim/pull/6)):
the household found through the choosers' `person_id`, `tour_id` or
`trip_id` when they have no `household_id`; the tracing re-run given the
skims' own rows and the skims restored after it; participation's rounds
stop choosing for skipped households' tours. With it, runs A and B finish,
skip the same households as asim_core, and every output file is the same
(40 of 40 in each).


## 35. School escorting uses `np.NaN`, which NumPy 2.0 removed

**Evidence: reproduced.** `create_school_escorting_bundles_table`
(`abm/models/school_escorting.py`, line 236) fills missing times with
`np.NaN`. NumPy 2.0 removed that name (`np.nan` stays), so on NumPy 2 the
step stops as soon as a household chooses an escorting bundle:

```
AttributeError: `np.NaN` was removed in the NumPy 2.0 release. Use `np.nan` instead.
```

Whether it stops depends on what else is installed. pandera, which 1.x
imports with its input checker (`abm/models/input_checker.py`), puts
`np.NaN` back in some versions (`pandera/_patch_numpy2.py`, "a temporary
fix for numpy 2", for pyspark). With pandera 0.30.1 on Linux, MTC extended
runs; on a Windows machine with NumPy 2.4 and another pandera, every worker
process of a 287,500-household MTC extended run stopped in school
escorting. The same code, the same model: the outcome is set by a third
package's workaround.

It is the only name NumPy 2 removed that 1.x's code still uses (a search
for `NaN`, `NAN`, `Inf`, `PINF`, `NINF`, `infty`, `float_`, `complex_`,
`unicode_`, `string_`, `product`, `alltrue`, `sometrue`, `round_`,
`row_stack`, `trapz` and similar finds only this line).

**Suggested change.** `np.nan` in place of `np.NaN` (the same value: the
results don't change). The harness's `numpy2_names` patch
(`asim_core/harness/asim1_patches.py`) puts the name back for 1.x runs
until then.

---

## 36. A failed run never exits when `memory_profile` is on

**Evidence: reproduced.** With `memory_profile: True`, a single-process run
starts a second process that writes `memory_profile.csv` every half second
(`MemorySidecar`, `core/memory_sidecar.py`). `run` (`cli/run.py`) stops it
only after the model steps succeed (line 461). When a step raises an error,
`run` logs it and raises it again (lines 439 to 442) without stopping the
profiler. At exit Python waits for every child process that isn't a daemon,
and the profiler is waiting for a stop message that never comes: the run
logs its error, then never exits, and keeps writing memory lines until it is
killed. An error found by the settings checker does the same: the checker
runs after the profiler starts and before the `try` (lines 285 to 403).

Multiprocess runs are not affected (the profiler runs only in single-process
runs). SANDAG's example ships with `memory_profile: True`. With 1,000
households and its own settings, `workplace_location` stopped the run at
16:30 (1.x's limit on households set aside,
`fraction_of_failed_choices_allowed`); the process was still running at
18:12, when it was stopped, holding 3.9 GB. A script or a batch job waiting
for the run waits forever, and on a shared server or a cloud machine the run
holds its memory until someone notices.

To see it, from `activitysim/examples/prototype_mtc`, with a folder
`overlay` holding this `settings.yaml` (a misspelled step name):

```yaml
inherit_settings: True
households_sample_size: 100
memory_profile: True
models:
  - initialize_landuse
  - initialize_households
  - no_such_step
```

```bash
timeout 180 python -m activitysim run -c overlay -c configs -d data -o output
echo $?
```

The error (`Unknown step no_such_step`) is logged after 6 seconds; `timeout`
stops the run at 180 seconds (exit code 124), and `memory_profile.csv` has a
line for every half second until then. A misspelled spec file name instead
(`SPEC: auto_ownershp.csv` in a copy of `auto_ownership.yaml` in `overlay`,
with the steps up to `auto_ownership_simulate`) stops it in the settings
checker, with the same result.

**Suggested change.** Two lines, tested on the cases above:

- start the profiler as a daemon process (`daemon=True` where `MemorySidecar`
  creates it): Python doesn't wait for a daemon at exit, so no error leaves
  the run hanging;
- stop the profiler in `run`'s `except`, before the error is raised again,
  so `memory_profile.csv` keeps the lines up to the error (a daemon alone is
  killed before it writes them).

With both, the misspelled step and the misspelled spec file each end the run
within 4 seconds with 1.x's error code (99); the first keeps its memory
profile up to the error (the settings checker's error comes before any step
has run, and its file is empty). A run that succeeds (100 households, six
steps) exits as before, with its profile.

---

## 37. MTC extended: every trip counts as escorting a school child, so no trip is drive-alone

**Evidence: reproduced.** In MTC extended's
`configs/trip_mode_choice_annotate_trips_preprocessor.csv` (row 95), the number
of school children escorted on a trip is:

```
num_escortees = df.escort_participants.fillna('').apply(lambda x: len(x.split('_')))
```

`escort_participants` holds the escorted children's person IDs joined by `_`,
and is empty for a trip with none. Python's `''.split('_')` is `['']`, of
length 1, so every trip without escortees counts one. In
`trip_mode_choice.csv`, `num_escortees >= 1` makes both drive-alone modes
unavailable (-999, "No SOV if on school escort tour"), so drive alone is
unavailable for every trip. Trips with escortees count correctly (one child
counts 1, two count 2), so the row for `num_escortees >= 2`, which makes the
two-person shared ride unavailable, is not affected.

Tour mode choice counts escortees correctly (its spec treats a missing count as
0), so tours can be drive-alone; their trips can't, and go to TNC, taxi or
walking.

Seen:

- The example as shipped (100 households): 0 drive-alone trips of 541. Its 2
  drive-alone tours have 8 trips, all walking.
- 2,000 households: 0 drive-alone trips of 10,778.
- A trace (`trace_hh_id: 2224873`, 2,000 households): the drive-alone utility
  of the household's work trips includes the -999 of `(num_escortees >= 1)`;
  the preprocessor's values show `escort_participants` blank and
  `num_escortees` 1.
- MTC extended's settings on the full MTC zones (1,475 zones, 50,000
  households, in asim_core, which gives 1.x's results): drive alone 0% of
  trips, TNC and taxi 26.5%. With the line corrected (below): drive alone
  39.2%, TNC and taxi 6.2%.

SANDAG's ABM3 example has the corrected line (`... if len(x)>0 else 0`); the
example in ActivitySim's repository doesn't. ActivitySim's regression test for
MTC extended compares with expected outputs made with the line as it is, so it
passes.

To see it, from `activitysim/examples/prototype_mtc_extended`:

```bash
python -m activitysim run -c configs -c ../prototype_mtc/configs -d ../prototype_mtc/data -o output
python -c "import pandas as pd; print(pd.read_csv('output/final_trips.csv').trip_mode.value_counts())"
```

No `DRIVEALONEFREE` or `DRIVEALONEPAY` trip appears.

**Suggested change.** Count none for an empty list, as SANDAG's example does:

```
df.escort_participants.fillna('').apply(lambda x: len(x.split('_')) if len(x) > 0 else 0)
```

The example's expected test outputs change with it.

**Fix drafted** on the fork's main
([sumitbindra/activitysim#13](https://github.com/sumitbindra/activitysim/pull/13)):
the corrected line, a test of it, and the example's expected outputs updated
(at the test's 10 households, 7 trips' logsums change and no trip's mode
does). With ActivitySim on the example as shipped (100 households), drive-alone
trips go from 0 to 3 of 541.

---

## 38. Trip matrices of two-zone models with renumbered zones lack trips, often all of them

**Evidence: reproduced.** With `recode_pipeline_columns: True` and the
two-zone examples' `recode_columns`, the run's zones are numbered from 0: a
trip's `origin` and `destination` are MAZ positions, and the land use's `TAZ`
is a position in `land_use_taz`. `write_trip_matrices`
(`abm/models/trip_matrices.py`, lines 214 to 231) then builds the list of TAZs
from `network_los.get_tazs(state)`, which gives the *original* TAZ numbers,
and `write_matrices` looks the trips' renumbered TAZs up in it. What comes out
depends on the original numbers:

- **No number in both lists**: every table is skipped, with a warning for
  each ("No valid OD pairs for table ... in domain; skipping."). The run ends
  normally.
- **Numbers in both lists**: only the trips between those zones are kept, in
  the rows of the wrong zones, and nothing is logged. With TAZs numbered 1, 2,
  3 and so on, every trip from or to the first TAZ is missing, and row 1
  holds the second TAZ's trips. The file's zone mapping is shifted along with
  the rows, and lists the last TAZ twice.

Seen, against the same run with `recode_pipeline_columns: False` (400
households; the other output tables are the same, zone for zone):

| Model | TAZ numbers | Matrices written | Trips in them |
|---|---|---|---|
| PSRC example, renumbering on | 331 to 358 | 0 of 115 | 0 of 102,647 |
| SANDAG two-zone example (its settings turn renumbering on) | 3093 to 3849 | 0 of 115 | 0 of 385,153 |
| PSRC example, its TAZs numbered 1 to 27, renumbering on | 1 to 27 | 115 of 115, every one shifted by a row | 100,825 of 102,647 |

Renumbering is off by default. One-zone models are not affected: there the
list of zones is the land use's own.

To see it, from `activitysim/examples/placeholder_psrc`, with a folder
`recode` holding a `settings.yaml` of these lines:

```yaml
inherit_settings: True
recode_pipeline_columns: True
households_sample_size: 400
```

```bash
mkdir -p output
python -m activitysim run -c recode -c configs -d data -o output
grep -c "No valid OD pairs" output/activitysim.log
```

**Suggested change.** Where `land_use_taz` has `_original_TAZ`, use its own
index (the run's TAZ numbers) as the list, and the original numbers as the
labels:

```
zone_index = land_use_taz["_original_TAZ"].rename("TAZ")
```

in place of the `pd.Series(...)` of lines 223 to 231. With it, PSRC's 115
matrices are those of the run with the original numbers, zone by zone.

One more case, from reading the code: `to_domain_vals` takes a trip's zones
to be TAZs already when all of them are in the list of TAZs. With both
numbered from 0, a small set of trips whose MAZ numbers are all below the
number of TAZs would be written by MAZ. asim_core always goes from MAZ to TAZ
here.

## 39. Calibration in one process keeps the schedules of the run before

**Evidence: reproduced** (the development version's calibration, not in a
release yet). Before each run of a calibrated step, and before each global
iteration, calibration puts the tables back as they were at an earlier
checkpoint (`_restore_parent_state_from_pipeline` in
`core/calibration/execution.py`). `person_windows`, the table with the hours
each person has taken, is put back too. But the scheduling steps don't read
that table: they use the `timetable` object, which 1.x makes from it once and
keeps (a `cached_object`, `abm/tables/time_windows.py`). That object isn't
dropped, so it still holds every tour the runs before scheduled.

- **A scheduling step being calibrated** schedules its tours into a day that
  its own earlier runs have filled.
- **From the second global iteration on**, every scheduling step does, and so
  does each later step that depends on the schedules.

Only runs in one process are affected: in a multiprocess run each worker makes
a timetable of its own, from the table. The two therefore end with different
coefficients.

Seen with `non_mandatory_tour_scheduling` as the calibrated step and its one
coefficient held (`hold_fast`), so that every run should give the same tours
(MTC example, 1,000 households):

| Run of the step | Mean hours of a non-mandatory tour, 1.x | with the change below |
|---|---|---|
| 1 | 2.75 | 2.75 |
| 2 | 1.01 | 2.75 |
| 3 | 0.53 | 2.75 |
| 4 | 0.29 | 2.75 |

And MTC's calibration example as shipped (`configs_calibration`, three
iterations, all 5,000 households), in one process and in two:

| | One process | Two processes |
|---|---|---|
| Tours | 8,456 | 9,495 |
| Trips | 20,137 | 22,662 |
| Joint tour participants | 176 | 260 |
| Largest difference in a calibrated coefficient | 0.93 | |

To see it, from the repository root (the example's helper modules read the
survey from there; calibration writes to the configs folder, so on copies):

```bash
MTC=activitysim/examples/prototype_mtc
mkdir -p one/output two/output
cp -r $MTC/configs_calibration one/configs
cp -r $MTC/configs_calibration two/configs
activitysim run -c one/configs -c $MTC/configs -d $MTC/data -o one/output
activitysim run -c two/configs -c $MTC/configs_mp -c $MTC/configs -d $MTC/data -o two/output
wc -l one/output/final_tours.csv two/output/final_tours.csv
```

**Suggested change.** Drop the object when the tables go back, at the end of
`_restore_parent_state_from_pipeline`; the next step that needs it makes it
again from the restored table:

```
if "timetable" in state._context:
    state.drop("timetable")
```

With it, the run in one process gives the coefficients and tables of the run
in two, row for row.

---

## 40. Every zone as an alternative in a two-zone model: trips lose their destination

**Evidence: reproduced.** With `disable_destination_sampling: True`, trip
destination in a two-zone model takes every TAZ into each trip's list and then
draws a MAZ in each, with the MAZs' size terms for the trip's purpose as the
weights. `choose_MAZ_for_TAZ` (`abm/models/trip_destination.py`, lines 460 to
463) divides by their sum:

```
row_sums = padded_maz_sizes.sum(axis=1)
maz_probs = np.divide(padded_maz_sizes, row_sums.reshape(-1, 1))
```

In a TAZ with nothing for the purpose (no shops, for a shopping trip) the sum
is 0, so its weights are missing values (0/0), and so is the utility of the MAZ
it gets. That spoils the whole trip's choice: by probabilities the choice fails
and the household is skipped; with explicit error terms the missing utility is
the one chosen, and the trip gets a destination it can't have, with no logsum.
With sampling on, a TAZ of size 0 is never drawn, so it doesn't happen.

**To reproduce**, in PSRC's example, with a folder `everywhere` holding a
`settings.yaml` of these lines:

```yaml
inherit_settings: True
households_sample_size: 60
disable_destination_sampling: True
```

```bash
mkdir -p output
python -m activitysim run -c everywhere -c configs -d data -o output
```

stops with "Too many weighted households skipped: 20.00%". With
`use_explicit_error_terms: True` as well it finishes, and 18 of the 365 trips
have no destination logsum where they should.

**Suggested change.** Leave the TAZs with a size of 0 for the purpose out of
the list, as sampling does. asim_core does this.

---

## Not issues, but worth knowing

- **Legacy and sharrow runs give the same choices on MTC, but stored
  logsums differ by up to 7.5e-6** (sharrow computes in 32-bit). This sets
  the tolerance for comparing the two engines.
- **Sharrow's one-time compile of the MTC example took about 37 minutes**
  and 4.4 GB of memory on this machine.
