# Laptop results, 6 December 2026

The two scripts' reports from the 32 GB Windows laptop (i7-14650HX, Windows 11),
run with `uv run` (uv 0.13.13, Python 3.13.2).

- `windows_check_report.md`: `windows_check.py` (pull request 1, `memmap-map-once`
  at c335f9a). The tests and the header ran in uv's environment (Python 3.13.2,
  numpy 2.4.6). The seven whole-model runs were kept by the script from an earlier
  run on the same commit, in the repository's older `.venv` (Python 3.10.16,
  numpy 2.2.6, pandas 2.3.2).
- `sandag_laptop_report.md`: `sandag_laptop.py` (pull request 2, `memmap-flipped`
  at d16f727), with `--work S:/asim1_pr` (C: had too little room).
  - The example data: `flipped` identical to skims in memory.
  - All three full-scale runs (`flipped`, `map_once`, `jit`, 10,000 households) were
    stopped for memory within 11 minutes. The report says "in
    initialize_proto_population", the last step that finished; each run's log
    shows it was in `compute_disaggregate_accessibility`, at
    `workplace_location.accessibilities.logsums.mngt_busi_scic_arts with 5536620
    rows` (60,000 proto-population persons at once: the explicit chunk of 2,000
    choosers doesn't reach this step). Stopped at 0.18 h (flipped), 0.03 h
    (map_once) and 0.08 h (jit); the negative room for map_once and jit means
    memory filled faster than the watcher's half-second checks.

## sandag_laptop.py: a fix made on the laptop

After `full_flipped` was stopped, the script deleted the flipped files at once to
make room for 1.x's skim cache file, and failed: `PermissionError: [WinError 32]
... S:\asim1_pr\cache\flipped_taz\AM-46bf6b97019a.npy`. Under uv, `python.exe` is
a launcher whose child is the real interpreter; `kill()` killed the child but
didn't wait for it, so it still held the files mapped. Now `kill()` waits for the
killed children (`psutil.wait_procs`), and `remove_skims` retries for up to a
minute on `PermissionError`. The same command then continued from where it
stopped.

# SANDAG at full scale, 6 and 7 December 2026

`sandag_laptop.py --work S:/asim1_pr` again, on `memmap-flipped` at d16f727, from
this branch at 75e0dce (uv 0.13.13, Python 3.13.2). The check, code and small stages
were kept from the first run. The three full-scale runs (10,000 households, one
process) were redone with the harness patch `location_logsum_blocks`
(`asim_core/harness/asim1_patches.py`): 1.x's location logsums a block of choosers
at a time. The script ran from 21:19 on 6 December to 14:22 on 7 December and exited 0.

| run | result | time | own memory, highest | working set, highest | room, lowest | disk read |
|---|---|---|---|---|---|---|
| map_once | finished, 52 steps | 4.83 h | 14.2 GB (compute_disaggregate_accessibility) | 23.3 GB (trip_destination) | 6.9 GB | 4,459 GB |
| jit | finished, 52 steps | 7.03 h | 13.8 GB (compute_disaggregate_accessibility) | 13.6 GB (compute_disaggregate_accessibility) | 9.2 GB | 5,188 GB |
| flipped | finished, 52 steps | 4.77 h | 14.2 GB (compute_disaggregate_accessibility) | 23.7 GB (compute_disaggregate_accessibility) | 10.2 GB | 4,600 GB |

- No run was stopped, for time or for memory, so no step or log lines from a stopped run apply.
- map_once and jit ran first, on the skim cache file left from the first run. The
  script then deleted the cache file for room (36 GB free on S:) and built the
  flipped files from the OMX files in 24.2 min.
- Compared: **jit against map_once IDENTICAL; flipped against map_once IDENTICAL.**
- Where the time went:
  - `flipped` was much faster wherever a step looks up many skims for a few zone
    pairs: `trip_destination` 434 s against map_once's 8,929 s,
    `non_mandatory_tour_scheduling` 64 s against 1,272 s, `trip_mode_choice` 16 s
    against 832 s, `compute_disaggregate_accessibility` 2,475 s against 3,749 s.
  - It was much slower in `compute_accessibility`, which reads a few skims for every
    zone pair: 13,724 s (3.8 h) against 366 s. See `flipped_accessibility_note.md`.
    Without that step, `flipped`'s steps took about 1 h against map_once's 4.7 h.
  - jit was slowest overall, mostly in `compute_disaggregate_accessibility` (8,861 s)
    and `trip_destination` (10,745 s). It holds fewer skim pages in memory (working
    set 13.6 GB), so it reads more from disk.
- No fix to `sandag_laptop.py` was needed in this run.

# SANDAG flipped again, with whole skims for every-pair lookups, 7 December 2026

`memmap-flipped` at e532099 (pull request 2's second commit: a skim looked up for
every zone pair is read whole). The report is `sandag_laptop_report_whole_skims.md`.

```
uv run python memmap_pr_testing/sandag_laptop.py --work S:/asim1_pr --again --stages code small runs compare --runs flipped
```

It ran from 16:52 to 18:21 and exited 0. The flipped files on S: from the run before
were reused, and the full-scale run had the `location_logsum_blocks` patch.

- Skim tests: 29 passed.
- Small (SANDAG's example data): in memory 649 s, flipped 677 s, **IDENTICAL**.
- Full scale, 10,000 households, finished, 52 steps:

  | flipped | before (d16f727) | now (e532099) |
  |---|---|---|
  | compute_accessibility | 13,724 s (3.8 h) | 486 s (8.1 min) |
  | whole run | 4.77 h | 1.09 h (steps 3,879 s) |
  | disk read | 4,600 GB | 48 GB |
  | own memory, highest | 14.2 GB | 14.3 GB |

  For comparison, map_once took 366 s in compute_accessibility.
  compute_disaggregate_accessibility took 2,473 s, as before.
- Compared with the map_once run from before: **flipped IDENTICAL, and jit IDENTICAL**.
- The report's run table lists only `flipped`, the run redone; map_once's and jit's
  are in `sandag_laptop_report.md`.

# Pull request 4 on Windows, 7 December 2026

`uv run python memmap_pr_testing/labels_windows_check.py` (`skim-label-lookups` at
97420d0 against `main` at e945c4c), 18:43 to 18:54, exit 0:
`labels_windows_report.md`. Skim tests 35 passed. MTC, MTC in 2 processes, ARC and SEMCOG
were each IDENTICAL to `main`, and 2%, 6%, 16% and -1% faster.

# SANDAG, all four pull requests combined

7 December 2026. `all-prs-combined` at 4e7736dd (pull request 1, pull request 2 with
e5320996, pull request 3 and pull request 4). Report: `sandag_laptop_report_all_prs.md`.

```
uv run python memmap_pr_testing/sandag_laptop.py --work S:/asim1_pr --branch all-prs-combined --again --stages code runs compare --runs flipped
```

- **The run.** It ran from 19:23 to 20:23 and exited 0.
  - Skim tests: 44 passed. The 15 more than before are pull request 4's tests.
  - The flipped files on S: were reused, not rebuilt.
  - The full-scale run (`flipped`, 10,000 households, `location_logsum_blocks`) finished all 52 steps in 0.98 h (steps 3,511 s).
  - Highest own memory was 14.3 GB, in compute_disaggregate_accessibility; disk read was 47 GB.
- **flipped against map_once: IDENTICAL.** map_once ran pull request 1's code, so this
  checks pull requests 3 and 4 at full scale as well.
- **Against the pull-request-2-only run: IDENTICAL**
  (`compare_asim1_runs.py S:/asim1_pr/full_flipped_pr2 S:/asim1_pr/full_flipped`).
  That run is kept in `S:/asim1_pr/full_flipped_pr2`, with `report_pr2.md` and `state_pr2.json`.
- The report's "Small" and "Full-scale skims" sections are carried over from the earlier runs:
  the small stage wasn't run again, and the flipped files were reused.

Steps' time, seconds: pull request 2 only (`sandag_laptop_report_whole_skims.md`, e5320996)
against all four combined (4e7736dd). Differences of under about 10% may be day-to-day
noise on this laptop. Percentages are given for steps of 5 s or more.

| step | PR 2 only | all four | difference |
|---|---|---|---|
| initialize_proto_population | 7.5 | 7.6 | +0.1 (+1%) |
| compute_disaggregate_accessibility | 2,473.2 | 2,166.5 | -306.7 (-12%) |
| initialize_landuse | 0.7 | 0.7 | +0.0 |
| initialize_households | 5.4 | 5.5 | +0.1 (+2%) |
| compute_accessibility | 486.2 | 485.9 | -0.3 (-0%) |
| av_ownership | 1.2 | 1.3 | +0.1 |
| auto_ownership_simulate | 0.9 | 1.0 | +0.1 |
| work_from_home | 0.8 | 0.8 | +0.0 |
| external_worker_identification | 2.6 | 2.7 | +0.1 |
| external_workplace_location | 1.4 | 1.4 | +0.0 |
| school_location | 27.2 | 24.5 | -2.7 (-10%) |
| workplace_location | 63.2 | 57.3 | -5.9 (-9%) |
| transit_pass_subsidy | 0.9 | 0.9 | +0.0 |
| transit_pass_ownership | 0.9 | 1.0 | +0.1 |
| vehicle_type_choice | 11.7 | 12.5 | +0.8 (+7%) |
| adjust_auto_operating_cost | 0.7 | 0.7 | +0.0 |
| transponder_ownership | 0.8 | 0.8 | +0.0 |
| free_parking | 0.9 | 0.9 | +0.0 |
| telecommute_frequency | 0.9 | 0.9 | +0.0 |
| telecommute_status | 0.9 | 0.9 | +0.0 |
| cdap_simulate | 9.8 | 9.8 | +0.0 (+0%) |
| mandatory_tour_frequency | 1.0 | 1.1 | +0.1 |
| mandatory_tour_scheduling | 29.9 | 25.9 | -4.0 (-13%) |
| school_escorting | 7.5 | 7.5 | +0.0 (+0%) |
| joint_tour_frequency_composition | 1.6 | 1.6 | +0.0 |
| external_joint_tour_identification | 1.4 | 1.4 | +0.0 |
| joint_tour_participation | 1.1 | 1.2 | +0.1 |
| joint_tour_destination | 11.2 | 10.4 | -0.8 (-7%) |
| external_joint_tour_destination | 3.7 | 3.8 | +0.1 |
| joint_tour_scheduling | 2.9 | 3.0 | +0.1 |
| non_mandatory_tour_frequency | 4.3 | 4.4 | +0.1 |
| external_non_mandatory_identification | 3.0 | 3.0 | +0.0 |
| non_mandatory_tour_destination | 78.2 | 69.8 | -8.4 (-11%) |
| external_non_mandatory_destination | 4.3 | 4.4 | +0.1 |
| non_mandatory_tour_scheduling | 64.5 | 60.3 | -4.2 (-7%) |
| vehicle_allocation | 2.5 | 2.5 | +0.0 |
| tour_mode_choice_simulate | 8.9 | 8.2 | -0.7 (-8%) |
| atwork_subtour_frequency | 1.0 | 1.0 | +0.0 |
| atwork_subtour_destination | 11.8 | 10.7 | -1.1 (-9%) |
| atwork_subtour_scheduling | 1.7 | 1.8 | +0.1 |
| atwork_subtour_mode_choice | 1.7 | 1.6 | -0.1 |
| stop_frequency | 2.7 | 2.9 | +0.2 |
| trip_purpose | 1.1 | 1.1 | +0.0 |
| trip_destination | 431.9 | 399.8 | -32.1 (-7%) |
| trip_purpose_and_destination | 1.0 | 1.0 | +0.0 |
| trip_scheduling | 1.5 | 1.5 | +0.0 |
| trip_mode_choice | 16.4 | 13.8 | -2.6 (-16%) |
| parking_location | 2.5 | 2.5 | +0.0 |
| write_data_dictionary | 2.2 | 2.1 | -0.1 |
| track_skim_usage | 1.0 | 0.9 | -0.1 |
| write_trip_matrices | 75.0 | 74.6 | -0.4 (-1%) |
| write_tables | 3.7 | 3.7 | +0.0 |
| **all steps** | **3,879** | **3,511** | **-368 (-9%)** |

# SANDAG with 1.x's multiprocessing

7 December 2026. `all-prs-combined` at 4e7736dd, `flipped` skims, 10,000 households, with
`location_logsum_blocks`, and 1.x's own multiprocessing. Report: `sandag_laptop_report_mp.md`
(its tables list the 3-process run).

```
uv run python memmap_pr_testing/sandag_laptop.py --work S:/asim1_pr --branch all-prs-combined --processes 4 --stages runs compare --runs flipped
```

The flipped files were reused, not rebuilt.

- **4 processes (`full_flipped_mp4`): stopped for memory** after 0.02 h, with "stopped: room for own
  memory 1.4 GB".
  - All four `mp_disaggregate_accessibility` workers had started, with 15,000 proto-persons each.
  - The log's last line was `Running workplace_location.accessibilities.sample.mngt_busi_scic_arts.presample
    with 15000 persons`, in compute_disaggregate_accessibility. The report says "in
    initialize_proto_population", the last step with a profile.
- **3 processes (`full_flipped_mp3`), the same command with `--processes 3`: finished.**
  - It ran 52 steps, from 21:56 to 22:47.
  - Whole run: 0.82 h, against 0.98 h in one process (16% less). Steps' time: 2,848 s, against
    3,511 s (19% less).
  - Highest own memory of any one process: 7.3 GB (write_trip_matrices). Highest working set: 14.2 GB.
  - Lowest room: 3.0 GB. Disk read: 74 GB, against 47 GB in one process.
- Worker and patch lines in `S:/asim1_pr/full_flipped_mp3.log`:
  - `run_asim1: worker process <name>, patches: ['location_logsum_blocks']` for every worker:
    mp_setup_skims, mp_init_proto_pop, mp_disaggregate_accessibility_apportion,
    mp_disaggregate_accessibility_0 to _2 and its coalesce, mp_initialize_hhs, mp_accessibility's apportion,
    _0 to _2 and coalesce, mp_households' apportion, _0 to _2 and coalesce, and mp_summarize (19 in all).
  - `location_logsum_blocks: 1845397 rows, 20000 choosers, 8 blocks (mp_disaggregate_accessibility_0)`,
    and the same for _1 (1,846,254 rows) and _2 (1,844,969 rows). Each of the three workers has three
    of these lines, one for each of disaggregate accessibility's location models (for example
    `1295565 rows, 20000 choosers, 6 blocks`).
  - In the 4-process try, the worker lines were there for _0 to _3, but no `location_logsum_blocks:`
    lines: it stopped in sampling, before the logsums.

Comparison line:

```
flipped_mp3 against map_once: DIFFERENT in 10 tables: accessibility (auOpRetail, auOpTotal, auPkRetail and 3 more); disaggregate_accessibility (othdiscr_accessibility_2); households (auOpRetail, auOpTotal, auPkRetail and 4 more); non_mandatory_tour_destination_accessibility (logsums); persons (school_location_logsum, school_modechoice_logsum, workplace_location_logsum and 1 more); proto_disaggregate_accessibility (othdiscr_accessibility, othdiscr_accessibility_0, othdiscr_accessibility_2 and 6 more); tours (destination_logsum, mode_choice_logsum, selected_vehicle and 2 more); trips (DRIVEALONE_NOTR_PM_LOW, WALK_PM, auto_op_cost and 58 more); vehicles (auto_operating_cost); workplace_location_accessibility (logsums)
```

## What differs

**As expected**, from adjust_auto_operating_cost's average taken in each process:
- vehicles' `auto_operating_cost`: all 17,843 rows, at most 0.08 (0.2%);
- what depends on it after that step:
  - tours' `mode_choice_logsum` and `destination_logsum`;
  - 2 tour modes and 2 selected vehicles;
  - trips' costs (`auto_op_cost`, `costOperatingDrive`, `cost_total`);
  - 10 trips' origins and destinations, and with them their distance, time, parking and
    microtransit columns;
  - 1 trip mode;
- tours' `tour_id_temp`;
- last-digit differences in the disaggregate accessibility logsums (about 1e-15):
  - households' `othdiscr_accessibility`;
  - `disaggregate_accessibility`;
  - `proto_disaggregate_accessibility`;
  - `workplace_location_accessibility`;
  - `non_mandatory_tour_destination_accessibility` (3 rows).

**Not on the expected list: values computed before adjust_auto_operating_cost.** No choice
before it differs: persons' school and work zones are the same for every person.
1. **`accessibility`** (compute_accessibility, split across the processes): `auOpRetail`,
   `auOpTotal`, `auPkRetail`, `auPkTotal`, `nmRetail` and `nmTotal`.
   - They differ in 20,898 to 24,300 of 24,333 zones, but only at float32's last digits: at most
     1.7e-7, relative 1e-7.
   - The same values copied to `households` differ likewise.
2. **persons' `workplace_location_logsum`**: 263 rows, at most 1.3e-7, the same size. Two
   `*_modechoice_logsum` columns differ at 1e-15 in 3 and 8 rows.
3. **persons' `school_location_logsum`**: 2,000 rows.
   - 1,999 of them differ at 1e-7, like the above. They are all grade-school students
     (school_segment 2).
   - **One differs by 0.023**: person 628997 (school_segment 1, school zone 3215), 5.8265
     against 5.8497. Its school zone is the same.
   - This one difference is bigger than float32 rounding and is worth looking into.

## Steps' time

One process (`sandag_laptop_report_all_prs.md`) against 3 processes. For 3 processes each
step's time is its slowest process's. Percentages are for steps of 5 s or more. Differences
of under about 10% may be day-to-day noise on this laptop.

| step | one process | 3 processes | difference |
|---|---|---|---|
| initialize_proto_population | 7.6 | 7.1 | -0.5 (-7%) |
| compute_disaggregate_accessibility | 2,166.5 | 1,913.4 | -253.1 (-12%) |
| initialize_landuse | 0.7 | 6.4 | +5.7 |
| initialize_households | 5.5 | 4.8 | -0.7 (-13%) |
| compute_accessibility | 485.9 | 203.2 | -282.7 (-58%) |
| av_ownership | 1.3 | 7.6 | +6.3 |
| auto_ownership_simulate | 1.0 | 0.3 | -0.7 |
| work_from_home | 0.8 | 0.1 | -0.7 |
| external_worker_identification | 2.7 | 1.0 | -1.7 |
| external_workplace_location | 1.4 | 13.1 | +11.7 |
| school_location | 24.5 | 23.1 | -1.4 (-6%) |
| workplace_location | 57.3 | 49.4 | -7.9 (-14%) |
| transit_pass_subsidy | 0.9 | 0.4 | -0.5 |
| transit_pass_ownership | 1.0 | 0.4 | -0.6 |
| vehicle_type_choice | 12.5 | 5.1 | -7.4 (-59%) |
| adjust_auto_operating_cost | 0.7 | 0.3 | -0.4 |
| transponder_ownership | 0.8 | 0.3 | -0.5 |
| free_parking | 0.9 | 0.4 | -0.5 |
| telecommute_frequency | 0.9 | 0.4 | -0.5 |
| telecommute_status | 0.9 | 0.3 | -0.6 |
| cdap_simulate | 9.8 | 9.9 | +0.1 (+1%) |
| mandatory_tour_frequency | 1.1 | 0.4 | -0.7 |
| mandatory_tour_scheduling | 25.9 | 13.3 | -12.6 (-49%) |
| school_escorting | 7.5 | 3.5 | -4.0 (-53%) |
| joint_tour_frequency_composition | 1.6 | 0.8 | -0.8 |
| external_joint_tour_identification | 1.4 | 0.5 | -0.9 |
| joint_tour_participation | 1.2 | 0.5 | -0.7 |
| joint_tour_destination | 10.4 | 8.6 | -1.8 (-17%) |
| external_joint_tour_destination | 3.8 | 3.3 | -0.5 |
| joint_tour_scheduling | 3.0 | 1.3 | -1.7 |
| non_mandatory_tour_frequency | 4.4 | 2.3 | -2.1 |
| external_non_mandatory_identification | 3.0 | 1.2 | -1.8 |
| non_mandatory_tour_destination | 69.8 | 58.3 | -11.5 (-16%) |
| external_non_mandatory_destination | 4.4 | 4.1 | -0.3 |
| non_mandatory_tour_scheduling | 60.3 | 43.2 | -17.1 (-28%) |
| vehicle_allocation | 2.5 | 1.4 | -1.1 |
| tour_mode_choice_simulate | 8.2 | 7.0 | -1.2 (-15%) |
| atwork_subtour_frequency | 1.0 | 0.5 | -0.5 |
| atwork_subtour_destination | 10.7 | 9.0 | -1.7 (-16%) |
| atwork_subtour_scheduling | 1.8 | 0.8 | -1.0 |
| atwork_subtour_mode_choice | 1.6 | 1.1 | -0.5 |
| stop_frequency | 2.9 | 1.3 | -1.6 |
| trip_purpose | 1.1 | 0.6 | -0.5 |
| trip_destination | 399.8 | 340.9 | -58.9 (-15%) |
| trip_purpose_and_destination | 1.0 | 0.7 | -0.3 |
| trip_scheduling | 1.5 | 1.0 | -0.5 |
| trip_mode_choice | 13.8 | 11.2 | -2.6 (-19%) |
| parking_location | 2.5 | 1.4 | -1.1 |
| write_data_dictionary | 2.1 | 3.2 | +1.1 |
| track_skim_usage | 0.9 | 4.9 | +4.0 |
| write_trip_matrices | 74.6 | 72.0 | -2.6 (-3%) |
| write_tables | 3.7 | 2.6 | -1.1 |
| **all steps** | **3,511** | **2,848** | **-663 (-19%)** |

# SANDAG with pull request 2's third commit: skims read whole shared by the processes

(Since split in two: the sharing is now pull request 5, `memmap_whole_skims: shared`, off by default;
the skim files built before the worker processes start are pull request 2's third commit. See
`../README.md`.)

8 December 2026. `all-prs-combined` at 848fcaf4 (pull request 2 with its third and fourth commits:
`memmap_whole_skims: shared`, the default, and the skim files built before the worker processes
start), `flipped` skims, 10,000 households, `location_logsum_blocks`. Report:
`sandag_laptop_report_shared.md`.

```
uv run python memmap_pr_testing/sandag_laptop.py --work S:/asim1_pr --branch all-prs-combined --again --stages code runs compare --runs flipped --processes 3 4 1 --tag shared
```

- Skim tests: 51 passed (with the fourth commit's Windows fix; at 31e3bc8d one test failed on
  Windows, see the README). The flipped files on S: were reused.
- **Identical**: `flipped_mp3_shared` against `flipped_mp3`, and `flipped_shared` against `flipped`
  and against `map_once`.
- **No faster, no smaller.**

  | run | whole run | steps' time | own memory, highest MB | room, lowest GB | disk read GB |
  |---|---|---|---|---|---|
  | 3 processes, shared | 0.82 h | 2,863 s | 7,291 (write_trip_matrices) | 2.6 | 76 |
  | 3 processes, before | 0.82 h | 2,848 s | 7,288 (write_trip_matrices) | 3.0 | 74 |
  | 1 process, shared | 0.98 h | 3,512 s | 14,171 (compute_disaggregate_accessibility) | 7.6 | 49 |
  | 1 process, before | 0.98 h | 3,511 s | 14,265 (compute_disaggregate_accessibility) | 7.0 | 47 |

  Every step within the laptop's run-to-run noise (compute_accessibility in 3 processes 221 s
  against 203 s; in one, 491 against 486).
- **4 processes stopped for memory again**, as before: at 0.02 h, room 1.4 GB, at the start of
  compute_disaggregate_accessibility (the report names initialize_proto_population, the last step
  with a profile).
- **Only 14 skims were read whole** (1.3 GB of files; their names are in `S:/asim1_pr`'s flipped
  folder, under `whole/`). Most likely compute_accessibility's: at 4,947 zones, destination
  sampling and the location logsums rarely look up enough of a block of zone pairs for it to count
  as full. So before the change each process's own copies came to 1.3 GB at most, mostly in the
  accessibility workers, which run after disaggregate accessibility's, not alongside them.

**What this says.** Sharing the skims read whole works and changes no result, but on this laptop
there was little to share: the memory that limits SANDAG to 3 processes is disaggregate
accessibility's own tables (14 GB in one process), not skims. It would matter with many
processes (SANDAG's `settings_mp.yaml` asks for 10 accessibility processes: up to 13 GB of copies),
which this laptop can't run.
