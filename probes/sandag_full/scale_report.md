# SANDAG at full scale: the whole model in asim_core

Written by `run_scale.py`; every number is in `scale_results.json`. SANDAG's ABM3 example (commit 68b23d4) on its full-scale data: 4,947 TAZs, 24,333 MAZs, 1,276,883 households. One thread per process; SANDAG's settings with shadow pricing off and the sample size changed. Skims: asim_core's skim file (172 GB, memory-mapped), read the default way or flipped (`skim_access: flipped`). Runs in several processes (`--processes`) use SANDAG's own multiprocess groups, each process one thread; they are in their own section, the others are runs in one process.

- **Steps' time**: the sum of the 52 steps' wall times (opening the skims, 5 s, and building the steps, about 10 s, are not in it).
- **Own memory**: the process's private bytes. **Process**: its working set, which also holds the skim file's pages it has mapped; those fill whatever memory is free, so the process peak says more about the laptop's memory than about the model.
- **Lowest available**: the system's, during the run. A run is stopped when the available memory plus the process's mapped skim pages (clean pages Windows can drop) falls below 1.5 GB.

Every run, in order (several processes: a step's own memory is its processes' peaks added up; all processes' own peak is the parent's reading of the processes' private bytes together, every quarter second; earlier runs didn't record it):

| households | skims | processes | result | steps' time, s | own peak MB (step) | process peak MB (step) | all processes' own peak MB | lowest available GB | asim_core |
|---|---|---|---|---|---|---|---|---|---|
| 1,000 | default | 1 | finished | 2,612 | 7,296 (compute_accessibility) | 23,729 (compute_disaggregate_accessibility) |  | 0.0 | before 292d387 |
| 25,000 | default | 1 | failed in trip_purpose_and_destination | 21,142 | 7,353 (compute_accessibility) | 24,123 (compute_disaggregate_accessibility) |  | 0.0 | before 292d387 |
| 25,000 | flipped | 1 | failed in trip_purpose_and_destination | 3,439 | 7,346 (compute_accessibility) | 23,436 (compute_disaggregate_accessibility) |  | 0.0 | before 292d387 |
| 25,000 | flipped | 1 | finished | 2,490 | 7,351 (compute_accessibility) | 22,473 (compute_disaggregate_accessibility) |  | 0.5 | 124e3570 |
| 100,000 | flipped | 1 | finished | 5,463 | 7,581 (write_trip_matrices) | 22,370 (compute_disaggregate_accessibility) |  | 0.6 | 124e3570 |

## Failed trips, and flipped files built

Trips with no destination in trip_destination; trip_purpose_and_destination chooses them and their half-tour's other trips again (SANDAG: `MAX_ITERATIONS: 2`), then drops those still failed.

| households | skims | failed in trip_destination | chosen again (with leg mates) | iterations | dropped at the end | flipped files built in this run |
|---|---|---|---|---|---|---|
| 25,000 | flipped | 3 | 4 | 2 | 3 | none |
| 100,000 | flipped | 3 | 4 | 2 | 3 | none |

## The accessibility steps

Both are fixed costs: disaggregate accessibility's 5,000 sampled origins and compute_accessibility's 24,333 x 24,333 MAZ pairs (in batches of about a million pairs) don't depend on the sample.

| households | skims | disaggregate accessibility s | its own peak MB | compute_accessibility s | its own peak MB |
|---|---|---|---|---|---|
| 1,000 | default | 1,007 | 4,484 | 131.5 | 7,296 |
| 25,000 | default | 1,014 | 4,482 | 133.8 | 7,353 |
| 25,000 | flipped | 1,029 | 5,975 | 162.7 | 7,351 |
| 100,000 | flipped | 1,017 | 5,963 | 163.0 | 7,472 |

Disaggregate accessibility, default against flipped skims: 25,000 households 1,014 s against 1,029 s.

## The largest rung that finished: 100,000 households, flipped skims

Steps 5,463 s (1.52 h), CPU 2,605 s. Rows at the end: households 100,000, persons 256,854, tours 353,591, trips 1,005,675, vehicles 178,337. Output files 2,083 MB (deleted after measuring).

The five slowest steps:

| step | s | of the steps' time |
|---|---|---|
| trip_destination | 2,596 | 48% |
| compute_disaggregate_accessibility | 1,017 | 19% |
| workplace_location | 258 | 5% |
| non_mandatory_tour_scheduling | 257 | 5% |
| non_mandatory_tour_destination | 254 | 5% |

The five with the most own memory:

| step | own peak MB | process peak MB |
|---|---|---|
| write_trip_matrices | 7,581 | 7,700 |
| compute_accessibility | 7,472 | 7,452 |
| trip_mode_choice | 6,595 | 8,313 |
| write_tables | 6,173 | 3,941 |
| compute_disaggregate_accessibility | 5,963 | 22,370 |

## Per household between rungs, flipped skims

Fixed: the accessibility steps (about 1,180 s; own peak about 7.4 GB in compute_accessibility), whatever the sample.

| between | household steps' own peak MB (step) | household steps' own peak, KB per household | overall own peak, KB per household | steps' time, ms per household |
|---|---|---|---|---|
| 25,000 to 100,000 | 4,662 (write_trip_matrices) to 7,581 (write_trip_matrices) | 39.9 | 3.1 | 39.6 |

A straight line through 25,000 and 100,000 households (two points only; the whole region's households may not behave like a sample's):

| households | own peak GB | steps' time h |
|---|---|---|
| 250,000 | 13.1 | 3.2 |
| 500,000 | 22.6 | 5.9 |
| 750,000 | 32.1 | 8.7 |
| 1,000,000 | 41.6 | 11.4 |
| 1,276,883 (all) | 52.1 | 14.5 |

28 GB of own memory at about 641,739 households; 6 hours of steps at about 507,075.

## Default against flipped skims

| households | default | flipped | default s | flipped s | default / flipped | default own MB | flipped own MB |
|---|---|---|---|---|---|---|---|
| 25,000 | failed in trip_purpose_and_destination | finished | 21,142 | 2,490 |  | 7,353 | 7,351 |

## 25,000 households, default skims: failed in trip_purpose_and_destination

```
Traceback (most recent call last):
  File "S:\Projects\asmin\activitysim\probes\sandag_full\run_scale.py", line 171, in child
    runner.run(steps, store, StepLog(split_memory=True), start_note="input files only; every step computed")
  File "S:\Projects\asmin\activitysim\asim_core\src\asim_core\runner.py", line 182, in run
    written = self._run_component(step, store, resolved[step], computed_cols, report.warnings)
  File "S:\Projects\asmin\activitysim\asim_core\src\asim_core\runner.py", line 230, in _run_component
    outputs = comp.run(ctx) or {}
  File "S:\Projects\asmin\activitysim\asim_core\src\asim_core\components\trip_purpose_and_destination.py", line 47, in run
    raise NotImplementedError(f"{STEP}: {int(trips.failed.sum())} trips failed in trip_destination; "
NotImplementedError: trip_purpose_and_destination: 3 trips failed in trip_destination; choosing them again is not supported yet
```

## Per step, every run

Wall seconds / own peak MB, per step and run (several processes: the slowest process's seconds, the processes' own peaks added up).

| step | 1,000 default | 25,000 default | 25,000 flipped | 100,000 flipped |
|---|---|---|---|---|
| initialize_proto_population | 1.4 / 2,468 | 1.4 / 2,466 | 2.0 / 2,478 | 2.1 / 2,481 |
| compute_disaggregate_accessibility | 1,006.7 / 4,484 | 1,014.0 / 4,482 | 1,029.2 / 5,975 | 1,017.4 / 5,963 |
| initialize_landuse | 0.2 / 2,720 | 0.2 / 2,732 | 0.1 / 2,775 | 0.2 / 2,743 |
| initialize_households | 1.1 / 3,397 | 2.5 / 3,641 | 2.5 / 3,629 | 5.5 / 3,799 |
| compute_accessibility | 131.5 / 7,296 | 133.8 / 7,353 | 162.7 / 7,351 | 163.0 / 7,472 |
| av_ownership | 0.0 / 2,972 | 0.0 / 3,033 | 0.1 / 3,022 | 0.2 / 3,157 |
| auto_ownership_simulate | 0.0 / 2,972 | 0.1 / 3,035 | 0.1 / 3,026 | 0.5 / 3,219 |
| work_from_home | 0.0 / 2,972 | 0.0 / 3,041 | 0.0 / 3,031 | 0.1 / 3,182 |
| external_worker_identification | 0.0 / 2,973 | 0.0 / 3,047 | 0.0 / 3,037 | 0.1 / 3,184 |
| external_workplace_location | 0.7 / 2,977 | 7.6 / 3,053 | 0.2 / 3,237 | 0.6 / 3,419 |
| school_location | 13.3 / 3,150 | 104.5 / 3,493 | 31.9 / 3,881 | 94.3 / 4,671 |
| workplace_location | 16.9 / 3,204 | 116.0 / 3,556 | 83.5 / 4,040 | 258.5 / 4,612 |
| transit_pass_subsidy | 0.0 / 3,012 | 0.1 / 3,027 | 1.8 / 3,012 | 2.3 / 3,246 |
| transit_pass_ownership | 0.0 / 3,012 | 0.0 / 3,042 | 0.0 / 3,026 | 0.2 / 3,295 |
| vehicle_type_choice | 0.5 / 3,076 | 12.4 / 3,788 | 15.0 / 3,777 | 57.5 / 4,069 |
| adjust_auto_operating_cost | 0.0 / 2,966 | 0.0 / 3,065 | 0.0 / 3,007 | 0.0 / 3,239 |
| transponder_ownership | 0.0 / 2,966 | 0.0 / 3,066 | 0.1 / 3,015 | 0.2 / 3,255 |
| free_parking | 0.0 / 2,966 | 0.0 / 3,066 | 0.0 / 3,020 | 0.1 / 3,278 |
| telecommute_frequency | 0.0 / 2,967 | 0.0 / 3,066 | 0.0 / 3,022 | 0.1 / 3,289 |
| telecommute_status | 0.0 / 2,967 | 0.0 / 3,066 | 0.0 / 3,024 | 0.1 / 3,278 |
| cdap_simulate | 0.1 / 2,969 | 0.3 / 3,121 | 0.5 / 3,097 | 1.8 / 3,549 |
| mandatory_tour_frequency | 0.0 / 2,970 | 0.1 / 3,091 | 0.1 / 3,066 | 0.3 / 3,373 |
| mandatory_tour_scheduling | 104.0 / 3,179 | 1,446.5 / 3,417 | 56.6 / 3,694 | 194.7 / 4,011 |
| school_escorting | 0.9 / 3,011 | 12.3 / 3,807 | 15.9 / 3,788 | 58.1 / 4,849 |
| joint_tour_frequency_composition | 0.1 / 3,011 | 0.5 / 3,192 | 0.5 / 3,187 | 2.2 / 3,808 |
| external_joint_tour_identification | 0.0 / 3,011 | 0.1 / 3,123 | 0.0 / 3,112 | 0.0 / 3,490 |
| joint_tour_participation | 0.1 / 3,011 | 0.2 / 3,203 | 0.3 / 3,192 | 1.0 / 3,942 |
| joint_tour_destination | 3.0 / 3,028 | 213.6 / 3,310 | 5.9 / 3,583 | 46.2 / 4,489 |
| external_joint_tour_destination | 0.1 / 3,023 | 0.6 / 3,185 | 0.3 / 3,410 | 0.4 / 3,680 |
| joint_tour_scheduling | 0.0 / 3,010 | 2.8 / 3,272 | 2.0 / 3,317 | 8.0 / 3,627 |
| non_mandatory_tour_frequency | 0.2 / 3,036 | 4.0 / 3,754 | 4.1 / 3,710 | 16.1 / 4,165 |
| external_non_mandatory_identification | 0.0 / 3,007 | 0.1 / 3,185 | 0.1 / 3,230 | 0.2 / 3,630 |
| non_mandatory_tour_destination | 18.5 / 3,152 | 156.7 / 3,658 | 50.4 / 4,439 | 253.8 / 5,365 |
| external_non_mandatory_destination | 0.3 / 3,008 | 0.6 / 3,123 | 0.5 / 3,291 | 1.0 / 3,808 |
| non_mandatory_tour_scheduling | 142.2 / 3,093 | 2,731.3 / 3,492 | 80.1 / 3,772 | 257.3 / 4,360 |
| vehicle_allocation | 0.1 / 3,050 | 4.3 / 3,270 | 5.0 / 3,256 | 14.3 / 4,306 |
| tour_mode_choice_simulate | 2.3 / 3,049 | 613.2 / 3,230 | 4.3 / 3,467 | 12.8 / 4,553 |
| atwork_subtour_frequency | 0.0 / 3,047 | 0.1 / 3,149 | 0.1 / 3,142 | 0.2 / 3,732 |
| atwork_subtour_destination | 5.5 / 3,137 | 126.4 / 3,567 | 7.9 / 3,900 | 31.6 / 4,639 |
| atwork_subtour_scheduling | 0.0 / 3,047 | 0.6 / 3,285 | 0.7 / 3,147 | 2.7 / 3,638 |
| atwork_subtour_mode_choice | 0.4 / 3,047 | 7.7 / 3,258 | 0.5 / 3,345 | 1.4 / 3,942 |
| stop_frequency | 0.1 / 3,047 | 0.9 / 3,363 | 0.9 / 3,286 | 3.6 / 4,261 |
| trip_purpose | 0.0 / 3,047 | 0.1 / 3,164 | 0.1 / 3,131 | 0.6 / 3,879 |
| trip_destination | 1,004.5 / 3,287 | 14,426.4 / 4,063 | 764.5 / 4,407 | 2,595.5 / 5,796 |
| trip_purpose_and_destination | 0.0 / 2,965 | 0.0 / 3,155 | 0.3 / 3,201 | 1.1 / 3,985 |
| trip_scheduling | 0.1 / 2,968 |  | 0.5 / 3,246 | 2.3 / 4,058 |
| trip_mode_choice | 82.8 / 2,978 |  | 30.6 / 4,008 | 125.0 / 6,595 |
| parking_location | 0.3 / 2,993 |  | 6.7 / 3,516 | 27.1 / 4,523 |
| write_data_dictionary | 0.1 / 2,993 |  | 0.1 / 3,260 | 0.1 / 4,177 |
| track_skim_usage | 0.0 / 2,993 |  | 0.0 / 3,260 | 0.0 / 4,177 |
| write_trip_matrices | 72.5 / 3,702 |  | 114.6 / 4,662 | 176.2 / 7,581 |
| write_tables | 1.4 / 3,099 |  | 6.7 / 3,813 | 24.4 / 6,173 |

