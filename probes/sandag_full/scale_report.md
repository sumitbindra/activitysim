# SANDAG at full scale: the whole model in one asim_core process

Written by `run_scale.py`; every number is in `scale_results.json`. SANDAG's ABM3 example (commit 68b23d4) on its full-scale data: 4,947 TAZs, 24,333 MAZs, 1,276,883 households. One process, one thread; SANDAG's settings with shadow pricing off and the sample size changed. Skims: asim_core's skim file (172 GB, memory-mapped), read the default way or flipped (`skim_access: flipped`).

- **Steps' time**: the sum of the 52 steps' wall times (opening the skims, 5 s, and building the steps, about 10 s, are not in it).
- **Own memory**: the process's private bytes. **Process**: its working set, which also holds the skim file's pages it has mapped; those fill whatever memory is free, so the process peak says more about the laptop's memory than about the model.
- **Lowest available**: the system's, during the run. A run is stopped when the available memory plus the process's mapped skim pages (clean pages Windows can drop) falls below 1.5 GB.

| households | skims | result | steps' time, s | own peak MB (step) | process peak MB (step) | lowest available GB |
|---|---|---|---|---|---|---|
| 1,000 | default | finished | 2,612 | 7,296 (compute_accessibility) | 23,729 (compute_disaggregate_accessibility) | 0.0 |
| 25,000 | default | failed in trip_purpose_and_destination | 21,142 | 7,353 (compute_accessibility) | 24,123 (compute_disaggregate_accessibility) | 0.0 |
| 25,000 | flipped | failed in trip_purpose_and_destination | 3,439 | 7,346 (compute_accessibility) | 23,436 (compute_disaggregate_accessibility) | 0.0 |

## The accessibility steps

Both are fixed costs: disaggregate accessibility's 5,000 sampled origins and compute_accessibility's 24,333 x 24,333 MAZ pairs (in batches of about a million pairs) don't depend on the sample.

| households | skims | disaggregate accessibility s | its own peak MB | compute_accessibility s | its own peak MB |
|---|---|---|---|---|---|
| 1,000 | default | 1,007 | 4,484 | 131.5 | 7,296 |
| 25,000 | default | 1,014 | 4,482 | 133.8 | 7,353 |
| 25,000 | flipped | 2,159 | 6,037 | 160.5 | 7,346 |

Disaggregate accessibility, default against flipped skims: 25,000 households 1,014 s against 2,159 s.

## The largest rung that finished: 1,000 households, default skims

Steps 2,612 s (0.73 h), CPU 786 s. Rows at the end: households 1,000, persons 2,491, tours 3,501, trips 10,034, vehicles 1,782. Output files 315 MB (deleted after measuring).

The five slowest steps:

| step | s | of the steps' time |
|---|---|---|
| compute_disaggregate_accessibility | 1,007 | 39% |
| trip_destination | 1,004 | 38% |
| non_mandatory_tour_scheduling | 142 | 5% |
| compute_accessibility | 132 | 5% |
| mandatory_tour_scheduling | 104 | 4% |

The five with the most own memory:

| step | own peak MB | process peak MB |
|---|---|---|
| compute_accessibility | 7,296 | 23,297 |
| compute_disaggregate_accessibility | 4,484 | 23,729 |
| write_trip_matrices | 3,702 | 22,016 |
| initialize_households | 3,397 | 22,373 |
| trip_destination | 3,287 | 22,683 |

## Default against flipped skims

| households | default | flipped | default s | flipped s | default / flipped | default own MB | flipped own MB |
|---|---|---|---|---|---|---|---|
| 25,000 | failed in trip_purpose_and_destination | failed in trip_purpose_and_destination | 21,142 | 3,439 |  | 7,353 | 7,346 |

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

## 25,000 households, flipped skims: failed in trip_purpose_and_destination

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

Wall seconds / own peak MB, per step and run.

| step | 1,000 default | 25,000 default | 25,000 flipped |
|---|---|---|---|
| initialize_proto_population | 1.4 / 2,468 | 1.4 / 2,466 | 2.0 / 2,467 |
| compute_disaggregate_accessibility | 1,006.7 / 4,484 | 1,014.0 / 4,482 | 2,158.9 / 6,037 |
| initialize_landuse | 0.2 / 2,720 | 0.2 / 2,732 | 0.2 / 2,760 |
| initialize_households | 1.1 / 3,397 | 2.5 / 3,641 | 3.0 / 3,629 |
| compute_accessibility | 131.5 / 7,296 | 133.8 / 7,353 | 160.5 / 7,346 |
| av_ownership | 0.0 / 2,972 | 0.0 / 3,033 | 0.0 / 3,027 |
| auto_ownership_simulate | 0.0 / 2,972 | 0.1 / 3,035 | 0.1 / 3,034 |
| work_from_home | 0.0 / 2,972 | 0.0 / 3,041 | 0.0 / 3,036 |
| external_worker_identification | 0.0 / 2,973 | 0.0 / 3,047 | 0.0 / 3,042 |
| external_workplace_location | 0.7 / 2,977 | 7.6 / 3,053 | 0.2 / 3,243 |
| school_location | 13.3 / 3,150 | 104.5 / 3,493 | 30.2 / 3,871 |
| workplace_location | 16.9 / 3,204 | 116.0 / 3,556 | 77.5 / 4,017 |
| transit_pass_subsidy | 0.0 / 3,012 | 0.1 / 3,027 | 1.9 / 3,012 |
| transit_pass_ownership | 0.0 / 3,012 | 0.0 / 3,042 | 0.1 / 3,021 |
| vehicle_type_choice | 0.5 / 3,076 | 12.4 / 3,788 | 14.7 / 3,783 |
| adjust_auto_operating_cost | 0.0 / 2,966 | 0.0 / 3,065 | 0.0 / 3,050 |
| transponder_ownership | 0.0 / 2,966 | 0.0 / 3,066 | 0.0 / 3,052 |
| free_parking | 0.0 / 2,966 | 0.0 / 3,066 | 0.0 / 3,050 |
| telecommute_frequency | 0.0 / 2,967 | 0.0 / 3,066 | 0.0 / 3,052 |
| telecommute_status | 0.0 / 2,967 | 0.0 / 3,066 | 0.0 / 3,050 |
| cdap_simulate | 0.1 / 2,969 | 0.3 / 3,121 | 0.4 / 3,103 |
| mandatory_tour_frequency | 0.0 / 2,970 | 0.1 / 3,091 | 0.1 / 3,072 |
| mandatory_tour_scheduling | 104.0 / 3,179 | 1,446.5 / 3,417 | 56.3 / 3,673 |
| school_escorting | 0.9 / 3,011 | 12.3 / 3,807 | 15.7 / 3,688 |
| joint_tour_frequency_composition | 0.1 / 3,011 | 0.5 / 3,192 | 0.6 / 3,178 |
| external_joint_tour_identification | 0.0 / 3,011 | 0.1 / 3,123 | 0.0 / 3,108 |
| joint_tour_participation | 0.1 / 3,011 | 0.2 / 3,203 | 0.3 / 3,188 |
| joint_tour_destination | 3.0 / 3,028 | 213.6 / 3,310 | 6.1 / 3,554 |
| external_joint_tour_destination | 0.1 / 3,023 | 0.6 / 3,185 | 0.3 / 3,333 |
| joint_tour_scheduling | 0.0 / 3,010 | 2.8 / 3,272 | 1.9 / 3,235 |
| non_mandatory_tour_frequency | 0.2 / 3,036 | 4.0 / 3,754 | 4.1 / 3,698 |
| external_non_mandatory_identification | 0.0 / 3,007 | 0.1 / 3,185 | 0.0 / 3,154 |
| non_mandatory_tour_destination | 18.5 / 3,152 | 156.7 / 3,658 | 49.6 / 4,275 |
| external_non_mandatory_destination | 0.3 / 3,008 | 0.6 / 3,123 | 0.5 / 3,293 |
| non_mandatory_tour_scheduling | 142.2 / 3,093 | 2,731.3 / 3,492 | 79.7 / 3,761 |
| vehicle_allocation | 0.1 / 3,050 | 4.3 / 3,270 | 5.8 / 3,255 |
| tour_mode_choice_simulate | 2.3 / 3,049 | 613.2 / 3,230 | 4.3 / 3,469 |
| atwork_subtour_frequency | 0.0 / 3,047 | 0.1 / 3,149 | 0.1 / 3,132 |
| atwork_subtour_destination | 5.5 / 3,137 | 126.4 / 3,567 | 7.7 / 3,904 |
| atwork_subtour_scheduling | 0.0 / 3,047 | 0.6 / 3,285 | 0.7 / 3,145 |
| atwork_subtour_mode_choice | 0.4 / 3,047 | 7.7 / 3,258 | 0.5 / 3,345 |
| stop_frequency | 0.1 / 3,047 | 0.9 / 3,363 | 1.0 / 3,276 |
| trip_purpose | 0.0 / 3,047 | 0.1 / 3,164 | 0.2 / 3,146 |
| trip_destination | 1,004.5 / 3,287 | 14,426.4 / 4,063 | 754.0 / 4,395 |
| trip_purpose_and_destination | 0.0 / 2,965 | 0.0 / 3,155 | 0.0 / 3,137 |
| trip_scheduling | 0.1 / 2,968 |  |  |
| trip_mode_choice | 82.8 / 2,978 |  |  |
| parking_location | 0.3 / 2,993 |  |  |
| write_data_dictionary | 0.1 / 2,993 |  |  |
| track_skim_usage | 0.0 / 2,993 |  |  |
| write_trip_matrices | 72.5 / 3,702 |  |  |
| write_tables | 1.4 / 3,099 |  |  |

