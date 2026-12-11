# 1.x on SANDAG's full-scale model with memory-mapped skims

- Windows-11-10.0.26300-SP0, Python 3.13.2, 24 CPUs, 30 GB memory
- work folder `S:\asim1_pr`: 199 GB free at the check; needed then 170 GB
- skims: 1755 matrices of 4,947 zones, 160 GB as 1.x holds them
- households 10,000; explicit chunks: accessibility 100 origins, location choices 2000 choosers

## 1.x: `memmap-flipped`

- commit d16f7274d3f1e82aaee141d8691404a2c37eef99
- imported from `S:\asim1_pr\src\activitysim\__init__.py`
- tests: exit 0, 27 passed, 847 warnings in 8.90s

## Small: SANDAG's example data, 2,000 households

| run | exit | time | own memory, highest MB | working set, highest MB |
|---|---|---|---|---|
| small_in_memory | 0 | 654 s | 6,143 | 6,119 |
| small_flipped | 0 | 676 s | 5,174 | 5,472 |

flipped against in memory: IDENTICAL

## Full-scale skims, built from the OMX files

- flipped files: 24.2 min, 160 GB, 6 files (exit 0); room for own memory, lowest, 15.1 GB
- skim cache file: 33.7 min, 160 GB (exit 0); room for own memory, lowest, 18.3 GB; deleted after its runs, for room

## Whole model, full scale

1.x's location logsums in blocks of choosers (harness patch `location_logsum_blocks`): flipped yes; map_once yes; jit yes.

Own memory: the process's private bytes (Windows) or anonymous memory (Linux), the highest of any step. Working set: with the skim pages mapped. Room: for the processes' own memory, the lowest. Disk read: all drives, during the run.

| skims | result | steps done | steps' time | own memory, highest MB (step) | working set, highest MB (step) | room, lowest GB | disk read GB |
|---|---|---|---|---|---|---|---|
| flipped | finished | 52 | 17,135 s (4.8 h) | 14,172 (compute_disaggregate_accessibility) | 23,742 (compute_disaggregate_accessibility) | 10.2 | 4,600 |
| map_once | finished | 52 | 17,342 s (4.8 h) | 14,175 (compute_disaggregate_accessibility) | 23,313 (trip_destination) | 6.9 | 4,459 |
| jit | finished | 52 | 25,275 s (7.0 h) | 13,842 (compute_disaggregate_accessibility) | 13,596 (compute_disaggregate_accessibility) | 9.2 | 5,188 |

Steps' time, seconds:

| step | flipped | map_once | jit |
|---|---|---|---|
| initialize_proto_population | 8.4 | 8.0 | 8.2 |
| compute_disaggregate_accessibility | 2,474.7 | 3,749.4 | 8,860.7 |
| initialize_landuse | 0.7 | 0.6 | 0.2 |
| initialize_households | 5.8 | 5.0 | 4.4 |
| compute_accessibility | 13,724.1 | 365.9 | 408.6 |
| av_ownership | 2.0 | 1.2 | 0.7 |
| auto_ownership_simulate | 1.3 | 0.8 | 0.3 |
| work_from_home | 1.0 | 0.7 | 0.2 |
| external_worker_identification | 2.8 | 2.2 | 6.4 |
| external_workplace_location | 2.3 | 5.2 | 5.4 |
| school_location | 30.6 | 111.3 | 157.4 |
| workplace_location | 64.9 | 167.1 | 268.3 |
| transit_pass_subsidy | 1.0 | 1.3 | 0.7 |
| transit_pass_ownership | 1.1 | 0.9 | 0.3 |
| vehicle_type_choice | 11.0 | 12.8 | 10.4 |
| adjust_auto_operating_cost | 0.8 | 0.7 | 0.1 |
| transponder_ownership | 1.0 | 0.8 | 0.2 |
| free_parking | 1.0 | 0.8 | 0.2 |
| telecommute_frequency | 1.0 | 0.8 | 0.2 |
| telecommute_status | 1.0 | 0.8 | 0.2 |
| cdap_simulate | 9.9 | 9.7 | 9.1 |
| mandatory_tour_frequency | 1.1 | 0.9 | 0.3 |
| mandatory_tour_scheduling | 29.5 | 669.1 | 722.5 |
| school_escorting | 7.6 | 9.1 | 7.7 |
| joint_tour_frequency_composition | 1.7 | 1.8 | 0.8 |
| external_joint_tour_identification | 1.5 | 1.7 | 1.8 |
| joint_tour_participation | 1.3 | 1.3 | 0.4 |
| joint_tour_destination | 11.8 | 174.9 | 199.7 |
| external_joint_tour_destination | 3.7 | 4.3 | 6.3 |
| joint_tour_scheduling | 3.1 | 3.3 | 2.2 |
| non_mandatory_tour_frequency | 4.3 | 4.7 | 3.6 |
| external_non_mandatory_identification | 3.2 | 3.0 | 6.6 |
| non_mandatory_tour_destination | 81.2 | 245.5 | 367.7 |
| external_non_mandatory_destination | 4.5 | 4.8 | 7.9 |
| non_mandatory_tour_scheduling | 64.3 | 1,272.3 | 1,534.2 |
| vehicle_allocation | 2.6 | 3.9 | 2.9 |
| tour_mode_choice_simulate | 9.0 | 235.8 | 330.9 |
| atwork_subtour_frequency | 1.1 | 1.2 | 0.2 |
| atwork_subtour_destination | 12.4 | 115.7 | 141.3 |
| atwork_subtour_scheduling | 1.9 | 2.1 | 1.0 |
| atwork_subtour_mode_choice | 1.8 | 5.3 | 6.4 |
| stop_frequency | 2.9 | 3.0 | 2.0 |
| trip_purpose | 1.2 | 1.2 | 0.3 |
| trip_destination | 433.8 | 8,929.2 | 10,744.8 |
| trip_purpose_and_destination | 1.1 | 1.0 | 0.2 |
| trip_scheduling | 1.5 | 1.5 | 0.6 |
| trip_mode_choice | 16.1 | 832.0 | 958.9 |
| parking_location | 2.5 | 2.9 | 1.5 |
| write_data_dictionary | 2.2 | 2.3 | 1.2 |
| track_skim_usage | 1.0 | 0.9 | 0.1 |
| write_trip_matrices | 74.6 | 357.6 | 476.5 |
| write_tables | 3.9 | 3.3 | 2.4 |

## Results compared

- jit against map_once: IDENTICAL
- flipped against map_once: IDENTICAL

