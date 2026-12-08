# 1.x on SANDAG's full-scale model with memory-mapped skims

- Windows-11-10.0.26300-SP0, Python 3.13.2, 24 CPUs, 30 GB memory
- work folder `S:\asim1_pr`: 199 GB free at the check; needed then 170 GB
- skims: 1755 matrices of 4,947 zones, 160 GB as 1.x holds them
- households 10,000; explicit chunks: accessibility 100 origins, location choices 2000 choosers

## 1.x: `memmap-flipped`

- commit e5320996155355e4dbf3f2fa17a03c69747dce14
- imported from `S:\asim1_pr\src\activitysim\__init__.py`
- tests: exit 0, 29 passed, 847 warnings in 10.42s

## Small: SANDAG's example data, 2,000 households

| run | exit | time | own memory, highest MB | working set, highest MB |
|---|---|---|---|---|
| small_in_memory | 0 | 649 s | 6,141 | 6,118 |
| small_flipped | 0 | 677 s | 5,289 | 5,269 |

flipped against in memory: IDENTICAL

## Full-scale skims, built from the OMX files

- flipped files: 24.2 min, 160 GB, 6 files (exit 0); room for own memory, lowest, 15.1 GB
- skim cache file: 33.7 min, 160 GB (exit 0); room for own memory, lowest, 18.3 GB; deleted after its runs, for room

## Whole model, full scale

1.x's location logsums in blocks of choosers (harness patch `location_logsum_blocks`): flipped yes; map_once yes; jit yes.

Own memory: the process's private bytes (Windows) or anonymous memory (Linux), the highest of any step. Working set: with the skim pages mapped. Room: for the processes' own memory, the lowest. Disk read: all drives, during the run.

| skims | result | steps done | steps' time | own memory, highest MB (step) | working set, highest MB (step) | room, lowest GB | disk read GB |
|---|---|---|---|---|---|---|---|
| flipped | finished | 52 | 3,879 s (1.1 h) | 14,266 (compute_disaggregate_accessibility) | 22,333 (compute_disaggregate_accessibility) | 6.8 | 48 |

Steps' time, seconds:

| step | flipped |
|---|---|
| initialize_proto_population | 7.5 |
| compute_disaggregate_accessibility | 2,473.2 |
| initialize_landuse | 0.7 |
| initialize_households | 5.4 |
| compute_accessibility | 486.2 |
| av_ownership | 1.2 |
| auto_ownership_simulate | 0.9 |
| work_from_home | 0.8 |
| external_worker_identification | 2.6 |
| external_workplace_location | 1.4 |
| school_location | 27.2 |
| workplace_location | 63.2 |
| transit_pass_subsidy | 0.9 |
| transit_pass_ownership | 0.9 |
| vehicle_type_choice | 11.7 |
| adjust_auto_operating_cost | 0.7 |
| transponder_ownership | 0.8 |
| free_parking | 0.9 |
| telecommute_frequency | 0.9 |
| telecommute_status | 0.9 |
| cdap_simulate | 9.8 |
| mandatory_tour_frequency | 1.0 |
| mandatory_tour_scheduling | 29.9 |
| school_escorting | 7.5 |
| joint_tour_frequency_composition | 1.6 |
| external_joint_tour_identification | 1.4 |
| joint_tour_participation | 1.1 |
| joint_tour_destination | 11.2 |
| external_joint_tour_destination | 3.7 |
| joint_tour_scheduling | 2.9 |
| non_mandatory_tour_frequency | 4.3 |
| external_non_mandatory_identification | 3.0 |
| non_mandatory_tour_destination | 78.2 |
| external_non_mandatory_destination | 4.3 |
| non_mandatory_tour_scheduling | 64.5 |
| vehicle_allocation | 2.5 |
| tour_mode_choice_simulate | 8.9 |
| atwork_subtour_frequency | 1.0 |
| atwork_subtour_destination | 11.8 |
| atwork_subtour_scheduling | 1.7 |
| atwork_subtour_mode_choice | 1.7 |
| stop_frequency | 2.7 |
| trip_purpose | 1.1 |
| trip_destination | 431.9 |
| trip_purpose_and_destination | 1.0 |
| trip_scheduling | 1.5 |
| trip_mode_choice | 16.4 |
| parking_location | 2.5 |
| write_data_dictionary | 2.2 |
| track_skim_usage | 1.0 |
| write_trip_matrices | 75.0 |
| write_tables | 3.7 |

## Results compared

- jit against map_once: IDENTICAL
- flipped against map_once: IDENTICAL

