# 1.x on SANDAG's full-scale model with memory-mapped skims

- Windows-11-10.0.26300-SP0, Python 3.13.2, 24 CPUs, 30 GB memory
- work folder `S:\asim1_pr`: 199 GB free at the check; needed then 170 GB
- skims: 1755 matrices of 4,947 zones, 160 GB as 1.x holds them
- households 10,000; explicit chunks: accessibility 100 origins, location choices 2000 choosers; 1.x's multiprocessing, 3 processes

## 1.x: `all-prs-combined`

- commit 4e7736dd9dd760f99c667d6a05c767cdd5ae9f52
- imported from `S:\asim1_pr\src\activitysim\__init__.py`
- tests: exit 0, 44 passed, 852 warnings in 9.34s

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

1.x's location logsums in blocks of choosers (harness patch `location_logsum_blocks`): flipped yes; map_once yes; jit yes; flipped_mp4 yes; flipped_mp3 yes.

Whole run: from start to end, with 1.x's start-up (and, multiprocess, its worker processes' start-up and the tables split and joined again). Steps' time: the steps' own (multiprocess, each step's slowest process). Own memory: the process's private bytes (Windows) or anonymous memory (Linux), the highest of any step (multiprocess: of any one process). Working set: with the skim pages mapped. Room: for all the processes' own memory together, the lowest. Disk read: all drives, during the run.

| skims | result | whole run | steps done | steps' time | own memory, highest MB (step) | working set, highest MB (step) | room, lowest GB | disk read GB |
|---|---|---|---|---|---|---|---|---|
| flipped_mp3 | finished | 0.82 h | 52 | 2,848 s (0.8 h) | 7,288 (write_trip_matrices) | 14,165 (compute_disaggregate_accessibility) | 3.0 | 74 |

Steps' time, seconds:

| step | flipped_mp3 |
|---|---|
| initialize_proto_population | 7.1 |
| compute_disaggregate_accessibility | 1,913.4 |
| initialize_landuse | 6.4 |
| initialize_households | 4.8 |
| compute_accessibility | 203.2 |
| av_ownership | 7.6 |
| auto_ownership_simulate | 0.3 |
| work_from_home | 0.1 |
| external_worker_identification | 1.0 |
| external_workplace_location | 13.1 |
| school_location | 23.1 |
| workplace_location | 49.4 |
| transit_pass_subsidy | 0.4 |
| transit_pass_ownership | 0.4 |
| vehicle_type_choice | 5.1 |
| adjust_auto_operating_cost | 0.3 |
| transponder_ownership | 0.3 |
| free_parking | 0.4 |
| telecommute_frequency | 0.4 |
| telecommute_status | 0.3 |
| cdap_simulate | 9.9 |
| mandatory_tour_frequency | 0.4 |
| mandatory_tour_scheduling | 13.3 |
| school_escorting | 3.5 |
| joint_tour_frequency_composition | 0.8 |
| external_joint_tour_identification | 0.5 |
| joint_tour_participation | 0.5 |
| joint_tour_destination | 8.6 |
| external_joint_tour_destination | 3.3 |
| joint_tour_scheduling | 1.3 |
| non_mandatory_tour_frequency | 2.3 |
| external_non_mandatory_identification | 1.2 |
| non_mandatory_tour_destination | 58.3 |
| external_non_mandatory_destination | 4.1 |
| non_mandatory_tour_scheduling | 43.2 |
| vehicle_allocation | 1.4 |
| tour_mode_choice_simulate | 7.0 |
| atwork_subtour_frequency | 0.5 |
| atwork_subtour_destination | 9.0 |
| atwork_subtour_scheduling | 0.8 |
| atwork_subtour_mode_choice | 1.1 |
| stop_frequency | 1.3 |
| trip_purpose | 0.6 |
| trip_destination | 340.9 |
| trip_purpose_and_destination | 0.7 |
| trip_scheduling | 1.0 |
| trip_mode_choice | 11.2 |
| parking_location | 1.4 |
| write_data_dictionary | 3.2 |
| track_skim_usage | 4.9 |
| write_trip_matrices | 72.0 |
| write_tables | 2.6 |

## Results compared

- jit against map_once: IDENTICAL
- flipped against map_once: IDENTICAL
- flipped_mp3 against map_once: DIFFERENT in 10 tables: accessibility (auOpRetail, auOpTotal, auPkRetail and 3 more); disaggregate_accessibility (othdiscr_accessibility_2); households (auOpRetail, auOpTotal, auPkRetail and 4 more); non_mandatory_tour_destination_accessibility (logsums); persons (school_location_logsum, school_modechoice_logsum, workplace_location_logsum and 1 more); proto_disaggregate_accessibility (othdiscr_accessibility, othdiscr_accessibility_0, othdiscr_accessibility_2 and 6 more); tours (destination_logsum, mode_choice_logsum, selected_vehicle and 2 more); trips (DRIVEALONE_NOTR_PM_LOW, WALK_PM, auto_op_cost and 58 more); vehicles (auto_operating_cost); workplace_location_accessibility (logsums)

