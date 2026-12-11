# 1.x on SANDAG's full-scale model with memory-mapped skims

- Windows-11-10.0.26300-SP0, Python 3.13.2, 24 CPUs, 30 GB memory
- work folder `S:\asim1_pr`: 199 GB free at the check; needed then 170 GB
- skims: 1755 matrices of 4,947 zones, 160 GB as 1.x holds them
- households 10,000; explicit chunks: accessibility 100 origins, location choices 2000 choosers; 1.x's multiprocessing, runs in 3, 4, 1 processes

## 1.x: `all-prs-combined`

- commit 848fcaf4365b99d60f03367df15785a57dd69032
- imported from `S:\asim1_pr\src\activitysim\__init__.py`
- tests: exit 0, 51 passed, 854 warnings in 15.31s

## Small: SANDAG's example data, 2,000 households

| run | exit | time | own memory, highest MB | working set, highest MB |
|---|---|---|---|---|
| small_in_memory | 0 | 649 s | 6,141 | 6,118 |
| small_flipped | 0 | 677 s | 5,289 | 5,269 |

flipped against in memory: IDENTICAL

## Full-scale skims, built from the OMX files

- flipped files: 24.2 min, 160 GB, 6 files (exit 0); room for own memory, lowest, 15.1 GB
- skim cache file: 33.7 min, 160 GB (exit 0); room for own memory, lowest, 18.3 GB; deleted after its runs, for room
- skims read whole, in files of their own (`memmap_whole_skims: shared`): 14 files, 1.3 GB, in the flipped files' folder

## Whole model, full scale

1.x's location logsums in blocks of choosers (harness patch `location_logsum_blocks`): flipped yes; map_once yes; jit yes; flipped_mp4 yes; flipped_mp3 yes; flipped_mp3_shared yes; flipped_mp4_shared yes; flipped_shared yes.

Whole run: from start to end, with 1.x's start-up (and, multiprocess, its worker processes' start-up and the tables split and joined again). Steps' time: the steps' own (multiprocess, each step's slowest process). Own memory: the process's private bytes (Windows) or anonymous memory (Linux), the highest of any step (multiprocess: of any one process). Working set: with the skim pages mapped. Room: for all the processes' own memory together, the lowest. Disk read: all drives, during the run.

| skims | result | whole run | steps done | steps' time | own memory, highest MB (step) | working set, highest MB (step) | room, lowest GB | disk read GB |
|---|---|---|---|---|---|---|---|---|
| flipped_mp3_shared | finished | 0.82 h | 52 | 2,863 s (0.8 h) | 7,291 (write_trip_matrices) | 14,359 (compute_disaggregate_accessibility) | 2.6 | 76 |
| flipped_mp3 | finished | 0.82 h | 52 | 2,848 s (0.8 h) | 7,288 (write_trip_matrices) | 14,165 (compute_disaggregate_accessibility) | 3.0 | 74 |
| flipped_mp4_shared | stopped: room for own memory 1.4 GB, in initialize_proto_population | 0.02 h | 1 | 7 s (0.0 h) | 2,356 (initialize_proto_population) | 2,320 (initialize_proto_population) | 1.4 | 2 |
| flipped_mp4 | stopped: room for own memory 1.4 GB, in initialize_proto_population | 0.02 h | 1 | 8 s (0.0 h) | 2,358 (initialize_proto_population) | 2,326 (initialize_proto_population) | 1.4 | 1 |
| flipped_shared | finished | 0.98 h | 52 | 3,512 s (1.0 h) | 14,171 (compute_disaggregate_accessibility) | 22,334 (mandatory_tour_scheduling) | 7.6 | 49 |
| flipped | finished | 0.98 h | 52 | 3,511 s (1.0 h) | 14,265 (compute_disaggregate_accessibility) | 21,848 (mandatory_tour_scheduling) | 7.0 | 47 |

Steps' time, seconds:

| step | flipped_mp3_shared | flipped_mp3 | flipped_mp4_shared | flipped_mp4 | flipped_shared | flipped |
|---|---|---|---|---|---|---|
| initialize_proto_population | 7.8 | 7.1 | 7.4 | 7.6 | 7.3 | 7.6 |
| compute_disaggregate_accessibility | 1,901.3 | 1,913.4 |  |  | 2,165.5 | 2,166.5 |
| initialize_landuse | 6.4 | 6.4 |  |  | 0.8 | 0.7 |
| initialize_households | 4.6 | 4.8 |  |  | 5.5 | 5.5 |
| compute_accessibility | 220.6 | 203.2 |  |  | 490.9 | 485.9 |
| av_ownership | 8.5 | 7.6 |  |  | 1.2 | 1.3 |
| auto_ownership_simulate | 0.3 | 0.3 |  |  | 0.9 | 1.0 |
| work_from_home | 0.2 | 0.1 |  |  | 0.8 | 0.8 |
| external_worker_identification | 1.1 | 1.0 |  |  | 2.6 | 2.7 |
| external_workplace_location | 14.6 | 13.1 |  |  | 1.4 | 1.4 |
| school_location | 23.5 | 23.1 |  |  | 24.3 | 24.5 |
| workplace_location | 49.5 | 49.4 |  |  | 56.0 | 57.3 |
| transit_pass_subsidy | 0.4 | 0.4 |  |  | 0.9 | 0.9 |
| transit_pass_ownership | 0.4 | 0.4 |  |  | 0.9 | 1.0 |
| vehicle_type_choice | 5.2 | 5.1 |  |  | 10.8 | 12.5 |
| adjust_auto_operating_cost | 0.3 | 0.3 |  |  | 0.7 | 0.7 |
| transponder_ownership | 0.3 | 0.3 |  |  | 0.8 | 0.8 |
| free_parking | 0.3 | 0.4 |  |  | 0.9 | 0.9 |
| telecommute_frequency | 0.4 | 0.4 |  |  | 0.9 | 0.9 |
| telecommute_status | 0.3 | 0.3 |  |  | 0.9 | 0.9 |
| cdap_simulate | 10.4 | 9.9 |  |  | 9.7 | 9.8 |
| mandatory_tour_frequency | 0.4 | 0.4 |  |  | 1.0 | 1.1 |
| mandatory_tour_scheduling | 14.2 | 13.3 |  |  | 27.6 | 25.9 |
| school_escorting | 3.5 | 3.5 |  |  | 7.6 | 7.5 |
| joint_tour_frequency_composition | 0.8 | 0.8 |  |  | 1.6 | 1.6 |
| external_joint_tour_identification | 0.6 | 0.5 |  |  | 1.4 | 1.4 |
| joint_tour_participation | 0.6 | 0.5 |  |  | 1.2 | 1.2 |
| joint_tour_destination | 8.9 | 8.6 |  |  | 10.5 | 10.4 |
| external_joint_tour_destination | 3.4 | 3.3 |  |  | 3.8 | 3.8 |
| joint_tour_scheduling | 1.4 | 1.3 |  |  | 2.9 | 3.0 |
| non_mandatory_tour_frequency | 2.3 | 2.3 |  |  | 4.3 | 4.4 |
| external_non_mandatory_identification | 1.4 | 1.2 |  |  | 3.1 | 3.0 |
| non_mandatory_tour_destination | 60.8 | 58.3 |  |  | 70.0 | 69.8 |
| external_non_mandatory_destination | 4.2 | 4.1 |  |  | 4.4 | 4.4 |
| non_mandatory_tour_scheduling | 43.8 | 43.2 |  |  | 60.2 | 60.3 |
| vehicle_allocation | 1.4 | 1.4 |  |  | 2.5 | 2.5 |
| tour_mode_choice_simulate | 7.2 | 7.0 |  |  | 8.2 | 8.2 |
| atwork_subtour_frequency | 0.5 | 0.5 |  |  | 1.0 | 1.0 |
| atwork_subtour_destination | 9.1 | 9.0 |  |  | 10.7 | 10.7 |
| atwork_subtour_scheduling | 0.9 | 0.8 |  |  | 1.7 | 1.8 |
| atwork_subtour_mode_choice | 1.2 | 1.1 |  |  | 1.7 | 1.6 |
| stop_frequency | 1.2 | 1.3 |  |  | 2.7 | 2.9 |
| trip_purpose | 0.5 | 0.6 |  |  | 1.1 | 1.1 |
| trip_destination | 343.4 | 340.9 |  |  | 399.6 | 399.8 |
| trip_purpose_and_destination | 0.8 | 0.7 |  |  | 1.0 | 1.0 |
| trip_scheduling | 1.0 | 1.0 |  |  | 1.4 | 1.5 |
| trip_mode_choice | 10.8 | 11.2 |  |  | 14.1 | 13.8 |
| parking_location | 1.4 | 1.4 |  |  | 2.6 | 2.5 |
| write_data_dictionary | 3.2 | 3.2 |  |  | 2.2 | 2.1 |
| track_skim_usage | 4.9 | 4.9 |  |  | 0.9 | 0.9 |
| write_trip_matrices | 70.9 | 72.0 |  |  | 74.1 | 74.6 |
| write_tables | 2.5 | 2.6 |  |  | 3.7 | 3.7 |

## Results compared

- jit against map_once: IDENTICAL
- flipped against map_once: IDENTICAL
- flipped_mp3 against map_once: DIFFERENT in 10 tables: accessibility (auOpRetail, auOpTotal, auPkRetail and 3 more); disaggregate_accessibility (othdiscr_accessibility_2); households (auOpRetail, auOpTotal, auPkRetail and 4 more); non_mandatory_tour_destination_accessibility (logsums); persons (school_location_logsum, school_modechoice_logsum, workplace_location_logsum and 1 more); proto_disaggregate_accessibility (othdiscr_accessibility, othdiscr_accessibility_0, othdiscr_accessibility_2 and 6 more); tours (destination_logsum, mode_choice_logsum, selected_vehicle and 2 more); trips (DRIVEALONE_NOTR_PM_LOW, WALK_PM, auto_op_cost and 58 more); vehicles (auto_operating_cost); workplace_location_accessibility (logsums)
- flipped_mp3_shared against map_once: DIFFERENT in 10 tables: accessibility (auOpRetail, auOpTotal, auPkRetail and 3 more); disaggregate_accessibility (othdiscr_accessibility_2); households (auOpRetail, auOpTotal, auPkRetail and 4 more); non_mandatory_tour_destination_accessibility (logsums); persons (school_location_logsum, school_modechoice_logsum, workplace_location_logsum and 1 more); proto_disaggregate_accessibility (othdiscr_accessibility, othdiscr_accessibility_0, othdiscr_accessibility_2 and 6 more); tours (destination_logsum, mode_choice_logsum, selected_vehicle and 2 more); trips (DRIVEALONE_NOTR_PM_LOW, WALK_PM, auto_op_cost and 58 more); vehicles (auto_operating_cost); workplace_location_accessibility (logsums)
- flipped_shared against map_once: IDENTICAL
- flipped_mp3_shared against flipped_mp3: IDENTICAL
- flipped_shared against flipped: IDENTICAL

