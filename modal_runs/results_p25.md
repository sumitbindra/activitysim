# SANDAG at full scale on Modal, 25% sample: 1.x and asim_core

SANDAG's ABM3 example on its full-scale data (4,947 TAZs, 24,333 MAZs, 172 GB
of skims), a 25% sample: 319,221 households (the same households in both:
SANDAG's seed, `households_sample_size: 319221`). Both in 16 processes, SANDAG's
own multiprocess groups, on identical Modal machines (16 physical cores,
336 GiB, preemptible), at the same time. Shadow pricing off; otherwise
SANDAG's settings. 1.x as SANDAG runs it: skims read into memory
(`NumpyArraySkimFactory`), numexpr on, no chunking. asim_core at commit
b9bed65 of this branch, its default skim access (its skim file,
memory-mapped).

Runs `1211-033626-asim1-p25-f158` and `1211-033630-asim_core-p25-3481`; each
run's summary.json, memory.csv, step profiles, log and outputs are on the
Modal volume `sandag-runs`.

## Time and memory

| | 1.x | asim_core | |
|---|---|---|---|
| copying the data to the machine (not the model) | 5.1 min | 1.1 min | Modal's volume reads varied |
| building the skim file | none (1.x reads the skims in its run, below) | 12.5 min | once per set of skims |
| **the model, every step from the input files** | **54.0 min** | **18.6 min** | **2.9 times as fast** |
| of which the 52 steps' own time | 38.5 min | 16.3 min | 2.4 times |
| skims and model, per feedback iteration | 54.0 min | 31.1 min | 1.7 times |
| **peak memory, the whole machine** | **280 GB** | **42 GB** | **6.7 times less** |
| machine time, all of it | 61 min | 34 min | |
| estimated cost (list prices) | about $3.50 | about $1.95 | |

1.x's model time beyond its steps (15.5 min) is reading the 172 GB of
skims into shared memory (about 9 min) and its multiprocessing: worker
processes that reload the tables, merging their results, saving
checkpoints. asim_core's is 2.4 min.

asim_core's 42 GB includes pages of its skim file that the system cached
(Modal's machines don't report a process's own memory apart from them); 1.x's
280 GB includes its 163 GB of skims in shared memory, which can't be dropped.

## Results

Not exactly the same; nearly. Rows: households 319,221 in both; vehicles
568,777 (1.x) against 568,778; tours 1,126,521 against 1,126,524; trips
3,205,610 against 3,205,634. In the tables compared (households, vehicles,
joint tour participants; tours and trips are over the control address's
50 MB download limit):

- the land use table: the same;
- compute_accessibility's values (auPkRetail, nmTotal...): differ in nearly
  every zone by at most 1e-7 relative, float rounding;
- disaggregate accessibility's logsums (workplace_location_accessibility,
  shopping_accessibility, othdiscr_accessibility): differ in every proto
  person by up to 0.25% relative;
- from there, a few choices: 1 household's auto ownership (hence the one
  vehicle), 10 vehicle types, and the vehicles' operating costs in 4 of the
  16 processes by 1e-5 relative (SANDAG scales them to a target average per
  process, and those processes' averages moved with the 10 vehicle types).

Not yet known why. Candidates: 1.x as SANDAG runs it uses numexpr
(asim_core is exact against 1.x with numexpr off, which rounds slightly
differently), and disaggregate accessibility hadn't been compared with 1.x
at full scale before (exact on the example data).

## Time by step

| Step | 1.x s | asim_core s | 1.x / asim_core |
|---|---|---|---|
| initialize_proto_population | 13.3 | 2.3 | 5.7 |
| compute_disaggregate_accessibility | 118.5 | 31.7 | 3.7 |
| initialize_landuse | 8.1 | 0.1 | 89.6 |
| initialize_households | 20.8 | 11.0 | 1.9 |
| compute_accessibility | 42.0 | 95.5 | 0.4 |
| av_ownership | 11.2 | 0.0 |  |
| auto_ownership_simulate | 0.7 | 0.1 | 7.7 |
| work_from_home | 0.5 | 0.0 |  |
| external_worker_identification | 6.7 | 0.0 |  |
| external_workplace_location | 83.2 | 0.5 | 153.2 |
| school_location | 49.1 | 13.7 | 3.6 |
| workplace_location | 133.8 | 34.2 | 3.9 |
| transit_pass_subsidy | 0.8 | 0.0 |  |
| transit_pass_ownership | 0.9 | 0.0 |  |
| vehicle_type_choice | 75.3 | 21.9 | 3.4 |
| adjust_auto_operating_cost | 0.1 | 0.0 |  |
| transponder_ownership | 0.6 | 0.1 | 10.0 |
| free_parking | 0.7 | 0.0 |  |
| telecommute_frequency | 0.7 | 0.0 |  |
| telecommute_status | 0.8 | 0.0 |  |
| cdap_simulate | 26.3 | 0.6 | 46.6 |
| mandatory_tour_frequency | 1.1 | 0.1 | 9.2 |
| mandatory_tour_scheduling | 97.1 | 55.5 | 1.7 |
| school_escorting | 23.6 | 17.2 | 1.4 |
| joint_tour_frequency_composition | 1.9 | 0.4 | 4.7 |
| external_joint_tour_identification | 2.5 | 0.0 |  |
| joint_tour_participation | 1.3 | 0.4 | 2.9 |
| joint_tour_destination | 20.5 | 3.7 | 5.6 |
| external_joint_tour_destination | 6.8 | 0.4 | 16.7 |
| joint_tour_scheduling | 7.8 | 1.5 | 5.0 |
| non_mandatory_tour_frequency | 11.8 | 3.6 | 3.3 |
| external_non_mandatory_identification | 10.0 | 0.0 |  |
| non_mandatory_tour_destination | 125.7 | 31.0 | 4.0 |
| external_non_mandatory_destination | 8.8 | 0.6 | 15.8 |
| non_mandatory_tour_scheduling | 170.4 | 33.6 | 5.1 |
| vehicle_allocation | 6.5 | 3.9 | 1.7 |
| tour_mode_choice_simulate | 21.1 | 3.2 | 6.6 |
| atwork_subtour_frequency | 0.5 | 0.1 | 5.4 |
| atwork_subtour_destination | 17.3 | 3.9 | 4.5 |
| atwork_subtour_scheduling | 2.6 | 0.6 | 4.6 |
| atwork_subtour_mode_choice | 2.5 | 1.0 | 2.5 |
| stop_frequency | 6.1 | 1.0 | 5.9 |
| trip_purpose | 0.8 | 0.2 | 5.2 |
| trip_destination | 578.5 | 195.4 | 3.0 |
| trip_purpose_and_destination | 1.9 | 0.5 | 3.9 |
| trip_scheduling | 1.7 | 0.7 | 2.3 |
| trip_mode_choice | 42.8 | 11.4 | 3.7 |
| parking_location | 3.3 | 3.9 | 0.9 |
| write_data_dictionary | 71.6 | 0.1 | 1023.5 |
| track_skim_usage | 12.7 | 0.0 |  |
| write_trip_matrices | 395.9 | 318.4 | 1.2 |
| write_tables | 59.3 | 71.0 | 0.8 |
| **all steps** | **2,308** | **975** | **2.4** |
