# SANDAG at full scale: the whole model in asim_core

Written by `run_scale.py`; every number is in `scale_results.json`. SANDAG's ABM3 example (commit 68b23d4) on its full-scale data: 4,947 TAZs, 24,333 MAZs, 1,276,883 households. One thread per process; SANDAG's settings with shadow pricing off and the sample size changed. Skims: asim_core's skim file (172 GB, memory-mapped), read the default way or flipped (`skim_access: flipped`). Runs in several processes (`--processes`) use SANDAG's own multiprocess groups, each process one thread; they are in their own section, the others are runs in one process.

- **Steps' time**: the sum of the 52 steps' wall times (opening the skims, 5 s, and building the steps, about 10 s, are not in it).
- **Own memory**: the process's private bytes. **Process**: its working set, which also holds the skim file's pages it has mapped; those fill whatever memory is free, so the process peak says more about the laptop's memory than about the model.
- **Lowest available**: the system's, during the run. **Lowest room**: the room left for the processes' own memory, which stops a run when it falls below 1.5 GB: the memory available at the run's start less what the system's commit charge (every process's private memory, each page once) has grown by since. The skim pages the processes have mapped aren't counted against it: Windows drops them when memory is short. Earlier runs (no room recorded) were stopped by another rule: available memory plus the processes' working sets beyond their own memory, which counted skim pages several processes share once per process, so a run in 6 processes went on with no room left.

Every run, in order (several processes: a step's own memory is its processes' peaks added up; all processes' own peak is the parent's reading of the processes' private bytes together, every quarter second; earlier runs didn't record it):

| households | skims | processes | result | steps' time, s | own peak MB (step) | process peak MB (step) | all processes' own peak MB | lowest available GB | lowest room GB | asim_core |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | default | 1 | finished | 2,612 | 7,296 (compute_accessibility) | 23,729 (compute_disaggregate_accessibility) |  | 0.0 |  | before 292d387 |
| 25,000 | default | 1 | failed in trip_purpose_and_destination | 21,142 | 7,353 (compute_accessibility) | 24,123 (compute_disaggregate_accessibility) |  | 0.0 |  | before 292d387 |
| 25,000 | flipped | 1 | failed in trip_purpose_and_destination | 3,439 | 7,346 (compute_accessibility) | 23,436 (compute_disaggregate_accessibility) |  | 0.0 |  | before 292d387 |
| 25,000 | flipped | 1 | finished | 2,490 | 7,351 (compute_accessibility) | 22,473 (compute_disaggregate_accessibility) |  | 0.5 |  | 124e3570 |
| 100,000 | flipped | 1 | finished | 5,463 | 7,581 (write_trip_matrices) | 22,370 (compute_disaggregate_accessibility) |  | 0.6 |  | 124e3570 |
| 250,000 | flipped | 1 | finished | 11,347 | 14,313 (write_trip_matrices) | 21,710 (trip_destination) |  | 0.5 |  | 89d2b7fd |
| 100,000 | flipped | 4 | finished | 2,045 | 15,777 (compute_disaggregate_accessibility) | 34,741 (trip_destination) | 17,727 | 0.1 |  | 7735dd24 |
| 100,000 | flipped | 8 | stopped: out of memory in mp_disaggregate_accessibility | 1 | 2,481 (initialize_proto_population) | 1,869 (initialize_proto_population) | 27,752 | 0.8 |  | 7735dd24 |
| 100,000 | flipped | 6 | finished | 1,785 | 21,381 (compute_disaggregate_accessibility) | 43,717 (compute_disaggregate_accessibility) | 23,582 | 0.0 |  | 73af7102 |
| 25,000 | flipped_sorted | 1 | finished | 2,012 | 7,354 (compute_accessibility) | 22,168 (compute_disaggregate_accessibility) | 7,298 | 0.5 |  | 39caf646 |
| 25,000 | flipped | 1 | finished | 2,016 | 7,371 (compute_accessibility) | 22,385 (trip_destination) | 7,307 | 0.5 |  | 7db455a9 |
| 100,000 | flipped | 4 | finished | 2,006 | 15,770 (compute_disaggregate_accessibility) | 35,258 (trip_destination) | 17,503 | 0.1 |  | 13f9c52a |
| 100,000 | flipped | 6 | finished | 1,796 | 21,402 (compute_disaggregate_accessibility) | 43,166 (compute_disaggregate_accessibility) | 23,572 | 0.0 |  | 497a965a |
| 25,000 | flipped_prefetch | 1 | finished | 839 | 7,353 (compute_accessibility) | 22,417 (compute_disaggregate_accessibility) | 7,220 | 0.4 |  | 76c670ab |
| 100,000 | flipped_prefetch | 6 | stopped: out of memory in mp_disaggregate_accessibility | 1 | 2,479 (initialize_proto_population) | 1,905 (initialize_proto_population) | 21,892 | 0.0 |  | 4fd90290 |
| 100,000 | flipped_prefetch | 4 | finished | 906 | 15,597 (compute_disaggregate_accessibility) | 38,025 (trip_destination) | 17,158 | 0.0 |  | d4d78c9c |
| 250,000 | flipped_prefetch | 4 | finished | 1,714 | 19,210 (write_trip_matrices) | 38,496 (workplace_location) | 21,089 | 0.1 |  | c4a3a2e9 |
| 100,000 | flipped_prefetch | 4 | finished | 914 | 16,422 (compute_disaggregate_accessibility) | 36,056 (trip_destination) | 19,170 | 0.2 | 2.3 | f7594027 |
| 100,000 | flipped_prefetch | 4 | finished | 903 | 13,396 (trip_destination) | 36,246 (trip_destination) | 16,203 | 0.0 | 4.9 | 0242593e |

## Failed trips, and flipped files built

Trips with no destination in trip_destination; trip_purpose_and_destination chooses them and their half-tour's other trips again (SANDAG: `MAX_ITERATIONS: 2`), then drops those still failed.

| households | skims | failed in trip_destination | chosen again (with leg mates) | iterations | dropped at the end | flipped files built in this run |
|---|---|---|---|---|---|---|
| 25,000 | flipped | 3 | 4 | 2 | 3 | none |
| 25,000 | flipped_prefetch | 3 | 4 | 2 | 3 | none |
| 25,000 | flipped_sorted | 3 | 4 | 2 | 3 | none |
| 100,000 | flipped | 3 | 4 | 2 | 3 | none |
| 250,000 | flipped | 5 | 7 | 2 | 5 | none |

## The accessibility steps

Both are fixed costs: disaggregate accessibility's 5,000 sampled origins and compute_accessibility's 24,333 x 24,333 MAZ pairs (in batches of about a million pairs) don't depend on the sample.

| households | skims | disaggregate accessibility s | its own peak MB | compute_accessibility s | its own peak MB |
|---|---|---|---|---|---|
| 1,000 | default | 1,007 | 4,484 | 131.5 | 7,296 |
| 25,000 | default | 1,014 | 4,482 | 133.8 | 7,353 |
| 25,000 | flipped | 855 | 5,965 | 127.9 | 7,371 |
| 25,000 | flipped_prefetch | 281 | 5,891 | 128.1 | 7,353 |
| 25,000 | flipped_sorted | 853 | 5,893 | 128.2 | 7,354 |
| 100,000 | flipped | 1,017 | 5,963 | 163.0 | 7,472 |
| 250,000 | flipped | 1,040 | 5,960 | 165.6 | 7,680 |

Disaggregate accessibility, default against flipped skims: 25,000 households 1,014 s against 855 s.

## The largest rung that finished: 250,000 households, flipped skims

Steps 11,347 s (3.15 h), CPU 5,452 s. Rows at the end: households 250,000, persons 641,436, tours 882,790, trips 2,512,180, vehicles 446,035. Output files 4,706 MB (deleted after measuring).

The five slowest steps:

| step | s | of the steps' time |
|---|---|---|
| trip_destination | 6,277 | 55% |
| compute_disaggregate_accessibility | 1,040 | 9% |
| non_mandatory_tour_scheduling | 650 | 6% |
| workplace_location | 609 | 5% |
| non_mandatory_tour_destination | 526 | 5% |

The five with the most own memory:

| step | own peak MB | process peak MB |
|---|---|---|
| write_trip_matrices | 14,313 | 16,636 |
| trip_mode_choice | 11,417 | 16,765 |
| write_tables | 10,669 | 8,104 |
| trip_destination | 8,111 | 21,710 |
| compute_accessibility | 7,680 | 7,743 |

## Per household between rungs, flipped skims

Fixed: the accessibility steps (about 1,180 s; own peak about 7.4 GB in compute_accessibility), whatever the sample.

| between | household steps' own peak MB (step) | household steps' own peak, KB per household | overall own peak, KB per household | steps' time, ms per household |
|---|---|---|---|---|
| 25,000 to 100,000 | 4,679 (write_trip_matrices) to 7,581 (write_trip_matrices) | 39.6 | 2.9 | 46.0 |
| 100,000 to 250,000 | 7,581 (write_trip_matrices) to 14,313 (write_trip_matrices) | 46.0 | 46.0 | 39.2 |

A straight line through 100,000 and 250,000 households (two points only; the whole region's households may not behave like a sample's):

| households | own peak GB | steps' time h |
|---|---|---|
| 250,000 | 14.0 | 3.2 |
| 500,000 | 24.9 | 5.9 |
| 750,000 | 35.9 | 8.6 |
| 1,000,000 | 46.8 | 11.3 |
| 1,276,883 (all) | 59.0 | 14.3 |

28 GB of own memory at about 569,958 households; 6 hours of steps at about 511,375.

## Several processes

SANDAG's multiprocess groups: disaggregate accessibility and the households' steps in N processes; the rest (initialising, compute_accessibility, the output steps) in the main process. Steps' time is the groups' wall time: workers starting, tables split and put back together included.

| households | skims | processes | result | steps' time s | one process s | faster | disaggregate accessibility group s | households group s | main process's groups s | all processes' own peak MB | lowest available GB | lowest room GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100,000 | flipped | 4 | finished | 2,006 | 5,463 | 2.72x | 340 | 1,390 | 274 | 17,503 | 0.1 |  |
| 100,000 | flipped | 6 | finished | 1,796 | 5,463 | 3.04x | 285 | 1,238 | 272 | 23,572 | 0.0 |  |
| 100,000 | flipped | 8 | stopped: out of memory in mp_disaggregate_accessibility | 1 | 5,463 |  |  |  | 0 | 27,752 | 0.8 |  |
| 100,000 | flipped_prefetch | 4 | finished | 903 |  |  | 116 | 513 | 272 | 16,203 | 0.0 | 4.9 |
| 100,000 | flipped_prefetch | 6 | stopped: out of memory in mp_disaggregate_accessibility | 1 |  |  |  |  | 0 | 21,892 | 0.0 |  |
| 250,000 | flipped_prefetch | 4 | finished | 1,714 |  |  | 119 | 1,199 | 394 | 21,089 | 0.1 |  |

## Disk reads

Read from all drives, by the drives' own counters: the memory-mapped skim pages count (a process's own counters leave them out on Windows), and so does anything else reading at the time. Seconds, GB read and the average rate. Several processes: a group's reads are all its processes' together (a step's in processes isn't recorded). One process: the households' steps are those SANDAG runs in its households group. Earlier runs didn't record disk reads.

| households | skims | processes | result | steps' time s | read in the run GB | disaggregate accessibility | households' steps | trip_destination |
|---|---|---|---|---|---|---|---|---|
| 25,000 | flipped | 1 | finished | 2,016 | 391.8 | 855 s, 190.7 GB (228 MB/s) | 940 s, 198.2 GB (216 MB/s) | 626 s, 150.9 GB (247 MB/s) |
| 25,000 | flipped_prefetch | 1 | finished | 839 | 43.1 | 281 s, 19.5 GB (71 MB/s) | 338 s, 20.9 GB (63 MB/s) | 168 s, 14.1 GB (86 MB/s) |
| 25,000 | flipped_sorted | 1 | finished | 2,012 | 389.6 | 853 s, 190.8 GB (229 MB/s) | 938 s, 196.4 GB (214 MB/s) | 623 s, 148.8 GB (245 MB/s) |
| 100,000 | flipped | 4 | finished | 2,006 | 970.1 | 340 s, 194.5 GB (585 MB/s) | 1,390 s, 771.7 GB (568 MB/s) |  |
| 100,000 | flipped | 6 | finished | 1,796 | 978.4 | 285 s, 177.8 GB (640 MB/s) | 1,238 s, 798.2 GB (660 MB/s) |  |
| 100,000 | flipped_prefetch | 4 | finished | 903 | 109.4 | 116 s, 22.0 GB (194 MB/s) | 513 s, 84.9 GB (170 MB/s) |  |
| 100,000 | flipped_prefetch | 6 | stopped: out of memory in mp_disaggregate_accessibility | 1 | 8.2 |  |  |  |
| 250,000 | flipped_prefetch | 4 | finished | 1,714 | 213.5 | 119 s, 21.3 GB (183 MB/s) | 1,199 s, 186.9 GB (160 MB/s) |  |

## Default against flipped skims

| households | default | flipped | default s | flipped s | default / flipped | default own MB | flipped own MB |
|---|---|---|---|---|---|---|---|
| 25,000 | failed in trip_purpose_and_destination | finished | 21,142 | 2,016 |  | 7,353 | 7,371 |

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

## 100,000 households, flipped skims in 8 processes: stopped: out of memory in mp_disaggregate_accessibility

At the stop (29 s into the run): own memory 27,752 MB, working set 22,462 MB, available 801 MB (801 MB counting the skim pages, once per process).

## 100,000 households, flipped_prefetch skims in 6 processes: stopped: out of memory in mp_disaggregate_accessibility

At the stop (52 s into the run): own memory 20,538 MB, working set 20,929 MB, available 330 MB (721 MB counting the skim pages, once per process).

## Per step, every run

Wall seconds / own peak MB, per step and run (several processes: the slowest process's seconds, the processes' own peaks added up).

| step | 1,000 default | 25,000 default | 25,000 flipped | 25,000 flipped_prefetch | 25,000 flipped_sorted | 100,000 flipped | 100,000 flipped 4 processes | 100,000 flipped 6 processes | 100,000 flipped 8 processes | 100,000 flipped_prefetch 4 processes | 100,000 flipped_prefetch 6 processes | 250,000 flipped | 250,000 flipped_prefetch 4 processes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| initialize_proto_population | 1.4 / 2,468 | 1.4 / 2,466 | 1.4 / 2,478 | 1.4 / 2,479 | 1.4 / 2,479 | 2.1 / 2,481 | 1.4 / 2,481 | 1.4 / 2,480 | 1.5 / 2,481 | 1.4 / 2,480 | 1.4 / 2,479 | 2.1 / 2,479 | 1.4 / 2,480 |
| compute_disaggregate_accessibility | 1,006.7 / 4,484 | 1,014.0 / 4,482 | 855.4 / 5,965 | 281.1 / 5,891 | 853.4 / 5,893 | 1,017.4 / 5,963 | 327.1 / 15,770 | 269.6 / 21,402 |  | 104.5 / 12,127 |  | 1,039.9 / 5,960 | 105.9 / 14,975 |
| initialize_landuse | 0.2 / 2,720 | 0.2 / 2,732 | 0.1 / 2,774 | 0.1 / 2,720 | 0.1 / 2,747 | 0.2 / 2,743 | 0.1 / 2,725 | 0.1 / 2,717 |  | 0.1 / 2,753 |  | 0.2 / 2,748 | 0.1 / 2,732 |
| initialize_households | 1.1 / 3,397 | 2.5 / 3,641 | 2.0 / 3,653 | 1.9 / 3,635 | 2.1 / 3,644 | 5.5 / 3,799 | 3.9 / 3,698 | 3.8 / 3,634 |  | 3.7 / 3,531 |  | 9.4 / 4,070 | 6.9 / 3,961 |
| compute_accessibility | 131.5 / 7,296 | 133.8 / 7,353 | 127.9 / 7,371 | 128.1 / 7,353 | 128.2 / 7,354 | 163.0 / 7,472 | 124.3 / 7,344 | 121.3 / 7,281 |  | 122.3 / 7,183 |  | 165.6 / 7,680 | 123.8 / 7,530 |
| av_ownership | 0.0 / 2,972 | 0.0 / 3,033 | 0.0 / 3,044 | 0.0 / 3,028 | 0.0 / 3,038 | 0.2 / 3,157 | 0.0 / 8,544 | 0.0 / 12,895 |  | 0.0 / 7,636 |  | 0.4 / 3,408 | 0.1 / 8,566 |
| auto_ownership_simulate | 0.0 / 2,972 | 0.1 / 3,035 | 0.1 / 3,050 | 0.1 / 3,035 | 0.1 / 3,045 | 0.5 / 3,219 | 0.1 / 8,580 | 0.1 / 12,929 |  | 0.1 / 7,677 |  | 1.1 / 3,562 | 0.3 / 8,659 |
| work_from_home | 0.0 / 2,972 | 0.0 / 3,041 | 0.0 / 3,052 | 0.0 / 3,037 | 0.0 / 3,048 | 0.1 / 3,182 | 0.0 / 8,570 | 0.0 / 12,914 |  | 0.0 / 7,661 |  | 0.2 / 3,487 | 0.1 / 8,629 |
| external_worker_identification | 0.0 / 2,973 | 0.0 / 3,047 | 0.0 / 3,058 | 0.0 / 3,043 | 0.0 / 3,052 | 0.1 / 3,184 | 0.0 / 8,570 | 0.0 / 12,917 |  | 0.0 / 7,667 |  | 0.3 / 3,465 | 0.1 / 8,617 |
| external_workplace_location | 0.7 / 2,977 | 7.6 / 3,053 | 0.2 / 3,259 | 0.1 / 3,244 | 0.3 / 3,253 | 0.6 / 3,419 | 0.2 / 9,381 | 0.2 / 14,110 |  | 0.1 / 8,472 |  | 0.9 / 3,726 | 0.2 / 9,488 |
| school_location | 13.3 / 3,150 | 104.5 / 3,493 | 24.5 / 3,878 | 9.8 / 3,866 | 26.2 / 3,877 | 94.3 / 4,671 | 41.2 / 12,137 | 37.5 / 17,731 |  | 12.9 / 11,226 |  | 188.0 / 5,464 | 32.1 / 13,253 |
| workplace_location | 16.9 / 3,204 | 116.0 / 3,556 | 65.2 / 4,039 | 30.2 / 4,027 | 67.6 / 4,032 | 258.5 / 4,612 | 114.5 / 12,813 | 99.4 / 18,738 |  | 42.5 / 11,908 |  | 608.7 / 5,929 | 104.6 / 14,249 |
| transit_pass_subsidy | 0.0 / 3,012 | 0.1 / 3,027 | 1.4 / 3,032 | 1.5 / 3,022 | 1.5 / 3,024 | 2.3 / 3,246 | 0.9 / 8,782 | 0.9 / 13,145 |  | 1.0 / 7,877 |  | 2.6 / 3,644 | 1.4 / 9,061 |
| transit_pass_ownership | 0.0 / 3,012 | 0.0 / 3,042 | 0.1 / 3,044 | 0.0 / 3,034 | 0.0 / 3,039 | 0.2 / 3,295 | 0.1 / 8,828 | 0.0 / 13,192 |  | 0.0 / 7,923 |  | 0.6 / 3,739 | 0.1 / 9,170 |
| vehicle_type_choice | 0.5 / 3,076 | 12.4 / 3,788 | 11.7 / 3,748 | 11.3 / 3,719 | 11.8 / 3,713 | 57.5 / 4,069 | 16.5 / 11,923 | 14.1 / 17,681 |  | 16.8 / 11,032 |  | 139.8 / 4,472 | 40.9 / 12,260 |
| adjust_auto_operating_cost | 0.0 / 2,966 | 0.0 / 3,065 | 0.0 / 3,070 | 0.0 / 3,063 | 0.0 / 3,068 | 0.0 / 3,239 | 0.0 / 8,772 | 0.0 / 13,120 |  | 0.0 / 7,865 |  | 0.0 / 3,634 | 0.0 / 9,148 |
| transponder_ownership | 0.0 / 2,966 | 0.0 / 3,066 | 0.0 / 3,070 | 0.0 / 3,063 | 0.0 / 3,068 | 0.2 / 3,255 | 0.0 / 8,814 | 0.0 / 13,161 |  | 0.1 / 7,904 |  | 0.4 / 3,685 | 0.1 / 9,191 |
| free_parking | 0.0 / 2,966 | 0.0 / 3,066 | 0.0 / 3,070 | 0.0 / 3,064 | 0.0 / 3,068 | 0.1 / 3,278 | 0.0 / 8,820 | 0.0 / 13,171 |  | 0.0 / 7,909 |  | 0.2 / 3,696 | 0.0 / 9,208 |
| telecommute_frequency | 0.0 / 2,967 | 0.0 / 3,066 | 0.0 / 3,072 | 0.0 / 3,064 | 0.0 / 3,068 | 0.1 / 3,289 | 0.0 / 8,829 | 0.0 / 13,188 |  | 0.0 / 7,920 |  | 0.3 / 3,712 | 0.1 / 9,224 |
| telecommute_status | 0.0 / 2,967 | 0.0 / 3,066 | 0.0 / 3,070 | 0.0 / 3,065 | 0.0 / 3,068 | 0.1 / 3,278 | 0.0 / 8,832 | 0.0 / 13,189 |  | 0.0 / 7,919 |  | 0.2 / 3,676 | 0.1 / 9,201 |
| cdap_simulate | 0.1 / 2,969 | 0.3 / 3,121 | 0.3 / 3,125 | 0.3 / 3,117 | 0.3 / 3,123 | 1.8 / 3,549 | 0.4 / 9,090 | 0.3 / 13,464 |  | 0.4 / 8,179 |  | 4.1 / 4,309 | 0.9 / 9,835 |
| mandatory_tour_frequency | 0.0 / 2,970 | 0.1 / 3,091 | 0.1 / 3,056 | 0.1 / 3,080 | 0.1 / 3,085 | 0.3 / 3,373 | 0.1 / 8,926 | 0.1 / 13,206 |  | 0.1 / 7,951 |  | 0.8 / 3,761 | 0.2 / 9,315 |
| mandatory_tour_scheduling | 104.0 / 3,179 | 1,446.5 / 3,417 | 44.7 / 3,706 | 18.6 / 3,689 | 44.8 / 3,698 | 194.7 / 4,011 | 58.4 / 11,408 | 48.2 / 16,976 |  | 25.2 / 10,468 |  | 467.1 / 4,566 | 60.9 / 11,905 |
| school_escorting | 0.9 / 3,011 | 12.3 / 3,807 | 10.8 / 3,736 | 10.8 / 3,492 | 10.9 / 3,697 | 58.1 / 4,849 | 13.2 / 11,871 | 10.0 / 16,138 |  | 13.1 / 10,878 |  | 141.3 / 5,652 | 32.4 / 13,280 |
| joint_tour_frequency_composition | 0.1 / 3,011 | 0.5 / 3,192 | 0.4 / 3,202 | 0.4 / 3,190 | 0.4 / 3,198 | 2.2 / 3,808 | 0.6 / 9,411 | 0.5 / 13,750 |  | 0.7 / 8,499 |  | 5.4 / 4,611 | 1.5 / 10,578 |
| external_joint_tour_identification | 0.0 / 3,011 | 0.1 / 3,123 | 0.0 / 3,131 | 0.0 / 3,118 | 0.0 / 3,123 | 0.0 / 3,490 | 0.0 / 9,121 | 0.0 / 13,461 |  | 0.0 / 8,167 |  | 0.1 / 4,261 | 0.0 / 9,789 |
| joint_tour_participation | 0.1 / 3,011 | 0.2 / 3,203 | 0.2 / 3,211 | 0.2 / 3,227 | 0.2 / 3,203 | 1.0 / 3,942 | 0.3 / 9,558 | 0.3 / 13,804 |  | 0.3 / 8,585 |  | 2.4 / 5,370 | 0.6 / 10,897 |
| joint_tour_destination | 3.0 / 3,028 | 213.6 / 3,310 | 4.6 / 3,572 | 2.9 / 3,562 | 4.4 / 3,565 | 46.2 / 4,489 | 16.5 / 10,925 | 13.6 / 15,687 |  | 4.7 / 10,017 |  | 92.0 / 5,425 | 10.6 / 13,043 |
| external_joint_tour_destination | 0.1 / 3,023 | 0.6 / 3,185 | 0.2 / 3,370 | 0.2 / 3,281 | 0.2 / 3,345 | 0.4 / 3,680 | 0.2 / 9,915 | 0.2 / 14,626 |  | 0.2 / 8,976 |  | 0.7 / 4,439 | 0.2 / 10,566 |
| joint_tour_scheduling | 0.0 / 3,010 | 2.8 / 3,272 | 1.5 / 3,279 | 1.5 / 3,205 | 1.5 / 3,255 | 8.0 / 3,627 | 2.3 / 9,593 | 2.0 / 14,121 |  | 2.3 / 8,644 |  | 19.7 / 4,409 | 5.9 / 10,274 |
| non_mandatory_tour_frequency | 0.2 / 3,036 | 4.0 / 3,754 | 3.2 / 3,548 | 3.2 / 3,688 | 3.2 / 3,668 | 16.1 / 4,165 | 4.3 / 11,267 | 3.9 / 15,911 |  | 4.4 / 10,437 |  | 39.4 / 5,169 | 11.0 / 12,295 |
| external_non_mandatory_identification | 0.0 / 3,007 | 0.1 / 3,185 | 0.0 / 3,184 | 0.0 / 3,146 | 0.0 / 3,167 | 0.2 / 3,630 | 0.0 / 9,230 | 0.0 / 13,496 |  | 0.0 / 8,302 |  | 0.5 / 4,494 | 0.1 / 9,917 |
| non_mandatory_tour_destination | 18.5 / 3,152 | 156.7 / 3,658 | 39.1 / 4,195 | 27.2 / 4,444 | 37.1 / 4,455 | 253.8 / 5,365 | 80.7 / 14,008 | 70.4 / 19,452 |  | 40.5 / 13,232 |  | 526.0 / 7,026 | 94.0 / 16,460 |
| external_non_mandatory_destination | 0.3 / 3,008 | 0.6 / 3,123 | 0.4 / 3,316 | 0.2 / 3,308 | 0.4 / 3,314 | 1.0 / 3,808 | 0.4 / 10,019 | 0.4 / 14,802 |  | 0.3 / 9,115 |  | 1.6 / 4,716 | 0.4 / 10,862 |
| non_mandatory_tour_scheduling | 142.2 / 3,093 | 2,731.3 / 3,492 | 63.1 / 3,802 | 24.8 / 3,755 | 62.9 / 3,795 | 257.3 / 4,360 | 75.9 / 11,810 | 70.7 / 17,364 |  | 31.0 / 10,910 |  | 650.3 / 5,382 | 77.0 / 12,861 |
| vehicle_allocation | 0.1 / 3,050 | 4.3 / 3,270 | 3.4 / 3,279 | 3.7 / 3,265 | 3.5 / 3,276 | 14.3 / 4,306 | 3.1 / 9,929 | 2.9 / 14,372 |  | 3.4 / 9,029 |  | 31.7 / 6,387 | 7.0 / 11,891 |
| tour_mode_choice_simulate | 2.3 / 3,049 | 613.2 / 3,230 | 3.0 / 3,510 | 2.4 / 3,474 | 3.0 / 3,494 | 12.8 / 4,553 | 9.0 / 10,778 | 8.8 / 15,520 |  | 3.4 / 9,866 |  | 62.8 / 6,556 | 7.2 / 12,552 |
| atwork_subtour_frequency | 0.0 / 3,047 | 0.1 / 3,149 | 0.1 / 3,157 | 0.1 / 3,155 | 0.1 / 3,152 | 0.2 / 3,732 | 0.1 / 9,413 | 0.1 / 13,818 |  | 0.1 / 8,465 |  | 0.7 / 4,829 | 0.2 / 10,471 |
| atwork_subtour_destination | 5.5 / 3,137 | 126.4 / 3,567 | 5.9 / 3,924 | 4.1 / 3,915 | 5.5 / 3,928 | 31.6 / 4,639 | 12.3 / 12,461 | 9.9 / 18,398 |  | 6.0 / 11,566 |  | 120.6 / 6,216 | 13.7 / 13,786 |
| atwork_subtour_scheduling | 0.0 / 3,047 | 0.6 / 3,285 | 0.5 / 3,265 | 0.5 / 3,288 | 0.5 / 3,263 | 2.7 / 3,638 | 0.6 / 9,671 | 0.5 / 14,122 |  | 0.7 / 8,783 |  | 6.5 / 4,507 | 1.7 / 10,401 |
| atwork_subtour_mode_choice | 0.4 / 3,047 | 7.7 / 3,258 | 0.3 / 3,440 | 0.2 / 3,463 | 0.4 / 3,438 | 1.4 / 3,942 | 0.4 / 10,394 | 0.3 / 15,183 |  | 0.3 / 9,505 |  | 2.9 / 5,017 | 0.7 / 11,318 |
| stop_frequency | 0.1 / 3,047 | 0.9 / 3,363 | 0.7 / 3,333 | 0.7 / 3,367 | 0.7 / 3,283 | 3.6 / 4,261 | 0.8 / 10,042 | 0.7 / 14,468 |  | 0.9 / 9,152 |  | 9.6 / 6,315 | 2.2 / 11,752 |
| trip_purpose | 0.0 / 3,047 | 0.1 / 3,164 | 0.1 / 3,267 | 0.1 / 3,144 | 0.1 / 3,157 | 0.6 / 3,879 | 0.1 / 9,408 | 0.1 / 13,830 |  | 0.2 / 8,513 |  | 1.7 / 5,204 | 0.4 / 10,494 |
| trip_destination | 1,004.5 / 3,287 | 14,426.4 / 4,063 | 626.2 / 4,431 | 167.6 / 4,417 | 622.5 / 4,896 | 2,595.5 / 5,796 | 852.0 / 14,303 | 759.7 / 20,656 |  | 241.8 / 13,396 |  | 6,277.2 / 8,111 | 583.1 / 16,597 |
| trip_purpose_and_destination | 0.0 / 2,965 | 0.0 / 3,155 | 0.3 / 3,220 | 0.2 / 3,207 | 0.3 / 3,227 | 1.1 / 3,985 | 0.3 / 9,497 | 0.3 / 13,805 |  | 0.3 / 8,597 |  | 2.8 / 5,439 | 0.7 / 10,846 |
| trip_scheduling | 0.1 / 2,968 |  | 0.5 / 3,261 | 0.4 / 3,254 | 0.5 / 3,265 | 2.3 / 4,058 | 0.5 / 9,787 | 0.4 / 14,213 |  | 0.6 / 8,869 |  | 5.9 / 5,571 | 1.4 / 11,227 |
| trip_mode_choice | 82.8 / 2,978 |  | 22.6 / 4,026 | 10.1 / 4,013 | 22.6 / 4,044 | 125.0 / 6,595 | 39.2 / 12,887 | 34.8 / 17,631 |  | 12.7 / 12,005 |  | 301.1 / 11,417 | 32.8 / 17,920 |
| parking_location | 0.3 / 2,993 |  | 4.9 / 3,523 | 4.6 / 3,524 | 4.7 / 3,538 | 27.1 / 4,523 | 7.7 / 10,925 | 6.0 / 15,363 |  | 6.9 / 9,982 |  | 66.4 / 6,450 | 20.6 / 12,815 |
| write_data_dictionary | 0.1 / 2,993 |  | 0.0 / 3,266 | 0.0 / 3,268 | 0.0 / 3,275 | 0.1 / 4,177 | 0.0 / 6,810 | 0.0 / 8,293 |  | 0.0 / 3,844 |  | 0.1 / 5,943 | 0.1 / 10,688 |
| track_skim_usage | 0.0 / 2,993 |  | 0.0 / 3,266 | 0.0 / 3,268 | 0.0 / 3,275 | 0.0 / 4,177 | 0.0 / 6,810 | 0.0 / 8,293 |  | 0.0 / 3,844 |  | 0.0 / 5,943 | 0.0 / 10,688 |
| write_trip_matrices | 72.5 / 3,702 |  | 83.7 / 4,679 | 83.4 / 4,665 | 84.3 / 4,682 | 176.2 / 7,581 | 128.0 / 10,323 | 128.6 / 11,803 |  | 128.0 / 7,381 |  | 285.9 / 14,313 | 224.1 / 19,210 |
| write_tables | 1.4 / 3,099 |  | 4.6 / 3,828 | 4.5 / 3,822 | 4.5 / 3,842 | 24.4 / 6,173 | 15.4 / 8,802 | 15.3 / 10,278 |  | 15.5 / 5,850 |  | 59.4 / 10,669 | 36.8 / 15,504 |

