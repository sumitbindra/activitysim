# SANDAG at full scale: the whole model in one asim_core process

Written by `run_scale.py`; the numbers are in `scale_results.json`. One process, one thread; SANDAG's settings with shadow pricing off and the sample size changed. Steps' time is the sum of the steps' wall times (the skims opened and the steps built before them are not in it). Own memory: the process's private bytes; process: its working set, which includes the skim file's pages it has mapped. Available: the system's lowest during the run.

| households | skims | result | steps' time, s | own peak MB (step) | process peak MB (step) | lowest available GB |
|---|---|---|---|---|---|---|
| 1,000 | default | stopped: out of memory in compute_accessibility | 779 | 4,481 (compute_disaggregate_accessibility) | 24,254 (compute_disaggregate_accessibility) | 0.1 |

## 1,000 households, default skims: stopped: out of memory in compute_accessibility

At the stop (805 s into the run): own memory 21,077 MB, working set 21,282 MB, available 794 MB (1,000 MB counting the child's skim pages).

Steps finished before it:

| step | s | own peak MB | process peak MB | lowest available GB |
|---|---|---|---|---|
| initialize_proto_population | 1.4 | 2,466 | 1,837 | 18.8 |
| compute_disaggregate_accessibility | 776.3 | 4,481 | 24,254 | 0.2 |
| initialize_landuse | 0.2 | 2,725 | 21,757 | 2.1 |
| initialize_households | 1.1 | 3,413 | 22,696 | 1.2 |

