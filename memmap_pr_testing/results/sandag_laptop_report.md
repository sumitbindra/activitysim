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

- flipped files: 24.9 min, 160 GB, 6 files (exit 0); room for own memory, lowest, 12.5 GB; deleted after its runs, for room
- skim cache file: 33.7 min, 160 GB (exit 0); room for own memory, lowest, 18.3 GB

## Whole model, full scale

Own memory: the process's private bytes (Windows) or anonymous memory (Linux), the highest of any step. Working set: with the skim pages mapped. Room: for the processes' own memory, the lowest. Disk read: all drives, during the run.

| skims | result | steps done | steps' time | own memory, highest MB (step) | working set, highest MB (step) | room, lowest GB | disk read GB |
|---|---|---|---|---|---|---|---|
| flipped | stopped: room for own memory 1.5 GB, in initialize_proto_population | 0 | 0 s (0.0 h) |  |  | 1.5 | 126 |
| map_once | stopped: room for own memory -2.5 GB, in initialize_proto_population | 0 | 0 s (0.0 h) |  |  | -2.5 | 1 |
| jit | stopped: room for own memory -0.3 GB, in initialize_proto_population | 0 | 0 s (0.0 h) |  |  | -0.3 | 18 |

Steps' time, seconds:

| step | flipped | map_once | jit |
|---|---|---|---|

## Results compared

- (nothing to compare): finished: none

