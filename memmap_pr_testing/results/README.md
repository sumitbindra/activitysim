# Laptop results, 6 December 2026

The two scripts' reports from the 32 GB Windows laptop (i7-14650HX, Windows 11),
run with `uv run` (uv 0.13.13, Python 3.13.2).

- `windows_check_report.md`: `windows_check.py` (pull request 1, `memmap-map-once`
  at c335f9a). The tests and the header ran in uv's environment (Python 3.13.2,
  numpy 2.4.6). The seven whole-model runs were kept by the script from an earlier
  run on the same commit, in the repository's older `.venv` (Python 3.10.16,
  numpy 2.2.6, pandas 2.3.2).
- `sandag_laptop_report.md`: `sandag_laptop.py` (pull request 2, `memmap-flipped`
  at d16f727), with `--work S:/asim1_pr` (C: had too little room).
  - The example data: `flipped` identical to skims in memory.
  - All three full-scale runs (`flipped`, `map_once`, `jit`, 10,000 households) were
    stopped for memory within 11 minutes. The report says "in
    initialize_proto_population", the last step that finished; each run's log
    shows it was in `compute_disaggregate_accessibility`, at
    `workplace_location.accessibilities.logsums.mngt_busi_scic_arts with 5536620
    rows` (60,000 proto-population persons at once: the explicit chunk of 2,000
    choosers doesn't reach this step). Stopped at 0.18 h (flipped), 0.03 h
    (map_once) and 0.08 h (jit); the negative room for map_once and jit means
    memory filled faster than the watcher's half-second checks.

## sandag_laptop.py: a fix made on the laptop

After `full_flipped` was stopped, the script deleted the flipped files at once to
make room for 1.x's skim cache file, and failed: `PermissionError: [WinError 32]
... S:\asim1_pr\cache\flipped_taz\AM-46bf6b97019a.npy`. Under uv, `python.exe` is
a launcher whose child is the real interpreter; `kill()` killed the child but
didn't wait for it, so it still held the files mapped. Now `kill()` waits for the
killed children (`psutil.wait_procs`), and `remove_skims` retries for up to a
minute on `PermissionError`. The same command then continued from where it
stopped.

# SANDAG at full scale, 6 and 7 December 2026

`sandag_laptop.py --work S:/asim1_pr` again, on `memmap-flipped` at d16f727, from
this branch at 75e0dce (uv 0.13.13, Python 3.13.2). The check, code and small stages
were kept from the first run. The three full-scale runs (10,000 households, one
process) were redone with the harness patch `location_logsum_blocks`
(`asim_core/harness/asim1_patches.py`): 1.x's location logsums a block of choosers
at a time. The script ran from 21:19 on 6 December to 14:22 on 7 December and exited 0.

| run | result | time | own memory, highest | working set, highest | room, lowest | disk read |
|---|---|---|---|---|---|---|
| map_once | finished, 52 steps | 4.83 h | 14.2 GB (compute_disaggregate_accessibility) | 23.3 GB (trip_destination) | 6.9 GB | 4,459 GB |
| jit | finished, 52 steps | 7.03 h | 13.8 GB (compute_disaggregate_accessibility) | 13.6 GB (compute_disaggregate_accessibility) | 9.2 GB | 5,188 GB |
| flipped | finished, 52 steps | 4.77 h | 14.2 GB (compute_disaggregate_accessibility) | 23.7 GB (compute_disaggregate_accessibility) | 10.2 GB | 4,600 GB |

- No run was stopped, for time or for memory, so no step or log lines from a stopped run apply.
- map_once and jit ran first, on the skim cache file left from the first run. The
  script then deleted the cache file for room (36 GB free on S:) and built the
  flipped files from the OMX files in 24.2 min.
- Compared: **jit against map_once IDENTICAL; flipped against map_once IDENTICAL.**
- Where the time went:
  - `flipped` was much faster wherever a step looks up many skims for a few zone
    pairs: `trip_destination` 434 s against map_once's 8,929 s,
    `non_mandatory_tour_scheduling` 64 s against 1,272 s, `trip_mode_choice` 16 s
    against 832 s, `compute_disaggregate_accessibility` 2,475 s against 3,749 s.
  - It was much slower in `compute_accessibility`, which reads a few skims for every
    zone pair: 13,724 s (3.8 h) against 366 s. See `flipped_accessibility_note.md`.
    Without that step, `flipped`'s steps took about 1 h against map_once's 4.7 h.
  - jit was slowest overall, mostly in `compute_disaggregate_accessibility` (8,861 s)
    and `trip_destination` (10,745 s). It holds fewer skim pages in memory (working
    set 13.6 GB), so it reads more from disk.
- No fix to `sandag_laptop.py` was needed in this run.

# SANDAG flipped again, with whole skims for every-pair lookups, 7 December 2026

`memmap-flipped` at e532099 (pull request 2's second commit: a skim looked up for
every zone pair is read whole). The report is `sandag_laptop_report_whole_skims.md`.

```
uv run python memmap_pr_testing/sandag_laptop.py --work S:/asim1_pr --again --stages code small runs compare --runs flipped
```

It ran from 16:52 to 18:21 and exited 0. The flipped files on S: from the run before
were reused, and the full-scale run had the `location_logsum_blocks` patch.

- Skim tests: 29 passed.
- Small (SANDAG's example data): in memory 649 s, flipped 677 s, **IDENTICAL**.
- Full scale, 10,000 households, finished, 52 steps:

  | flipped | before (d16f727) | now (e532099) |
  |---|---|---|
  | compute_accessibility | 13,724 s (3.8 h) | 486 s (8.1 min) |
  | whole run | 4.77 h | 1.09 h (steps 3,879 s) |
  | disk read | 4,600 GB | 48 GB |
  | own memory, highest | 14.2 GB | 14.3 GB |

  For comparison, map_once took 366 s in compute_accessibility.
  compute_disaggregate_accessibility took 2,473 s, as before.
- Compared with the map_once run from before: **flipped IDENTICAL, and jit IDENTICAL**.
- The report's run table lists only `flipped`, the run redone; map_once's and jit's
  are in `sandag_laptop_report.md`.

# Pull request 4 on Windows, 7 December 2026

`uv run python memmap_pr_testing/labels_windows_check.py` (`skim-label-lookups` at
97420d0 against `main` at e945c4c), 18:43 to 18:54, exit 0:
`labels_windows_report.md`. Skim tests 35 passed. MTC, MTC in 2 processes, ARC and SEMCOG
were each IDENTICAL to `main`, and 2%, 6%, 16% and -1% faster.
