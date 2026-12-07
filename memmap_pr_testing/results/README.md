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
