# ActivitySim sensitivity testing package

This package runs the model many times with different inputs, and reports what its
outputs do. How to use it is in the users guide, `docs/users-guide/sensitivity.rst`.

- `__init__.py` defines the public API.
- `settings.py` defines `sensitivity.yaml`.
- `orchestrator.py` is the order of the work, from the first run to the report.
- `design.py` decides which runs to make: one input at a time, and all at once.
- `inputs.py` finds each input in the model's files, reads its value today, and writes
  the files of one run.
- `execution.py` runs the model, and keeps track of which runs are done.
- `finished_run.py` lets a run start from the tables of a finished run, for
  `only_steps`.
- `outputs.py` works out each output from a run's final tables.
- `meta_model.py` makes the meta-model, and what is learned from it.
- `expect.py` tells whether the outputs respond as the rules under `expect` say.
- `report.py` writes the page.

## How it differs from calibration

Both are switched on by a file in the configs folder, checked by the settings checker,
and started by `activitysim run`. Calibration keeps one model in memory, because it
only changes coefficients and picks up after an earlier step. A sensitivity test can
change anything, travel times and land use too, so every test is a whole run in a
program of its own:

- It is started with the command that started the tests (`sys.orig_argv`), so a script
  that adds its own steps, or the option `--ext`, works as usual.
- It gets a configs and a data folder in front of the model's own, with only the files
  that differ. The model's own files are never changed.
- It gets a network name of its own. Travel times in shared memory go by that name, and
  two runs with the same name would share one run's travel times.
- It doesn't read or write skim caches, for the same reason.

A run's folder is named after everything that decides its results: its inputs, the
settings, the command, and the size and time of each model file. So the same command
again finds the runs that are done, and a changed model file makes them all new.
