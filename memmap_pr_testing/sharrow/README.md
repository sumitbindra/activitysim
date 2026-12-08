# Sharrow test patches (not for a pull request)

Used for the "Sharrow" section of pull request 2's description, on full-scale
MTC with 10,000 households. Each is a `sitecustomize.py`: copy it into a
folder of its own as `sitecustomize.py`, put that folder first on
`PYTHONPATH`, set its variables, and run the model with sharrow on
(`configs_sh`). Each removes its variables when applied, so worker processes
don't apply it again, and imports nothing until ActivitySim does.

- `flipped_layout_sitecustomize.py`: sharrow reading pull request 2's
  layout. `SHARROW_FLIPPED=<folder>` writes sharrow's skims once to one
  file of (origin, destination, time period, skim) in that folder, and the
  skims named in `SHARROW_WHOLE` (comma-separated; on MTC
  `SOVTOLL_TIME,WLK_TRN_WLK_IVT,WLK_TRN_WLK_IWAIT,WLK_TRN_WLK_WACC,WLK_TRN_WLK_WAUX,WLK_TRN_WLK_WEGR,WLK_TRN_WLK_XWAIT`)
  and those without a time period to files of their own, then gives sharrow
  read-only views of them instead of shared memory.
  `SHARROW_FLIPPED_ADVICE=random` sets `MADV_RANDOM` on the file. Needs the
  land use's zones to be the skims' first zones (MTC's are); otherwise it
  falls back to sharrow's own loading.
- `memmap_backend_sitecustomize.py`: 1.x's memory-mapped option for
  sharrow's skims, which the settings drop (`TAZ_Settings` has no `backend`
  field). `SHARROW_MEMMAP=<file>` sends sharrow's skims to that file.

Results, against 1.x without sharrow and pull request 2, are in pull
request 2's description.
