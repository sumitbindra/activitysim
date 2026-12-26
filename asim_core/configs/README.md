# Configs used by asim_core's tests and checks

Files here are read before an example's own configs folder (listed first
among the configs folders), the way 1.x layers configs folders. The 1.x
examples themselves are not changed.

- `<example>/input_tables.yaml`: the region's input columns (meaning, unit,
  rules), on top of asim_core's standard tables
  (`src/asim_core/inputs/standard_tables.yaml`). Check an example's inputs:

      python -m asim_core.inputs -c asim_core/configs/prototype_mtc \
          -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data

- `<example>/*.yaml` and their CSV tables (everything else in those
  folders): steps converted to asim_core's own model files (see
  `docs/options.md`). Listed first, they replace the example's files of the
  same name for those steps.
- `multiprocess/settings.yaml`: a region in several processes, as 1.x's
  examples set it up (MTC's `configs_mp`). List it first; change
  `num_processes` there or pass `-m N`.
- `shadow_pricing/mtc_<method>/` (`ctramp`, `daysim`, `simulation`): the MTC
  example's school and workplace location shadow priced by each of 1.x's
  methods, from no saved prices, ten runs at most; `shadow_pricing/sandag_iter2`:
  SANDAG's own settings with two runs at most. List one first, with
  `use_shadow_pricing=True`.
- `calibrate_and_test/`: the MTC example's car ownership calibrated and tested in
  one run, step by step in [docs/calibrate_and_test.md](../docs/calibrate_and_test.md).
- `park_and_ride/`: the park-and-ride test model's lot choice
  (`harness/make_pnr_example.py` builds the model; `tests/README.md`).
