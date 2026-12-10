# asim_core additions to the 1.x example configs

Files here are read before the example's own configs folder (listed first
in `configs_dirs`), the way 1.x layers configs folders. The 1.x examples
themselves are not changed.

- `<example>/input_tables.yaml`: the region's input columns (meaning, unit,
  rules), on top of asim_core's standard tables
  (`src/asim_core/inputs/standard_tables.yaml`). See `docs/input_checks.md`.
- `<example>/*.yaml` and their CSV tables (everything else): the six ported
  steps converted to asim_core's model files, by
  `harness/check_model_files.py`. See `docs/model_files.md`. When this
  folder is listed first, these replace the example's files of the same
  name for those steps; the milestone run does that with `--model-files`.

Check an example's inputs:

    python -m asim_core.inputs -c asim_core/configs/prototype_mtc \
        -c activitysim/examples/prototype_mtc/configs -d activitysim/examples/prototype_mtc/data

- `multiprocess/settings.yaml`: run a region in several processes, as 1.x's
  examples set it up (MTC's `configs_mp`). List it first; change
  `num_processes` there or pass `-m N`. See `docs/multiprocess.md`.

- `shadow_pricing/mtc_<method>/shadow_pricing.yaml` (`ctramp`, `daysim`,
  `simulation`): the MTC example's school and workplace location shadow
  priced by each of 1.x's methods, from no saved prices, ten runs at most;
  `shadow_pricing/sandag_iter2`: SANDAG's own settings with two runs at
  most. List one first, with `use_shadow_pricing=True`. See the shadow
  pricing section of `docs/location_choice.md`.
