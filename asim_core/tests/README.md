# asim_core's tests

```bash
python -m pytest -q asim_core/tests
```

Most tests need nothing but the repository. The tests that compare
asim_core with ActivitySim 1.x need 1.x's own runs of the example models,
saved under `asim_core/work/` (not in the repository: they are made on your
machine with `harness/run_asim1.py`). A test whose run isn't there is
skipped and says which run it needs.

A run needs a `day_state.yaml` (`docs/day_state.md`). The tests that compare
with 1.x add `tests/as_1x` to their configs folders: its file turns nothing on.

`harness/run_asim1.py` runs 1.x on an example model with the settings that
make its results reproducible (one thread per process; numexpr's arithmetic
off with `--patch no_numexpr`) and saves every step. Run these from the
repository root, in the environment with ActivitySim installed.

## MTC example (`activitysim/examples/prototype_mtc`)

```bash
python asim_core/harness/run_asim1.py --out asim_core/work/asim1_legacy
python asim_core/harness/run_asim1.py --configs configs_mp configs --out asim_core/work/asim1_mp2
```

Shadow pricing, by each of 1.x's methods (`<m>` is `simulation`, `ctramp`
or `daysim`), in one process and in two:

```bash
python asim_core/harness/run_asim1.py --configs $PWD/asim_core/configs/shadow_pricing/mtc_<m> configs --households 0 --set use_shadow_pricing=True --out asim_core/work/shadow/asim1_mtc_<m>
python asim_core/harness/run_asim1.py --configs $PWD/asim_core/configs/shadow_pricing/mtc_<m> configs_mp configs --out asim_core/work/shadow/asim1_mp2_<m> --set use_shadow_pricing=True
```

## Park-and-ride test model

`harness/make_pnr_example.py` builds a small park-and-ride model from the
MTC example in `asim_core/work/pnr`; then 1.x's runs of it:

```bash
python asim_core/harness/make_pnr_example.py
python asim_core/harness/run_asim1.py --configs $PWD/asim_core/work/pnr/configs configs --data $PWD/asim_core/work/pnr/data --households 0 --out asim_core/work/pnr/asim1_latest
python asim_core/harness/run_asim1.py --configs $PWD/asim_core/work/pnr/configs_mp $PWD/asim_core/work/pnr/configs configs --data $PWD/asim_core/work/pnr/data --households 0 --out asim_core/work/pnr/asim1_mp2_latest
```

## Other example models

```bash
python asim_core/harness/run_asim1.py --example-dir activitysim/examples/prototype_mwcog --out asim_core/work/mwcog/asim1_legacy
python asim_core/harness/run_asim1.py --example-dir activitysim/examples/prototype_arc --out asim_core/work/arc/asim1_legacy
python asim_core/harness/run_asim1.py --example-dir activitysim/examples/prototype_mtc_extended --configs configs ../prototype_mtc/configs --data ../prototype_mtc/data --households 2000 --out asim_core/work/mtc_extended/asim1_2000
python asim_core/harness/run_asim1.py --example-dir activitysim/examples/placeholder_sandag --configs configs_1_zone ../prototype_mtc/configs --data data_1 --patch no_numexpr --out asim_core/work/sandag/asim1_1zone
```

A few tests compare with a variant of the MTC run (a forced failure, an
added spec line); each test's docstring or comment says how its run was
made.

SANDAG's two-zone example (the `sandag-abm3-example` repository, `$EX`
below), 5,000 households, in one process and in two (`$W` is
`asim_core/work/sandag_abm3`; `configs_mp2` there is the example's
multiprocess settings with `num_processes: 2`):

```bash
python asim_core/harness/run_asim1.py --example-dir $EX --configs configs/common configs/resident --data data --ext extensions --households 5000 --set use_shadow_pricing=False cleanup_pipeline_after_run=False --patch no_numexpr --out $W/asim1_5k
python asim_core/harness/run_asim1.py --example-dir $EX --configs $W/configs_mp2 configs/common configs/resident --data data --ext extensions --households 5000 --set use_shadow_pricing=False cleanup_pipeline_after_run=False --patch no_numexpr --out $W/asim1_5k_mp2
python asim_core/harness/run_asim1.py --example-dir $EX --configs $PWD/asim_core/configs/shadow_pricing/sandag_iter2 configs/common configs/resident --data data --ext extensions --households 5000 --set use_shadow_pricing=True cleanup_pipeline_after_run=False --patch no_numexpr --out $W/asim1_5k_sp2
```

## The property tests

`test_properties.py` checks rules over generated inputs with Hypothesis (a
test-only dependency, the `test` extra: from a clone,
`uv pip install -e "asim_core[test]"`; without it these tests are skipped).
The default profile tries 100 inputs per test;
`--hypothesis-profile=thorough` tries 3,000.
