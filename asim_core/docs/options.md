# Options: other ways to compute the same steps

asim_core's runs use one implementation of each of its swappable pieces
("seams", `src/asim_core/seams.py`): the reference, which reproduces
ActivitySim 1.x. This pull request adds the other implementations that were
built and measured along the way, the tools to try them, and asim_core's
own model-file format. None is used unless asked for, so a run's results
don't change. The one exception is `packed` skims, which every run uses and
which give the same values (`packed_skims: False` in `settings.yaml` turns
them off).

Some of these may be worth making the default after more measurement on
full-size models; others are kept as baselines (1.x's way of doing the same
thing) or as starting points.

## How an option is chosen

An option is chosen per piece, by name, with `Engine`:

```python
from asim_core.seams import Engine

engine = Engine({"skim_access": "flipped", "sample": "inverse_cdf"})
```

`python -m asim_core.seams` lists every piece and its implementations. Each
implementation says how its results relate to the reference's: `exact`
(identical), `approximate` (identical up to floating-point rounding) or
`statistical` (the same distribution, different individual draws).

To run a whole model with an option and compare its output files with 1.x's:

```bash
python asim_core/harness/run_multiprocess.py --example-dir <model> --configs configs_mp configs \
    --asim1-out <1.x run> --out <folder> --seams '{"skim_access": "flipped"}'
```

To run single steps with several options, each checked against 1.x and
profiled next to 1.x's own runs (`harness/experiments.yaml` lists them;
`experiments_skims.yaml`, `experiments_skim_reuse.yaml` and
`experiments_jax.yaml` are other sets):

```bash
python asim_core/harness/run_experiments.py --config asim_core/harness/experiments_skims.yaml
```

## The implementations

| Piece | Implementation | Agrees | What it does |
|---|---|---|---|
| `skim_access` | `prefault` | exact | maps the pages of the step's skims up front (Linux `madvise`), instead of one page fault at a time |
| `skim_access` | `in_memory` | exact | copies the step's skims into memory before it runs, as 1.x holds its skims |
| `skim_access` | `whole` | exact | reads each skim whole when first needed and keeps the most recently used, up to 1 GB: for skim files several times bigger than memory |
| `skim_access` | `flipped` | exact | reads a time period's skims for a batch's zone pairs at once, from "flipped" files where each zone pair's skims sit side by side (built next to the skim file when first needed) |
| `skim_access` | `flipped_prefetch` | exact | `flipped`, and each batch's pages asked of the operating system all at once before they're read |
| `skim_access` | `packed` | exact | a run's default: reads the skims that are mostly zeros (transit) from "packed" files that leave the zeros out, and the others as the reference, in much less memory |
| `skim_lookup` | `index_2d` | exact | NumPy two-dimensional indexing, `matrix[orig, dest]` |
| `skim_reuse` | `once` | exact | each skim a model's formulas name more than once is looked up once per batch and shared |
| `utilities` | `accumulate` | approximate | adds each term into a running total, never holding every term's values at once |
| `utilities`, `interaction_utilities` | `jax` | approximate | formulas and the utility sum compiled together with JAX (JAX: `uv pip install "jax[cpu]"`, or the `jax` extra) |
| `logsum_keys` | `asim1` | exact | one tour scheduling logsum per departure period, return period and duration, as 1.x, even where the mode choice formulas read only some of them |
| `option_utilities` | `every_row` | exact | tour scheduling's formulas worked out for every (tour, option) row, as 1.x, not once per distinct input |
| `sample` | `inverse_cdf` | exact | 1.x's sampling of alternatives as 1.x does it, each draw compared with every running sum |
| `sample_columns` | `all_columns` | exact | trip destination's sample copies every chooser column, not only those its spec reads |
| `size_lookup` | `match` | exact | trip destination's size terms matched row by row, as 1.x's `DataFrameMatrix.get` |
| `trip_matrix_table` | `one_table` | exact | every trip column in one pandas table while trip matrices are added up, as 1.x |
| `random` | `asim1` | exact | 1.x's random streams, reseeded row by row in a loop, as 1.x |
| `random` | `counter` | statistical | counter-based draws (a hash of row seed and draw number), no per-row loop; different numbers from 1.x |
| `random_positions` | `rebuilt` | exact | each stream's position kept in a pandas Series rebuilt on every draw |
| `trip_attempts` | `pandas` | exact | trip scheduling's attempts with 1.x's pandas code, as ported |
| `trip_retries` | `every_attempt` | exact | every retried trip through every attempt, as 1.x |

Where an option is `exact`, the tests check that it gives the reference's
results, value for value.

## asim_core's own model files

Besides 1.x's settings and spec files, which asim_core reads unchanged,
eight steps (accessibility, auto ownership, school and workplace location,
non-mandatory tour destination, mandatory and non-mandatory tour
scheduling, tour mode choice) can read asim_core's own model files: one YAML
file per model, CSV tables of terms, coefficients and derived values, and
formulas in one language whose names say which table a column comes from
(`household.income`, `tour.start`, `skim.SOV_TIME[o, d, out_period]`).

A converter writes them from a region's 1.x files. It needs the column
names a 1.x run saved, to know which table each column comes from:

```bash
python -m asim_core.converter -c configs --asim1-run output/pipeline.parquetpipeline --out new_configs
```

List the new folder first among the configs folders to run with them.
`configs/prototype_mtc`, `prototype_arc` and `prototype_mwcog` hold the
example models' steps converted this way, and
`harness/check_model_files.py` converts an example's steps and checks each
against the example's own files and 1.x:

```bash
python asim_core/harness/check_model_files.py --example prototype_mtc
```

On the three examples, every converted step gives exactly 1.x's results.
