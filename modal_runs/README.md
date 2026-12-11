# SANDAG at full scale on Modal: 1.x and asim_core

Runs SANDAG's full-scale model (ABM3: 4,947 TAZs, 24,333 MAZs, 1,276,883
households, 172 GB of skims) in ActivitySim 1.x and in asim_core on Modal
machines, side by side, and records each run's time and memory.

**Results so far:** [RESULTS.md](RESULTS.md), the comparison of every run at
full scale (December 11, 2026).

It is controlled over HTTPS. Claude's cloud session can't run Modal's own
client: Modal's client talks gRPC, and the session's network proxy doesn't
carry it. So a small web app, deployed once from your computer, starts and
watches the runs. Plain HTTPS gets through.

| File | What it is |
|---|---|
| `app.py` | The Modal app: the machines, the volume, and the control address. You deploy it. |
| `run_in_container.py` | What a run does inside its machine: fetch the data, build the skims, run the model, record time and memory. It is read from this branch at the start of every run, so a change needs a push, not a new deploy. |
| `client.py` | Calls the control address (Claude uses it). |
| `test_app.py` | Tests of the control address on a stand-in for Modal. |

## Deploy (once, from your computer)

You need Modal's client and your Modal token, as you already have:

```bash
pip install --upgrade modal
```

```bash
git fetch origin modal-sandag-runs
```

```bash
git checkout modal-sandag-runs
```

```bash
modal deploy modal_runs/app.py
```

If your token is saved under a named profile, add `--profile <name>`, or run
`modal profile activate <name>` first.

The first deploy builds the machine images (a few minutes). It ends by
printing the control address, ending `--sandag-runs-control.modal.run`.
Send that address to Claude; it isn't secret.

**The proxy token.** Every request to the address must carry a Modal proxy
token. You make one in Modal's dashboard: Settings, then Proxy Auth Tokens.
Claude's cloud environment reads it from the variables `MODAL_PROXY_TOKEN_ID`
and `MODAL_PROXY_TOKEN_SECRET`. If the token already saved there was made in
Proxy Auth Tokens, nothing more is needed.

`app.py` needs nothing else from the repository, so deploying that one file
from anywhere works too.

## Limits

These are at the top of `app.py`. Change them, then run `modal deploy`
again.

| Setting | Default | |
|---|---|---|
| `MAX_CPU` | 64 | physical cores per run (Modal's most for a machine without a GPU) |
| `MAX_MEMORY_GIB` | 336 | memory per run (Modal's most for a machine without a GPU) |
| `MAX_HOURS` | 24 | a run's time limit (Modal's most) |
| `MAX_RUNNING` | 3 | runs at once, the data download included |
| `BUDGET_USD` | 50 | estimated spending, all runs together |

**How the budget is checked.** Each run's cost is estimated when it starts,
at Modal's list prices:

- a finished run counts at the time it took;
- a run still going counts at its full time limit;
- the new run counts at its full time limit.

If those add up to more than the budget, the address refuses the run.

**Prices.** At Modal's list prices, a 64-core, 336 GiB machine is about $5.70
an hour, and about $17 an hour non-preemptible. A machine Modal preempts
starts the run again from the beginning; the run records which attempt it
is. Modal's bill is what counts: these are estimates.

**What's stored.** The data and the results stay on the Modal volume
`sandag-runs`, about 31 GB plus each run's outputs. Modal may charge for
volume storage.

## What a run does

1. Clones this fork at `code_ref` (default `modal-sandag-runs`).
2. Copies SANDAG's example configs and the full-scale data from the volume to
   the machine's own disk. This is timed apart from the model.
3. Builds the skims the program reads, also timed apart:
   - asim_core: its 172 GB skim file;
   - 1.x with `asim1_skims: flipped`: the pull requests' memory-mapped
     files;
   - 1.x as SANDAG runs it: nothing here, because 1.x reads the skims into
     memory in its first step.
   - 1.x with sharrow (`--patch sharrow`, or `sharrow: true` once the app
     knows the field): sharrow's one-time compile, timed apart
     (`sharrow_compile_s`): the model on a few households (100 on the
     example data, 5,000 on the full data) in one process, with
     `sharrow: require` and `recode_pipeline_columns` as SANDAG's
     `settings_mp_sharrow.yaml` has them. The run itself then reuses the
     compiled code from the same folder. The compiled code is also kept on
     the volume (`sharrow_cache/`) and loaded before a later run's compile,
     where sharrow uses what still matches (`cache_files_from_volume` in the
     summary says how much was there).
4. Runs every step of SANDAG's model list from the input files. Settings
   changed from SANDAG's:
   - the households;
   - shadow pricing (on only with `shadow_pricing`);
   - the processes: SANDAG's own multiprocess groups, each run in that many
     processes;
   - for 1.x, `memory_profile` off.
5. Saves to `runs/<run_id>/` on the volume:
   - `summary.json`: time per phase and per step, peak memory overall and by
     phase, and the machine;
   - `memory.csv`: the machine's memory every 2 s;
   - the program's own step profiles;
   - the log;
   - `outputs/`, gzipped, for comparing the two programs' results.

**Memory columns.**

| Column | What it counts |
|---|---|
| `cgroup_total` | everything the machine holds for the run, including file pages it has read, which the system drops when memory is short |
| `cgroup_anon` + `cgroup_shmem` | what can't be dropped: the processes' own memory, and 1.x's skims when they are held in shared memory |
| `tree_rss` | the processes' resident memory added up; shared pages count once per process |

## Commands (from Claude's session)

```bash
python modal_runs/client.py info
```

```bash
python modal_runs/client.py prepare-data
```

```bash
python modal_runs/client.py start asim_core --households 10000 --processes 8 --memory-gib 64 --max-hours 3
```

```bash
python modal_runs/client.py start asim1 --households 10000 --processes 8 --memory-gib 300 --max-hours 6
```

```bash
python modal_runs/client.py list
```

```bash
python modal_runs/client.py log RUN_ID
```

```bash
python modal_runs/client.py get RUN_ID summary.json --out summary.json
```

```bash
python modal_runs/client.py cancel RUN_ID
```

## Stopping and cleaning up (from your computer)

```bash
modal app stop sandag-runs
```

```bash
modal volume delete sandag-runs
```
