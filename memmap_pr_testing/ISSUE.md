**Title:** Faster runs in less memory, same results: five changes to skim lookups, memory-mapped skims and tour scheduling

---

I've been working on making ActivitySim 1.x run faster, and in less
memory, without changing its results. It came to five changes, which I'd
like to offer as five pull requests. This issue ties them together, so the
whole picture is in one place while each pull request stays small enough to
review on its own. I'd be glad to walk through them on a call, as the
development guide suggests before a submission.

None of them changes a result: every model I ran gave tables identical,
column by column, to `main`'s. Each comes with unit tests and an entry under
"Upcoming Changes" in `docs/dev-guide/changes.md`, and passed the CI suites
(`black --check`, `activitysim.core`, `activitysim.abm.models`,
`activitysim.abm.test`, `activitysim.cli` and the tests under `test/`).
Sharrow is unchanged by all of them.

## The five changes

| | Change | Who it affects | Setting | Measured |
|---|---|---|---|---|
| 1 | `MemMapSkimFactory` maps the skim cache file once, instead of again for every lookup (the `JIT` FIXME in `skim_dict_factory.py`) | models with `skim_dict_factory: MemMapSkimFactory` | `memmap_skim_access: map_once` (new default) or `jit` (as today) | full-scale MTC, 10,000 households: 278 s against 319 s, with 1.3 GB of memory against 8.7 GB for skims in memory |
| 2 | Memory-mapped skims stored by time period and zone pair, so a trip's skims are read from disk together: for regions whose skims are bigger than memory | only when set | `memmap_skim_access: flipped` | SANDAG at full scale (160 GB of skims), 10,000 households, on a laptop with 30 GB of memory: 1.09 h, against 4.83 h with `map_once` and 7.03 h with `jit` |
| 3 | Tour scheduling computes one mode choice logsum for all durations with the same two time periods, when the logsums don't read `duration` | models without a `tour_departure_and_duration_segments.csv` whose logsums don't read `duration` (ARC, for one) | `SHARE_LOGSUMS_ACROSS_DURATIONS` (on by default; `False` as today) | `prototype_arc`, 4,000 households: mandatory tour scheduling 15.6 s against 51.4 s; all 24,061 households ran in 5.8 GB, where before they ran out of memory at about 14 GB |
| 4 | Time-of-day skim lookups map each row's time period to its skim without a Python call per row | every model run without sharrow | none | full-scale MTC, 50,000 households: 454 s against 658 s |
| 5 | With `flipped`, the skims read whole can be kept once for all the processes of a multiprocess run | only when set | `memmap_whole_skims: shared` (default `private`, as in 2) | no difference at the scale I could test; for big regions run in many processes |

2 builds on 1, and 5 on 2; 3 and 4 stand alone.

## All together

Full-scale MTC (1,475 zones), 10,000 households, Linux, 4 CPUs, the same
day, one run at a time. "Memory held" is the processes' own memory plus
shared memory (the pages of memory-mapped skim files, which the operating
system can drop, aren't counted). "Limited to 4 GB" is a cgroup memory limit
that counts the file cache too. "All five" has 3 too, though it doesn't
apply to MTC, which has a segments file.

| One process | Whole run | Memory held | Limited to 4 GB |
|---|---|---|---|
| `main`, skims in memory (the default) | 215 s | 8.4 GB | can't: the skims are 7.2 GB |
| `main` with 4 | 179 s | 8.3 GB | can't |
| `main` with all five, `flipped` | 183 s | 1.5 GB | 202 s |
| `main` with sharrow, for reference | 129 s | 7.8 GB | can't |

| Two processes | Whole run | Memory held | Limited to 4 GB |
|---|---|---|---|
| `main`, skims in memory | 200 s | 9.1 GB | can't |
| `main` with all five, `flipped` | 171 s | 2.0 GB | 160 s |
| `main` with sharrow, for reference | 141 s | 8.3 GB | can't |

Pull request 2's description has more on sharrow, including a test of
sharrow reading 2's layout: sharrow's speed in a fifth of the memory.

## How I'd open them

One at a time, so that each can be reviewed, changed, or turned down on its
own:

1. 4 and 1 (about 110 lines each, one commit each)
2. 3
3. 2, once 1 is merged, since it builds on 1's setting
4. 5, if you're interested

Would you rather have them some other way: all open at once, or 1, 2 and 5
as one? And is there someone in particular who should review the tour
scheduling change (3)?

## Found along the way

- `taz_skims.backend` (a memory-mapped backing store for sharrow's skims,
  read by `Network_LOS.skim_backing_store`) is dropped when the settings are
  read: `TAZ_Settings` has no `backend` field. If it got through,
  `skim_dataset.load_skim_dataset_to_shared_memory` would then call
  `config.get_cache_dir()`, which `activitysim.core.config` doesn't have
  (`state.filesystem.get_cache_dir()` is used elsewhere). I can open a
  separate issue, or a small pull request, if that's useful.
- `MemMapSkimFactory` builds its skim cache file (`cached_<skim tag>.mmap`)
  once, and from then on uses it whenever it exists, without comparing it
  with the OMX files. A feedback loop whose assignment rewrites the skims
  between iterations therefore runs every later iteration on the first
  iteration's skims, with no warning, unless the file is deleted in
  between. (`read_skim_cache` reads its cache the same way, but only when
  asked to.) Sharrow's zarr cache does check, against the OMX files'
  modification times, and 2 and 5 do too for their own files: they're
  built again when the skim files change, and the earlier ones deleted. I
  can do the same for the skim cache file, as a small pull request after
  2: in a multiprocess run each worker builds the file itself, so without
  2's change (the main process builds the skim files before the workers
  start) every worker would rewrite it at once each time the skims
  change.
