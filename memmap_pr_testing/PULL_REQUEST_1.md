**Title:** MemMapSkimFactory: map the skim cache file once (new `memmap_skim_access` setting)

**Branch:** `sumitbindra:pr-memmap-map-once` into `ActivitySim:main`

---

## Summary

`MemMapSkimFactory.get_skim_data` decides how to read the skim cache file
with a hard-coded flag:

```python
JIT = True  # FIXME - this should be a network_los setting, along with selection of the factory?
```

With `JIT = True`, every skim lookup maps the whole cache file again, reads
the values and closes it (`JitMemMapSkimData`). This PR makes the flag the
`network_los.yaml` setting the FIXME asks for:

```yaml
skim_dict_factory: MemMapSkimFactory
memmap_skim_access: map_once   # the new default; jit for the previous behavior
```

- `map_once`: the cache file is mapped once for the run. This is the
  existing `JIT = False` branch.
- `jit`: as today.

Results are identical either way. Only models with
`skim_dict_factory: MemMapSkimFactory` are affected. The default
`NumpyArraySkimFactory` and sharrow are unchanged.

## Why

Full-scale MTC (1,475 zones, 826 skims, a 7.2 GB skim cache file), 10,000
households, the whole model in one process. Linux, 4 CPUs, 15 GB of
memory. Before each memory-mapped run, the cache file's pages were dropped
from the operating system's file cache, so the skims were read from disk.

| Skims | Whole run | Own memory, highest | Resident memory reported (RSS), highest |
|---|---|---|---|
| `NumpyArraySkimFactory` (the default) | 320 s, of which 59 s loading the skims | 8.7 GB | 8.9 GB |
| `MemMapSkimFactory`, `jit` (today) | 319 s | 1.3 GB | 1.5 GB |
| `MemMapSkimFactory`, `map_once` (this PR) | **278 s** | 1.3 GB | 7.6 GB |

"Own memory" is the process's anonymous memory (Linux `smaps`), which
leaves out the pages of mapped files. The memory-mapped runs read a cache
file written beforehand: writing it from the OMX files took 80 s, once.
Some steps, in seconds:

| Step | `NumpyArraySkimFactory` | `jit` | `map_once` |
|---|---|---|---|
| trip_destination | 74.1 | 95.7 | 75.6 |
| mandatory_tour_scheduling | 26.3 | 41.7 | 36.0 |
| tour_mode_choice_simulate | 8.0 | 13.3 | 8.7 |
| trip_mode_choice | 9.5 | 14.3 | 9.8 |
| school_location | 13.6 | 19.4 | 15.1 |
| workplace_location | 25.4 | 28.8 | 26.6 |

- **`map_once` is faster than `jit` in every step that looks up many
  skims.** With `jit`, each lookup maps the 7.2 GB file again.
- **Against skims in memory, the whole run is faster and uses a seventh of
  the memory.** The steps take a little longer (265 s against 249 s),
  because they read skim pages from disk the first time each is used:
  6.2 GB here. The in-memory run reads all 7.2 GB before the first step.
- Times on this machine vary by about 10% from run to run. Over two earlier
  pairs of runs, `map_once` was 8% and 18% faster than `jit`.

When memory is short, `map_once` is no worse. We limited the process to
4 GB with a cgroup limit, which counts the file cache, so the skims couldn't
stay in memory beside the model. `map_once` then took 694 s and `jit`
711 s. Those runs used the same code applied as a patch, in earlier runs.

## Memory reported: worth knowing

With `map_once`, the skim pages a run has read stay mapped. Memory logs
(`mem.csv`'s `rss`, and on Linux its `uss` when no other process maps the
file) and tools that show a process's resident memory or working set count
them, up to the size of the skims the model uses: 7.6 GB reported here, of
which 1.3 GB is the process's own. They are the operating system's file
cache, not a copy of the skims. Processes reading the same file share them, and the operating system
gives them back when memory is needed, reading them again if they are used
again. The old comment `# WARNING: memmap gobbles ram up to skim size` was
about this; the docstrings and the setting's description now explain it.
Users who watch these numbers, or whose job scheduler limits resident
memory, can set `memmap_skim_access: jit`.

## Changes

- `activitysim/core/configuration/network.py`: the new
  `memmap_skim_access: Literal["map_once", "jit"] = "map_once"` setting,
  with its description.
- `activitysim/core/skim_dict_factory.py`:
  - `get_skim_data` reads the setting in place of the hard-coded flag.
  - `map_once` raises a clear error if the cache file can't be mapped. The
    old `JIT = False` branch would have wrapped `None`.
  - The docstrings of `MemMapSkimFactory` and `JitMemMapSkimData` describe
    both ways and the memory reported.
- `activitysim/core/test/test_los.py`: `test_one_zone_memmap_skims`, for
  `map_once` and `jit`. It reads every skim of the one-zone test skims for
  all zone pairs, by one skim and by each row's time period, and compares
  the values with `NumpyArraySkimFactory`'s.
- `docs/dev-guide/changes.md`: an entry under Upcoming Changes.

## Testing

- ActivitySim's CI checks, run as its workflow runs them (`uv sync --locked`,
  Python 3.12): `black --check`, and pytest of `activitysim.core`,
  `activitysim.abm.models`, `activitysim.abm.test`, `activitysim.cli` and
  the tests under `test/`: all passed.
- `activitysim/core/test/test_los.py` and `test_skim.py`: 22 passed. The new
  test fails if a lookup through the cache file returns a wrong value.
- Whole models with this change, each compared table by table and column by
  column with the same model run with `NumpyArraySkimFactory`. All
  identical:

  | Example | Households | Runs |
  |---|---|---|
  | full-scale MTC | 10,000 | `map_once` and `jit` |
  | `prototype_arc` | 2,000 | `map_once` |
  | `production_semcog` (two zones) | 2,000 | `map_once` and `jit` |
  | `prototype_mtc` in two processes (`configs_mp`) | 5,000 | `map_once` |

- Earlier, with the same code applied as a patch, `prototype_mwcog` and
  `prototype_mtc_extended` gave identical results too.
- Windows 11: `test_los.py` and `test_skim.py`, 22 passed (Python 3.13,
  numpy 2.4); MTC's example (2,000 households) with `map_once` and `jit`,
  in two processes (all households) with `map_once`, and SEMCOG's (two
  zones, 2,000 households) with `map_once`: all identical to `main` with
  skims in memory (Python 3.10, numpy 2.2).
- SANDAG at full scale (4,947 zones, 1,755 skims, 172 GB as the skim cache
  file, much more than memory), 10,000 households, one process, on a
  Windows 11 laptop with 30 GB of memory: `map_once` 4.83 h, `jit` 7.03 h,
  identical. `jit` was slower mostly in disaggregate accessibility (8,861 s
  against 3,749 s) and trip destination (10,745 s against 8,929 s). For
  1.x to fit in memory at all, these runs computed disaggregate
  accessibility's location logsums a block of choosers at a time (a patch
  in our test harness, not part of this PR; on SANDAG's example data it
  changed no result).

## For reviewers

- **The default.** `map_once` was as fast or faster in every run, with the
  same own memory, but it changes the memory that tools report (above). To
  keep today's behavior as the default instead, change one word (`= "jit"`)
  and the change log entry.
- **Windows.** A mapped file can't be replaced while it is mapped. With
  `map_once` the cache file stays mapped for the whole run; with `jit`, only
  during each lookup. ActivitySim writes the cache file before mapping it
  and doesn't change it during a run, so this shouldn't matter.
