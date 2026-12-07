# Pull request 1 (memory-mapped skims mapped once, `memmap-map-once`): check on this computer

- Windows-11-10.0.26300-SP0, Python 3.13.2, numpy 2.4.6, 24 CPUs, 30 GB memory

- `main`: e945c4c00b27aaf6d7c9a77caf80ce2788973f04
- `memmap-map-once`: c335f9a570ecfa5641806db995383769f648cb9e
- runs from `src_main` import 1.x from `S:\Projects\asmin\activitysim\asim_core\work\pr_memmap_map_once\src_main\activitysim\__init__.py`
- runs from `src_changed` import 1.x from `S:\Projects\asmin\activitysim\asim_core\work\pr_memmap_map_once\src_changed\activitysim\__init__.py`

## Tests

exit 0, 72 s: ================= 22 passed, 842 warnings in 62.80s (0:01:02) =================

## Whole models

| run | 1.x | skims held by | exit | time | own memory, highest (MB) | working set, highest (MB) | against the in-memory run |
|---|---|---|---|---|---|---|---|
| mtc_in_memory | in memory, `main` | SkimData | 0 | 61 s | 440 | 455 |  |
| mtc_map_once | memory-mapped, map_once (default), `memmap-map-once` | SkimData | 0 | 60 s | 438 | 455 | IDENTICAL |
| mtc_jit | memory-mapped, jit, `memmap-map-once` | JitMemMapSkimData | 0 | 58 s | 438 | 454 | IDENTICAL |
| mtc_mp2_in_memory | in memory, `main` | SkimData | 0 | 115 s |  |  |  |
| mtc_mp2_map_once | memory-mapped, map_once (default), `memmap-map-once` | SkimData | 0 | 114 s |  |  | IDENTICAL |
| semcog_in_memory | in memory, `main` | SkimData | 0 | 83 s | 759 | 758 |  |
| semcog_map_once | memory-mapped, map_once (default), `memmap-map-once` | SkimData | 0 | 80 s | 712 | 716 | IDENTICAL |

