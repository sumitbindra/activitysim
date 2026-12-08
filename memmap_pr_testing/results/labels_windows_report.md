# Pull request 4 (time periods mapped to skims without a Python call per row, `skim-label-lookups`): check on this computer

- Windows-11-10.0.26300-SP0, Python 3.13.2, numpy 2.4.6, pandas 2.3.3, 24 CPUs, 30 GB memory

- `main`: e945c4c00b27aaf6d7c9a77caf80ce2788973f04
- `skim-label-lookups`: 97420d0df3240bafcc4443d17d7784c2eba10556
- runs from `src_main` import 1.x from `S:\Projects\asmin\activitysim\asim_core\work\pr_skim_label_lookups\src_main\activitysim\__init__.py`
- runs from `src_changed` import 1.x from `S:\Projects\asmin\activitysim\asim_core\work\pr_skim_label_lookups\src_changed\activitysim\__init__.py`

## Tests

exit 0, 9 s: ====================== 35 passed, 843 warnings in 6.45s =======================

## Whole models

| model | `main` | `skim-label-lookups` | faster by | own memory, highest (MB): `main`, branch | the two runs |
|---|---|---|---|---|---|
| mtc | 53 s (exit 0) | 52 s (exit 0) | 2% | 482 / 487 | IDENTICAL |
| mtc_mp2 | 95 s (exit 0) | 89 s (exit 0) | 6% | ? / ? | IDENTICAL |
| arc | 103 s (exit 0) | 86 s (exit 0) | 16% | 2,691 / 2,691 | IDENTICAL |
| semcog | 74 s (exit 0) | 75 s (exit 0) | -1% | 755 / 782 | IDENTICAL |

One run each, the branch first, so a cold start counts against it. These examples have 25 to 184 zones, so the gain is small and a few seconds' noise shows; it grows with zones and rows (full MTC, 1,475 zones: 31%).

## The steps that gained most (s; the harness records none for MTC in 2 processes)

| model | step | `main` | branch |
|---|---|---|---|
| arc | mandatory_tour_scheduling | 37.0 | 23.1 |
| arc | trip_destination | 17.2 | 15.3 |
| arc | workplace_location | 2.8 | 2.0 |
| arc | non_mandatory_tour_destination | 2.7 | 2.1 |
| semcog | trip_destination | 21.7 | 20.3 |
| semcog | workplace_location | 2.6 | 2.1 |

