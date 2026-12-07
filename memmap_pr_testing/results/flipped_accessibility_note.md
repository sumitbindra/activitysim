# Note for investigation: `flipped` is very slow in SANDAG's `compute_accessibility`

From the laptop's `sandag_laptop.py --work S:/asim1_pr` run on 7 December 2026, on
`memmap-flipped` at `d16f7274`. The full-scale runs had the `location_logsum_blocks` patch,
with 10,000 households, one process, and the script's overlays: `explicit_chunk` 100 for
accessibility and 2,000 elsewhere.

This note was first written while the `flipped` run was still going. **Update, after the
run:** `flipped` finished in 4.77 h, identical to `map_once`. `compute_accessibility` took
13,724 s (3.8 h), against map_once's 366 s. The later chunks went faster than the
projection below assumed (chunk 244 at 14:05:25), so the run wasn't stopped. In every other
step `flipped` was as fast or much faster: its other steps took about 1 h in all, against
map_once's 4.7 h. Full step times are in `sandag_laptop_report.md`. So the issue is the one
step; it costs `flipped` most of its time.

## What we saw

`compute_accessibility` (24,333 choosers in 244 chunks of 100, chunk 1 at 10:16:44):

| skims | compute_accessibility | whole run |
|---|---|---|
| map_once | 6 min 6 s (22:22:29 to 22:28:35) | finished, 4.83 h |
| jit | 6 min 48 s (04:37:25 to 04:44:13) | finished, 7.03 h |
| flipped | 3 h 49 min (10:16:44 to 14:05:29) | finished, 4.77 h |

Timestamps of `flipped`'s chunks (from `S:/asim1_pr/full_flipped/activitysim.log`):

```
10:16:44  chunk 1 of 244
10:29:17  chunk 10
10:43:23  chunk 20
11:15:16  chunk 40
12:14:35  chunk 71
13:03:35  chunk 100
13:37:46  chunk 150
13:49:12  chunk 200
14:05:25  chunk 244
```

The time per chunk varies:
- about 1.4 to 1.9 min each up to chunk 100;
- about 0.7 min between chunks 100 and 150;
- about 0.2 min between chunks 150 and 200;
- about 0.4 min after that.

It may depend on which origins a chunk has, for example how many distinct TAZs its MAZs
cover or where they are in the file.

While this step ran, at 11:40:
- reads on S: were about 557 MB/s; map_once read 270 to 360 MB/s in `trip_destination`;
- available memory was 0.9 GB and commit 21.9 GB, much the same as the other runs. Memory
  isn't the limit; reading is.

`compute_disaggregate_accessibility` was not slow with `flipped`: 41 min, against map_once's 62
min (jit's was 2 h 28 min).

## Why, probably

SANDAG's `configs/resident/accessibility.csv` has about 21 skim lookups: `skim_od` and
`skim_do` of DIST, SOV_TR_M_TIME, WALK_MIX_*, WLK_TRN_*, over the AM, MD and PM periods. Each
chunk is 100 origin MAZs against every destination.

The flipped files hold each time period's skims as zone pair, then matrix: in each of the
six files (five periods and `_no_period`), all of that period's matrices for a zone pair are
in a row, a few hundred of the 1,755. So:
- one value for a pair brings in at least that pair's row, more than 1 KB and often a whole
  4 KB page, to use one value;
- accessibility wants a few matrices for every pair of zones, which is the access pattern the
  matrix-major cache file (`map_once`) suits and `flipped` suits worst;
- the files are 160 GB and memory holds about 20 GB of them, so pages read for one chunk are
  gone by the next, and each chunk reads again.

`trip_destination` and the location choices, which look up many matrices for a few pairs,
are what `flipped` is laid out for.

## Worth checking

1. How many bytes a chunk of `compute_accessibility` reads with `flipped` and with `map_once`:
   process I/O counters around one chunk, or SANDAG's example data with the full spec.
2. Whether the lookups are by distinct TAZ pair or by MAZ pair: 24,333 MAZs map to 4,947
   TAZs. If they are by MAZ pair, the same TAZ pair's row is read many times in a chunk.
3. Whether `flipped` could serve the whole-matrix case differently. For example:
   - reading a skim that is wanted for all pairs as a strided pass, once per chunk or once
     per step;
   - keeping the few skims accessibility needs in memory as whole matrices (about 98 MB
     each at 4,947 zones);
   - falling back to the cache file's layout for this step.
4. Whether a larger accessibility chunk (`explicit_chunk` above 100) helps `flipped` by
   reading each row once for more origins. The run didn't change settings; nothing has been
   rerun.

## Logs

- `S:/asim1_pr/full_flipped/activitysim.log`, `S:/asim1_pr/full_flipped.log`
- for comparison: `S:/asim1_pr/full_map_once/activitysim.log`,
  `S:/asim1_pr/full_jit/activitysim.log`
- the overlays the script gave each run: `S:/asim1_pr/overlays/full_<run>/`
