# Skim layout: flipped skims

An experiment, separate from asim_core: it uses asim_core's skim file and
lookups and changes nothing in them.

**The idea.** asim_core's skim file holds one skim after another: each
skim has every origin and every destination. A trip in mode choice needs
one value from each of the skims its period's formulas name, so its values
sit in that many places, one skim's size apart. A flipped file holds, for
each origin and destination, all of a period's mode choice skims side by
side: a trip's values in one place. The values are only moved, so results
can't change.

**`flip_mtc.py`** (Linux): full MTC, trip mode choice's 148 skims per
period, the 442,682 real trips of the 50,000-household 1.x run with their
periods. It builds a flipped file per period, then times the trips' skim
reads four ways, each from disk (the files dropped from the system cache)
and again from memory, and checks the values are the same.

```bash
python probes/skim_layout/flip_mtc.py /tmp/flip_mtc
```

Results on this repository's cloud machine (4 CPUs, 15 GB, a disk reading
about 1 to 2 GB/s), 2 December 2026, four runs each. The flipped files: 6.4
GB for the five periods, built in 64 s. Every way gave the same values.

| Way | From disk | From memory |
|---|---|---|
| skim file, a skim at a time, trips' order (asim_core's default) | 9.0 to 9.9 s | 0.76 to 1.25 s |
| skim file, each skim read whole | **2.2 to 2.9 s** | 1.4 to 2.0 s |
| flipped files | 4.1 to 4.4 s | **0.46 to 0.56 s** |
| flipped files, file order | 4.4 to 4.9 s | 0.57 to 0.70 s |

- **From memory**, the usual case for MTC: the flipped files are the
  fastest, about twice as fast as the default. For comparison, the whole
  trip mode choice step takes about 4.8 s.
- **From disk**: the flipped files read 2 to 2.5 times faster than the
  default, but reading each skim whole is faster still at MTC's size.
  Whole skims are read in long runs: 6.4 GB in 2 to 3 s. The flipped
  files' reads are short and scattered: about one 4 KB piece per trip.
- **Sorting the reads into file order** didn't help here.

**SANDAG at full scale** (4,947 zones, 209 skims a period), midday trips of
100,000 households on a 32 GB Windows laptop (`probes/sandag_full`,
`flip_test.py`): the default 157.6 s from disk and 4.31 s from memory;
whole skims 17.0 and 7.43 s; the flipped file in file order 17.4 and
0.67 s, reading only 2.2 GB of its 20.5 GB. On a made-up file of the same
size on Linux, the flipped file was the slowest from disk: Linux reads
128 KB around each piece, and with random trips that covered the whole
file.

## In ActivitySim 1.x

The same idea tried in 1.x, first through its own `ROW_MAJOR_LAYOUT`
switch, then as files by time period mapped once, is in
`../../asim1_findings/README.md` (findings 31 and 32), with its results.
The change itself is on the fork's branches `memmap-map-once` and
`memmap-flipped`; the probes that measured it (`asim1/`) were removed and
are in this repository's history.
