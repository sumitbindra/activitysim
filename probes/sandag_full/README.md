# SANDAG full scale: can this computer read the skims?

A test, separate from asim_core, of the one thing that decides whether
SANDAG's full-scale model (ABM3, ActivitySim's two-zone SANDAG example) can
run on a workstation: its skims.

- **The problem.** 1,755 skim matrices of 4,947 x 4,947 zones come to
  172 GB (160 GiB) as float32. 1.x as SANDAG runs it holds all of them in
  memory, which is why SANDAG asks for a server with 1 TB of memory.
- **What asim_core does instead.** It keeps the skims in one file on disk
  and reads them as a step needs them (memory mapping). The computer keeps
  in memory what fits.
- **What this measures.** Whether that is fast enough when the file is
  several times bigger than memory. It doesn't run the model: asim_core
  can't run SANDAG's model yet (two-zone system, 17 steps and shadow
  pricing still to do).

`probe.py` uses asim_core's skim file and lookups as they are and changes
nothing in asim_core.

## Result on a 32 GB Windows laptop

Yes, it can read them. The way asim_core reads skims today is the slow way
once they don't fit in memory, and reading each skim whole is the fast way.

"asim_core today" means asim_core's current default, not 1.x: the skims in
asim_core's one file on disk (memory-mapped), each value looked up in the
order the rows come. All three ways below read that same file. 1.x as
SANDAG runs it isn't in the table because it can't run on this laptop: it
loads all 172 GB of skims into memory before the first step. 1.x's
disk-read option (`skim_dict_factory: MemMapSkimFactory`) works like
asim_core's default but opens the file again for every lookup; it wasn't
timed.

The laptop: Intel i7-14650HX (16 cores), 32 GB of memory, a 1 TB NVMe SSD
(1.74 GB/s reading the skim file in order), Windows 11. It was plugged in
on the Balanced power mode. 100,000 households (of the region's 1,276,883),
2 December 2026.

Skim reading time per step, from disk:

| Step | Skim reads | Rows' order (asim_core today) | File order | Each skim whole |
|---|---|---|---|---|
| trip mode choice (952,488 trips) | 1,771 | 21.9 min (0.74 s per skim) | 4.7 min (0.16 s) | **2.6 min (0.09 s)**, timed whole: 2.6 min |
| tour mode choice (352,168 tours) | 3,522 | 39.8 min (0.68 s) | 8.9 min (0.15 s) | **4.7 min (0.08 s)** |
| work location logsums (128,534 workers x 30) | 704 | 5.3 min (0.46 s) | 2.1 min (0.18 s) | **1.4 min (0.12 s)** |

- **From memory the order flips.** Today's way is the fastest when the
  skims fit in memory: 0.015 s per skim for trip mode choice, against
  0.038 s for reading each skim whole. So today's way stays right for
  regions whose skims fit (MTC, ARC, MWCOG). Reading each skim whole is for
  skim files bigger than memory.
- **Memory stayed comfortable.** The process held at most 3 GB, and the
  system kept at least 22 GB available throughout.
- **All three ways gave the same values** in every step.
- **The timed steps read more skims than SANDAG's model does.** The probe
  gave each trip and tour all of its period's skims (about 351); SANDAG's
  mode choice formulas name 209 per period, and the whole model 215 of the
  353 skims (1,069 of 1,755 matrices, 105 of 172 GB; 1.x's own lookups,
  recorded, ask for exactly those). So the step times above are about 40%
  too high in every column; the comparison between the ways stands.
- **The disk wasn't the limit.** The whole 172 GB file read in order took
  99 s. Trip mode choice reading each skim whole read about that much in
  156 s.

Setting up took 56 minutes in all:

| Stage | Minutes |
|---|---|
| download (30.0 GB, about 14.5 MB/s) | 34.4 |
| unpack (31.0 GB) | 1.6 |
| skim file (171.8 GB, asim_core's own import; process memory up to 1.5 GB) | 14.4 |
| timing | 5.8 |

**Earlier, on this repository's cloud machine** (Linux, 17 GB of memory, a
disk reading about 1 GB/s, a made-up 25 GB skim file at SANDAG's zone
size), per skim from disk:

| Step | Rows' order | File order | Each skim whole |
|---|---|---|---|
| trip mode choice | 0.15 s | 0.07 s | 0.09 s |
| tour mode choice | 0.13 s | 0.04 s | 0.06 s |
| work location logsums | 0.23 s | 0.17 s | 0.10 s |

Today's way cost much less, relative to file order, there than on the
laptop: 1.4 to 3 times file order's time, against 2.5 to 4.7 times. The
setups differ (a file 1.5 times memory there, 5 times on the laptop), so a
full-scale run on Linux would show how much of the gap is the operating
system.

## Run it

From the repository root, in the environment with asim_core's requirements:

```bash
pip install zstandard
```

```bash
python probes/sandag_full/probe.py --delete-parts
```

To put the data and the skim file on other drives (local SSDs, not network
drives), use `--work` for the skim file and report and `--data` for the
downloaded and unpacked data:

```bash
python probes/sandag_full/probe.py --delete-parts --work D:/sandag_full --data E:/sandag_data/data-full
```

It writes `report.md` (paste it back) and `results.json` in the work
folder. Each stage is skipped when it's already done, so it can be stopped
and started again; an interrupted download resumes.

| Stage | What | Disk | Time on the laptop |
|---|---|---|---|
| check | memory, cores, power, free disk, drive types | | seconds |
| download | ActivitySim's full-scale SANDAG data, 16 parts, each checked against its checksum | 30 GB, next to the data folder | 34 min (depends on the connection) |
| unpack | the parts streamed in order into the data folder, every file checked against its checksum | 31 GB | 2 min |
| skims | asim_core's skim file, built by asim_core's own import | 172 GB, in the work folder | 14 min |
| reads | the timing (below) | | 6 min, with the whole step |

On one drive, about 208 GB at the peak with `--delete-parts` (the parts are
deleted once the data is unpacked and checked), 239 GB without.
`--stages reads` redoes only the timing, e.g. with `--households 200000` or
`--households 0` (the whole region).

Laptop: plug it in. A hot laptop slows down, so compare runs made one after
another.

## What the timing does

It sets up three model steps as skim reads, for 100,000 households by
default. Each step looks up its skims at random zone pairs: origins are
drawn by households and destinations by households and jobs, from the land
use. Tours, trips and time periods follow the example's own reference run.

- **trip mode choice**: every trip, the skims of its time period;
- **tour mode choice**: every tour, the skims of both legs' periods;
- **work location logsums**: half the persons, 30 sampled destinations
  each, the AM and PM skims.

Each step's skims are read three ways, which all give the same values (the
report checks):

1. **memory-mapped, rows' order**: as asim_core's steps read skims today
   (its current default, not 1.x);
2. **memory-mapped, file order**: the same lookups sorted by their place in
   the file, the values then put back in the rows' order;
3. **each skim read whole, one at a time**: one plain read of the matrix,
   lookups in memory, then let go.

For each way it reports:

- the seconds per skim read from disk: skims not read since more than
  memory's worth of the file. On Linux the file is dropped from the
  system's cache instead;
- the seconds per skim read again right after, from memory;
- the whole step estimated from the first.

If the best estimate for trip mode choice is under 45 minutes, it then
times that whole step for real. The report also gives the disk's own speed
(the whole file read in order) and how low the memory available got.

## What's inside the skims: `skim_contents.py`

Reads the skim file `probe.py` built and reports:

- which skims are exact copies of others, and what their names differ in:
  time period, vehicle class, value-of-time class, toll choice, transit
  access or service, or a different measure. Each kind of copy should have
  a reason, or it is a red flag;
- how many values are zero;
- whether the road skims show congestion: AM and PM times against midday,
  toll path against no toll, shared ride against drive alone. Free-flow
  (starting) skims would have the same times in every period;
- how small the skims become without losing anything: copies stored once,
  then compressed (zstd and lz4, from PyArrow), and how fast they
  decompress.

It does this for every skim, and for the 215 skims SANDAG's resident model
reads (`model_skims.txt`).

```bash
python probes/sandag_full/skim_contents.py
```

`--work` points to another work folder. It writes `skim_contents.md`
(paste it back), `duplicates.csv` (every group of copies) and
`skim_contents.json`. It reads the 172 GB file once, with 8 threads.

On the example's small data (385 zones, a cropped region), of the 1,069
matrices the model reads:

- 84 are all zeros (services that don't reach the cropped area);
- the rest of the copies are the same measure across transit access modes
  (in-vehicle times after park-and-ride, kiss-and-ride or TNC access),
  vehicle classes, toll choices or periods;
- for local bus, total in-vehicle time equals bus in-vehicle time;
- with copies stored once and zstd, 0.6 GB becomes 0.1 GB;
- the road skims are congested, not free-flow: AM times up to 1.5 times
  midday's (95th percentile 1.15). But drive-alone times with and without
  tolls are identical for every pair, as if the cropped area has no toll
  road worth taking.

## What it doesn't tell

- **The model's own computing.** Only skim reads are timed.
- **Skims read more than once in a step.** A real step may read the same
  skim more than once, e.g. per segment; once memory is full, each read
  comes from disk again.
- **asim_core's household tables.** Their memory, at 100,000 households:
  a few GB for MTC at that size.
- **Whether 1.x can run here with its own disk-read option**
  (`skim_dict_factory: MemMapSkimFactory`).
