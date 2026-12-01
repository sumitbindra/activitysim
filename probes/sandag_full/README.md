# SANDAG full scale: can this computer read the skims?

A test, separate from asim_core, of the one thing that decides whether
SANDAG's full-scale model (ABM3, ActivitySim's two-zone SANDAG example) can
run on a workstation: its skims.

- **The problem.** About 1,750 skim matrices of 4,947 x 4,947 zones come to
  ~160 GB as float32. 1.x as SANDAG runs it holds all of them in memory,
  which is why SANDAG asks for a server with 1 TB of memory.
- **What asim_core does instead.** It keeps the skims in one file on disk
  and reads them as a step needs them (memory mapping). The computer keeps
  in memory what fits.
- **What this measures.** Whether that is fast enough when the file is
  several times bigger than memory. It doesn't run the model: asim_core
  can't run SANDAG's model yet (two-zone system, 17 steps and shadow
  pricing still to do).

`probe.py` uses asim_core's skim file and lookups as they are and changes
nothing in asim_core.

## Run it

From the repository root, in the environment with asim_core's requirements:

```bash
pip install zstandard
```

```bash
python probes/sandag_full/probe.py
```

To put the ~240 GB on another drive (a local SSD, not a network drive):

```bash
python probes/sandag_full/probe.py --work D:/sandag_full
```

It writes `work/report.md` (paste it back) and `work/results.json`. Each
stage is skipped when it's already done, so it can be stopped and started
again; an interrupted download resumes.

| Stage | What | Disk | Time (rough) |
|---|---|---|---|
| check | memory, cores, power, free disk, drive type | | seconds |
| download | ActivitySim's full-scale SANDAG data, 16 parts, each checked against its checksum | 28 GB | depends on the connection (5 to 60 min) |
| unpack | the parts streamed in order into `data-full`, every file checked against its checksum | ~50 GB | 10 to 20 min |
| skims | asim_core's skim file, built by asim_core's own import | ~160 GB | 20 to 40 min |
| reads | the timing (below) | | 10 to 30 min, plus a whole step if quick enough |

`--delete-parts` deletes the downloaded parts once the data is unpacked
and checked (28 GB back). `--stages reads` redoes only the timing, e.g.
with `--households 200000` or `--households 0` (the whole region).

Laptop: plug it in and use the best-performance power mode. A hot laptop
slows down, so compare runs made one after another.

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

1. **memory-mapped, rows' order**: as asim_core's steps read skims today;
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

## Tried here first

On a cloud machine with 17 GB of memory and a disk reading about 1 GB/s,
with a made-up 25 GB skim file at SANDAG's zone size and 100,000
households, per skim from disk:

| Step | Rows' order (today) | File order | Each skim whole |
|---|---|---|---|
| trip mode choice | 0.15 s | 0.07 s | 0.09 s |
| tour mode choice | 0.13 s | 0.04 s | 0.06 s |
| work location logsums | 0.23 s | 0.17 s | 0.10 s |

At those rates, a step reading all of SANDAG's ~1,750 skims once would take
about 2 to 4 minutes of skim reading. The whole made-up trip mode choice
step took 0.5 min, against 0.3 estimated, so the estimates may be low.
Memory available stayed above 15 GB throughout.

The download (with resume and checksum) and the unpacking were tried on
real parts and on a small archive split the same way. The skim import and
the timing were also run on the example's small data (385 zones).

## What it doesn't tell

- **The model's own computing.** Only skim reads are timed.
- **Skims read more than once in a step.** A real step may read the same
  skim more than once, e.g. per segment; once memory is full, each read
  comes from disk again.
- **asim_core's household tables.** Their memory, at 100,000 households:
  a few GB for MTC at that size.
- **Whether 1.x can run here with its own disk-read option**
  (`skim_dict_factory: MemMapSkimFactory`).
