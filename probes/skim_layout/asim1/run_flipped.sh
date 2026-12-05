#!/bin/bash
# This probe's prototype for 1.x's memory-mapped skims (flipped_skims.py) on full MTC zones, the whole model, Linux.
# Runs, each timed with the disk reads it took, the skim files' pages dropped from the page cache first:
#   in_memory                   skims in memory, 1.x's default
#   jit, jit_capped             MemMapSkimFactory as 1.x ships it: the cache file opened at every skim lookup
#   mapped_once(_capped)        the cache file mapped once for the run
#   flipped(_capped)            a file per time period, zone pair after zone pair, mapped once
#   flipped_prefetch(_capped)   the same, each batch's pages asked for at once
# then checks every run gives in_memory's results exactly. "capped": a cgroup v1 memory limit of CAP_GB (8) GB on the
# process (needs root), which counts the page cache too, so the 7.2 GB of skim files can't all stay in memory with the
# model; without it, the capped runs are skipped. Each run's own memory (not the skim files' pages) is sampled
# (run_asim1.py --split-memory).
#
#   bash probes/skim_layout/asim1/run_flipped.sh OUT_DIR [HOUSEHOLDS]     (from the repository root; HOUSEHOLDS 10000)
#   RUNS="jit_capped flipped_prefetch_capped" CAP_GB=4 bash ...           (some runs only; in_memory's must be there)
#
# Builds, untimed, what isn't in OUT_DIR yet: 1.x's cache file (80 s here) and the flipped files from it. Needs about
# 15 GB of disk.
set -u
cd "$(dirname "$0")/../../.."
OUT=$(realpath -m "$1"); HH=${2:-10000}; CAP_GB=${CAP_GB:-8}
HERE=probes/skim_layout/asim1
EX=asim_core/work/mtc_full/prototype_mtc_full
PY=.venv/bin/python
CACHE=$OUT/cache
mkdir -p $OUT/overlay_memmap $OUT/overlay_inmem $CACHE
cp $EX/configs/network_los.yaml $OUT/overlay_memmap/
printf '\nskim_dict_factory: MemMapSkimFactory\n' >> $OUT/overlay_memmap/network_los.yaml
sed 's/^write_skim_cache: True/write_skim_cache: False/' $EX/configs/network_los.yaml > $OUT/overlay_inmem/network_los.yaml

CG=/sys/fs/cgroup/memory$(grep -s memory /proc/self/cgroup | cut -d: -f3)/asim_flipped
if ! (mkdir -p $CG && echo $((CAP_GB << 30)) > $CG/memory.limit_in_bytes) 2>/dev/null; then
  CG=""; echo "no memory cap available (needs cgroup v1 and root): capped runs skipped"
fi
reads() { $PY -c "import psutil; print(psutil.disk_io_counters().read_bytes)"; }
evict_all() {
  $PY -c "import sys, glob; sys.path.insert(0, 'asim_core/harness'); import page_cache
for f in glob.glob('$CACHE/*.mmap') + glob.glob('$CACHE/flipped_asim1/*.npy'): page_cache.evict(f)"
}
own_peak() {  # highest own memory of any step, MB
  $PY -c "import csv; print(round(max(float(r['anon_peak_mb'] or 0) for r in csv.DictReader(open('$1/asim_core_profile.csv')))))"
}
ALL="in_memory jit mapped_once flipped flipped_prefetch jit_capped mapped_once_capped flipped_capped flipped_prefetch_capped"
RUNS=${RUNS:-$ALL}
one() {  # label, capped (0/1), skims: in_memory, jit (1.x's memory-mapped skims as shipped) or a flipped_skims.py patch
  label=$1; capped=$2; skims=$3
  [[ " $RUNS " == *" $label "* ]] || return
  [ $capped = 1 ] && [ -z "$CG" ] && return
  args="--configs $OUT/overlay_memmap configs --set cache_dir=$CACHE"; patch=$skims
  [ $skims = in_memory ] && args="--configs $OUT/overlay_inmem configs"
  [ $skims = in_memory ] || [ $skims = jit ] && patch=""
  evict_all
  rm -rf $OUT/$label
  pre="exec"
  if [ $capped = 1 ]; then
    echo $((CAP_GB << 30)) > $CG/memory.limit_in_bytes; echo 0 > $CG/memory.max_usage_in_bytes
    pre="echo \$\$ > $CG/cgroup.procs; exec"
  fi
  r0=$(reads); t0=$(date +%s)
  timeout 7200 sh -c "$pre $PY $HERE/run_flipped.py --example-dir $EX $args --households $HH --out $OUT/$label --split-memory --patch no_numexpr $patch" > $OUT/$label.log 2>&1
  rc=$?; t1=$(date +%s); r1=$(reads)
  peak=""; [ $capped = 1 ] && peak=", cgroup peak $(( $(cat $CG/memory.max_usage_in_bytes) >> 20 )) MB"
  echo "$label: exit $rc, $((t1 - t0)) s, disk read $(( (r1 - r0) >> 20 )) MB, own memory peak $(own_peak $OUT/$label) MB$peak"
}

if [ ! -f $CACHE/cached_taz.mmap ]; then
  $PY asim_core/harness/run_asim1.py --example-dir $EX --configs $OUT/overlay_memmap configs --households $HH --set cache_dir=$CACHE --stop-after initialize_landuse --out $OUT/build_cache > $OUT/build_cache.log 2>&1
  echo "built 1.x's cache file: exit $?"
fi
if [ ! -d $CACHE/flipped_asim1 ]; then
  t0=$(date +%s)
  $PY $HERE/run_flipped.py --example-dir $EX --configs $OUT/overlay_memmap configs --households $HH --set cache_dir=$CACHE --stop-after initialize_landuse --patch flipped --out $OUT/build_flipped > $OUT/build_flipped.log 2>&1
  echo "built the flipped files: exit $?, $(( $(date +%s) - t0 )) s with initialize_landuse"
fi
one in_memory 0 in_memory
one jit 0 jit
one mapped_once 0 mapped_once
one flipped 0 flipped
one flipped_prefetch 0 flipped_prefetch
one jit_capped 1 jit
one mapped_once_capped 1 mapped_once
one flipped_capped 1 flipped
one flipped_prefetch_capped 1 flipped_prefetch
for r in $RUNS; do
  [ $r != in_memory ] && [ -d $OUT/$r ] && echo "$r against in_memory: $($PY asim_core/harness/compare_asim1_runs.py $OUT/in_memory $OUT/$r 2>&1 | tail -1)"
done
