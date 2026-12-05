#!/bin/bash
# 1.x's own skim layout switch (ROW_MAJOR_LAYOUT in activitysim/core/skim_dictionary.py) on full MTC zones, the whole
# model, Linux. Five runs, each timed with the disk reads it took:
#   R0   skims in memory, 1.x's default
#   R1   MemMapSkimFactory, cache file in 1.x's default order (skim-major: one skim after another), memory capped
#   R2   MemMapSkimFactory, cache file pair-major (ROW_MAJOR_LAYOUT off: each zone pair's skims together), capped
#   R1u, R2u   the same with no cap
# then checks R1, R2, R1u and R2u give R0's results exactly. The cap (CAP_GB, 8) is a cgroup v1 memory limit (needs
# root); it counts the page cache too, so the 7.2 GB cache file can't all stay in memory. Without it, the capped runs
# are skipped.
#
#   bash probes/skim_layout/asim1/run.sh OUT_DIR [HOUSEHOLDS]      (from the repository root; HOUSEHOLDS 10000)
#
# The cache files are built once, untimed: the skim-major one by 1.x (as it does at its first skim lookup; 80 s here),
# the pair-major one by transpose_cache.py from the skim-major one, as 1.x's own build of it ran over 30 minutes here
# without finishing. Needs about 15 GB of disk.
set -u
cd "$(dirname "$0")/../../.."
OUT=$(realpath -m "$1"); HH=${2:-10000}; CAP_GB=${CAP_GB:-8}
HERE=probes/skim_layout/asim1
EX=asim_core/work/mtc_full/prototype_mtc_full
PY=.venv/bin/python
mkdir -p $OUT/overlay_memmap $OUT/overlay_inmem $OUT/cache_skim_major $OUT/cache_pair_major
cp $EX/configs/network_los.yaml $OUT/overlay_memmap/
printf '\nskim_dict_factory: MemMapSkimFactory\n' >> $OUT/overlay_memmap/network_los.yaml
sed 's/^write_skim_cache: True/write_skim_cache: False/' $EX/configs/network_los.yaml > $OUT/overlay_inmem/network_los.yaml

CG=/sys/fs/cgroup/memory$(grep -s memory /proc/self/cgroup | cut -d: -f3)/asim_layout
if ! (mkdir -p $CG && echo $((CAP_GB << 30)) > $CG/memory.limit_in_bytes) 2>/dev/null; then
  CG=""; echo "no memory cap available (needs cgroup v1 and root): capped runs skipped"
fi
reads() { $PY -c "import psutil; print(psutil.disk_io_counters().read_bytes)"; }
evict() { $PY -c "import sys; sys.path.insert(0, 'asim_core/harness'); import page_cache; page_cache.evict('$1')"; }
one() {  # label, capped (0/1), cache layout (none, skim_major, pair_major), extra arguments
  label=$1; capped=$2; layout=$3; shift 3
  [ $capped = 1 ] && [ -z "$CG" ] && return
  if [ $layout = none ]; then
    args="--configs $OUT/overlay_inmem configs"
  else
    args="--configs $OUT/overlay_memmap configs --set cache_dir=$OUT/cache_$layout"
    evict $OUT/cache_$layout/cached_taz.mmap
  fi
  rm -rf $OUT/$label
  pre="exec"
  if [ $capped = 1 ]; then
    echo $((CAP_GB << 30)) > $CG/memory.limit_in_bytes; echo 0 > $CG/memory.max_usage_in_bytes
    pre="echo \$\$ > $CG/cgroup.procs; exec"
  fi
  r0=$(reads); t0=$(date +%s)
  timeout 7200 sh -c "$pre $PY asim_core/harness/run_asim1.py --example-dir $EX $args --households $HH --out $OUT/$label --patch no_numexpr $*" > $OUT/$label.log 2>&1
  rc=$?; t1=$(date +%s); r1=$(reads)
  peak=""; [ $capped = 1 ] && peak=", memory cgroup peak $(( $(cat $CG/memory.max_usage_in_bytes) >> 20 )) MB"
  echo "$label: exit $rc, $((t1 - t0)) s, disk read $(( (r1 - r0) >> 20 )) MB$peak"
}

if [ ! -f $OUT/cache_skim_major/cached_taz.mmap ]; then
  $PY asim_core/harness/run_asim1.py --example-dir $EX --configs $OUT/overlay_memmap configs --households $HH --set cache_dir=$OUT/cache_skim_major --stop-after initialize_landuse --out $OUT/build_skim_major > $OUT/build_skim_major.log 2>&1
  echo "built the skim-major cache: exit $?"
fi
if [ ! -f $OUT/cache_pair_major/cached_taz.mmap ]; then
  $PY $HERE/transpose_cache.py $OUT/cache_skim_major/cached_taz.mmap $OUT/cache_pair_major/cached_taz.mmap --zones 1475
fi
one R0_in_memory 0 none
one R1_skim_major_capped 1 skim_major
one R2_pair_major_capped 1 pair_major pair_major_skims
one R1u_skim_major 0 skim_major
one R2u_pair_major 0 pair_major pair_major_skims
for r in R1_skim_major_capped R2_pair_major_capped R1u_skim_major R2u_pair_major; do
  [ -d $OUT/$r ] && echo "$r against R0: $($PY asim_core/harness/compare_asim1_runs.py $OUT/R0_in_memory $OUT/$r 2>&1 | tail -1)"
done
$PY $HERE/fault_check.py $OUT --zones 1475
