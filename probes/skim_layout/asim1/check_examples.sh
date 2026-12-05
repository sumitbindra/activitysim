#!/bin/bash
# Does flipped_skims.py work with other models than MTC? Runs 1.x on example models that ship with ActivitySim, five
# ways each: skims in memory (as the example ships), then MemMapSkimFactory as 1.x ships it (jit), and with each patch
# (mapped_once, flipped, flipped_prefetch); then checks each run gives the in-memory run's results exactly.
#
#   bash probes/skim_layout/asim1/check_examples.sh OUT_DIR [EXAMPLE ...]     (from the repository root; all by default)
#
# Examples: mwcog, arc (one zone); mtc_extended (MTC with its extended models); semcog (two zones, MAZs, with its own
# steps); mtc_mp2 (MTC's example in 2 processes). 2,000 households each (MTC in 2 processes: all 5,000). (SANDAG's
# two-zone placeholder isn't here: part of its data is downloaded by `activitysim create`, not in the repository.)
set -u
cd "$(dirname "$0")/../../.."
OUT=$(realpath -m "$1"); shift
HERE=probes/skim_layout/asim1
EXAMPLES=activitysim/examples
PY=.venv/bin/python

example() {  # name -> "example dir|configs|data|extensions|households|data model"
  case $1 in
    mwcog) echo "$EXAMPLES/prototype_mwcog|configs|data||2000" ;;
    arc) echo "$EXAMPLES/prototype_arc|configs|data||2000" ;;
    mtc_extended) echo "$EXAMPLES|prototype_mtc_extended/configs prototype_mtc/configs|prototype_mtc/data||2000|prototype_mtc_extended/data_model" ;;
    semcog) echo "$EXAMPLES/production_semcog|configs|data|extensions|2000|data_model" ;;
    mtc_mp2) echo "$EXAMPLES/prototype_mtc|configs_mp configs|data||" ;;
    *) echo "unknown example $1" >&2; return 1 ;;
  esac
}

check() {  # one example, five runs, compared
  name=$1
  IFS='|' read -r dir configs data ext hh dm <<< "$(example $name)" || return
  W=$OUT/$name
  mkdir -p $W/overlay
  for c in $configs; do  # the example's network_los.yaml, with 1.x's memory-mapped skims
    if [ -f $dir/$c/network_los.yaml ]; then
      cp $dir/$c/network_los.yaml $W/overlay/; printf '\nskim_dict_factory: MemMapSkimFactory\n' >> $W/overlay/network_los.yaml
      break
    fi
  done
  common="--example-dir $dir --data $data"
  [ -n "$ext" ] && common="$common --ext $ext"
  [ -n "$hh" ] && common="$common --households $hh"
  [ -n "$dm" ] && common="$common --data-model $dm"
  for run in in_memory jit mapped_once flipped flipped_prefetch; do
    if [ $run = in_memory ]; then
      args="--configs $configs --set cache_dir=$W/cache_in_memory"
    else
      args="--configs $W/overlay $configs --set cache_dir=$W/cache"
    fi
    patch=$run; [ $run = in_memory ] || [ $run = jit ] && patch=""
    rm -rf $W/$run
    t0=$(date +%s)
    $PY $HERE/run_flipped.py $common $args --out $W/$run --patch no_numexpr $patch > $W/$run.log 2>&1
    rc=$?
    [ $run = in_memory ] && base_rc=$rc
    cmp=""
    if [ $run != in_memory ]; then
      if [ $rc = 0 ] && [ $base_rc = 0 ]; then
        cmp=", against in_memory: $($PY asim_core/harness/compare_asim1_runs.py $W/in_memory $W/$run 2>&1 | tail -1)"
      else
        cmp=", not compared (a run failed)"
      fi
    fi
    echo "$name $run: exit $rc, $(( $(date +%s) - t0 )) s$cmp"
  done
}

for name in ${@:-mwcog arc mtc_extended semcog mtc_mp2}; do
  check $name
done
