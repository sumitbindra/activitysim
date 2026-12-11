"""
ARC, 4,000 households, through mandatory_tour_scheduling: every call of
compute_tour_scheduling_logsums computed both ways (SHARE_LOGSUMS_ACROSS_DURATIONS
on and off) and compared bit for bit. The run goes on with the 'off' logsums.
Usage: python logsum_dedupe_bits.py <prototype_arc dir> <scratch output dir>
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

from activitysim import abm  # noqa: F401
from activitysim.core import workflow
import activitysim.abm.models.util.vectorize_tour_scheduling as vts

print("activitysim from", vts.__file__)
original = vts.compute_tour_scheduling_logsums
original_dedupe = vts.dedupe_alt_tdd
results = []
counts = {False: 0, True: 0}


def counted_dedupe(state, alt_tdd, tour_purpose, trace_label, share_across_durations=False):
    deduped, columns = original_dedupe(
        state, alt_tdd, tour_purpose, trace_label, share_across_durations=share_across_durations
    )
    counts[share_across_durations] += len(deduped)
    return deduped, columns


vts.dedupe_alt_tdd = counted_dedupe


def both(state, alt_tdd, tours_merged, tour_purpose, model_settings, trace_label, *, chunk_sizer):
    on = model_settings.model_copy(update={"SHARE_LOGSUMS_ACROSS_DURATIONS": True})
    off = model_settings.model_copy(update={"SHARE_LOGSUMS_ACROSS_DURATIONS": False})
    a = original(state, alt_tdd.copy(), tours_merged, tour_purpose, off, trace_label, chunk_sizer=chunk_sizer)
    b = original(state, alt_tdd.copy(), tours_merged, tour_purpose, on, trace_label, chunk_sizer=chunk_sizer)
    assert a.index.equals(b.index)
    av, bv = a.to_numpy(np.float64), b.to_numpy(np.float64)
    same = int((av.view(np.uint64) == bv.view(np.uint64)).sum())
    results.append((tour_purpose, av.size, same))
    return a


vts.compute_tour_scheduling_logsums = both
ex, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
models = yaml.safe_load(open(ex / "configs" / "settings.yaml"))["models"]
models = models[: models.index("mandatory_tour_scheduling") + 1]
state = workflow.State.make_default(
    working_dir=ex, configs_dir=("configs",), data_dir=("data",), output_dir=out,
    settings={"households_sample_size": 4000},
)
state.run(models=models)
total, same = sum(r[1] for r in results), sum(r[2] for r in results)
for r in results:
    print(r)
print(f"calls: {len(results)}; logsums compared: {total:,}; bit for bit identical: {same:,}")
print(f"logsums computed: {counts[False]:,} by duration, {counts[True]:,} shared across durations")
