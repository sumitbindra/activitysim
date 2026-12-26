"""
Whole runs with explicit error terms, in one process and in two, against ActivitySim's own reference results:
the trips its SEMCOG example's test expects (activitysim/examples/production_semcog/test/regress).
The choices themselves are compared with 1.x's functions in test_choices.py.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
SEMCOG = REPO / "activitysim/examples/production_semcog"
AS_1X = str(Path(__file__).parent / "as_1x")  # a day_state.yaml that turns nothing on
REFERENCE = SEMCOG / "test/regress/final_eet_trips.csv"


@pytest.mark.skipif(not REFERENCE.exists(), reason="the SEMCOG example or its error term results not present")
@pytest.mark.parametrize("configs", [["test/configs"], ["test/configs_mp", "configs_mp"]], ids=["one", "several"])
def test_semcogs_trips_are_activitysims_own_results(tmp_path, configs):
    folders = [a for c in ["test/configs_eet", *configs, "configs", AS_1X] for a in ("-c", str(SEMCOG / c))]
    run = subprocess.run(
        [sys.executable, "-m", "asim_core", "run", "--no-bridge", *folders, "-d", str(SEMCOG / "data"), "-o",
         str(tmp_path), "-e", str(REPO / "asim_core/example_extensions/production_semcog")],
        capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    ours = pd.read_csv(tmp_path / "final_trips.csv").sort_values("trip_id").reset_index(drop=True)
    want = pd.read_csv(REFERENCE).sort_values("trip_id").reset_index(drop=True)
    assert sorted(ours) == sorted(want) and len(ours) == len(want)
    for c in want:
        if want[c].dtype.kind == "f":
            np.testing.assert_allclose(ours[c], want[c], rtol=1e-3, err_msg=c)  # 1.x's own tolerance
        else:
            assert ours[c].tolist() == want[c].tolist(), c
