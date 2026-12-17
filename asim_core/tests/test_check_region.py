"""harness/check_region.py: each step of a region's models list is ready, can't be built, or not ported."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "asim_core" / "harness"))
import check_region  # noqa: E402

MTC = REPO / "activitysim" / "examples" / "prototype_mtc"


def test_mtc_steps_ready_and_a_regions_own_step_not_ported(tmp_path):
    """A region's own step (a made-up name) is 'not ported'; MTC's are ready."""
    overlay = tmp_path / "configs_overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text(
        "inherit_settings: True\nmodels:\n  - initialize_landuse\n  - initialize_households\n"
        "  - my_region_step\n  - auto_ownership_simulate\n", encoding="utf-8")
    rows = check_region.check([overlay, MTC / "configs"], [MTC / "data"])
    assert rows == [("initialize_landuse", "ready", ""), ("initialize_households", "ready", ""),
                    ("my_region_step", "not ported", ""), ("auto_ownership_simulate", "ready", "")]


def test_exit_status_says_whether_every_step_is_ready(tmp_path):
    assert check_region.main(["--example-dir", str(MTC), "--configs", "configs", "--data", "data",
                              "--out", str(tmp_path / "check.md")]) == 0
    assert "34 steps; 34 ready" in (tmp_path / "check.md").read_text(encoding="utf-8")
