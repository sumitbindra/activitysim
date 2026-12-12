"""
The example models' own steps written for asim_core (asim_core/example_extensions): each model's extensions
folder with the asim_core_steps package added, checked with ``asim_core verify`` (the same steps run by
1.x's code, every output file the same) and against 1.x's own run of the model.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "activitysim" / "examples"
PORTS = REPO / "asim_core" / "example_extensions"


def extensions_with_asim_core_steps(model: Path, ports: Path, into: Path) -> Path:
    """The model's extensions folder (its 1.x steps) with the asim_core_steps package added, as a region
    sets it up."""
    shutil.copytree(model / "extensions", into, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ports / "asim_core_steps", into / "asim_core_steps", ignore=shutil.ignore_patterns("__pycache__"))
    return into


def _overlay(tmp_path: Path, households: int) -> Path:
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text(f"inherit_settings: True\nhouseholds_sample_size: {households}\n",
                                           encoding="utf-8")
    return overlay


def test_semcog_steps_written_for_asim_core(tmp_path):
    """SEMCOG's four steps (university zones, university parking, parking trips): the same output files as
    the same steps run by 1.x's code, and as 1.x's own run of the model."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    model = EXAMPLES / "production_semcog"
    ext = extensions_with_asim_core_steps(model, PORTS / "production_semcog", tmp_path / "extensions")
    common = ["-c", str(_overlay(tmp_path, 1000)), "-c", "configs", "-d", "data", "-e", str(ext)]
    res = subprocess.run([sys.executable, "-m", "asim_core", "verify", "-w", str(model), *common,
                          "-o", str(tmp_path / "verify")], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]
    for step in ("university_location_zone_override", "trip_destination_univ_zone_override",
                 "parking_location_choice_at_university", "stop_frequency_university_parking"):
        assert step in res.stdout.splitlines()[0]
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *common, "-o", str(tmp_path / "asim1")],
                            cwd=model, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    from asim_core.output_compare import compare_output_files

    rows = compare_output_files(tmp_path / "verify" / "asim_core_steps", tmp_path / "asim1")
    different = [r for r in rows if r[1] != "exact"]
    assert len(rows) >= 16 and not different, different
