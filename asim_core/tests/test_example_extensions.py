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
AS_1X = Path(__file__).parent / "as_1x"  # a day_state.yaml that turns nothing on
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
    the same steps run by 1.x's code, and as 1.x's own run of the model. Every step runs in asim_core
    (input_checker too: the same input_checker.log as 1.x's)."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    model = EXAMPLES / "production_semcog"
    ext = extensions_with_asim_core_steps(model, PORTS / "production_semcog", tmp_path / "extensions")
    common = ["-c", str(_overlay(tmp_path, 1000)), "-c", "configs", "-c", str(AS_1X), "-d", "data", "-e", str(ext)]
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
    # input_checker (1.x's own step, run by asim_core): the same report
    assert ((tmp_path / "verify" / "asim_core_steps" / "input_checker.log").read_bytes()
            == (tmp_path / "asim1" / "input_checker.log").read_bytes())


SANDAG = Path("/home/user/sandag/sandag-abm3-example")  # github.com/ActivitySim/sandag-abm3-example


@pytest.mark.skipif(not (SANDAG / "extensions").exists(), reason="needs SANDAG's ABM3 example")
def test_sandag_steps_written_for_asim_core(tmp_path):
    """SANDAG's nine steps (AV and transponder ownership, operating costs, external travel): the same output
    files as the same steps run by SANDAG's 1.x code (shadow pricing off, as 1.x's saved runs)."""
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    ext = extensions_with_asim_core_steps(SANDAG, PORTS / "sandag_abm3", tmp_path / "extensions")
    overlay = _overlay(tmp_path, 500)
    (overlay / "settings.yaml").write_text("inherit_settings: True\nhouseholds_sample_size: 500\n"
                                           "use_shadow_pricing: False\n", encoding="utf-8")
    res = subprocess.run([sys.executable, "-m", "asim_core", "verify", "-w", str(SANDAG), "-c", str(overlay),
                          "-c", "configs/common", "-c", "configs/resident", "-c", str(AS_1X), "-d", "data",
                          "-e", str(ext),
                          "-o", str(tmp_path / "verify")], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]
    assert all(s in res.stdout.splitlines()[0] for s in ("av_ownership", "external_workplace_location",
                                                          "external_joint_tour_destination"))
