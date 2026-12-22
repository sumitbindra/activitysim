"""
Location choice with 1.x's preprocessors: the choosers' (``preprocessor``) and
the alternatives' before the sample and the choice
(``alts_preprocessor_sample``, ``alts_preprocessor_simulate``), as a region
can set them, with shadow pricing by simulation. MTC's example with made-up
columns (the home zone's and each alternative's district and county) and a
term on them in each spec; ``asim_core run`` against ``activitysim run`` of the
same model, every output file, in one process and in two.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
AS_1X = Path(__file__).parent / "as_1x"  # a day_state.yaml that turns nothing on
MTC = REPO / "activitysim" / "examples" / "prototype_mtc"
SIMULATION = REPO / "asim_core" / "configs" / "shadow_pricing" / "mtc_simulation"
HARNESS = REPO / "asim_core" / "harness"

PREPROCESSORS = {
    "school_location": {
        "preprocessor": ("choosers", "school_location_preprocessor", [
            ("home_district", "reindex(land_use.DISTRICT, df.home_zone_id).fillna(-1).astype(int)")]),
        "alts_preprocessor_sample": ("alts", "school_location_alts_preprocessor_sample", [
            ("alt_dest_district", "reindex(land_use.DISTRICT, df.alt_dest if 'alt_dest' in df.columns "
                                  "else df.index).fillna(-1).astype(int)")]),
        "alts_preprocessor_simulate": ("alts", "school_location_alts_preprocessor", [
            ("alt_dest_district", "reindex(land_use.DISTRICT, df.alt_dest).fillna(-1).astype(int)")]),
    },
    "workplace_location": {  # alternatives only, a column left as land use has it
        "alts_preprocessor_sample": ("alts", "workplace_location_alts_preprocessor_sample", [
            ("alt_dest_county", "reindex(land_use.county_id, df.alt_dest if 'alt_dest' in df.columns else df.index)")]),
        "alts_preprocessor_simulate": ("alts", "workplace_location_alts_preprocessor", [
            ("alt_dest_county", "reindex(land_use.county_id, df.alt_dest)")]),
    },
}
TERMS = {
    "school_location": ("util_same_district", "@df.home_district == df.alt_dest_district", "coef_same_district", 0.9),
    "workplace_location": ("util_same_county", "@df.county_id == df.alt_dest_county", "coef_same_county", 0.7),
}


def _overlay(folder: Path, mp: bool) -> Path:
    """The model's own files with the preprocessors added (MTC's left untouched)."""
    folder.mkdir()
    settings = {"inherit_settings": True, "use_shadow_pricing": True}
    if not mp:
        settings["multiprocess"] = False
    (folder / "settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    for step, pres in PREPROCESSORS.items():
        s = yaml.safe_load((MTC / "configs" / f"{step}.yaml").read_text(encoding="utf-8"))
        for key, (df_name, spec, rows) in pres.items():
            s[key] = {"SPEC": spec, "DF": df_name, "TABLES": ["land_use"]}
            pd.DataFrame({"Description": "", "Target": [t for t, _ in rows], "Expression": [f for _, f in rows]}
                         ).to_csv(folder / f"{spec}.csv", index=False)
        (folder / f"{step}.yaml").write_text(yaml.safe_dump(s, sort_keys=False), encoding="utf-8")
        label, formula, coef, value = TERMS[step]
        for spec_key in ("SPEC", "SAMPLE_SPEC"):
            spec = pd.read_csv(MTC / "configs" / s[spec_key], dtype=str, keep_default_na=False)
            row = {c: coef for c in spec.columns}
            row.update(Label=label, Description="made up, for the test", Expression=formula)
            pd.concat([spec, pd.DataFrame([row])]).to_csv(folder / s[spec_key], index=False)
        coefs = pd.read_csv(MTC / "configs" / s["COEFFICIENTS"], dtype=str, keep_default_na=False)
        row = {c: "" for c in coefs.columns}
        row.update(coefficient_name=coef, value=str(value), constrain="F")
        pd.concat([coefs, pd.DataFrame([row])]).to_csv(folder / s["COEFFICIENTS"], index=False)
    return folder


@pytest.mark.parametrize("mp", [False, True], ids=["one process", "two processes"])
def test_location_preprocessors_give_1x_files(mp, tmp_path):
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    overlay = _overlay(tmp_path / "overlay", mp)
    configs = ["-c", overlay, "-c", SIMULATION, *(["-c", "configs_mp"] if mp else []), "-c", "configs",
               "-c", AS_1X]
    common = [*configs, "-d", "data"]
    check = subprocess.run([sys.executable, "-m", "asim_core", "check", "-w", MTC, *map(str, common)],
                           capture_output=True, text=True)
    assert check.returncode == 0 and "with 1.x's code" in check.stdout, check.stdout[-3000:]
    assert ", 0 with 1.x's code" in check.stdout, check.stdout  # every step in asim_core
    ours = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", MTC, *map(str, common), "-o",
                           str(tmp_path / "asim_core")], capture_output=True, text=True)
    assert ours.returncode == 0, ours.stderr[-3000:]
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *map(str, common), "-o",
                             str(tmp_path / "asim1")], cwd=MTC, capture_output=True, text=True)
    assert theirs.returncode == 0, theirs.stderr[-3000:]
    persons = pd.read_csv(tmp_path / "asim_core" / "final_persons.csv")
    assert (persons.school_zone_id > 0).any() and (persons.workplace_zone_id > 0).any()
    sys.path.insert(0, str(HARNESS))
    from compare_outputs import compare_output_files

    rows = compare_output_files(tmp_path / "asim_core", tmp_path / "asim1")
    different = [r for r in rows if r[1] != "exact"]
    assert len(rows) >= 39 and not different, different
    shutil.rmtree(tmp_path / "asim1", ignore_errors=True)  # large; nothing more to read
