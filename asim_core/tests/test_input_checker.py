"""
input_checker (components/input_checker.py), 1.x's step that checks the input tables against the region's
own rules: MTC's example with made-up checks (pandera checks that pass, warn and fail, notes from
log_info, a table read from its own file, a pydantic check), against 1.x's own step: the same
input_checker.log, byte for byte, and the run stops where 1.x's does. The checks are made up.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
AS_1X = Path(__file__).parent / "as_1x"  # a day_state.yaml that turns nothing on
MTC = REPO / "activitysim" / "examples" / "prototype_mtc"

CHECKS = '''
import pandas as pd
import pandera.pandas as pa
from pydantic import BaseModel

from activitysim.abm.models.input_checker import TABLE_STORE, log_info


class Household(pa.DataFrameModel):
    household_id: int = pa.Field(unique=True, gt=0)
    hhsize: int = pa.Field(ge=1, le=MAX_SIZE)

    @pa.dataframe_check(name="Every household has a person?", raise_warning=True)
    def every_household_has_a_person(cls, households: pd.DataFrame):
        persons = TABLE_STORE["persons"]
        missing = ~households.household_id.isin(persons.household_id)
        log_info(f"{int(missing.sum())} households without persons\\n")
        return ~missing

    @pa.dataframe_check(name="Made-up: fewer than 3 cars?", raise_warning=True)
    def few_cars(cls, households: pd.DataFrame):
        return households.auto_ownership < 3


class Person(pa.DataFrameModel):
    person_id: int = pa.Field(unique=True, gt=0)
    age: int = pa.Field(ge=0, le=MAX_AGE)


class Zone(pa.DataFrameModel):
    TAZ: int = pa.Field(unique=True)
    TOTHH: int = pa.Field(ge=0)


class Car(BaseModel):
    household_id: int
    auto_ownership: int


class CarValidator(BaseModel):
    list_of_cars: list[Car]
'''

SETTINGS = '''
input_checker_code: made_up_checks.py
table_list:
  - name: households
    is_activitysim_input: True
    validation:
      method: pandera
      class: Household
  - name: persons
    is_activitysim_input: True
    validation:
      method: pandera
      class: Person
  - name: land_use
    is_activitysim_input: False
    validation:
      method: pandera
      class: Zone
  - name: households_again
    is_activitysim_input: False
    path: made_up_tables
    validation:
      method: pydantic
      helper_class: CarValidator
      helper_class_attribute: list_of_cars
'''


def _setup(tmp_path: Path, max_age: int):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "settings.yaml").write_text("inherit_settings: True\nhouseholds_sample_size: 100\nmodels:\n"
                                           "  - input_checker\n", encoding="utf-8")
    (overlay / "input_checker.yaml").write_text(SETTINGS, encoding="utf-8")
    data_model = tmp_path / "data_model"
    data_model.mkdir()
    (data_model / "made_up_checks.py").write_text(
        f"MAX_SIZE = 12\nMAX_AGE = {max_age}\n" + CHECKS, encoding="utf-8")
    tables = MTC / "data" / "made_up_tables"
    return overlay, data_model, tables


@pytest.mark.parametrize("max_age", [120, 80], ids=["warnings only", "a failed check"])
def test_input_checker_as_1x(max_age, tmp_path):
    pytest.importorskip("activitysim.core.workflow", reason="needs ActivitySim 1.x")
    pytest.importorskip("pandera")
    import pandas as pd

    overlay, data_model, tables = _setup(tmp_path, max_age)
    # a non-ActivitySim table read from its own file, in a folder under the data folder
    data = tmp_path / "data"
    data.mkdir()
    for f in (MTC / "data").iterdir():
        (data / f.name).symlink_to(f)
    (data / "made_up_tables").mkdir()
    raw = pd.read_csv(MTC / "data" / "households.csv", nrows=50)
    raw.rename(columns={"HHID": "household_id", "VEHICL": "auto_ownership"})[
        ["household_id", "auto_ownership"]].to_csv(data / "made_up_tables" / "households_again.csv", index=False)
    common = ["-c", str(overlay), "-c", "configs", "-c", str(AS_1X), "-d", str(data), "--data_model",
              str(data_model)]
    ours = subprocess.run([sys.executable, "-m", "asim_core", "run", "-w", str(MTC), *common, "-o",
                           str(tmp_path / "asim_core")], capture_output=True, text=True)
    theirs = subprocess.run([sys.executable, "-m", "activitysim", "run", *common, "-o", str(tmp_path / "asim1")],
                            cwd=MTC, capture_output=True, text=True)
    fails = max_age < 100
    assert (ours.returncode != 0) == fails, ours.stderr[-3000:]
    assert (theirs.returncode != 0) == fails, theirs.stderr[-3000:]
    if fails:
        assert "Encountered error in input checker" in ours.stderr
    log = (tmp_path / "asim_core" / "input_checker.log").read_text(encoding="utf-8")
    assert log == (tmp_path / "asim1" / "input_checker.log").read_text(encoding="utf-8")
    assert "households additional messages" in log and "households without persons" in log
    assert ("persons errors" in log) == fails


def test_a_missing_table_is_reported_before_the_run(tmp_path):
    """A table_list table that isn't an ActivitySim input is read from a file when the step runs; a file that
    isn't in the data folders is reported by the startup check (asim_core check) instead."""
    import pytest

    from asim_core.component import MissingInputError
    from asim_core.components.input_checker import input_checker

    configs, data = tmp_path / "configs", tmp_path / "data"
    configs.mkdir()
    data.mkdir()
    (configs / "input_checker.yaml").write_text(
        "table_list:\n  - name: made_up_links\n    is_activitysim_input: False\n"
        "    validation:\n      method: pandera\n      class: Links\n")
    comp = input_checker([configs], [data])
    with pytest.raises(MissingInputError, match="made_up_links"):
        comp.resolve_needs({})
    (data / "made_up_links.csv").write_text("a,b\n1,2\n")
    assert comp.resolve_needs({}) == {}


def test_checks_that_need_1x_are_reported_before_the_run_when_1x_is_missing(tmp_path, monkeypatch):
    """The region's check file imports 1.x's input_checker module: without 1.x installed, the startup check
    (asim_core check) says so, rather than the run stopping when the step is reached."""
    import pytest

    from asim_core.component import MissingInputError
    from asim_core.components import input_checker as ic

    configs, data = tmp_path / "configs", tmp_path / "data"
    configs.mkdir()
    data.mkdir()
    (configs / "input_checker.yaml").write_text(
        "table_list:\n  - name: made_up_links\n    is_activitysim_input: False\n"
        "    validation:\n      method: pandera\n      class: Links\n")
    (data / "made_up_links.csv").write_text("a,b\n1,2\n")
    comp = ic.input_checker([configs], [data])
    assert comp.resolve_needs({}) == {}
    monkeypatch.setattr(ic, "_asim1_installed", lambda: False)
    with pytest.raises(MissingInputError, match="ActivitySim 1.x has to be installed"):
        comp.resolve_needs({})
