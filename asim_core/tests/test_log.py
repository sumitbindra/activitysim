"""asim_core's progress log (log.py): what a run says as it goes, and how its lines look."""

import logging

import pytest

from asim_core import log
from asim_core.component import Component
from asim_core.runner import Runner

from test_runner import STEP_A, STEP_B, make_store


class Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)

    def text(self):
        return [r.getMessage() for r in self.records]


@pytest.fixture
def lines(monkeypatch):
    monkeypatch.delenv(log.LEVEL_VARIABLE, raising=False)
    handler = Lines()
    log.logger.addHandler(handler)
    yield handler
    log.logger.removeHandler(handler)
    log._process = "main"


def test_a_run_says_each_step_as_it_starts_and_ends(lines, tmp_path):
    Runner([STEP_A, STEP_B], tmp_path).run(["rich", "rich_and_dense"], make_store(), start_note="test")
    text = lines.text()
    assert text[0] == "run: 2 steps (test)"
    assert text[1] == "rich: started (step 1 of 2)"
    assert text[2].startswith("rich: done in ") and text[2].endswith("; households 3 rows")
    assert "(cpu " in text[2]
    assert text[3] == "rich_and_dense: started (step 2 of 2)"
    assert text[-1].startswith("run: 2 steps done in ")


def test_a_failing_step_is_said_before_the_error_goes_on(lines, tmp_path):
    def broken(ctx):
        raise ValueError("no such zone 7")

    step = Component("broken", broken, needs={"households": ["income"]}, provides={"households": ["x"]})
    with pytest.raises(ValueError):
        Runner([step], tmp_path).run(["broken"], make_store())
    error = [r for r in lines.records if r.levelno == logging.ERROR]
    assert len(error) == 1 and error[0].getMessage().startswith("broken: failed after ")
    assert error[0].getMessage().endswith("ValueError: no such zone 7")


def test_lines_carry_the_process_and_the_time_since_the_run_started(monkeypatch):
    monkeypatch.setenv(log.T0_VARIABLE, "1000.0")  # the main process's start, as a worker reads it
    fmt = log._Format(1000.0)
    monkeypatch.setattr(log, "_process", "mp_households_3")
    record = logging.LogRecord("asim_core", logging.INFO, __file__, 1, "trip_destination: started", (), None)
    record.created = 1000.0 + 195.4
    assert fmt.format(record) == "[03:15.40] mp_households_3 INFO: trip_destination: started"


def test_setup_names_the_process_and_can_be_turned_off(lines, monkeypatch):
    log.setup(process="mp_households_0")
    assert log._process == "mp_households_0"
    assert log.logger.isEnabledFor(logging.INFO)
    monkeypatch.setenv(log.LEVEL_VARIABLE, "off")
    log.setup()
    assert not log.logger.isEnabledFor(logging.ERROR)
    monkeypatch.setenv(log.LEVEL_VARIABLE, "warning")
    log.setup()
    assert log.logger.isEnabledFor(logging.WARNING) and not log.logger.isEnabledFor(logging.INFO)
    monkeypatch.delenv(log.LEVEL_VARIABLE)
    log.setup()
