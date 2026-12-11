"""
The live status of a 1.x run (run_in_container.py's Asim1Progress), on log
lines in 1.x's own wording, written a little at a time as a run writes them.
Plain Python; nothing is sent to Modal.

    python -m pytest modal_runs/test_run_in_container.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_in_container import Asim1Progress  # noqa: E402

T = "11/12/2026 07:11:55 - INFO - "
MAIN = "activitysim.log"

# (file, line) in the order a 2-process run writes them (1.x's wording, from a real run's logs)
RUN = [
    (MAIN, "activitysim.core.mp_tasks - #run_model running sub_process mp_setup_skims"),
    (MAIN, "activitysim.core.tracing - Time to execute #run_model sub_process mp_setup_skims : 8.6 seconds (0.1 minutes)"),
    (MAIN, "activitysim.core.mp_tasks - run_sub_simulations step mp_households models resume_after None"),
    (MAIN, "activitysim.core.mp_tasks - start process mp_households_0"),
    ("mp_households_0-activitysim.log", "activitysim.core.workflow.runner - #run_model running step av_ownership"),
    (MAIN, "activitysim.core.mp_tasks - start process mp_households_1"),
    ("mp_households_0-activitysim.log", "activitysim.core.workflow.runner - #run_model running step school_location"),
    ("mp_households_1-activitysim.log", "activitysim.core.workflow.runner - #run_model running step av_ownership"),
    ("mp_households_1-activitysim.log", "activitysim.core.workflow.runner - #run_model running step school_location"),
    ("mp_households_0-activitysim.log", "activitysim.core.workflow.runner - #run_model running step write_tables"),
    ("mp_households_1-activitysim.log", "activitysim.core.workflow.runner - #run_model running step write_tables"),
    (MAIN, "activitysim.core.mp_tasks - process mp_households_0 completed"),
    (MAIN, "activitysim.core.mp_tasks - Process mp_households_0 completed with exitcode 0"),
    (MAIN, "activitysim.core.mp_tasks - Process mp_households_1 completed with exitcode 0"),
    (MAIN, "activitysim.core.tracing - Time to execute run_sub_simulations step mp_households : 264.84 seconds (4.4 minutes)"),
]


def write(out: Path, name: str, text: str) -> None:
    with open(out / name, "a", encoding="utf-8") as f:
        f.write(text)


def test_a_multiprocess_run_line_by_line(tmp_path):
    p = Asim1Progress(tmp_path)
    seen = []
    for name, line in RUN:
        write(tmp_path, name, T + line + "\n")
        seen.append(p.update())
    assert seen[0]["step_going"] == "mp_setup_skims" and seen[0]["processes_on"] == {}
    assert seen[3]["step_going"] == "mp_households: starting ×1"
    assert seen[8]["step_going"] == "mp_households: school_location ×2"
    assert seen[8]["processes_on"] == {"mp_households_0": "school_location", "mp_households_1": "school_location"}
    assert seen[12]["processes_on"] == {"mp_households_1": "write_tables"}
    end = seen[-1]
    assert end["step_going"] is None and end["processes_on"] == {}
    assert end["groups_done"] == [["mp_setup_skims", 8.6], ["mp_households", 264.8]]


def test_lines_read_in_any_order_within_a_look(tmp_path):
    """All of a run's lines at once: the main process's log is read last, so a worker's own lines don't bring
    back a process that has ended, and a worker's step isn't overwritten by its start."""
    for name, line in RUN[:9]:
        write(tmp_path, name, T + line + "\n")
    p = Asim1Progress(tmp_path)
    assert p.update()["processes_on"] == {"mp_households_0": "school_location", "mp_households_1": "school_location"}
    for name, line in RUN[9:]:
        write(tmp_path, name, T + line + "\n")
    assert p.update()["processes_on"] == {}
    write(tmp_path, "mp_households_1-activitysim.log", T + RUN[10][1] + "\n")  # read after its end
    assert p.update()["processes_on"] == {}


def test_a_line_being_written_is_read_once_whole(tmp_path):
    p = Asim1Progress(tmp_path)
    line = T + RUN[2][1] + "\n"
    write(tmp_path, MAIN, line[:40])
    assert p.update()["step_going"] is None
    write(tmp_path, MAIN, line[40:])
    assert p.update()["step_going"] == "mp_households"


def test_a_run_in_one_process(tmp_path):
    p = Asim1Progress(tmp_path)
    write(tmp_path, MAIN, T + "activitysim.core.workflow.runner - #run_model running step school_location\n")
    assert p.update()["step_going"] == "school_location"


def test_steps_done_from_the_profiles(tmp_path):
    """The harness's profiles, a row per step as each process ends it: each step's slowest process and how many
    processes have ended it; a row still being written is left for the next look."""
    head = "step,mode,wall_s,cpu_s\n"
    write(tmp_path, "asim_core_profile.mp_households_0.csv", head + "av_ownership,asim1,2.0,1.9\nschool_location,asim1,7.3,7.0\n")
    write(tmp_path, "asim_core_profile.mp_households_1.csv", head + "av_ownership,asim1,2.4,2.0\nschool_loc")
    s = Asim1Progress(tmp_path).update()
    assert s["steps_done"] == [["av_ownership", 2.4, 2], ["school_location", 7.3, 1]]
