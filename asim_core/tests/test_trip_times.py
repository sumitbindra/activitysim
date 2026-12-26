"""day_state.yaml's TRIP_TIMES: a time of day for every trip (trip_times)."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from asim_core.day_state_settings import CAR_STEPS, SettingsError, clock, parse
from asim_core.trip_times import Links, leave_minutes

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
CARS = ["tour", "car", "person", "shared", "joined", "first", "last"]
MWCOG = HERE.parents[1] / "activitysim" / "examples" / "prototype_mwcog"


def _leave(hours, took, people=(), together=(), cars=None, households=None, draw=None):
    """Trips by their hours and travel; ``people``: each person's trips in order; ``together``: (trip, whose it goes
    with)."""
    n = len(hours)
    took = np.asarray(took, dtype=float)
    leader = np.arange(n)
    for a, b in together:
        leader[a] = b
    links = [(a, b) for trips in people for a, b in zip(trips, trips[1:], strict=False)]
    before, after = np.array(links, dtype=np.int64).reshape(-1, 2).T
    leave, counts = leave_minutes(np.asarray(hours) * 60.0, 60.0, Links(before, after, took[before]), leader, took,
                                  np.random.default_rng(1).random(n) if draw is None else np.asarray(draw),
                                  np.zeros(n, dtype=int) if households is None else np.asarray(households),
                                  None if cars is None else pd.DataFrame(cars, columns=CARS).set_index("tour"))
    return leave, counts


def test_trips_leave_in_their_hour_and_in_order():
    rng = np.random.default_rng(0)
    for _ in range(200):  # a person's day: each trip in the hour it can leave, or a later one
        took, at, hours = rng.uniform(1, 90, 6), 0.0, []
        for t in took:
            hours.append(int(at // 60) + int(rng.integers(0, 2)))
            at = max(at, hours[-1] * 60) + t
        leave, counts = _leave(hours, took, [range(6)], draw=rng.random(6))
        assert (np.floor(leave / 60) == hours).all() and not counts["leaving after their period"]
        assert (leave[1:] >= leave[:-1] + took[:-1]).all()


def test_the_spare_time_is_shared_evenly():
    # three short trips in one hour: over many days, as many leave in each part of it
    n = 3000
    trips = np.arange(3 * n).reshape(n, 3)
    leave, _ = _leave([8] * (3 * n), [0.0] * (3 * n), trips, households=np.repeat(np.arange(n), 3))
    share = np.histogram(leave, bins=6, range=(480, 540))[0] / len(leave)
    assert np.abs(share - 1 / 6).max() < 0.02
    np.testing.assert_allclose(leave.reshape(n, 3).mean(axis=0), [495, 510, 525], atol=1)


def test_a_trip_that_cant_leave_in_its_hour_leaves_when_its_person_can():
    # home at 8:00 to 8:59 plus 150 minutes, and out again in the hour from 9:00
    leave, counts = _leave([8, 9, 12], [150, 10, 5], [[0, 1, 2]])
    assert counts["leaving after their period"] == 1
    assert leave[1] >= leave[0] + 150 and leave[1] >= 600 and 720 <= leave[2] < 780


def test_people_who_travel_together_leave_together():
    # trip 3 (a child's) goes with trip 1 (its parent's), who is back at 8:40 at the earliest; the child has to be on
    # another trip by 9:20
    leave, _ = _leave([7, 8, 9, 8, 9], [100, 5, 5, 25, 5], [[0, 1, 2], [3, 4]], [(3, 1)])
    assert leave[3] == leave[1] and 520 <= leave[1] < 540 and leave[4] >= leave[3] + 25


def test_a_car_is_back_before_it_leaves_again():
    # one car: out at 8 and home by the trip of 9 (30 minutes), then another person's at 9
    cars = [(1, 7, 1, False, False, 0, 1), (2, 7, 2, False, False, 2, 3)]
    for seed in range(50):
        leave, counts = _leave([8, 9, 9, 10], [10, 30, 10, 10], [[0, 1], [2, 3]], cars=cars,
                               draw=np.random.default_rng(seed).random(4))
        assert leave[2] >= leave[1] + 30 and leave[1] < 570 and leave[2] < 600
        assert counts["cars not back in time"] == counts["shared cars leaving at two times"] == 0
    # 70 minutes to get home: the car can't be back, so the two aren't held to it, and leave in their hours
    leave, counts = _leave([8, 9, 9, 10], [10, 70, 10, 10], [[0, 1], [2, 3]], cars=cars)
    assert counts["cars not back in time"] == 1 and (np.floor(leave / 60) == [8, 9, 9, 10]).all()


def test_shared_rides_in_one_car_leave_together():
    cars = [(1, 7, 1, True, False, 0, 1), (2, 7, 2, True, True, 2, 3)]
    leave, counts = _leave([8, 17, 8, 15], [10, 10, 20, 10], [[0, 1], [2, 3]], cars=cars)
    assert leave[0] == leave[2] and counts["shared cars leaving at two times"] == 0
    # one is busy until 8:40, the other's trip takes 80 minutes and the next leaves by 9:59: each on their own
    leave, counts = _leave([8, 17, 8, 15, 7, 8, 9], [10, 10, 80, 10, 100, 0, 5], [[4, 0, 1], [2, 6, 3]], cars=cars)
    assert counts["shared cars leaving at two times"] == 1 and leave[0] != leave[2]
    assert (np.floor(leave / 60) == [8, 17, 8, 15, 7, 8, 9]).all()


def test_one_persons_two_tours_in_a_car_follow_each_other():
    # tours 1 and 2 are one person's, both marked as shared rides in the car; tour 3 is another's, who goes with tour 1
    cars = [(1, 7, 1, True, False, 0, 1), (2, 7, 1, True, True, 2, 3), (3, 7, 2, True, True, 4, 5)]
    leave, counts = _leave([8, 8, 8, 9, 8, 8], [5] * 6, [[0, 1, 2, 3], [4, 5]], cars=cars)
    assert leave[4] == leave[0] < leave[1] < leave[2] and leave[5] + 5 <= leave[2]
    assert counts["cars not back in time"] == counts["shared cars leaving at two times"] == 0


def test_a_child_and_a_parent_whose_days_cross():
    # the parent's pick-up (trip 0) is listed before the drop-off (1), the child's (2, 3) the right way round
    leave, counts = _leave([8, 8, 8, 8], [5] * 4, [[0, 1], [2, 3]], [(2, 1), (3, 0)])
    assert counts["children leaving without their parent"] == 2 and (np.floor(leave / 60) == 8).all()


def test_households_dont_change_each_other():
    cars = [(1, 7, 1, False, False, 0, 1), (2, 7, 2, False, False, 2, 3)]
    alone, _ = _leave([8, 9, 9, 10], [10, 70, 10, 10], [[0, 1], [2, 3]], cars=cars, draw=[0.2, 0.4, 0.6, 0.8])
    more, _ = _leave([8, 9, 9, 10] * 2, [10, 70, 10, 10, 10, 30, 10, 10], [[0, 1], [2, 3], [4, 5], [6, 7]],
                     cars=[*cars, (3, 8, 3, False, False, 4, 5), (4, 8, 4, False, False, 6, 7)],
                     households=[0] * 4 + [1] * 4, draw=[0.2, 0.4, 0.6, 0.8] * 2)
    np.testing.assert_array_equal(more[:4], alone)


# --- the settings ------------------------------------------------------------------------------------


def _parse(**given):
    return parse({**yaml.safe_load((DOCS / "day_state.yaml").read_text(encoding="utf-8")), **given})


def test_on_with_the_days_fixes_unless_said_otherwise():
    assert _parse().trip_times and not _parse(TRIP_TIMES=False).trip_times
    assert not parse({"FEASIBLE_ONLY": False}).trip_times  # 1.x's results: none
    with pytest.raises(SettingsError, match="TRIP_TIMES: needs FEASIBLE_ONLY: True"):
        parse({"FEASIBLE_ONLY": False, "TRIP_TIMES": True})


def test_the_time_of_day_the_periods_start_at():
    assert clock(_parse(), 60) == ([], ["TRIP_TIMES: period 8 is 8:00 to 8:59 (PERIOD_1_STARTS)"])
    errors, _ = clock(_parse(), 30)  # half hours: 1.x's settings don't say when the first starts
    assert len(errors) == 1 and errors[0].startswith("PERIOD_1_STARTS: missing")
    assert clock(_parse(TRIP_TIMES=False), 30) == ([], [])
    for given in ("03:00", "3:00", yaml.safe_load("3:00")):
        s = _parse(PERIOD_1_STARTS=given)
        assert s.first_minute == 180 and clock(s, 30)[1] == ["TRIP_TIMES: period 8 is 6:30 to 6:59 (PERIOD_1_STARTS)"]
    assert _parse(PERIOD_1_STARTS="0:30").first_minute == 30
    for given in (3, "3 am", "24:00", 3.5, True):
        with pytest.raises(SettingsError, match="PERIOD_1_STARTS: is a time of day"):
            _parse(PERIOD_1_STARTS=given)


# --- a whole run --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """MWCOG's example with its day_state.yaml, 1,500 households: as it is (and again from a step near the end),
    without the times, and in two processes."""
    models = yaml.safe_load((MWCOG / "configs" / "settings.yaml").read_text(encoding="utf-8"))["models"]
    for step, after in CAR_STEPS.items():
        models.insert(models.index(after) + 1, step)

    folder = tmp_path_factory.mktemp("times")

    def run(name, processes=(), again=(), **day):
        w = folder / name
        w.mkdir()
        settings = {"inherit_settings": True, "households_sample_size": 1500, "multiprocess": False, "models": models}
        (w / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        given = yaml.safe_load((DOCS / "day_state_mwcog.yaml").read_text(encoding="utf-8"))
        (w / "day_state.yaml").write_text(yaml.safe_dump({**given, **day}, sort_keys=False), encoding="utf-8")
        command = [sys.executable, "-m", "asim_core", "run", "-w", str(w), "-c", str(w), *processes, "-c",
                   str(MWCOG / "configs"), "-d", str(MWCOG / "data"), "-o", str(w / "out")]
        for more in ([], again) if again else ([],):
            done = subprocess.run([*command, *more], capture_output=True, text=True)
            assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        return {t: pd.read_csv(w / "out" / f"final_{t}.csv", index_col=f"{t[:-1]}_id") for t in ("trips", "tours")}

    with ThreadPoolExecutor(3) as pool:
        jobs = {"as_it_is": pool.submit(run, "as_it_is", again=["-r", "trip_scheduling"]),
                "without": pool.submit(run, "without", TRIP_TIMES=False),
                "two": pool.submit(run, "two", processes=["-c", str(MWCOG / "configs_mp"), "-m", "2"])}
        return {name: job.result() for name, job in jobs.items()}


def test_a_run_gives_every_trip_its_times(runs):
    trips, tours = runs["as_it_is"]["trips"], runs["as_it_is"]["tours"]
    opens = (180 + (trips.depart - 1) * 30) * 60  # period 1 is 3:00 am to 3:29
    assert (trips.depart_seconds >= opens).all()
    assert (trips.depart_seconds >= opens + 30 * 60).sum() <= 2 and (trips.arrive_seconds >= trips.depart_seconds).all()
    assert trips.arrive_seconds.max() > 24 * 3600  # after midnight
    assert (trips.depart_seconds % 60).nunique() == 60
    alone = trips[trips.tour_id.map(tours.tour_category) != "joint"].sort_values(
        ["person_id", "depart_seconds", "arrive_seconds"])
    then = alone.shift(-1)
    same = then.person_id == alone.person_id
    assert same.sum() > 1000 and (then.depart_seconds[same] >= alone.arrive_seconds[same]).all()
    assert (then.origin[same] == alone.destination[same]).all()


def test_nothing_else_changes(runs):
    trips, plain = runs["as_it_is"]["trips"], runs["without"]["trips"]
    assert set(trips.columns) - set(plain.columns) == {"depart_seconds", "arrive_seconds"}
    pd.testing.assert_frame_equal(trips[plain.columns], plain)
    pd.testing.assert_frame_equal(runs["as_it_is"]["tours"], runs["without"]["tours"])


def test_the_same_times_in_two_processes(runs):
    columns = ["depart", "depart_seconds", "arrive_seconds"]
    pd.testing.assert_frame_equal(runs["as_it_is"]["trips"][columns].sort_index(),
                                  runs["two"]["trips"][columns].sort_index())
