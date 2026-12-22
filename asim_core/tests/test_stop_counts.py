"""Numbers of stops the tour has time for (stop_counts; day_state.yaml MINUTES_PER_STOP)."""

import itertools

import numpy as np
import pandas as pd
import pytest

from asim_core.day_state import DayState, TravelTimes
from asim_core.skims import TimePeriods
from asim_core.stop_counts import StopCountFit, minutes_per_stop

ALTS = list(itertools.product(range(4), range(4)))  # (out, in)
OUTS, INS = [a for a, _ in ALTS], [b for _, b in ALTS]


class Ctx:
    """Zones are minutes apart on a line."""

    def skim_positions(self, z):
        return np.asarray(z, dtype=np.int64)

    def skim(self, name, o, d, by_period=None):
        return np.abs(np.asarray(o) - np.asarray(d)).astype(float)


def _day(per_stop=10.0, dwell=0.0):
    settings = {"TRAVEL_TIME": {"DRIVE": {"skims": ["T"]}, "WALK": {"skims": ["T"], "scale": 3.0}},
                "SKIMS_WITHOUT_PERIODS": ["T"], "DEFAULT_MODE": "DRIVE"}
    return DayState(True, True, dwell, TravelTimes(settings, TimePeriods(periods=[0, 24], labels=["ALL"])),
                    minutes_per_stop=per_stop)


def _tours(rows):
    """rows: (tour_id, person_id, category, origin, destination, start, end[, parent])"""
    t = pd.DataFrame([(*r, np.nan) if len(r) == 7 else r for r in rows],
                     columns=["tour_id", "person_id", "tour_category", "origin", "destination", "start", "end",
                              "parent_tour_id"]).set_index("tour_id")
    return t.assign(tour_mode="DRIVE")


def _offered(rows, day=None, members=None, escorted=None):
    """Which (out, in) each tour is offered, when every tour then makes no stops."""
    tours, seen = _tours(rows), {}
    fit = StopCountFit(Ctx(), day or _day(), tours, members, OUTS, INS, escorted)

    def pick(r, ok):
        for i, o in zip(r, ok, strict=True):
            seen[tours.index[i]] = {a for a, k in zip(ALTS, o, strict=True) if k}
        return np.zeros(len(r), dtype=np.int64)

    fit.choose(pick)
    return seen


def test_a_tour_within_one_hour_has_time_for_few_stops():
    # 10 minutes there: with a stop out and 10 more minutes for each, the last trip must leave by 8:59
    offered = _offered([(1, 1, "non_mandatory", 0, 10, 8, 8), (2, 2, "non_mandatory", 0, 10, 8, 12)])
    assert offered[2] == set(ALTS)  # four hours: any number
    # out: 10 + 10 a stop. In, before the last trip: (10 + 10 a stop) * stops / (stops + 1): 10, 20, 30 minutes
    assert offered[1] == {(o, i) for o, i in ALTS if 10 + 10 * o + 10 * i <= 59}
    # a tour whose direct way is already too long is still offered no stops
    assert _offered([(1, 1, "non_mandatory", 0, 70, 8, 8)])[1] == {(0, 0)}


def test_home_in_time_for_the_next_tour():
    # back by 9:59 less nothing: the next tour leaves in hour 9 and is 10 minutes away, home again whenever
    alone = _offered([(1, 1, "non_mandatory", 0, 30, 8, 9)])[1]
    then = _offered([(1, 1, "non_mandatory", 0, 30, 8, 9), (2, 1, "non_mandatory", 0, 10, 9, 10)])[1]
    assert then < alone
    # leaves at 9:00 at the earliest (its end hour), later with its stops before the last trip, 30 minutes direct
    for o, i in ALTS:
        travel = 30 + 10 * i
        last = max(540, 480 + 30 + 10 * o + travel * i / (i + 1))
        assert ((o, i) in then) == (last + travel / (i + 1) <= 599)


def test_a_joint_tour_waits_for_and_answers_to_every_participant():
    rows = [(1, 1, "non_mandatory", 0, 5, 8, 8), (2, 2, "non_mandatory", 0, 30, 8, 9), (3, 1, "joint", 0, 10, 9, 9),
            (4, 2, "non_mandatory", 0, 5, 9, 10)]
    members = pd.DataFrame({"tour_id": [3, 3], "person_id": [1, 2]})
    offered = _offered(rows, members=members)
    # the second person is back at 9:30, and leaves again by 9:59: 29 minutes for 20 of travel. Without them:
    assert offered[3] == {(0, 0)}
    assert len(_offered(rows, members=members.iloc[:1])[3]) > 1


def test_stops_on_the_way_to_work_leave_time_for_lunch():
    work = (1, 1, "mandatory", 0, 10, 11, 17)
    lunch = (2, 1, "atwork", 10, 20, 11, 12, 1)
    assert max(o for o, _ in _offered([work])[1]) == 3
    # lunch leaves by 11:59: at work by then, with 10 minutes there and 20 for each stop
    offered = _offered([work, lunch], _day(per_stop=20.0))
    assert {o for o, _ in offered[1]} == {0, 1, 2}
    assert (0, 3) in offered[1]


def test_minutes_by_mode():
    by_mode = {"DRIVE": 5, "WALK": 15}
    assert minutes_per_stop(by_mode, ["WALK", "BUS", None], "DRIVE").tolist() == [15, 5, 5]
    assert minutes_per_stop(8, ["WALK", "BUS"], "DRIVE").tolist() == [8, 8]
    with pytest.raises(ValueError, match="DEFAULT_MODE"):
        minutes_per_stop({"WALK": 15}, ["WALK"], "DRIVE")


def test_a_school_escorted_way_keeps_its_own_stops():
    escorted = pd.DataFrame({"out": [2.0], "in": [np.nan]}, index=[1])
    offered = _offered([(1, 1, "mandatory", 0, 10, 8, 8)], escorted=escorted)[1]
    # two stops out whatever is chosen, 30 minutes: time for two on the way back
    assert offered == {(o, i) for o, i in ALTS if 30 + 10 * i <= 59}


def _late(rows, members, stops, day):
    """An independent day, person by person, trip by trip: the most minutes a tour's first or last trip leaves
    after its hour. ``rows``: as ``_tours``; ``stops``: by tour ID, (out, in)."""
    main = sorted((r for r in rows if r[2] != "atwork"), key=lambda r: (r[5], r[6]))  # (start, end), then as given
    now, late = {}, [0.0]

    def go(tour, _, category, origin, destination, start, end, *parent, x):
        """The tour with its people ready at ``x``: when it is back."""
        o, i = stops[tour]
        direct = abs(origin - destination)
        x = max(x, start * 60)
        late.append(x - (start * 60 + 59))
        for _ in range(o + 1):
            x += (direct + day.minutes_per_stop * o) / (o + 1) + day.dwell
        for s in sorted((r for r in rows if r[2] == "atwork" and r[7] == tour), key=lambda r: (r[5], r[6])):
            x = go(*s, x=x)
        for k in range(i + 1):
            if k == i:
                x = max(x, end * 60)
                late.append(x - (end * 60 + 59))
            x += (direct + day.minutes_per_stop * i) / (i + 1) + day.dwell
        return x

    for r in main:
        who = [p for t, p in members if t == r[0]] if r[2] == "joint" else [r[1]]
        back = go(*r, x=max(now.get(p, 0.0) for p in who))
        now.update(dict.fromkeys(who, back))
    return max(late)


@pytest.mark.parametrize("dwell", [0.0, 5.0])
def test_days_with_stops_that_were_offered_are_never_late(dwell):
    """Random days that are on time without stops: on time with any stops offered, and late with one that wasn't."""
    rng = np.random.default_rng(7)
    day = _day(per_stop=12.0, dwell=dwell)
    kept = refused = 0
    for _ in range(400):
        rows, members, hour = [], [], {1: 7, 2: 7}
        for k in range(int(rng.integers(1, 5))):
            who = [1, 2] if rng.random() < 0.3 else [int(rng.integers(1, 3))]
            start = max(hour[p] for p in who) + int(rng.integers(0, 2))
            end = start + int(rng.integers(0, 4))
            kind = "joint" if len(who) == 2 else "mandatory"
            rows.append((k + 1, who[0], kind, 0, int(rng.integers(1, 40)), start, end))
            members += [(k + 1, p) for p in who] if len(who) == 2 else []
            hour.update(dict.fromkeys(who, end))
            for j in range(int(rng.integers(0, 3)) if kind == "mandatory" and end > start + 1 else 0):
                s = int(rng.integers(start, end))
                rows.append((10 * (k + 1) + j, who[0], "atwork", rows[k if j == 0 else -1][4], 0, s, s, k + 1))
        rows = [r if r[2] != "atwork" else (*r[:3], next(q[4] for q in rows if q[0] == r[7]),
                                            int(rng.integers(0, 40)), *r[5:]) for r in rows]
        tours = _tours(rows)
        none = dict.fromkeys(tours.index, (0, 0))
        if _late(rows, members, none, day) > 0:
            continue
        kept += 1
        fit = StopCountFit(Ctx(), day, tours, pd.DataFrame(members, columns=["tour_id", "person_id"]), OUTS, INS)
        chosen = dict(none)  # the tours that haven't chosen yet make no stops

        def pick(r, ok, rows=rows, members=members, ids=tours.index, chosen=chosen):
            nonlocal refused
            out = np.empty(len(r), dtype=np.int64)
            for n, (i, o) in enumerate(zip(r, ok, strict=True)):
                for a, offered in zip(ALTS, o, strict=True):  # exactly those that leave the whole day on time
                    late = _late(rows, members, {**chosen, ids[i]: a}, day)
                    assert (late <= 1e-6) == offered, (rows, members, chosen, ids[i], a, late)
                refused += int((~o).sum())
                out[n] = rng.choice(np.flatnonzero(o))
            for i, a in zip(r, out, strict=True):
                chosen[ids[i]] = ALTS[a]
            return out

        choices = fit.choose(pick)
        assert [ALTS[c] for c in choices] == list(chosen.values())
        assert _late(rows, members, chosen, day) <= 1e-6
    assert kept > 60 and refused > 500
