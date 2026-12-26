"""A tour's trip modes chosen together (car_chains; day_state.yaml VEHICLES: TRIP_MODES_TOGETHER)."""

import itertools

import numpy as np
import pandas as pd
import pytest

from asim_core.car_chains import CarChains, choose_together, log_odds, mode_classes
from asim_core.choices import by_probabilities, with_error_terms
from asim_core.components.household_vehicle_trips import tour_sequences
from asim_core.seams import Engine

MODES = ["DRIVE", "RIDE", "WALK", "TAXI", "PNR"]
WHAT = mode_classes(MODES, ["DRIVE"], ["RIDE"], ["PNR"])
HOME, COFFEE, WORK, LUNCH = 1, 2, 3, 4


def _choose(p, draws):
    return np.minimum((np.cumsum(p, axis=1) <= np.reshape(draws, (-1, 1))).sum(axis=1), p.shape[1] - 1)


def _again(numbers, explicit=False):
    """The trips that choose again, by probabilities or with error terms; ``numbers(n, k)``: their random numbers."""
    way = with_error_terms if explicit else by_probabilities
    return lambda trips, odds: way(Engine(), None, log_odds(odds), None, None, drawn=numbers(
        len(trips), odds.shape[1] if explicit else 1)).positions


def _chains(stops, copies=1, outbound=1, subtour=()):
    """``copies`` of a tour from home through ``stops``, the first ``outbound`` trips outbound; ``subtour``: the
    zones of an at-work subtour from the last outbound trip's end."""
    zones = [HOME, *stops, HOME]
    trips, tours = [], []
    for i in range(copies):
        tours.append((10 * i, "mandatory", HOME, 8, 0, np.nan))
        n = 0
        for k, (a, b) in enumerate(itertools.pairwise(zones)):
            out = k < outbound
            trips.append((100 * i + k, 10 * i, k + 1 if out else k + 1 - outbound, out, a, b, ""))
            n = k + 1
        if subtour:
            at = zones[outbound]
            tours.append((10 * i + 1, "atwork", at, 12, -1, 10 * i))
            for j, (a, b) in enumerate(itertools.pairwise([at, *subtour, at])):
                trips.append((100 * i + n + j, 10 * i + 1, 1, j == 0, a, b, ""))
    t = pd.DataFrame(trips, columns=["trip_id", "tour_id", "trip_num", "outbound", "origin", "destination",
                                     "trip_mode"]).set_index("trip_id")
    tours = pd.DataFrame(tours, columns=["tour_id", "tour_category", "origin", "start", "vehicle_id",
                                         "parent_tour_id"]).set_index("tour_id")
    return CarChains.from_sequences(tour_sequences(t, tours), t.index)


def _works(chains, *modes):
    return bool(chains.works(WHAT[[MODES.index(m) for m in modes]])[0])


def _by_place(chains):
    def in_order(todo):
        for k in range(chains.pos.max() + 1):
            trips = chains.trip[chains.pos == k]
            if todo[trips].any():
                yield trips[todo[trips]], None
    return in_order


def test_the_sets_that_work_for_the_car():
    c = _chains([COFFEE, WORK])
    assert _works(c, "DRIVE", "DRIVE", "DRIVE")
    assert _works(c, "DRIVE", "RIDE", "DRIVE")  # the modes differ, the car is always along
    assert not _works(c, "WALK", "DRIVE", "DRIVE")  # the car is at home
    assert not _works(c, "DRIVE", "WALK", "TAXI")  # the car stays at the coffee shop
    assert not _works(c, "WALK", "WALK", "TAXI")  # the car is never used
    there_and_back = _chains([COFFEE, WORK, COFFEE])
    assert _works(there_and_back, "DRIVE", "WALK", "WALK", "DRIVE")  # back to the car


def test_a_stop_in_the_home_zone_is_not_home():
    c = _chains([WORK, HOME])
    assert not _works(c, "WALK", "WALK", "DRIVE")  # the car is in the garage, not at the stop
    assert _works(c, "DRIVE", "DRIVE", "DRIVE")


def test_a_walk_to_lunch_leaves_the_car_at_work():
    c = _chains([WORK], subtour=[LUNCH])
    assert c.length.tolist() == [4]
    assert _works(c, "DRIVE", "WALK", "WALK", "DRIVE")
    assert not _works(c, "DRIVE", "DRIVE", "WALK", "DRIVE")


def test_drive_to_transit_fetches_the_car_from_the_lot():
    c = _chains([WORK])
    assert _works(c, "PNR", "PNR")
    assert not _works(c, "PNR", "WALK")
    assert not _works(c, "DRIVE", "PNR")


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_the_odds_are_those_of_every_set_that_works(seed, explicit):
    """Against listing every set: each tour's odds of working, and how often each set is chosen."""
    rng = np.random.default_rng(seed)
    stops = rng.integers(1, 5, rng.integers(1, 4)).tolist()
    outbound = int(rng.integers(1, len(stops) + 1))
    subtour = [LUNCH] if seed % 2 else ()
    n = len(stops) + 1 + (2 if subtour else 0)
    copies = 20_000
    one, many = _chains(stops, 1, outbound, subtour), _chains(stops, copies, outbound, subtour)
    p = rng.dirichlet(np.ones(len(MODES)), n)
    by_row = p[one.trip]  # in the chain's order
    odds = {s: np.prod([by_row[i, m] for i, m in enumerate(s)])
            for s in itertools.product(range(len(MODES)), repeat=n) if one.works(WHAT[list(s)])[0]}
    total = sum(odds.values())
    by_class = np.stack([by_row[:, WHAT == q].sum(axis=1) for q in range(4)], axis=1)
    assert one.odds_ahead(by_class)[1][0] == pytest.approx(total, rel=1e-12)

    probs = np.tile(p, (copies, 1))
    choices = _choose(probs, rng.random(len(probs)))
    first = choices.copy()
    counts = choose_together(many, choices, probs, WHAT, _again(lambda *size: rng.random(size), explicit),
                             _by_place(many))
    assert many.works(WHAT[choices[many.trip]]).all()
    assert counts["worked"] + counts["again"] == copies and counts["unused"] == counts["none"] == 0
    worked = many.works(WHAT[first[many.trip]])
    assert (choices[many.trip][worked[many.chain]] == first[many.trip][worked[many.chain]]).all()
    drawn = pd.Series(map(tuple, choices[many.trip].reshape(copies, n))).value_counts()
    for s, w in odds.items():
        expected = w / total
        assert abs(drawn.get(s, 0) / copies - expected) < 5 * np.sqrt(expected * (1 - expected) / copies) + 1e-4


def test_a_tour_that_cannot_use_its_car_or_has_no_set_that_works():
    c = _chains([WORK], copies=2)
    assert c.possible(np.full((4, len(MODES)), 1 / len(MODES)), WHAT).all()
    probs = np.zeros((4, len(MODES)))
    probs[[0, 1], MODES.index("WALK")] = 1.0  # the first tour's trips can only walk
    probs[2, MODES.index("DRIVE")] = probs[3, MODES.index("WALK")] = 1.0  # the second's drive there and walk home
    assert c.possible(probs, WHAT).tolist() == [True, False]
    choices = _choose(probs, np.full(4, 0.5))
    n = choose_together(c, choices, probs, WHAT, _again(lambda *size: np.full(size, 0.5)), _by_place(c))
    assert (n["unused"], n["none"], n["changed"]) == (1, 1, 0)
    assert [MODES[m] for m in choices] == ["WALK", "WALK", "DRIVE", "WALK"]


def test_only_modes_in_time_unless_none_of_them_works_for_the_car():
    c = _chains([WORK, COFFEE], copies=1)
    probs = np.tile([0.3, 0.3, 0.2, 0.2, 0.0], (3, 1))
    late = {0: ["RIDE", "WALK"], 1: ["DRIVE", "RIDE"], 2: []}  # driving is needed from work: it wins

    def fits(trips, room):
        return np.array([[m not in late[t] for m in MODES] for t in trips.tolist()])

    def in_order(todo):
        for trips, _ in _by_place(c)(todo):
            yield trips, np.zeros(len(trips))

    for draw in np.linspace(0.01, 0.99, 25):
        choices = np.array([MODES.index(m) for m in ("WALK", "DRIVE", "DRIVE")])
        choose_together(c, choices, probs, WHAT, _again(lambda *size, d=draw: np.full(size, d)), in_order, fits)
        assert MODES[choices[0]] == "DRIVE"
        assert MODES[choices[1]] in ("DRIVE", "RIDE")
        assert c.works(WHAT[choices]).all()


def test_tours_that_cannot_go_on_by_park_and_ride_from_the_school():
    """A child dropped off by car: the tours with no park and ride on from the school are the stuck ones."""
    school = WORK + 5
    c = _chains([school, WORK], copies=3, outbound=2)  # home, school, work, home
    probs = np.zeros((9, len(MODES)))
    probs[[0, 3, 6], MODES.index("RIDE")] = 1.0  # with the child aboard
    probs[[1, 2, 7, 8], MODES.index("PNR")] = 0.5
    probs[[1, 2, 4, 5, 7, 8], MODES.index("TAXI")] = 0.5  # the second tour's: only a taxi from the school
    probs /= probs.sum(axis=1, keepdims=True)
    child = np.zeros(9, dtype=bool)
    child[[0, 3]] = True
    assert c.possible(probs, WHAT).tolist() == [True, False, True]
    assert sorted(c.stuck_with(child, probs, WHAT)) == [3, 4, 5]
    child[3] = False
    assert len(c.stuck_with(child, probs, WHAT)) == 0
    # driven all the way, it works
    probs[[4, 5]] = np.eye(len(MODES))[MODES.index("DRIVE")]
    assert c.possible(probs, WHAT).all()
