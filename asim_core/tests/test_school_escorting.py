"""
School escorting, checked against 1.x's own functions: in tour mode choice, escorted children's
school tours take their chauffeur's tour mode (force_escortee_tour_modes_to_match_chauffeur); in
stop frequency, the escort model's trips take the place of the escorting half-tours' stops
(merge_school_escort_trips_into_pipeline).
"""

import numpy as np
import pandas as pd
import pytest

from asim_core.components.tour_mode_choice import escortee_tour_modes


class _State:
    def __init__(self, bundles):
        self.bundles = bundles

    def get_dataframe(self, name):
        assert name == "escort_bundles"
        return self.bundles


def test_escortee_modes_are_1x_values():
    pytest.importorskip("activitysim")
    from activitysim.abm.models.util.school_escort_tours_trips import force_escortee_tour_modes_to_match_chauffeur

    rng = np.random.default_rng(2)
    ids = np.arange(1000, 1040)
    modes = rng.choice(["WALK", "SHARED2", "SHARED3", "DRIVEALONE", "BIKE"], len(ids)).astype(object)
    children = ids[:10]
    chauffeurs = ids[20:]
    rows = []
    for k in range(14):  # some children in two bundles (outbound, inbound): the later bundle's mode
        kids = rng.choice(children, rng.integers(1, 3), replace=False)
        rows.append({"school_tour_ids": "_".join(str(x) for x in kids),
                     "chauf_tour_id": float(rng.choice(chauffeurs))})
    bundles = pd.DataFrame(rows)
    tours = pd.DataFrame({"tour_mode": modes.copy()}, index=pd.Index(ids, name="tour_id"))
    want = force_escortee_tour_modes_to_match_chauffeur(_State(bundles), tours.copy()).tour_mode.to_numpy()
    got = escortee_tour_modes(modes, ids, bundles.school_tour_ids.to_numpy(), bundles.chauf_tour_id.to_numpy())
    assert got.tolist() == want.tolist()
    assert (got != modes).any()  # some modes changed
    assert (got[10:] == modes[10:]).all()  # only the children's


def test_no_bundles_changes_nothing():
    modes = np.array(["WALK", "BIKE"], dtype=object)
    assert escortee_tour_modes(modes, np.array([1, 2]), np.array([], dtype=object), np.array([])) is modes


# --- stop frequency: the school escort trips merged into the trips -----------------

class _Pipeline:
    """The little of 1.x's workflow.State that merge_school_escort_trips_into_pipeline uses."""

    def __init__(self, tables):
        self.tables = dict(tables)

    def get_dataframe(self, name):
        return self.tables[name]

    def add_table(self, name, df):
        self.tables[name] = df

    def get_rn_generator(self):
        class _Rng:
            def drop_channel(self, name):
                pass

            def add_channel(self, name, df):
                pass

        return _Rng()


def _escort_example():
    from asim_core.components.stop_frequency import initialize_from_tours

    alts = pd.DataFrame({"out": [o for o in range(4) for _ in range(4)], "in": list(range(4)) * 4},
                        index=pd.Index([f"{o}out_{i}in" for o in range(4) for i in range(4)], name="alt"))
    purposes = pd.CategoricalDtype(["escort", "school", "work", "atwork", "home"])
    tours = pd.DataFrame({
        "person_id": [1, 2, 3, 4, 5, 6],
        "household_id": [10, 10, 20, 20, 30, 30],
        "origin": [100, 100, 200, 200, 300, 300],
        "destination": [150, 160, 250, 260, 350, 360],
        "primary_purpose": pd.Categorical(["escort", "school", "work", "school", "work", "escort"], dtype=purposes),
        "school_esc_outbound": pd.Categorical(["pure_escort", "pure_escort", "ride_share", "ride_share", None, None]),
        "school_esc_inbound": pd.Categorical(["pure_escort", None, None, None, None, "pure_escort"]),
        "stop_frequency": pd.Categorical(["0out_0in", "1out_1in", "2out_0in", "0out_2in", "1out_1in", "0out_0in"],
                                         categories=list(alts.index)),
    }, index=pd.Index([101, 102, 201, 202, 301, 302], name="tour_id"))
    trips = initialize_from_tours(tours, alts, 4)
    # the escort model's trips: outbound ones numbered -1 (before the others), inbound ones 999 (after)
    rows = [  # tour, outbound, trip_num, origin, destination, purpose
        (101, True, -1, 100, 160, "escort"), (101, True, -1, 160, 150, "escort"),
        (101, False, 999, 150, 100, "home"),
        (102, True, -1, 100, 160, "school"),
        (201, True, -1, 200, 260, "escort"), (202, True, -1, 200, 260, "school"),
        (302, True, -1, 300, 360, "escort"), (302, False, 999, 360, 300, "home"),
    ]
    tour = tours.loc[[r[0] for r in rows]]
    se = pd.DataFrame({
        "household_id": tour.household_id.to_numpy(), "person_id": tour.person_id.to_numpy(),
        "tour_id": [r[0] for r in rows], "outbound": np.array([r[1] for r in rows], dtype=object),
        "trip_num": [r[2] for r in rows], "origin": np.array([r[3] for r in rows], dtype=object),
        "destination": np.array([float(r[4]) if r[1] is False else r[4] for r in rows], dtype=object),
        "purpose": pd.Categorical([r[5] for r in rows], categories=["work", "school", "home", "escort"]),
        "primary_purpose": pd.Categorical(tour.primary_purpose.astype(str).to_numpy(), categories=["escort", "school", "work"]),
        "trip_count": np.nan, "escort_participants": ["2", "2", "", "2", "4", "4", "", ""],
        "school_escort_direction": pd.Categorical(["outbound"] * 2 + ["inbound"] + ["outbound"] * 4 + ["inbound"]),
        "school_escort_trip_id": np.arange(5000, 5000 + len(rows)),
    }, index=[3, 1, 0, 2, 4, 5, 7, 6])
    return tours, trips, se


def test_escort_trips_merged_as_1x(monkeypatch):
    pytest.importorskip("activitysim")
    from activitysim.abm.models.util import canonical_ids, school_escort_tours_trips

    from asim_core.components.stop_frequency import merge_school_escort_trips

    tours, trips, se = _escort_example()
    monkeypatch.setattr(canonical_ids, "determine_max_trips_per_leg", lambda state, *a, **k: 4)
    state = _Pipeline({"tours": tours.copy(), "trips": trips.copy(), "school_escort_trips": se.copy()})
    school_escort_tours_trips.merge_school_escort_trips_into_pipeline(state)
    got_tours, got_trips, got_se = merge_school_escort_trips(tours, trips, se, 4)

    pd.testing.assert_frame_equal(got_trips, state.tables["trips"])
    pd.testing.assert_frame_equal(got_se, state.tables["school_escort_trips"])
    pd.testing.assert_frame_equal(got_tours, state.tables["tours"])
    assert (got_tours.stop_frequency != tours.stop_frequency).any()  # the escort trips changed some
    assert len(got_trips) != len(trips)


def test_no_escort_trips_adds_missing_columns():
    from asim_core.components.stop_frequency import merge_school_escort_trips

    tours, trips, se = _escort_example()
    t, merged, e = merge_school_escort_trips(tours, trips, se.iloc[:0], 4)
    assert t is tours and len(merged) == len(trips) and len(e) == 0
    assert merged[["escort_participants", "school_escort_direction", "school_escort_trip_id"]].isna().all().all()


def test_escortee_trip_modes_are_1x_values():
    """Trip mode choice: escorted children's trips take their chauffeur's trip mode, as 1.x's
    force_escortee_trip_modes_to_match_chauffeur."""
    pytest.importorskip("activitysim")
    from activitysim.abm.models.util.school_escort_tours_trips import force_escortee_trip_modes_to_match_chauffeur

    from asim_core.components.trip_mode_choice import match_chauffeur_modes

    rng = np.random.default_rng(4)
    rows = []
    for k in range(12):  # a chauffeur's escort trip and the children's matching ones; some unmatched
        o, d, dep, part = rng.integers(1, 9), rng.integers(1, 9), rng.integers(5, 30), str(rng.integers(100, 110))
        chauf_tour, child_tour = 500 + k, 900 + k
        rows.append((10 * k + 1, chauf_tour, o, d, dep, part, chauf_tour))
        rows.append((10 * k + 2, child_tour, o, d, dep, part, chauf_tour))
        if k % 4 == 0:
            rows.append((10 * k + 3, child_tour, d, o, dep + 1, part, chauf_tour))  # no chauffeur trip like it
    trips = pd.DataFrame(rows, columns=["trip_id", "tour_id", "origin", "destination", "depart",
                                       "escort_participants", "chauf"]).set_index("trip_id")
    trips["trip_mode"] = rng.choice(["WALK", "SHARED2", "SHARED3", "DRIVEALONE"], len(trips)).astype(object)
    trips.loc[999] = [77, 1, 2, 10, "", 0, "BIKE"]  # not an escort trip
    se = pd.DataFrame({"chauf_tour_id": trips.chauf.iloc[:-1].astype(float)}, index=trips.index[:-1])

    class _State:
        class settings:
            skip_failed_choices = False

        def get_dataframe(self, name):
            assert name == "school_escort_trips"
            return se

    want = force_escortee_trip_modes_to_match_chauffeur(_State(), trips.drop(columns="chauf").copy()).trip_mode
    got = match_chauffeur_modes(trips.drop(columns="chauf"), se.chauf_tour_id)
    assert got.tolist() == want.tolist()
    assert (got != trips.trip_mode.to_numpy()).any()
