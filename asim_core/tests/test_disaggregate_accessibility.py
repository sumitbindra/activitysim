"""Disaggregate accessibility's origin sample against 1.x's own ProtoPop.zone_sampler."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from asim_core.components.disaggregate_accessibility import origin_sample


def _zones(n_maz=60, n_taz=12, seed=3):
    rng = np.random.default_rng(seed)
    maz = np.arange(1, n_maz + 1) * 10
    land_use = pd.DataFrame({"pop": rng.integers(0, 50, n_maz)}, index=pd.Index(maz, name="zone_id"))
    land_use.loc[land_use.index[::7], "pop"] = 0  # zones without people aren't sampled
    maz_taz = pd.DataFrame({"MAZ": maz, "TAZ": rng.integers(1, n_taz + 1, n_maz)}).sort_values(by="MAZ")
    return land_use, maz_taz


@pytest.mark.parametrize("two_zone", [True, False])
@pytest.mark.parametrize("n_samples", [0, 5, 11, 12, 20, 40, 1000])
def test_origin_sample_is_1x(two_zone, n_samples):
    pytest.importorskip("activitysim")
    from activitysim.abm.models.disaggregate_accessibility import ProtoPop
    from activitysim.core import los

    land_use, maz_taz = _zones()
    seed = 0 + len(land_use.index)  # 1.x: BASE_RANDOM_SEED plus the number of zones
    fake = SimpleNamespace(
        model_settings=SimpleNamespace(zone_id_names={"index_col": "zone_id"}, ORIGIN_SAMPLE_METHOD=None,
                                       ORIGIN_SAMPLE_SIZE=n_samples, ORIGIN_WEIGHTING_COLUMN="pop"),
        land_use=land_use, seed=seed,
        network_los=SimpleNamespace(zone_system=los.TWO_ZONE if two_zone else los.ONE_ZONE, maz_taz_df=maz_taz))
    expected = ProtoPop.zone_sampler(fake)["zone_id"]
    got = origin_sample(land_use, "pop", n_samples, None, seed, maz_taz if two_zone else None)
    assert list(got) == list(expected)


@pytest.mark.parametrize("value, expected", [(0.5, 12), (0.3, 8), (0.02, 0), (100, 100), (5000, 5000), (0, 0),
                                             (None, 0)])
def test_a_share_of_the_zones_is_rounded_as_1x(value, expected):
    """ORIGIN_/DESTINATION_SAMPLE_SIZE between 0 and 1: that share of the zones, Python's round (25 zones)."""
    from asim_core.components.disaggregate_accessibility import sample_size

    assert sample_size(value, 25) == expected


def test_templates_copied_to_every_zone_as_1x():
    """FROM_TEMPLATES: the households, persons and tours templates copied to every origin zone, with 1.x's IDs,
    against 1.x's own ProtoPop.expand_template_zones."""
    pytest.importorskip("activitysim")
    from activitysim.abm.models.disaggregate_accessibility import ProtoPop

    from asim_core.components.disaggregate_accessibility import expand_template_zones

    households = pd.DataFrame({"proto_household_id": [1, 2, 3], "income": [15000, 45000, 90000],
                               "hhsize": [1, 2, 2]})
    persons = pd.DataFrame({"proto_person_id": [1, 2, 3, 4, 5], "proto_household_id": [1, 2, 2, 3, 3],
                            "age": [70, 40, 38, 30, 8], "ptype": [4, 1, 2, 1, 7]})
    tours = pd.DataFrame({"proto_household_id": [1, 1, 2, 2, 3, 3, 3], "proto_person_id": [1, 1, 2, 3, 4, 5, 5],
                          "tour_type": ["shopping", "othdiscr", "shopping", "eatout", "work", "school", "escort"],
                          "tour_category": ["non_mandatory"] * 4 + ["mandatory"] * 2 + ["non_mandatory"]})
    zones = [3, 7, 12, 40]

    def tables():
        return {"proto_households": households.copy(), "proto_persons": persons.copy(),
                "proto_tours": tours.copy()}

    fake = SimpleNamespace(params={"zone_id": zones})
    expected = ProtoPop.expand_template_zones(fake, tables())
    got = expand_template_zones(tables(), zones)
    assert len(got) == len(expected) == 3
    for a, b in zip(got, expected, strict=True):
        pd.testing.assert_frame_equal(a, b)
    assert len(got[0]) == 3 * len(zones) and got[0].proto_household_id.is_unique


def test_templates_must_match_each_other():
    from asim_core.components.disaggregate_accessibility import expand_template_zones

    households = pd.DataFrame({"proto_household_id": [1, 2]})
    persons = pd.DataFrame({"proto_person_id": [1], "proto_household_id": [1]})
    tours = pd.DataFrame({"proto_household_id": [1], "proto_person_id": [1], "tour_type": ["shopping"]})
    with pytest.raises(ValueError, match="households/persons"):
        expand_template_zones({"proto_households": households, "proto_persons": persons, "proto_tours": tours}, [1])
