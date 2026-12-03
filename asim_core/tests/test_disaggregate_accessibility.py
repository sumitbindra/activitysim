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
