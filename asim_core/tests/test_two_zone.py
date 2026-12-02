"""
Two-zone skims (1.x's zone_system 2): lookups by MAZ read the TAZ skims through each MAZ's TAZ; the
MAZ-to-MAZ tables give their measures for the pairs they list, the TAZ skim of the same name for the
others, or 0 when there is none, as 1.x's MazSkimDict without blending. The expected values below are
worked out as 1.x does: the tables joined on OMAZ * ceiling + DMAZ and looked up with pandas reindex.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from asim_core.skims import ZonePairs, import_omx
from asim_core.two_zone import TwoZoneSkims, two_zone_skims
from test_skims import write_omx

TAZ = [10, 20, 30]
MAZ_TAZ = {101: 10, 102: 10, 201: 20, 202: 20, 203: 20, 301: 30}  # MAZ -> TAZ


@pytest.fixture
def two_zone(tmp_path):
    rng = np.random.default_rng(5)
    mats = {"DIST": rng.random((3, 3)), "SOV_TIME__AM": rng.random((3, 3)), "BIKE_TIME": rng.random((3, 3))}
    write_omx(tmp_path / "taz.omx", mats, lookup=TAZ)
    taz = import_omx(tmp_path / "taz.omx", tmp_path / "cache", zone_ids="omx")
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"MAZ": list(MAZ_TAZ), "TAZ": list(MAZ_TAZ.values()), "hh": 1}).to_csv(data / "land_use.csv",
                                                                                    index=False)
    walk = pd.DataFrame({"JunkValue": [1, 2, 3], "OMAZ": [101, 102, 201], "DMAZ": [102, 101, 301],
                         "DISTWALK": [0.25, 0.3, 1.7], "walkTime": [5.0, 6.0, 34.0]})
    walk.to_csv(data / "maz_maz_walk.csv", index=False)
    bike = pd.DataFrame({"OMAZ": [101, 202], "DMAZ": [102, 203], "BIKE_TIME": [1.25, 2.5]})
    bike.to_csv(data / "maz_maz_bike.csv", index=False)
    los = {"zone_system": 2, "maz": "land_use.csv", "maz_to_maz": {"tables": ["maz_maz_walk.csv", "maz_maz_bike.csv"]}}
    return taz, two_zone_skims(taz, los, [data]), walk, bike


def expected(taz, walk, bike, name, o_maz, d_maz):
    """1.x's MazSkimDict.lookup, worked out with its own steps."""
    taz_pos = {t: i for i, t in enumerate(TAZ)}
    ot = np.array([taz_pos[MAZ_TAZ[m]] for m in o_maz])
    dt = np.array([taz_pos[MAZ_TAZ[m]] for m in d_maz])
    if name not in ("DISTWALK", "walkTime", "BIKE_TIME", "JunkValue"):
        return np.asarray(taz[name])[ot, dt]
    ceiling = max(MAZ_TAZ) + 1
    frames = []
    for df in (walk, bike):
        df = df.set_index(df.OMAZ * ceiling + df.DMAZ).drop(columns=["OMAZ", "DMAZ"]).astype(np.float32)
        frames.append(df)
    joined = pd.concat(frames, axis=1)
    values = joined[[name]].reindex(np.asarray(o_maz) * ceiling + np.asarray(d_maz))[name].to_numpy()
    missing = np.isnan(values)
    if name in {n.split("__")[0] for n in taz.names}:
        values = np.where(missing, np.asarray(taz[name])[ot, dt], values)
    else:
        values = np.where(missing, 0, values)
    return values.astype(np.float32)


def test_lookups_by_maz_are_1x_values(two_zone):
    taz, skims, walk, bike = two_zone
    mazs = np.array(list(MAZ_TAZ))
    o_maz, d_maz = np.meshgrid(mazs, mazs, indexing="ij")
    o_maz, d_maz = o_maz.ravel(), d_maz.ravel()
    pairs = ZonePairs(skims.positions(o_maz), skims.positions(d_maz), skims.shape[1])
    assert skims.shape == (len(skims.names), 6, 6)
    for name in ["DIST", "SOV_TIME__AM", "BIKE_TIME", "DISTWALK", "walkTime", "JunkValue"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = skims.values_at(name, pairs)
        want = expected(taz, walk, bike, name, o_maz, d_maz)
        assert got.dtype == np.float32
        assert np.array_equal(got, want), name
        # and from destination to origin
        back = skims.values_at(name, pairs.reversed())
        assert np.array_equal(back, expected(taz, walk, bike, name, d_maz, o_maz)), name
    # walk and bike measures: the tables' values where listed
    i = (o_maz == 201) & (d_maz == 301)
    assert skims.values_at("DISTWALK", pairs)[i][0] == np.float32(1.7)
    assert skims.values_at("BIKE_TIME", pairs)[(o_maz == 202) & (d_maz == 203)][0] == np.float32(2.5)


def test_no_taz_skim_of_the_name_gives_0_with_a_warning(two_zone):
    _, skims, _, _ = two_zone
    pairs = ZonePairs(skims.positions(np.array([101, 301])), skims.positions(np.array([102, 101])), 6)
    with pytest.warns(UserWarning, match="no TAZ skim 'DISTWALK'"):
        values = skims.values_at("DISTWALK", pairs)
    assert values.tolist() == [np.float32(0.25), 0.0]


def test_names_matrices_and_positions(two_zone):
    taz, skims, _, _ = two_zone
    assert set(taz.names) <= set(skims.names) and {"DISTWALK", "walkTime", "JunkValue"} <= set(skims.names)
    assert "DISTWALK" in skims and "SOV_TIME__AM" in skims and "NOPE" not in skims
    assert skims.positions(np.array([301, 101])).tolist() == [5, 0]
    with pytest.raises(KeyError):
        skims.positions(np.array([999]))
    with pytest.raises(TypeError, match="looked up by MAZ pairs"):
        skims["DIST"]


def test_listed_pairs_must_be_unique(tmp_path, two_zone):
    taz, _, walk, _ = two_zone
    data = tmp_path / "data2"
    data.mkdir()
    pd.DataFrame({"MAZ": list(MAZ_TAZ), "TAZ": list(MAZ_TAZ.values())}).to_csv(data / "land_use.csv", index=False)
    pd.concat([walk, walk.iloc[:1]]).to_csv(data / "maz_maz_walk.csv", index=False)
    los = {"zone_system": 2, "maz": "land_use.csv", "maz_to_maz": {"tables": ["maz_maz_walk.csv"]}}
    with pytest.raises(ValueError, match="more than once"):
        two_zone_skims(taz, los, [data])


def test_other_skim_access_options_refuse_two_zone_skims(two_zone):
    from asim_core.seams import Engine

    _, skims, _, _ = two_zone
    assert Engine({}).skim_access(skims, ["DIST"]) is skims
    for access in ("prefault", "in_memory", "whole", "flipped"):
        with pytest.raises(NotImplementedError, match="two-zone"):
            Engine({"skim_access": access}).skim_access(skims, ["DIST"])


def test_a_two_zone_store_without_maz_tables(two_zone):
    taz, _, _, _ = two_zone
    skims = TwoZoneSkims(taz, list(MAZ_TAZ), list(MAZ_TAZ.values()))
    pairs = ZonePairs(skims.positions(np.array([101])), skims.positions(np.array([301])), 6)
    assert skims.values_at("DIST", pairs)[0] == np.asarray(taz["DIST"])[0, 2]
