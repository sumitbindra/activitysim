# ActivitySim
# See full license in LICENSE.txt.
from __future__ import annotations

import os
import shutil

import numpy as np
import numpy.testing as npt
import openmatrix as omx
import pandas as pd
import pandas.testing as pdt
import pytest

import activitysim.abm.tables  # noqa  -- load table defs
from activitysim.core import exceptions, flipped_skims, los, workflow


def add_canonical_dirs(configs_dir_name):
    state = workflow.State()
    configs_dir = os.path.join(os.path.dirname(__file__), f"los/{configs_dir_name}")
    data_dir = os.path.join(os.path.dirname(__file__), f"los/data")
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    state.initialize_filesystem(
        working_dir=os.path.dirname(__file__),
        configs_dir=(configs_dir,),
        output_dir=output_dir,
        data_dir=(data_dir,),
    )
    return state


def test_legacy_configs():
    state = add_canonical_dirs("configs_legacy_settings").load_settings()

    with pytest.raises(exceptions.SettingsFileNotFoundError):
        network_los = los.Network_LOS(state)

    # if backwards compatability is ever fixed...
    # assert network_los.setting("zone_system") == los.ONE_ZONE
    # assert "z1_taz_skims.omx" in network_los.omx_file_names("taz")


def test_one_zone():
    state = add_canonical_dirs("configs_1z").load_settings()

    network_los = los.Network_LOS(state)

    assert network_los.setting("zone_system") == los.ONE_ZONE

    assert "z1_taz_skims.omx" in network_los.omx_file_names("taz")

    network_los.load_data()

    # OMAZ, DMAZ, DIST, DISTBIKE
    # 23000,21000,1.89,1.89
    # 23000,22000,0.89,0.89
    # 23000,23000,0.19,0.19

    od_df = pd.DataFrame({"orig": [5, 23, 23, 23], "dest": [7, 20, 21, 22]})

    skim_dict = network_los.get_default_skim_dict()

    # skims should be the same as maz_to_maz distances in test data where 1 MAZ per TAZ
    # OMAZ, DMAZ, DIST, DISTBIKE
    # 1000, 2000, 0.24, 0.24
    # 23000,20000,2.55,2.55
    # 23000,21000,1.9,1.9
    # 23000,22000,0.62,0.62
    skims = skim_dict.wrap("orig", "dest")
    skims.set_df(od_df)
    pdt.assert_series_equal(
        skims["DIST"], pd.Series([0.4, 2.55, 1.9, 0.62]).astype(np.float32)
    )

    # OMAZ, DMAZ, DIST, DISTBIKE
    # 2000, 1000, 0.37, 0.37
    # 20000,23000,2.45,2.45
    # 21000,23000,1.89,1.89
    # 22000,23000,0.89,0.89

    skims = skim_dict.wrap("dest", "orig")
    skims.set_df(od_df)
    pdt.assert_series_equal(
        skims["DIST"], pd.Series([0.46, 2.45, 1.89, 0.89]).astype(np.float32)
    )


def test_one_zone_parquet():
    # same as test_one_zone, but skims are stored in parquet format rather than omx,
    # to confirm parquet skims are auto-detected and read correctly
    state = add_canonical_dirs("configs_1z_parquet").load_settings()

    network_los = los.Network_LOS(state)

    assert network_los.setting("zone_system") == los.ONE_ZONE

    assert "z1_taz_skims.parquet" in network_los.omx_file_names("taz")

    network_los.load_data()

    od_df = pd.DataFrame({"orig": [5, 23, 23, 23], "dest": [7, 20, 21, 22]})

    skim_dict = network_los.get_default_skim_dict()

    skims = skim_dict.wrap("orig", "dest")
    skims.set_df(od_df)
    pdt.assert_series_equal(
        skims["DIST"], pd.Series([0.4, 2.55, 1.9, 0.62]).astype(np.float32)
    )
    pdt.assert_series_equal(
        skims["DISTBIKE"], pd.Series([0.4, 2.55, 1.9, 0.62]).astype(np.float32)
    )

    skims = skim_dict.wrap("dest", "orig")
    skims.set_df(od_df)
    pdt.assert_series_equal(
        skims["DIST"], pd.Series([0.46, 2.45, 1.89, 0.89]).astype(np.float32)
    )


def test_one_zone_parquet_multi_file():
    # skims are split across two parquet files, and the second file's rows are
    # shuffled (not row-major or column-major), to confirm that each parquet
    # skim file is independently inspected for its own layout/zone ordering
    state = add_canonical_dirs("configs_1z_parquet_multi").load_settings()

    network_los = los.Network_LOS(state)

    assert network_los.setting("zone_system") == los.ONE_ZONE

    file_names = network_los.omx_file_names("taz")
    assert "z1_taz_skims_part1.parquet" in file_names
    assert "z1_taz_skims_part2.parquet" in file_names

    network_los.load_data()

    od_df = pd.DataFrame({"orig": [5, 23, 23, 23], "dest": [7, 20, 21, 22]})

    skim_dict = network_los.get_default_skim_dict()

    skims = skim_dict.wrap("orig", "dest")
    skims.set_df(od_df)
    pdt.assert_series_equal(
        skims["DIST"], pd.Series([0.4, 2.55, 1.9, 0.62]).astype(np.float32)
    )
    pdt.assert_series_equal(
        skims["DISTBIKE"], pd.Series([0.4, 2.55, 1.9, 0.62]).astype(np.float32)
    )


def memmap_state(tmp_path, configs, data_dir=None, **settings):
    """
    A state reading the skims of ``configs`` with the MemMapSkimFactory and these
    settings; files in ``data_dir``, if given, are found before the test data.
    """
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    text = open(
        os.path.join(os.path.dirname(__file__), f"los/{configs}/network_los.yaml")
    ).read()
    text += "\nskim_dict_factory: MemMapSkimFactory\n"
    for name, value in settings.items():
        text += f"{name}: {value}\n"
    (configs_dir / "network_los.yaml").write_text(text)
    state = workflow.State()
    state.initialize_filesystem(
        working_dir=os.path.dirname(__file__),
        configs_dir=(
            configs_dir,
            os.path.join(os.path.dirname(__file__), f"los/{configs}"),
        ),
        output_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        data_dir=(
            *([data_dir] if data_dir else []),
            os.path.join(os.path.dirname(__file__), "los/data"),
        ),
    )
    return state.load_settings()


@pytest.mark.parametrize(
    "memmap_skim_access, configs, whole_skims",
    [
        ("map_once", "configs_1z", None),
        ("jit", "configs_1z", None),
        ("flipped", "configs_1z", "shared"),
        ("flipped", "configs_1z", "private"),
        ("flipped", "configs_1z_parquet", "shared"),
    ],
)
def test_one_zone_memmap_skims(
    tmp_path, monkeypatch, memmap_skim_access, configs, whole_skims
):
    # the MemMapSkimFactory reads the same values from its cache file as the
    # NumpyArraySkimFactory holds in memory, for lookups of one skim (2-D) and
    # of a skim by each row's time period (3-D)
    in_memory = los.Network_LOS(add_canonical_dirs(configs).load_settings())
    in_memory.load_data()
    # skims read whole written to files however full the test machine's drive is
    monkeypatch.setattr(flipped_skims, "WHOLE_SKIMS_MIN_FREE", 0)

    settings = {"memmap_skim_access": memmap_skim_access}
    if whole_skims:
        settings["memmap_whole_skims"] = whole_skims
    state = memmap_state(tmp_path, configs, **settings)
    memmapped = los.Network_LOS(state)
    memmapped.load_data()

    if memmap_skim_access == "flipped":
        # the flipped files are built from the OMX files; skims in parquet
        # files go through the skim cache file
        cache_file = tmp_path / "cache" / "cached_taz.mmap"
        assert cache_file.exists() == (configs == "configs_1z_parquet")
        flipped_files = sorted((tmp_path / "cache" / "flipped_taz").iterdir())
        assert flipped_files
        # once they're built, they're used as they are
        if cache_file.exists():
            os.remove(cache_file)
        memmapped = los.Network_LOS(state)
        memmapped.load_data()
        assert sorted((tmp_path / "cache" / "flipped_taz").iterdir()) == flipped_files
        assert not cache_file.exists()

    expected = in_memory.get_default_skim_dict()
    skim_dict = memmapped.get_default_skim_dict()
    skim_data = skim_dict.skim_data
    if memmap_skim_access == "flipped":
        skim_data = skim_data._skim_data
    expected_class = {
        "map_once": "SkimData",
        "jit": "JitMemMapSkimData",
        "flipped": "FlippedSkims",
    }[memmap_skim_access]
    assert type(skim_data).__name__ == expected_class

    zones = expected.zone_ids
    orig = np.repeat(zones, len(zones))
    dest = np.tile(zones, len(zones))
    for key in expected.skim_info.block_offsets:
        npt.assert_array_equal(
            skim_dict.lookup(orig, dest, key), expected.lookup(orig, dest, key)
        )
    for key, offsets in expected.skim_dim3.items():
        periods = np.resize(sorted(offsets), len(orig))  # the periods this skim has
        npt.assert_array_equal(
            skim_dict.lookup_3d(orig, dest, periods, key),
            expected.lookup_3d(orig, dest, periods, key),
        )
    if memmap_skim_access == "flipped":
        # every zone pair at once: each skim read whole (and kept, there's room)
        offsets = sorted(expected.skim_info.block_offsets.values())
        whole_files = sorted((tmp_path / "cache" / "flipped_taz" / "whole").glob("*"))
        if whole_skims == "shared":  # each in a file of its own, mapped
            assert sorted(skim_data._mapped) == offsets and not skim_data._whole
            assert whole_files == sorted(skim_data.whole_path(b) for b in offsets)
            assert all(
                isinstance(skim_data._mapped[b].data, np.memmap) for b in offsets
            )
        else:  # in this process's memory
            assert sorted(skim_data._whole) == offsets and not skim_data._mapped
            assert not whole_files
            assert not any(isinstance(s, np.memmap) for s in skim_data._whole.values())


@pytest.mark.parametrize("memmap_skim_access", ["map_once", "flipped"])
def test_memmap_build_skim_files(tmp_path, memmap_skim_access):
    # a multiprocess run's main process builds the skim files before the
    # worker processes start; the workers then use them as they are
    state = memmap_state(tmp_path, "configs_1z", memmap_skim_access=memmap_skim_access)
    cache = tmp_path / "cache"

    def skim_files():  # each with when it was written
        return {
            p: p.stat().st_mtime_ns
            for p in cache.rglob("*")
            if p.is_file() and p.name != ".gitignore"
        }

    network_los = los.Network_LOS(state)
    network_los.build_skim_files()
    built = skim_files()
    if memmap_skim_access == "flipped":
        assert len(built) == len(list((cache / "flipped_taz").glob("*.npy"))) > 0
    else:
        assert list(built) == [cache / "cached_taz.mmap"]

    network_los.build_skim_files()  # nothing more to build
    worker = los.Network_LOS(state)
    worker.load_data()
    assert skim_files() == built


@pytest.mark.parametrize(
    "configs, skim_file",
    [
        ("configs_1z", "z1_taz_skims.omx"),
        ("configs_1z_parquet", "z1_taz_skims.parquet"),
    ],
)
def test_flipped_skims_when_skims_change(tmp_path, configs, skim_file):
    # a feedback loop's assignment rewrites the skim file between runs: the next
    # run builds new flipped files from it (for a parquet file, through a new skim
    # cache file), deletes the ones built from its earlier version, and reads the
    # new values
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(os.path.join(os.path.dirname(__file__), "los/data", skim_file), data)
    # every lookup from the flipped files (none of the skims read whole, from the skim file)
    state = memmap_state(
        tmp_path,
        configs,
        data_dir=data,
        memmap_skim_access="flipped",
        memmap_whole_skims_mb=0,
    )
    folder = tmp_path / "cache" / "flipped_taz"
    cache_file = tmp_path / "cache" / "cached_taz.mmap"

    def build():  # as a multiprocess run's main process: nothing left mapped
        los.Network_LOS(state).build_skim_files()
        return sorted(p.name for p in folder.glob("*.npy"))

    first = build()
    assert first and build() == first  # the same skims: the same files
    cache_version = (
        (tmp_path / "cache" / "cached_taz.mmap.version").read_text()
        if cache_file.exists()
        else None
    )

    if skim_file.endswith(".omx"):
        with omx.open_file(str(data / skim_file), "a") as f:
            f["DIST"][:] = f["DIST"][:] * 2
    else:
        df = pd.read_parquet(data / skim_file)
        df["DIST"] = df["DIST"] * 2
        df.to_parquet(data / skim_file, index=False)
    st = os.stat(
        data / skim_file
    )  # a later modification time, whatever the clock's resolution
    os.utime(data / skim_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    second = build()
    assert len(second) == len(first) and not set(second) & set(first)
    if cache_version is not None:
        assert (
            tmp_path / "cache" / "cached_taz.mmap.version"
        ).read_text() != cache_version

    expected = los.Network_LOS(add_canonical_dirs(configs).load_settings())
    expected.load_data()
    expected = expected.get_default_skim_dict()
    network_los = los.Network_LOS(state)
    network_los.load_data()
    skim_dict = network_los.get_default_skim_dict()
    zones = expected.zone_ids
    orig, dest = np.repeat(zones, len(zones)), np.tile(zones, len(zones))
    npt.assert_array_equal(
        skim_dict.lookup(orig, dest, "DIST"), expected.lookup(orig, dest, "DIST") * 2
    )
    npt.assert_array_equal(
        skim_dict.lookup(orig, dest, "DISTWALK"),
        expected.lookup(orig, dest, "DISTWALK"),
    )
    assert sorted(p.name for p in folder.glob("*.npy")) == second


def test_two_zone():
    state = add_canonical_dirs("configs_2z").load_settings()

    network_los = los.Network_LOS(state)

    assert network_los.setting("zone_system") == los.TWO_ZONE

    assert "z2_taz_skims.omx" in network_los.omx_file_names("taz")

    assert network_los.blend_distance_skim_name == "DIST"

    network_los.load_data()

    skim_dict = network_los.get_default_skim_dict()

    # skims should be the same as maz_to_maz distances when no blending
    od_df = pd.DataFrame(
        {
            "orig": [1000, 2000, 23000, 23000, 23000],
            "dest": [2000, 2000, 20000, 21000, 22000],
        }
    )
    # compare to distances from maz_to_maz table
    dist = pd.Series(network_los.get_mazpairs(od_df.orig, od_df.dest, "DIST")).astype(
        np.float32
    )
    # make sure we got the right values
    pdt.assert_series_equal(
        dist, pd.Series([0.24, 0.14, 2.55, 1.9, 0.62]).astype(np.float32)
    )

    skims = skim_dict.wrap("orig", "dest")
    skims.set_df(od_df)
    # assert no blending for DISTBIKE
    assert network_los.max_blend_distance.get("DISTBIKE", 0) == 0

    skim_dist = skims["DISTBIKE"]

    print(type(skims), type(skim_dist.iloc[0]))
    print(type(dist.iloc[0]))
    pdt.assert_series_equal(skim_dist, dist)

    # but should be different where maz-maz distance differs from skim backstop and blending desired
    # blending enabled for DIST
    assert network_los.max_blend_distance.get("DIST") > 0
    with pytest.raises(AssertionError) as excinfo:
        pdt.assert_series_equal(skims["DIST"], dist)


def test_30_minute_windows():
    state = add_canonical_dirs("configs_test_misc").default_settings()
    network_los = los.Network_LOS(state, los_settings_file_name="settings_30_min.yaml")

    assert network_los.skim_time_period_label(1) == "EA"
    assert network_los.skim_time_period_label(16) == "AM"
    assert network_los.skim_time_period_label(24) == "MD"
    assert network_los.skim_time_period_label(36) == "PM"
    assert network_los.skim_time_period_label(46) == "EV"

    np.testing.assert_array_equal(
        network_los.skim_time_period_label(pd.Series([1, 16, 24, 36, 46])),
        np.array(["EA", "AM", "MD", "PM", "EV"]),
    )


def test_60_minute_windows():
    state = add_canonical_dirs("configs_test_misc").default_settings()
    network_los = los.Network_LOS(state, los_settings_file_name="settings_60_min.yaml")

    assert network_los.skim_time_period_label(1) == "EA"
    assert network_los.skim_time_period_label(8) == "AM"
    assert network_los.skim_time_period_label(12) == "MD"
    assert network_los.skim_time_period_label(18) == "PM"
    assert network_los.skim_time_period_label(23) == "EV"

    np.testing.assert_array_equal(
        network_los.skim_time_period_label(pd.Series([1, 8, 12, 18, 23])),
        np.array(["EA", "AM", "MD", "PM", "EV"]),
    )


def test_1_week_time_window():
    state = add_canonical_dirs("configs_test_misc").default_settings()
    network_los = los.Network_LOS(state, los_settings_file_name="settings_1_week.yaml")

    assert network_los.skim_time_period_label(1) == "Sunday"
    assert network_los.skim_time_period_label(2) == "Monday"
    assert network_los.skim_time_period_label(3) == "Tuesday"
    assert network_los.skim_time_period_label(4) == "Wednesday"
    assert network_los.skim_time_period_label(5) == "Thursday"
    assert network_los.skim_time_period_label(6) == "Friday"
    assert network_los.skim_time_period_label(7) == "Saturday"

    weekly_series = network_los.skim_time_period_label(pd.Series([1, 2, 3, 4, 5, 6, 7]))

    np.testing.assert_array_equal(
        weekly_series,
        np.array(
            [
                "Sunday",
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
            ]
        ),
    )


def test_skim_time_periods_future_warning():
    state = add_canonical_dirs("configs_test_misc").default_settings()

    with pytest.warns(FutureWarning) as warning_test:
        network_los = los.Network_LOS(
            state, los_settings_file_name="settings_legacy_hours_key.yaml"
        )
