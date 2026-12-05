import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from asim_core.profiler import Profiler
from asim_core.store import Table


def test_positions_and_missing_ids():
    t = Table("t", np.array([30, 10, 20]), "id", {"v": np.array([3, 1, 2])})
    assert t["v"][t.positions([10, 20, 30])].tolist() == [1, 2, 3]
    with pytest.raises(KeyError, match="IDs not found"):
        t.positions([99])


def test_pandas_round_trip_keeps_dtypes_and_categories():
    df = pd.DataFrame(
        {"a": np.array([1, 2], dtype=np.int8), "b": pd.Categorical(["x", "y"])},
        index=pd.Index([5, 6], name="household_id"),
    )
    t = Table.from_pandas("households", df)
    back = t.to_pandas()
    pd.testing.assert_frame_equal(back, df)


def test_saving_without_a_copy_writes_the_same_file(tmp_path):
    """The runner saves a step's columns with to_pandas(copy=False): the table's own arrays, the file
    byte for byte the one a merged (copied) frame gives, as it reads back."""
    from asim_core.store import read_frame, write_frame

    n = 1000
    rng = np.random.default_rng(0)
    cols = {"i": rng.integers(0, 9, n), "f": rng.random(n), "j": rng.integers(0, 9, n),
            "g": np.where(rng.random(n) < .1, np.nan, rng.random(n)), "b": rng.random(n) < .5,
            "c": pd.Categorical(rng.choice(["x", "y"], n)), "s": rng.choice(["a", "bb"], n).astype(object)}
    t = Table("trips", np.arange(n) * 3, "trip_id", cols)
    shared = t.to_pandas(copy=False)
    assert np.shares_memory(shared["i"].to_numpy(), cols["i"])
    a = write_frame(t.to_pandas(), tmp_path / "copied", "trips")
    b = write_frame(shared, tmp_path / "shared", "trips")
    assert a.read_bytes() == b.read_bytes()
    pd.testing.assert_frame_equal(read_frame(tmp_path / "shared", "trips"), t.to_pandas())


@pytest.mark.parametrize("env", [None, "mimalloc"])
def test_main_process_uses_the_system_allocator_unless_one_is_chosen(tmp_path, env):
    """The main process of a run in processes switches pyarrow to the system allocator (pyarrow's own
    keeps the memory it frees), unless ARROW_DEFAULT_MEMORY_POOL chooses one; reading or writing a
    table's file alone (the workers) leaves pyarrow's; the file is the same either way."""
    import os
    import subprocess

    src = str(Path(__file__).resolve().parents[1] / "src")
    code = (f"import sys; sys.path.insert(0, {src!r})\n"
            "import numpy as np, pandas as pd, pyarrow as pa\n"
            "from asim_core.store import read_frame, write_frame, release_arrow_memory, use_system_arrow_allocator\n"
            "default = pa.default_memory_pool().backend_name\n"
            "df = pd.DataFrame({'a': np.arange(1000), 'c': pd.Categorical(['x', 'y'] * 500)})\n"
            f"p = write_frame(df, {str(tmp_path / str(env))!r}, 't')\n"
            f"read_frame({str(tmp_path / str(env))!r}, 't')\n"
            "assert pa.default_memory_pool().backend_name == default\n"
            "use_system_arrow_allocator()\n"
            f"write_frame(df, {str(tmp_path / 'after')!r}, 't')\n"
            "release_arrow_memory()\n"
            "print(pa.default_memory_pool().backend_name, p)\n")
    run_env = {k: v for k, v in os.environ.items() if k != "ARROW_DEFAULT_MEMORY_POOL"}
    if env:
        run_env["ARROW_DEFAULT_MEMORY_POOL"] = env
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=run_env)
    backend, path = out.stdout.strip().splitlines()[-1].split(" ", 1)
    assert backend == (env or "system")
    from asim_core.store import write_frame

    df = pd.DataFrame({"a": np.arange(1000), "c": pd.Categorical(["x", "y"] * 500)})
    here = write_frame(df, tmp_path / "here", "t").read_bytes()
    assert Path(path).read_bytes() == here == (tmp_path / "after" / Path(path).name).read_bytes()


def test_column_length_is_checked():
    t = Table("t", np.array([1, 2]), "id")
    with pytest.raises(ValueError, match="2 rows"):
        t.set_column("x", np.zeros(3))


def _in_fresh_process(code: str) -> dict:
    """Run ``code`` (which sets ``r``, a StepProfile) in a new Python process and return r's fields:
    memory measurements in the test process depend on what earlier tests left with the allocator
    (after the whole suite, a new 160 MB array can come from memory the process already holds)."""
    import json
    import subprocess

    src = str(Path(__file__).resolve().parents[1] / "src")
    script = (f"import sys, json, dataclasses; sys.path.insert(0, {src!r})\n" + code
              + "\nprint(json.dumps(dataclasses.asdict(r)))")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_profiler_records_time_and_memory():
    r = _in_fresh_process(
        "import numpy as np\n"
        "from asim_core.profiler import Profiler\n"
        "p = Profiler()\n"
        "with p.step('allocate'):\n"
        "    x = np.ones(20_000_000)  # 160 MB\n"
        "    del x\n"
        "(r,) = p.records")
    assert r["wall_s"] > 0
    if sys.platform.startswith("linux"):
        assert r["step_extra_mb"] > 100


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_profiler_splits_own_memory_from_mapped_file_pages(tmp_path):
    path = tmp_path / "m.npy"
    r = _in_fresh_process(
        "import time\n"
        "import numpy as np\n"
        "from asim_core.profiler import Profiler\n"
        f"np.save({str(path)!r}, np.ones(10_000_000))  # 80 MB file\n"
        f"m = np.load({str(path)!r}, mmap_mode='r')\n"
        "p = Profiler(split_memory=True)\n"
        "with p.step('touch'):\n"
        "    x = np.ones(20_000_000)  # 160 MB of the process's own memory\n"
        "    assert m.sum() == 10_000_000  # maps every page of the file\n"
        "    time.sleep(0.05)\n"
        "    del x\n"
        "(r,) = p.records")
    assert r["anon_peak_mb"] - r["anon_before_mb"] > 120
    assert r["file_peak_mb"] > 60


def test_profiler_on_windows_samples_the_peak(monkeypatch):
    """Windows can't reset its peak counter: the profiler samples the working set and private bytes
    (stood in for here; the real counters are read through GetProcessMemoryInfo)."""
    import asim_core.profiler as prof

    held = {"ws": 500.0, "private": 300.0}
    monkeypatch.setattr(prof, "_LINUX", False)
    monkeypatch.setattr(prof, "_WINDOWS", True)
    monkeypatch.setattr(prof, "_windows_memory", lambda: (held["ws"], held["private"]))
    p = Profiler(split_memory=True)
    with p.step("grow"):
        held.update(ws=900.0, private=700.0)
        time.sleep(0.05)  # several samples
        held.update(ws=600.0, private=350.0)
    r = p.records[0]
    assert r.rss_before_mb == 500.0 and r.peak_mb == 900.0 and r.rss_after_mb == 600.0
    assert r.step_extra_mb == 400.0
    assert r.anon_before_mb == 300.0 and r.anon_peak_mb == 700.0 and r.file_peak_mb is None


def test_profiler_without_memory_counters(monkeypatch):
    """A system the profiler can't read memory on: times still recorded, memory left empty."""
    import asim_core.profiler as prof

    monkeypatch.setattr(prof, "_LINUX", False)
    monkeypatch.setattr(prof, "_WINDOWS", False)
    p = Profiler(split_memory=True)
    with p.step("x"):
        pass
    r = p.records[0]
    assert r.wall_s >= 0 and r.peak_mb is None and r.anon_peak_mb is None
