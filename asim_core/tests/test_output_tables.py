"""write_tables writes a CSV in pieces of rows: the same bytes as the table made whole (pandas, PyArrow,
sorted) and written at once, for the kinds of columns the models make, sorted and decoded as 1.x does."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from asim_core.component import Component
from asim_core.components import output
from asim_core.runner import Runner
from asim_core.store import Store, Table


def _store(n=997, seed=2):
    rng = np.random.default_rng(seed)
    zones = np.array([101, 102, 205, 309, 410])
    land_use = Table("land_use", np.arange(len(zones)), "zone_id", {"_original_zone_id": zones,
                                                                      "TAZ": np.array([1, 1, 2, 3, 3])})
    floats = rng.random(n)
    floats[::7] = np.nan
    text = np.array(["walk", "drive", None, "bike"], dtype=object)[rng.integers(0, 4, n)]
    flags = np.array([True, False, None], dtype=object)[rng.integers(0, 3, n)]
    trips = Table("trips", rng.permutation(np.arange(10, 10 + n)) * 3, "trip_id", {
        "household_id": rng.integers(1, 60, n),
        "person_id": rng.integers(1, 200, n),
        "origin": rng.integers(0, 5, n),
        "destination": np.where(rng.random(n) < 0.1, -1, rng.integers(0, 5, n)),
        "depart": rng.integers(0, 4, n),
        "value": floats,
        "count": rng.integers(-5, 5, n).astype(np.int8),
        "mode": text,
        "flag": flags,
        "purpose": pd.Categorical(np.array(["work", "shop", "eat"])[rng.integers(0, 3, n)]),
        "ok": rng.random(n) < 0.5,
        "weight": rng.random(n).astype(np.float32),
    })
    return Store([land_use, trips])


@pytest.mark.parametrize("threads", ["0", "3"])  # the pieces made one after another, or by threads
@pytest.mark.parametrize("sort_by", [None, ["household_id", "person_id", "trip_id"], ["household_id", "person_id"]])
@pytest.mark.parametrize("decode", [{}, {"origin": "land_use.zone_id", "destination": "nonnegative | land_use.zone_id",
                                         "depart": "time_period"}])
def test_csv_in_pieces_is_the_whole_tables_csv(tmp_path, monkeypatch, sort_by, decode, threads):
    monkeypatch.setenv(output.THREADS_VARIABLE, threads)
    store = _store()
    labels = ["EA", "AM", "MD", "PM"]
    written = {}

    def run(ctx):
        monkeypatch.setattr(output, "PIECE_BYTES", 8 * 13 * 50)  # about 50 rows a piece: 20 pieces
        output.write_table(ctx, "trips", None, decode, "pieces_", "csv", labels, sort_by=sort_by)
        output._write_whole(ctx, "trips", None, decode, "whole_", "csv", labels, sort_by=sort_by)
        written["ok"] = True
        return {}

    needs = {"trips": store["trips"].column_names, "land_use": ["_original_zone_id", "TAZ"]}
    Runner([Component("write_tables", run, needs=needs)], tmp_path).run(["write_tables"], store)
    assert written
    pieces = (tmp_path / "output" / "pieces_trips.csv").read_bytes()
    whole = (tmp_path / "output" / "whole_trips.csv").read_bytes()
    assert pieces == whole
    assert pieces.count(b"\n") == 998  # header and every row


def test_an_empty_table_gets_its_header(tmp_path):
    store = Store([Table("trips", np.array([], dtype=np.int64), "trip_id", {"x": np.array([], dtype=float)})])

    def run(ctx):
        output.write_table(ctx, "trips", None, {}, "pieces_", "csv", None)
        output._write_whole(ctx, "trips", None, {}, "whole_", "csv", None)
        return {}

    Runner([Component("write_tables", run, needs={"trips": ["x"]})], tmp_path).run(["write_tables"], store)
    assert (tmp_path / "output" / "pieces_trips.csv").read_bytes() == (tmp_path / "output" / "whole_trips.csv").read_bytes()


def test_data_dictionary_dtypes_without_making_the_table(tmp_path):
    store = _store(50)
    got = {}

    def run(ctx):
        got["schema"], got["shapes"] = output.data_dictionary(ctx, ["trips"])
        frame = ctx.table_frame("trips").reset_index()
        got["expected"] = frame.dtypes.astype(str).tolist(), list(frame.columns)
        return {}

    Runner([Component("dd", run, needs={"trips": store["trips"].column_names})], tmp_path).run(["dd"], store)
    info = got["schema"]["trips"]
    assert info.dtype.tolist() == got["expected"][0]
    assert info.column_name.tolist() == got["expected"][1]
    assert got["shapes"]["trips"] == (50, 12)
