"""
Where each household car is, period by period, from a run's output files.

    python vehicle_days.py OUTPUT_FOLDER                  # summary, and vehicle_days.csv
    python vehicle_days.py OUTPUT_FOLDER --household 123  # one household's cars, as a table

With household vehicle tracking in the run, each car's day comes from the tours
that have it (``tours.vehicle_id``): at home until a tour leaves, then away until it
comes back. With the trip step too (``trips.vehicle_id``), the car is where the last
trip that drove it went (a park-and-ride lot after a drive-to-transit trip out), and
home again once a trip has driven it home; without it, at the tour's destination.
``--household`` also shows 1.x's own allocation (``selected_vehicle_allocated``),
where two tours can have one car at once, and, with the trip step, the trips.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def vehicle_days(out: Path) -> pd.DataFrame:
    """One row per household car and period: where the car is and which tour has it."""
    tours = pd.read_csv(out / "final_tours.csv")
    vehicles = pd.read_csv(out / "final_vehicles.csv")
    homes = pd.read_csv(out / "final_households.csv", usecols=["household_id", "home_zone_id"])
    periods = np.arange(int(tours["start"].min()), int(tours["end"].max()) + 1)
    days = vehicles[["vehicle_id", "household_id", "vehicle_type"]].merge(homes, on="household_id")
    days = days.loc[days.index.repeat(len(periods))].reset_index(drop=True)
    days["period"] = np.tile(periods, len(vehicles))
    days["where"], days["zone"], days["tour_id"] = "home", days["home_zone_id"], -1
    trips_out = tours[(tours["vehicle_id"] >= 0) & (tours["tour_category"] != "atwork")]
    for t in trips_out.itertuples():
        here = np.flatnonzero((days["vehicle_id"].to_numpy() == t.vehicle_id)
                              & (days["period"].to_numpy() >= t.start) & (days["period"].to_numpy() < max(t.end, t.start + 1)))
        days.loc[here, ["where", "zone", "tour_id"]] = ["away", t.destination, t.tour_id]
    trips = _driving_trips(out, tours)
    if trips is not None:  # the trip step ran: where the car is, trip by trip
        away = days["tour_id"].to_numpy() >= 0
        d = days[away].reset_index().sort_values("period")
        located = pd.merge_asof(d, trips.sort_values("depart"), left_on="period", right_on="depart",
                                left_by=["vehicle_id", "tour_id"], right_by=["vehicle_id", "chain"],
                                direction="backward").set_index("index")
        zone = located["car_zone"]
        found = zone.notna()
        zone = zone.where(found, located["home_zone_id"])  # no driving trip yet: still at home
        where = np.where(zone == LOT, "lot", np.where(zone == located["home_zone_id"], "home", "away"))
        days.loc[located.index, "zone"] = zone.astype(np.int64).to_numpy()
        days.loc[located.index, "where"] = where
    return days.drop(columns="home_zone_id")


LOT = -2  # the car at a park-and-ride lot


def _driving_trips(out: Path, tours: pd.DataFrame) -> pd.DataFrame | None:
    """The trips that drive a household car (the trip step's ``trips.vehicle_id``), with the tour from home they
    belong to (``chain``) and where they leave the car (``car_zone``; LOT for a drive-to-transit trip out)."""
    path = out / "final_trips.csv"
    if not path.exists():
        return None
    head = pd.read_csv(path, nrows=0).columns
    if "vehicle_id" not in head:
        return None
    t = pd.read_csv(path, usecols=["trip_id", "tour_id", "outbound", "trip_num", "depart", "destination",
                                   "trip_mode", "vehicle_id"])
    t = t[t["vehicle_id"] >= 0].copy()
    parent = tours.set_index("tour_id")["parent_tour_id"] if "parent_tour_id" in tours else pd.Series(dtype=float)
    p = pd.to_numeric(parent.reindex(t["tour_id"].to_numpy()), errors="coerce").to_numpy()
    t["chain"] = np.where(np.isnan(p), t["tour_id"].to_numpy(), np.nan_to_num(p)).astype(np.int64)
    to_lot = t["trip_mode"].astype(str).str.startswith("DRIVE_") & t["outbound"].astype(bool)
    t["car_zone"] = np.where(to_lot, LOT, t["destination"]).astype(np.int64)
    # trips leaving in the same period: the car is where the later one goes
    t = t.sort_values(["chain", "depart", "outbound", "trip_num"], ascending=[True, True, False, True])
    return t.groupby(["vehicle_id", "chain", "depart"], as_index=False).last()[
        ["vehicle_id", "chain", "depart", "car_zone"]]


def household_view(out: Path, household_id: int) -> str:
    tours = pd.read_csv(out / "final_tours.csv")
    vehicles = pd.read_csv(out / "final_vehicles.csv")
    t = tours[tours["household_id"] == household_id].sort_values(["start", "tour_id"])
    cols = ["tour_id", "person_id", "tour_type", "start", "end", "tour_mode", "selected_vehicle_allocated",
            "vehicle_id", "selected_vehicle", "vehicle_tracking"]
    lines = [f"household {household_id}: cars {vehicles.loc[vehicles['household_id'] == household_id, ['vehicle_id', 'vehicle_type']].to_records(index=False).tolist()}",
             t[cols].to_string(index=False), ""]
    days = vehicle_days(out)
    d = days[days["household_id"] == household_id]
    grid = d.pivot(index="vehicle_id", columns="period", values="tour_id").astype(int)
    lines.append("each car, period by period (the tour that has it; . at home):")
    lines.append(grid.replace(-1, ".").to_string())
    trips_file = out / "final_trips.csv"
    if trips_file.exists() and "vehicle_id" in pd.read_csv(trips_file, nrows=0).columns:
        trips = pd.read_csv(trips_file)
        tr = trips[trips["household_id"] == household_id].sort_values(["depart", "tour_id", "outbound", "trip_num"],
                                                                      ascending=[True, True, False, True])
        cols = ["trip_id", "tour_id", "depart", "origin", "destination", "trip_mode_before_tracking", "trip_mode",
                "vehicle_id", "vehicle_tracking"]
        lines += ["", "trips (trip by trip tracking):", tr[cols].fillna("").to_string(index=False), "",
                  "each car, period by period (its zone; . at home, P at a park-and-ride lot):"]
        z = d.assign(cell=np.where(d["where"] == "home", ".", np.where(d["where"] == "lot", "P",
                                                                          d["zone"].astype(str))))
        lines.append(z.pivot(index="vehicle_id", columns="period", values="cell").to_string())
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", type=Path)
    p.add_argument("--household", type=int)
    a = p.parse_args()
    if a.household is not None:
        print(household_view(a.output, a.household))
        return
    days = vehicle_days(a.output)
    days.to_csv(a.output / "vehicle_days.csv", index=False)
    away = days[days["where"] == "away"]
    print(f"{days['vehicle_id'].nunique()} cars; away in {len(away)} car-periods; written to {a.output / 'vehicle_days.csv'}")
    print("cars away, by period:")
    print(away.groupby("period").size().reindex(sorted(days["period"].unique()), fill_value=0).to_string())


if __name__ == "__main__":
    main()
