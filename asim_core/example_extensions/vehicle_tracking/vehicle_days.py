"""
Where each household car is, period by period, from a run's output files.

    python vehicle_days.py OUTPUT_FOLDER                  # summary, and vehicle_days.csv
    python vehicle_days.py OUTPUT_FOLDER --household 123  # one household's cars, as a table

With household vehicle tracking in the run, each car's day comes from the tours
that have it (``tours.vehicle_id``): at home until a tour leaves, then away (at the
tour's destination) until it comes back. ``--household`` also shows 1.x's own
allocation (``selected_vehicle_allocated``), where two tours can have one car at once.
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
    return days.drop(columns="home_zone_id")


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
