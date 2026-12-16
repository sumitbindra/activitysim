"""
Household vehicle tracking: each household car followed through the day.

In ActivitySim 1.x, ``vehicle_allocation`` picks a car for each tour on its own,
by vehicle type, and nothing checks that the car is free: two members of a
household can take its only car at the same time. This step follows each
household car through the day and gives each tour that uses one a specific car
that is free for the whole tour.

It runs once every tour has its mode (after ``atwork_subtour_mode_choice``,
before ``stop_frequency``), so the trips that come after use the car the
household actually has free (in MTC extended, its operating cost in trip mode
choice).

The rules, applied household by household:

- A car is away from home from the period its tour leaves to the period it comes
  back. A tour can take a car that comes back in the period it leaves.
- Tours are taken in the order they leave; at the same period, mandatory tours
  first, then joint, then the rest, then by tour ID. The tour that leaves first
  keeps its car.
- A tour gets a car of the type 1.x chose for it if one is free; otherwise
  another household car that is free (``other_car``); otherwise none is free
  and it uses a car from outside the household (1.x's own ``non_hh_veh``
  alternative; ``no_car``).
- Shared-ride tours of the same household that leave in the same period may be
  one car trip (one person drives the other): with
  ``SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR``, a shared-ride tour can take the
  car another such tour took in that period (``carpool``), which then stays away
  until the later of the two comes back.
- At-work subtours use the car their parent tour has (``parent_car``): a
  household car, or a car from outside the household if the parent tour found
  none (as 1.x's own rule gives a subtour its parent tour's vehicle).

Columns written:

- ``tours.vehicle_id``: the household car the tour uses (-1: none);
- ``tours.vehicle_tracking``: ``kept``, ``carpool``, ``other_car``, ``no_car``
  or ``parent_car`` for tours with a car, empty for the others;
- ``tours.selected_vehicle``: the type of that car, or ``non_hh_veh``;
- ``tours.selected_vehicle_allocated``: 1.x's choice, before tracking;
- ``vehicles.vehicle_uses``: how many times the car leaves home.

No random numbers are drawn: the rules decide. A household is never split
between worker processes, so the step gives the same results in one process
or several.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from asim_core.component import Component
from asim_core.extension import ExtensionModel, step

logger = logging.getLogger(__name__)

STEP = "household_vehicle_tracking"
SETTINGS_FILE = "household_vehicle_tracking.yaml"

TOUR_COLUMNS = ["household_id", "tour_category", "start", "end", "tour_mode", "selected_vehicle", "parent_tour_id"]
VEHICLE_COLUMNS = ["household_id", "vehicle_type", "vehicle_num"]
CATEGORY_ORDER = {"mandatory": 0, "joint": 1}  # the rest after these

KEPT, CARPOOL, OTHER_CAR, NO_CAR, PARENT_CAR = "kept", "carpool", "other_car", "no_car", "parent_car"
STATUSES = ["", KEPT, CARPOOL, OTHER_CAR, NO_CAR, PARENT_CAR]


def track_vehicles(tours: pd.DataFrame, vehicles: pd.DataFrame, *, shared_ride_modes, non_household: str,
                   carpool_together: bool = True) -> pd.DataFrame:
    """
    The rules above, on whole tables: ``tours`` indexed by tour ID with TOUR_COLUMNS,
    ``vehicles`` indexed by vehicle ID with VEHICLE_COLUMNS. Returns, in the tours' order,
    ``vehicle_id``, ``vehicle_tracking`` and ``selected_vehicle`` (as plain values).
    """
    selected = tours["selected_vehicle"].astype(object)
    uses_car = selected.notna() & (selected != non_household)
    atwork = tours["tour_category"].astype(object).eq("atwork").to_numpy()
    out_vehicle = np.full(len(tours), -1, dtype=np.int64)
    out_status = np.full(len(tours), "", dtype=object)
    out_selected = selected.to_numpy(dtype=object).copy()

    # the household's cars: vehicle IDs, types, in vehicle_num order
    cars = vehicles.sort_values(["household_id", "vehicle_num"])
    cars_by_hh: dict = {}
    for vid, hh, vtype in zip(cars.index.to_numpy(), cars["household_id"].to_numpy(),
                              cars["vehicle_type"].astype(object).to_numpy()):
        cars_by_hh.setdefault(hh, []).append((vid, vtype))

    # the tours that take a household car from home, in the order they leave
    pos = np.flatnonzero(uses_car.to_numpy() & ~atwork)
    order = pd.DataFrame({
        "pos": pos,
        "hh": tours["household_id"].to_numpy()[pos],
        "start": tours["start"].to_numpy()[pos],
        "rank": tours["tour_category"].astype(object).map(CATEGORY_ORDER).fillna(2).to_numpy()[pos],
        "id": tours.index.to_numpy()[pos],
    }).sort_values(["hh", "start", "rank", "id"], kind="stable")
    shared = tours["tour_mode"].astype(object).isin(list(shared_ride_modes)).to_numpy()
    ends = tours["end"].to_numpy()
    starts = tours["start"].to_numpy()

    uses = {}  # vehicle ID -> times it leaves home
    hh_now = None
    for p, hh in zip(order["pos"].to_numpy(), order["hh"].to_numpy()):
        if hh != hh_now:  # a new household: every car at home
            hh_now = hh
            fleet = cars_by_hh.get(hh, [])
            back = {vid: -np.inf for vid, _ in fleet}  # the period each car is back home
            out_at = {}  # car -> (period it left, whether it left on a shared ride)
        start, end, want = starts[p], ends[p], out_selected[p]
        # riding together: a shared-ride tour leaving with another one, in its car
        if carpool_together and shared[p]:
            together = [vid for vid, (left, sr) in out_at.items() if sr and left == start and back[vid] > start]
            if together:
                vid = together[0]
                back[vid] = max(back[vid], end)
                out_vehicle[p], out_status[p] = vid, CARPOOL
                out_selected[p] = dict(fleet)[vid]
                continue
        free = [(vid, vtype) for vid, vtype in fleet if back[vid] <= start]
        same_type = [vid for vid, vtype in free if vtype == want]
        if same_type:
            vid, status = same_type[0], KEPT
        elif free:
            vid, status = free[0][0], OTHER_CAR
        else:
            out_status[p], out_selected[p] = NO_CAR, non_household
            continue
        back[vid] = end
        out_at[vid] = (start, bool(shared[p]))
        uses[vid] = uses.get(vid, 0) + 1
        out_vehicle[p], out_status[p] = vid, status
        out_selected[p] = dict(fleet)[vid]

    # at-work subtours: the car their parent tour has (a household car or not)
    sub = np.flatnonzero(uses_car.to_numpy() & atwork)
    if len(sub):
        parent_ids = pd.to_numeric(pd.Series(tours["parent_tour_id"].to_numpy()[sub])).to_numpy()
        parent_pos = pd.Index(tours.index).get_indexer(np.nan_to_num(parent_ids, nan=-1).astype(np.int64))
        has_parent = parent_pos >= 0
        pv = np.where(has_parent, out_vehicle[np.maximum(parent_pos, 0)], -1)
        out_vehicle[sub] = pv
        out_status[sub] = PARENT_CAR
        out_selected[sub] = np.where(has_parent, out_selected[np.maximum(parent_pos, 0)], non_household)

    result = pd.DataFrame({"vehicle_id": out_vehicle, "vehicle_tracking": out_status,
                           "selected_vehicle": out_selected}, index=tours.index)
    result.attrs["vehicle_uses"] = uses
    return result


@step(STEP)
def household_vehicle_tracking(model: ExtensionModel) -> Component:
    s = model.settings(SETTINGS_FILE)
    shared_ride_modes = list(s.get("SHARED_RIDE_MODES") or [])
    carpool_together = bool(s.get("SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR", True))
    non_household = s.get("NON_HOUSEHOLD_VEHICLE", "non_hh_veh")

    def run(ctx):
        tours = ctx.table_frame("tours")
        vehicles = ctx.table_frame("vehicles")
        result = track_vehicles(tours, vehicles, shared_ride_modes=shared_ride_modes,
                                non_household=non_household, carpool_together=carpool_together)
        before = tours["selected_vehicle"]
        categories = list(before.cat.categories) if isinstance(before.dtype, pd.CategoricalDtype) \
            else sorted(set(before.dropna().astype(str)) | {non_household})
        if non_household not in categories:
            categories.append(non_household)
        counts = pd.Series(result["vehicle_tracking"]).value_counts()
        logger.info("%s: %s", STEP, ", ".join(f"{k} {v}" for k, v in counts.items() if k))
        uses = result.attrs["vehicle_uses"]
        return {
            "tours": {
                "vehicle_id": result["vehicle_id"].to_numpy(),
                "vehicle_tracking": pd.Categorical(result["vehicle_tracking"], categories=STATUSES),
                "selected_vehicle": pd.Categorical(result["selected_vehicle"], categories=categories),
                "selected_vehicle_allocated": pd.Categorical(before.astype(object), categories=categories),
            },
            "vehicles": {
                "vehicle_uses": np.array([uses.get(v, 0) for v in vehicles.index.to_numpy()], dtype=np.int64),
            },
        }

    return Component(
        name=STEP, run=run,
        needs={"tours": TOUR_COLUMNS, "vehicles": VEHICLE_COLUMNS},
        provides={"tours": ["vehicle_id", "vehicle_tracking", "selected_vehicle", "selected_vehicle_allocated"],
                  "vehicles": ["vehicle_uses"]},
        description="household cars followed through the day: one tour at a time per car",
    )
