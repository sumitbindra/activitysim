"""
A model's steps, built from its settings files: which of ActivitySim 1.x's
steps asim_core runs, and how each is made from an example's configs.

``build_steps`` is what the harness and the multiprocess runner both use, so a
worker process (started fresh, as Windows starts processes) builds exactly
the steps the main process would.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

from .component import Component
from .components import (
    atwork_subtour_destination,
    atwork_subtour_frequency,
    atwork_subtour_mode_choice,
    atwork_subtour_scheduling,
    auto_ownership,
    cdap_simulate,
    compute_accessibility,
    free_parking,
    initialize_households,
    initialize_landuse,
    initialize_proto_population,
    compute_disaggregate_accessibility,
    joint_tour_composition,
    joint_tour_destination,
    joint_tour_frequency,
    joint_tour_frequency_composition,
    joint_tour_participation,
    joint_tour_scheduling,
    mandatory_tour_frequency,
    mandatory_tour_scheduling,
    non_mandatory_tour_destination,
    non_mandatory_tour_frequency,
    non_mandatory_tour_scheduling,
    park_and_ride_lot_choice,
    parking_location,
    school_escorting,
    school_location,
    stop_frequency,
    telecommute_frequency,
    telecommute_status,
    tour_mode_choice,
    transit_pass_ownership,
    transit_pass_subsidy,
    trip_departure_choice,
    trip_destination,
    trip_mode_choice,
    trip_purpose,
    trip_purpose_and_destination,
    trip_scheduling,
    trip_scheduling_choice,
    vehicle_allocation,
    vehicle_type_choice,
    household_vehicle_tracking,
    household_vehicle_tracking_trips,
    work_from_home,
    workplace_location,
)
from .components.input_checker import input_checker
from .components.output import track_skim_usage, write_data_dictionary, write_tables
from .components.summarize import summarize
from .components.trip_matrices import write_trip_matrices
from .day_state_settings import SettingsError
from .spec.translate import FormulaError

# every step asim_core can run, as factories taking the example's configs folders
STEPS = [input_checker, initialize_proto_population, compute_disaggregate_accessibility, initialize_landuse, initialize_households, compute_accessibility, school_location,
         workplace_location, work_from_home, transit_pass_subsidy, transit_pass_ownership, auto_ownership,
         vehicle_type_choice,
         free_parking, telecommute_frequency, telecommute_status, cdap_simulate, mandatory_tour_frequency,
         mandatory_tour_scheduling, school_escorting, joint_tour_frequency, joint_tour_composition, joint_tour_frequency_composition,
         joint_tour_participation, joint_tour_destination, joint_tour_scheduling,
         non_mandatory_tour_frequency, non_mandatory_tour_destination,
         non_mandatory_tour_scheduling, vehicle_allocation, park_and_ride_lot_choice, tour_mode_choice,
         household_vehicle_tracking, atwork_subtour_frequency,
         atwork_subtour_destination, atwork_subtour_scheduling, atwork_subtour_mode_choice,
         stop_frequency, trip_purpose, trip_destination, trip_purpose_and_destination, trip_scheduling,
         trip_scheduling_choice, trip_departure_choice, trip_mode_choice, household_vehicle_tracking_trips,
         parking_location,
         write_data_dictionary, track_skim_usage, write_trip_matrices, write_tables, summarize]
# the step each factory makes, where the names differ
STEP_NAMES = {auto_ownership: "auto_ownership_simulate", tour_mode_choice: "tour_mode_choice_simulate"}
# steps that write files instead of tables
OUTPUT_STEPS = {"write_data_dictionary", "track_skim_usage", "write_trip_matrices", "write_tables", "summarize"}
# steps that read the input files: they also take the data folders (and the households sample size)
READS_INPUTS = {initialize_proto_population, initialize_landuse, initialize_households}
# shadow pricing: saved prices in the data folders; whether it's a full run
SHADOW_PRICED = {school_location, workplace_location}


def step_name(make) -> str:
    return STEP_NAMES.get(make, make.__name__)


def build_steps(configs: Sequence[str | Path], data_dirs: Sequence[str | Path],
                households_sample_size: int | None = None,
                not_built: dict[str, str] | None = None, only: Collection[str] | None = None,
                bridge=None, models: Sequence[str] | None = None,
                ext: Sequence[str | Path] = (), data_model_dirs: Sequence[str | Path] = ()) -> list[Component]:
    """
    The steps asim_core can run for these configs (``only``: just these
    steps, e.g. a worker process's). A step whose configs use something
    asim_core doesn't support yet is left out, with the reason in
    ``not_built`` (factory name -> first line of the error).

    ``ext``: the region's extensions folders (1.x's ``-e``; default: the
    bridge's). ``data_model_dirs``: 1.x's ``--data_model`` (default: ``data_model``
    in the model's folder), where input_checker finds the region's checks. Steps their ``asim_core_steps`` define (``extension.py``) run
    in asim_core, in place of the bridge and of asim_core's own step of that
    name.

    With ``bridge`` (a ``bridge.BridgeSpec``), every step of ``models`` (or of
    ``only``) asim_core doesn't build, and every step the spec names, is a
    step run with ActivitySim 1.x's own code instead (``bridge.py``): a
    region's own steps, 1.x steps asim_core doesn't have, and options it
    doesn't support yet.
    """
    from .extension import ExtensionModel, load_steps

    configs = [Path(c) for c in configs]
    data_dirs = [Path(d) for d in data_dirs]
    not_built = {} if not_built is None else not_built
    forced = set(bridge.steps) if bridge is not None else set()
    ext = tuple(ext) or (tuple(bridge.ext) if bridge is not None else ())
    region_steps = load_steps(ext) if ext else {}
    out = []
    for make in STEPS:
        if only is not None and step_name(make) not in only:
            continue
        if step_name(make) in forced or step_name(make) in region_steps:
            continue
        try:
            if make is input_checker:
                out.append(make(configs, data_dirs, data_model_dirs=data_model_dirs))
            elif make is initialize_households or make in SHADOW_PRICED:
                out.append(make(configs, data_dirs, households_sample_size=households_sample_size))
            elif make in READS_INPUTS:
                out.append(make(configs, data_dirs))
            else:
                out.append(make(configs))
        except (NotImplementedError, FormulaError, ValueError, FileNotFoundError) as err:
            if isinstance(err, SettingsError) and step_name(make) in (models or ()):
                raise  # a day_state.yaml that can't be used stops the run: 1.x's code would leave it out
            not_built[make.__name__] = str(err)  # the whole message (e.g. every problem found)
    model = ExtensionModel(tuple(configs), tuple(data_dirs), households_sample_size)
    for name, s in region_steps.items():
        if (only is not None and name not in only) or name in forced:
            continue
        try:
            comp = s.factory(model)
        except (NotImplementedError, FormulaError, ValueError, FileNotFoundError) as err:
            not_built[name] = f"the region's asim_core step ({s.source}): {err}"
            continue
        if not isinstance(comp, Component) or comp.name != name:
            raise ValueError(f"{s.source}: the step registered as '{name}' must return a Component named '{name}'")
        comp.info.update(extension=s.source)
        out.append(comp)
    if bridge is not None:
        from .bridge import bridged_step

        wanted = list(models) if models is not None else sorted(only or ())
        built = {c.name for c in out}
        factories = {step_name(make): make.__name__ for make in STEPS}
        for name in wanted:
            if name in built or (only is not None and name not in only):
                continue
            if name in forced:
                reason = "named to run in 1.x"
            elif name in region_steps:
                reason = "its asim_core version can't be built: " + " ".join(not_built.get(name, "").split())
            elif name in factories:
                reason = "asim_core can't build it: " + " ".join(not_built.get(factories[name], "").split())
            else:
                reason = "not in asim_core"
            out.append(bridged_step(name, bridge, reason))
            built.add(name)
    return out
