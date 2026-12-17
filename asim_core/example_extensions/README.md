# The example models' own steps, written for asim_core

ActivitySim's example models carry steps of their own in their `extensions`
folders, written for 1.x. asim_core runs those as they are through the bridge
(1.x's own code). This folder has them written for asim_core instead, one
`asim_core_steps` package per model, as a region writes its own
(see [docs/region_steps.md](../docs/region_steps.md), section 3). They are not part
of the asim_core package: to use one, copy its `asim_core_steps` folder into
the model's `extensions` folder, next to the 1.x steps.

| Model | Steps | Checked |
|---|---|---|
| `production_semcog` | `university_location_zone_override`, `trip_destination_univ_zone_override`, `parking_location_choice_at_university`, `stop_frequency_university_parking` | `asim_core verify`: every output file the same as with 1.x's code; and as 1.x's own run (`tests/test_example_extensions.py`) |
| `sandag_abm3` (SANDAG's ABM3 example) | `av_ownership`, `transponder_ownership`, `adjust_auto_operating_cost`, `external_worker_identification`, `external_workplace_location`, `external_non_mandatory_identification`, `external_non_mandatory_destination`, `external_joint_tour_identification`, `external_joint_tour_destination` | each step from 1.x's saved state (`tests/test_against_asim1.py`); `asim_core verify` on the whole model |

SANDAG's steps were first built into asim_core itself; they moved here, as
a region's own steps belong in its own folder. Its external destination steps
are asim_core's own location and destination choice with SANDAG's settings.

Each step keeps its model's logic as it is, quirks included, so its results
are 1.x's: SEMCOG's university zone override, for one, draws new zones but
writes them to a column it then drops, so school zones and trip destinations
stay as they were.

## New steps

Steps 1.x doesn't have, written for asim_core as a region would write its own:

| Folder | Steps | What they do |
|---|---|---|
| `time_space` | `time_space_feasibility`, `time_space_check` | each person's trips fit the time their day has: a trip that can't leave in its hour, after arriving from the person's previous trip, moves to the first hour it can (see its README) |
