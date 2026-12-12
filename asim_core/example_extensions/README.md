# The example models' own steps, written for asim_core

ActivitySim's example models carry steps of their own in their `extensions`
folders, written for 1.x. asim_core runs those as they are through the bridge
(1.x's own code). This folder has them written for asim_core instead, one
`asim_core_steps` package per model, as a region writes its own
([docs/extensions.md](../docs/extensions.md), section 3). They are not part
of the asim_core package: to use one, copy its `asim_core_steps` folder into
the model's `extensions` folder, next to the 1.x steps.

| Model | Steps | Checked |
|---|---|---|
| `production_semcog` | `university_location_zone_override`, `trip_destination_univ_zone_override`, `parking_location_choice_at_university`, `stop_frequency_university_parking` | `asim_core verify`: every output file the same as with 1.x's code; and as 1.x's own run (`tests/test_example_extensions.py`) |

Each step keeps its model's logic as it is, quirks included, so its results
are 1.x's: SEMCOG's university zone override, for one, draws new zones but
writes them to a column it then drops, so school zones and trip destinations
stay as they were.
