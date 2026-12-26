"""
SANDAG's external location steps (extensions/external_location_choice.py), written for
asim_core: 1.x's location and tour destination choice with SANDAG's settings, which is
what SANDAG's code runs, so asim_core's own location and destination choice do the work.
"""

from __future__ import annotations

from asim_core.component import Component
from asim_core.components.location_choice import location_choice_component
from asim_core.components.tour_destination import tour_destination_component
from asim_core.extension import ExtensionModel, step


@step("external_workplace_location")
def external_workplace_location(model: ExtensionModel) -> Component:
    """1.x's location choice (iterate_location_choice) with the external workers as choosers and the
    external zones' sizes; shadow priced as its settings say."""
    return location_choice_component(model.configs, "external_workplace_location", "external_workplace_location.yaml",
                                     data_dirs=model.data_dirs, households_sample_size=model.households_sample_size)


@step("external_non_mandatory_destination")
def external_non_mandatory_destination(model: ExtensionModel) -> Component:
    """The external non-mandatory tours' destinations chosen again with the external model."""
    return tour_destination_component(model.configs, "external_non_mandatory_destination.yaml",
                                      "external_non_mandatory_destination", "non_mandatory",
                                      filter_col="is_external_tour")


@step("external_joint_tour_destination")
def external_joint_tour_destination(model: ExtensionModel) -> Component:
    """The same for the external joint tours."""
    return tour_destination_component(model.configs, "external_joint_tour_destination.yaml",
                                      "external_joint_tour_destination", "joint", filter_col="is_external_tour")
