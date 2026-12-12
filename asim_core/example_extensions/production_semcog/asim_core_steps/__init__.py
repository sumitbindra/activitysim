"""
SEMCOG's own steps (the example's extensions folder), written for asim_core:
put this package in the model's ``extensions`` folder, next to the 1.x
versions, and ``asim_core run -e extensions`` runs them in asim_core.
"""

from . import parking_location_choice_at_university  # noqa: F401
from . import stop_frequency_university_parking  # noqa: F401
from . import university_location_zone_override  # noqa: F401
