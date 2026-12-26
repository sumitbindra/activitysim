"""
Calibration, as ActivitySim 1.x does it (its users guide's "Calibration"):
with a ``calibration.yaml`` in the configs folders that says ``enable:
True``, a run adjusts the coefficients it names until each of its targets is
met, writes them to the model's own coefficient files, and then runs the
model with them.

* ``settings.py``: ``calibration.yaml``.
* ``targets.py``: a step's targets (its ``calibration_spec`` file), the
  coefficients they adjust, and how far each moves.
* ``expressions.py``: what a target's formulas and a helper module see (the
  run's tables, its skims, 1.x's state).
* ``loop.py``: the order things run in, and starting again after a stop.
* ``reports.py``: the files in ``output/calibration``.

The rules, the numbers and the files are 1.x's, so the same calibration
folder gives the same coefficients with either. Unlike 1.x's, it ends with a
run of the whole model with them (``final_run``).
"""

from .loop import calibration_problems, run_calibration, starts_partway
from .settings import FILE_NAME, CalibrationConfig, read_calibration_settings

__all__ = ["FILE_NAME", "CalibrationConfig", "calibration_problems", "read_calibration_settings", "run_calibration",
           "starts_partway"]
