"""
Sensitivity testing, as ActivitySim 1.x does it (its users guide's
"Sensitivity Testing"): with a ``sensitivity.yaml`` in the configs folders
that says ``enable: True``, the run command runs the model many times with
different inputs, and reports what its outputs do.

* ``settings.py``: ``sensitivity.yaml``.
* ``orchestrator.py``: the order of the work, from the first run to the report.
* ``design.py``: which runs to make, one input at a time and all at once.
* ``inputs.py``: finds each input in the model's files, reads its value today,
  and writes the files of one run.
* ``execution.py``: runs the model, and keeps track of which runs are done.
* ``outputs.py``: works out each output from a run's final tables.
* ``meta_model.py``: the meta-model, and what is learned from it.
* ``expect.py``: whether the outputs respond as ``expect`` says they should.
* ``formulas.py``: which coefficients to look at when one doesn't.
* ``report.py``: the page.

The modules, the file, the runs and the results are 1.x's. ``design.py``,
``meta_model.py`` and ``report.py`` are the same code. What is asim_core's own:
runs that don't change the travel times share one converted copy of them;
``expect``; and, with a ``calibration.yaml`` that is on too, the tests come
after the calibration, with the calibrated model.

``design.py`` and ``meta_model.py`` need SciPy and scikit-learn (the
``sensitivity`` extra), so nothing here imports them before they are used.
"""

from .settings import SENSITIVITY_SETTINGS_FILE_NAME, SensitivityConfig, read_sensitivity_settings

__all__ = ["SENSITIVITY_SETTINGS_FILE_NAME", "SensitivityConfig", "read_sensitivity_settings"]
