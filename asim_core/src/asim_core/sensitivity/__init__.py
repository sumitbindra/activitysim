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
* ``mistakes.py``: what looks wrong before the long runs, and the short trial.
* ``names.py``: the names in the model's files, and what its formulas do with them.
* ``find.py``: ``asim_core find``.
* ``execution.py``: runs the model, and keeps track of which runs are done.
* ``outputs.py``: works out each output from a run's final tables.
* ``meta_model.py``: the meta-model, and what is learned from it.
* ``expect.py``: whether the outputs respond as ``expect`` says they should.
* ``formulas.py``: which coefficients to look at when one doesn't.
* ``report.py``: the page. ``plain_text.py``: the same page as plain text.
* ``with_calibration.py``: what a calibration adds to the page.
* ``record.py``: what an ordinary run says of the last tests.

The modules, the file, the runs and the results are 1.x's. ``design.py`` and
``meta_model.py`` are the same code. What is asim_core's own: runs that don't
change the travel times share one converted copy of them; ``expect``; runs that
end after the last ``step`` that an output comes from; ``mistakes.py`` and
``find.py``; and, in a run that calibrates the model, tests before it and after,
with one report of both.

``design.py`` and ``meta_model.py`` need SciPy and scikit-learn (the
``sensitivity`` extra), so nothing here imports them before they are used.
"""

from .settings import SENSITIVITY_SETTINGS_FILE_NAME, SensitivityConfig, read_sensitivity_settings

__all__ = ["SENSITIVITY_SETTINGS_FILE_NAME", "SensitivityConfig", "read_sensitivity_settings"]
