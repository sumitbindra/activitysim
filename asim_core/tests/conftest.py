"""
Settings for the property tests (test_properties.py): rules checked over inputs Hypothesis generates.

Hypothesis is in asim_core's ``test`` extra; without it the property tests are skipped and everything
else runs as before. Two profiles:

* ``asim_core`` (everyday runs): Hypothesis's 100 inputs per test.
* ``thorough`` (before big runs): 3,000 inputs per test, e.g.
  ``pytest asim_core/tests/test_properties.py --hypothesis-profile=thorough``

Inputs that made a test fail are kept in ``tests/.hypothesis`` (not committed) and tried first next time.
"""

from pathlib import Path

try:
    from hypothesis import settings
    from hypothesis.configuration import set_hypothesis_home_dir
except ImportError:
    pass
else:
    set_hypothesis_home_dir(Path(__file__).parent / ".hypothesis")
    # no time limit per input: a test's first input includes NumPy and pandas warming up
    settings.register_profile("asim_core", deadline=None, print_blob=True)
    settings.register_profile("thorough", settings.get_profile("asim_core"), max_examples=3000)
    if settings.get_current_profile_name() == "default":  # (not one chosen with --hypothesis-profile)
        settings.load_profile("asim_core")
