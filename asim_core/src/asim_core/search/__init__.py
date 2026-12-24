"""
The search: which values of a model's coefficients make it respond as it should.

With a ``search.yaml`` in the configs folders that says ``enable: True``, the run
command looks for them. The file says which coefficients to look for and between
which values, what the model has to match today, and how its outputs should respond
when something changes, such as ``driving falls 0.15% to 0.35% for each percent
that its cost goes up``.

* ``settings.py``: ``search.yaml``.
* ``combinations.py``: one combination of coefficients: resets the constants until
  the model matches today, then makes each change that a rule is about.
* ``narrowing.py``: rules out the values that can't work, and picks the next ones.
* ``orchestrator.py``: the order of the work, and the files it leaves.

This is history matching, which climate and disease models use for the same
question (Craig et al., 1997): it doesn't look for the one best answer, but
rules out what can't be right, round by round. What is left can be wide, and that
is an answer too: the rules don't say more than that. Or nothing is left: no
values between those limits do all that was asked.

The runs are those of sensitivity testing (``sensitivity/``): the model's own files
are never changed, and a search that was stopped goes on where it was.
"""

from .settings import SEARCH_SETTINGS_FILE_NAME, SearchConfig, read_search_settings

__all__ = ["SEARCH_SETTINGS_FILE_NAME", "SearchConfig", "read_search_settings"]
