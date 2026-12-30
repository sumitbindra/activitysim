"""
Destination choice over every zone, without a sample (settings.yaml: ``destination_kernel: True`` with
``disable_destination_sampling: True``). The same choices as asim_core's own every-zone code, many times faster:

- ``split.py`` finds, in a model's own formulas, the sums of (traveller number) x (zone table) they are made of;
- ``tables.py`` works out those zone tables, once for all travellers, only for the zones travellers are at;
- ``kernel.py`` adds them up for every zone, takes the nested logsums and draws a zone (or, with explicit error terms,
  takes the one with the largest utility): compiled, the same for every model;
- ``lots.py`` finds the park-and-ride lot each traveller would use for each zone, in models with lots in the logsums;
- ``steps.py`` connects this to the destination steps.

In two-zone models the zones on offer are the big ones, with a small zone drawn in each, or all of the small ones.
A model it can't do stops the run with a message (``CantSplit``); nothing is approximated. Needs Numba.
"""
