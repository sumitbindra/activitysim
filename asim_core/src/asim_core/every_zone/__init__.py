"""
Destination choice over every zone, without a sample (settings.yaml: ``destination_kernel: True`` with
``disable_destination_sampling: True``). The same choices as asim_core's own every-zone code, a hundred times faster:

- ``split.py`` finds, in a model's own formulas, the sums of (traveller number) x (zone table) they are made of;
- ``tables.py`` works out those zone tables, once for all travellers, only for the zones travellers are at;
- ``kernel.py`` adds them up for every zone, takes the nested logsums and draws a zone: compiled, the same for any model;
- ``steps.py`` connects this to the destination steps.

A model it can't do stops the run with a message (``CantSplit``); nothing is approximated. Needs Numba.
"""
