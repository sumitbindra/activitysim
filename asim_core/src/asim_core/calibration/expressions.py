"""
What a calibration target's formulas, and a helper module's functions, see:
1.x's names, with the run's tables as they are after the step's latest run.

* every table there is, by name (pandas DataFrames, indexed by their IDs);
* ``skim_dict.lookup(origins, destinations, "DIST")`` and
  ``skim_dict.lookup_3d(origins, destinations, periods, "SOV_TIME")``;
* ``np``, ``pd``, ``component_output_dir``, ``component_settings``,
  ``calibration_global_iteration``, ``calibration_attempt`` and
  ``calibration_component_iteration``;
* everything the helper module defines, and ``context``: all of these, by name;
* ``state`` and ``network_los``, 1.x's own objects: made through the bridge
  the first time one of them is used, which needs ActivitySim 1.x installed.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..skims import ZonePairs
from ..spec.legacy import find_config_file

NO_ZONE = -1  # 1.x's NOT_IN_SKIM_ZONE_ID


def number(value, context: dict, what: str, column: str) -> float:
    """A target's ``column``: a number, or a formula that gives one."""
    if isinstance(value, str) or pd.isna(value):
        try:
            value = eval(str(value), {}, context)  # noqa: S307 (the model's own formulas, as 1.x evaluates them)
        except Exception as err:
            raise RuntimeError(f"calibration: {what}: {column} can't be worked out: {value} "
                               f"({type(err).__name__}: {err})") from err
    try:
        result = float(value)
    except (TypeError, ValueError) as err:
        raise RuntimeError(f"calibration: {what}: {column} isn't a number: {value}") from err
    if not math.isfinite(result):
        raise RuntimeError(f"calibration: {what}: {column} is {result}")
    return result


class From1x:
    """One of 1.x's objects, got with ``get`` each time something is asked of it."""

    def __init__(self, get):
        self.__dict__["_get"] = get

    def __getattr__(self, name):
        if name.startswith("__"):  # (what Python itself looks for, e.g. when copying)
            raise AttributeError(name)
        return getattr(self._get(), name)

    def __setattr__(self, name, value):
        setattr(self._get(), name, value)

    def __getitem__(self, key):
        return self._get()[key]

    def __contains__(self, key):
        return key in self._get()


class State1x:
    """1.x's ``state`` and ``network_los`` with the run's tables, through the bridge (``bridge.py``)."""

    def __init__(self, bridge_spec):
        self._spec = bridge_spec
        self._store = None
        self._loaded = False
        self.state = From1x(self._state)
        self.network_los = From1x(lambda: self._state().get_injectable("network_los"))

    def set_tables(self, store) -> None:
        self._store = store
        self._loaded = False

    def _state(self):
        from ..bridge import BridgeSpec, bridge_for

        bridge = bridge_for(self._spec or BridgeSpec((), ()))
        if self._loaded:
            return bridge.state
        self._loaded = True
        return bridge.load({name: table.to_pandas() for name, table in self._store.tables.items()})


class SkimDict:
    """The run's skims by zone ID, as 1.x's ``skim_dict`` gives them (its other methods: 1.x's own)."""

    def __init__(self, skims, state: State1x):
        self._skims = skims
        self._state = state

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._state.network_los.get_default_skim_dict(), name)

    def lookup(self, orig, dest, key) -> np.ndarray:
        """``key``: a skim's name; one by period, ``("SOV_TIME", "AM")``. Zone -1 (none): a missing value."""
        name = "__".join(map(str, key)) if isinstance(key, tuple) else key
        if name not in self._skims:
            raise KeyError(f"no skim named '{name}'")
        orig, dest = (np.asarray(z).astype(int) for z in (orig, dest))
        there = (orig != NO_ZONE) & (dest != NO_ZONE)
        values = self._values(name, orig[there], dest[there])
        if there.all():
            return values
        out = np.full(len(orig), np.nan, dtype=values.dtype)
        out[there] = values
        return out

    def lookup_3d(self, orig, dest, dim3, key) -> np.ndarray:
        """Each row by its own period (``dim3``: the periods' labels)."""
        orig, dest, periods = np.asarray(orig), np.asarray(dest), np.asarray(dim3)
        out = None
        for period in pd.unique(periods):
            rows = periods == period
            values = self.lookup(orig[rows], dest[rows], (key, period))
            out = np.empty(len(orig), dtype=values.dtype) if out is None else out
            out[rows] = values
        return np.empty(0) if out is None else out

    def _values(self, name: str, orig, dest) -> np.ndarray:
        pairs = ZonePairs(self._skims.positions(orig), self._skims.positions(dest), self._skims.shape[1])
        if getattr(self._skims, "two_zone", False):
            return self._skims.values_at(name, pairs)
        return self._skims[name].reshape(-1).take(pairs.flat)


def load_helper(configs: Sequence[Path], name: str, state):
    """A helper module: a ``.py`` file of the configs folders, or a module by its import name. As in 1.x it
    has ``state`` as one of its own names."""
    if not name.endswith(".py"):
        module = importlib.import_module(name)
        module.state = state
        return module
    path = find_config_file(configs, name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    module.state = state
    spec.loader.exec_module(module)
    return module


class Context(dict):
    """The names a formula or helper sees; each table is made when it is first asked for (a copy, so nothing
    done to it changes the run's own)."""

    def __init__(self, names: dict, store):
        super().__init__(names)
        self._store = store
        self["context"] = self

    def __missing__(self, name):
        if name not in self._store:
            raise KeyError(name)
        self[name] = self._store[name].to_pandas()
        return self[name]

    def __contains__(self, name) -> bool:
        return super().__contains__(name) or name in self._store

    def get(self, name, default=None):
        return self[name] if name in self else default


class Names:
    """The names one step's targets and helper see."""

    def __init__(self, configs: Sequence[Path], settings, output_dir: Path | None, skims, bridge_spec):
        self.state = State1x(bridge_spec)
        self.fixed = {"state": self.state.state, "network_los": self.state.network_los, "np": np, "pd": pd,
                      "component_output_dir": output_dir, "component_settings": settings}
        if skims is not None:
            self.fixed["skim_dict"] = SkimDict(skims, self.state)
        self.helper: dict = {}
        self.bespoke = None
        report = settings.reports.bespoke
        if settings.helper_module:
            module = load_helper(configs, settings.helper_module, self.state.state)
            self.helper = {k: v for k, v in vars(module).items() if not k.startswith("__")}
            if report:
                self.bespoke = self.helper.get(report)
                if self.bespoke is None:
                    raise ValueError(f"{settings.helper_module} has no function {report} (reports.bespoke)")

    def context(self, store, **iteration) -> Context:
        """All of them, with the store's tables now."""
        self.state.set_tables(store)
        return Context({**self.fixed, **self.helper, **iteration}, store)
