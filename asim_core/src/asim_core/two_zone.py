"""
Two-zone skims: ActivitySim 1.x's ``zone_system: 2`` (``network_los.yaml``).

Households, jobs and choices are in MAZs (micro zones: the land use table's
zones); the skims are TAZ skims. A MAZ lies in one TAZ (the ``maz`` file's
``MAZ`` and ``TAZ`` columns), and a lookup between two MAZs reads the TAZ
skim between their TAZs (1.x's ``MazSkimDict``). Some measures are kept for
nearby MAZ pairs in MAZ-to-MAZ tables (``maz_to_maz.tables``: walk and bike
distances and times); a lookup of one of those reads the table, and pairs
not in it get the TAZ skim of the same name, or 0 when there is none (1.x's
``sparse_lookup``). With ``maz_to_maz.max_blend_distance`` for a skim (a
distance above 0), pairs in the table blend the two: the TAZ value's share is
the pair's distance (``blend_distance_skim_name``, else the skim itself) over
that distance, at most 1. As in 1.x, the setting is read per skim name: a
single number (1.x stores it as ``DEFAULT``) blends no skim.

``TwoZoneSkims`` gives a step's lookups by MAZ through ``values_at`` (which
``StepContext.skim`` uses), so steps look skims up as in one-zone models.
Zone positions are MAZ positions; ``zone_pairs`` are MAZ pairs. Each set of
MAZ pairs becomes TAZ pairs once (``skims.ZonePairs``, shared by every
lookup for them), which a skim access alternative can read the TAZ skims
for (``with_taz_access``; e.g. ``flipped``: every skim of a period for the
batch's TAZ pairs at once).
"""

from __future__ import annotations

import copy
import warnings
import weakref
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .skims import SkimStore, ZonePairs, ZoneRows


class TwoZoneSkims:
    """MAZ lookups on TAZ skims, plus the MAZ-to-MAZ tables (see the module)."""

    two_zone = True

    def __init__(self, taz: SkimStore, maz_ids, taz_of_maz, maz_to_maz: pd.DataFrame | None = None,
                 max_blend_distance: dict | None = None, blend_distance_skim_name: str | None = None):
        self.taz = taz
        self.max_blend_distance = dict(max_blend_distance or {})  # skim name -> distance (1.x's, by name)
        self.blend_distance_skim_name = blend_distance_skim_name
        self.zone_ids = np.asarray(maz_ids)
        self._rows = ZoneRows(self.zone_ids)
        self.taz_positions = taz.positions(np.asarray(taz_of_maz))  # each MAZ's TAZ, as a skim position
        self.dtype = taz.dtype
        self.path = taz.path
        self.fingerprint = taz.fingerprint
        self.manifest = taz.manifest
        self.omx_zone_numbers = None  # zone checks against the OMX lookup are for one-zone models
        self.declared = None
        self._taz_access = None  # reads the TAZ skims for TAZ pairs (skim access alternatives), or None
        n = len(self.zone_ids)
        self._keys = np.empty(0, dtype=np.int64)  # MAZ pairs in the tables, as origin * MAZs + destination
        self.sparse: dict[str, np.ndarray] = {}
        if maz_to_maz is not None and len(maz_to_maz):
            known = np.isin(maz_to_maz["OMAZ"], self.zone_ids) & np.isin(maz_to_maz["DMAZ"], self.zone_ids)
            table = maz_to_maz[known]
            keys = (self._rows(table["OMAZ"].to_numpy()).astype(np.int64) * n
                    + self._rows(table["DMAZ"].to_numpy()))
            order = np.argsort(keys, kind="stable")
            self._keys = keys[order]
            for col in table.columns:
                if col not in ("OMAZ", "DMAZ"):
                    self.sparse[col] = table[col].to_numpy()[order]
        base = {name.split("__")[0] for name in taz.names}
        self._base_keys = base
        self.names = list(taz.names) + [k for k in self.sparse if k not in set(taz.names)]
        self._taz_pairs: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # MAZ pairs -> TAZ pairs

    @property
    def declared(self) -> frozenset[str] | None:
        """The skims the run's steps declare (the runner sets it); the TAZ skims among them go on to the
        TAZ skim cache, whose flipped files hold just those."""
        return self._declared

    @declared.setter
    def declared(self, names) -> None:
        self._declared = names
        self.taz.declared = None if names is None else frozenset(n for n in names if n in self.taz)

    def with_taz_access(self, access) -> TwoZoneSkims:
        """The same skims, with the TAZ skims read through ``access`` (``values_at(name, taz_pairs)``,
        None where it leaves a lookup to the skim cache), for one step."""
        view = copy.copy(self)
        view._taz_access = access
        view._taz_pairs = weakref.WeakKeyDictionary()
        return view

    def prepare(self) -> None:
        """Files the TAZ skim access builds when first needed, built now (``FlippedSkims.prepare``)."""
        prepare = getattr(self._taz_access, "prepare", None)
        if prepare is not None:
            prepare()

    # --- what the runner and steps ask of a skim store ---------------------------

    def __contains__(self, name: str) -> bool:
        return name in self.sparse or name in self.taz

    def __getitem__(self, name: str):
        raise TypeError(f"skim '{name}': a two-zone model's skims are looked up by MAZ pairs "
                        "(StepContext.skim); a whole skim matrix isn't available")

    @property
    def shape(self) -> tuple[int, int, int]:
        n = len(self.zone_ids)
        return (len(self.names), n, n)

    def positions(self, zone_ids) -> np.ndarray:
        """MAZ positions for MAZ IDs."""
        return self._rows(zone_ids)

    def taz_of(self, maz_ids) -> np.ndarray:
        """Each MAZ's TAZ ID (1.x's network_los.map_maz_to_taz)."""
        return self.taz.zone_ids[self.taz_positions[self.positions(maz_ids)]]

    def __repr__(self) -> str:
        return (f"TwoZoneSkims({len(self.zone_ids):,} MAZs on {self.taz!r}; "
                f"{len(self._keys):,} MAZ pairs in the MAZ-to-MAZ tables: {sorted(self.sparse)})")

    # --- lookups -----------------------------------------------------------------

    def _taz_values(self, name: str, pairs) -> np.ndarray:
        taz_pairs = self._taz_pairs.get(pairs)  # the MAZ pairs' TAZs, once for all of their lookups
        if taz_pairs is None:
            taz_pairs = ZonePairs(self.taz_positions[pairs.orig], self.taz_positions[pairs.dest], self.taz.shape[1])
            self._taz_pairs[pairs] = taz_pairs
        if self._taz_access is not None:
            values = self._taz_access.values_at(name, taz_pairs)
            if values is not None:
                return values
        return self.taz[name].reshape(-1).take(taz_pairs.flat)

    def values_at(self, name: str, pairs) -> np.ndarray:
        """A skim's values for MAZ pairs (``skims.ZonePairs`` of MAZ positions)."""
        if name not in self.sparse:
            return self._taz_values(name, pairs)
        flat = pairs.flat.astype(np.int64)
        at = np.searchsorted(self._keys, flat)
        found = at < len(self._keys)
        found[found] = self._keys[at[found]] == flat[found]
        values = np.full(len(flat), np.nan, dtype=self.sparse[name].dtype)
        values[found] = self.sparse[name][at[found]]
        missing = np.isnan(values)
        blend = self.max_blend_distance.get(name, 0)
        if blend > 0:  # 1.x: the MAZ-to-MAZ value blended with the TAZ skim's, by distance
            backstop = self._taz_values(name, pairs)
            distance_name = self.blend_distance_skim_name
            if distance_name != name:
                if distance_name not in self.sparse:
                    raise ValueError(f"maz_to_maz.blend_distance_skim_name: no MAZ-to-MAZ column "
                                     f"{distance_name!r} to blend '{name}' by")
                distance = np.full(len(flat), np.nan, dtype=self.sparse[distance_name].dtype)
                distance[found] = self.sparse[distance_name][at[found]]
            else:
                distance = values
            fractions = np.minimum(distance / blend, 1)
            values = np.where(missing, backstop, fractions * backstop + (1 - fractions) * values)
        elif missing.any():
            if name in self._base_keys:  # the TAZ skim of the same name, as 1.x's backstop
                values = np.where(missing, self._taz_values(name, pairs), values)
            else:
                warnings.warn(f"no TAZ skim '{name}' for MAZ pairs not in the MAZ-to-MAZ tables: 0 for them, "
                              "as in 1.x", stacklevel=2)
                values = np.where(missing, 0, values)
        return values.astype(self.dtype)


# --- from the settings ------------------------------------------------------------


def _data_file(name: str, data_dirs: Sequence[Path]) -> Path:
    for d in data_dirs:
        for suffix in ("", ".csv.gz", ".parquet"):
            candidates = [Path(d) / name] if not suffix else [Path(d) / (Path(name).stem + suffix)]
            for c in candidates:
                if c.exists():
                    return c
    raise FileNotFoundError(f"{name} not found in {[str(d) for d in data_dirs]}")


def _read(path: Path) -> pd.DataFrame:
    """As 1.x reads input files (``input.read_input_file``)."""
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    try:
        return pd.read_csv(path, comment="#")
    except UnicodeDecodeError:
        return pd.read_csv(path, comment="#", encoding="cp1252")


def two_zone_skims(taz: SkimStore, los: dict, data_dirs: Sequence[str | Path]) -> TwoZoneSkims:
    """The two-zone skims of network_los.yaml's settings (``maz``, ``maz_to_maz.tables``), as 1.x loads them."""
    data_dirs = [Path(d) for d in data_dirs]
    maz = _read(_data_file(los["maz"], data_dirs))[["MAZ", "TAZ"]].sort_values(by="MAZ")
    tables = (los.get("maz_to_maz") or {}).get("tables") or []
    tables = [tables] if isinstance(tables, str) else list(tables)
    blend = (los.get("maz_to_maz") or {}).get("max_blend_distance") or {}
    if isinstance(blend, (int, float)):
        blend = {"DEFAULT": blend}  # (as 1.x: then blending no skim, which are looked up by name)
    blend_name = (los.get("maz_to_maz") or {}).get("blend_distance_skim_name")
    ceiling = int(maz.MAZ.max()) + 1
    joined = None
    for name in tables:  # as 1.x: each table's values as the skims' type, joined on the MAZ pair
        df = _read(_data_file(name, data_dirs))
        df.index = pd.Index(df.OMAZ.astype(np.int64) * ceiling + df.DMAZ.astype(np.int64), name="i")
        if not df.index.is_unique:
            raise ValueError(f"{name}: MAZ pairs listed more than once")
        df = df.drop(columns=["OMAZ", "DMAZ"]).astype(taz.dtype)
        joined = df if joined is None else pd.concat([joined, df], axis=1)
    pairs = None
    if joined is not None:
        idx = joined.index.to_numpy()
        pairs = joined.reset_index(drop=True)
        pairs.insert(0, "DMAZ", idx % ceiling)
        pairs.insert(0, "OMAZ", idx // ceiling)
    return TwoZoneSkims(taz, maz.MAZ.to_numpy(), maz.TAZ.to_numpy(), pairs, max_blend_distance=blend,
                        blend_distance_skim_name=blend_name)
