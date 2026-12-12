"""
Vehicle type choice: a body type, age and fuel type for each household
vehicle (1.x: ``abm/models/vehicle_type_choice.py``, its
``interaction_simulate`` form; SANDAG runs it).

As 1.x:

* without a vehicles table yet, it is made first (1.x's ``vehicles``
  table): one vehicle per car each household owns (``auto_ownership``), in
  household order, numbered ``vehicle_num`` 1, 2, ... within the household,
  its ID ``household_id * 10 + vehicle_num``;
* the alternatives are every combination of ``combinatorial_alts`` (body
  type, age, fuel type), joined with ``VEHICLE_TYPE_DATA_FILE`` (each
  type's data, its age ``1 + FLEET_YEAR - vehicle_year``); combinations
  without data are left out (``REQUIRE_DATA_FOR_ALL_ALTS`` makes them an
  error). ``alts_preprocessor`` adds columns to them; with
  ``COLS_TO_INCLUDE_IN_ALTS_TABLE`` the formulas see only those columns;
* the vehicles choose one household vehicle number at a time (1.x's
  ``vehicles_merged``: each vehicle with its household's
  ``households_merged``); before each round the preprocessor runs on every
  vehicle, seeing the types chosen so far (``already_owned_veh``), so a
  household's later vehicles depend on its earlier ones;
* the vehicles get ``vehicle_type`` ("body_age_fuel", a category of the
  types there are) and the type's ``COLS_TO_INCLUDE_IN_VEHICLE_TABLE``;
  ``annotate_households`` etc. run after.

Random draws: one per vehicle, on the vehicles' stream.

Not supported yet (reported before the run): ``SIMULATION_TYPE``
simple_simulate, ``PROBS_SPEC``, ``COLS_TO_INCLUDE_IN_CHOOSER_TABLE``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import Component, MissingInputError, StepContext
from ..logit import FormulaValues
from ..spec.legacy import (
    find_config_file,
    load_global_constants,
    load_interaction_model,
    load_top_settings,
    read_settings,
)
from ..spec.translate import INDEX
from ..store import Table
from . import annotate
from .non_mandatory_tour_frequency import _interaction_rows
from .runtime import TableLookup, plain
from .simple_choice import ChooserView

STEP = "vehicle_type_choice"
CHANNEL = "vehicles"
OWNED = "already_owned_veh"
# 1.x's vehicles_merged: each vehicle with its household's households_merged
VIEW = ChooserView("vehicles", [
    ("households", "household_id"),
    ("land_use", "home_zone_id"),
    ("accessibility", "home_zone_id"),
])


def vehicle_type_data(path: Path, fleet_year: int) -> pd.DataFrame:
    """1.x's get_vehicle_type_data: the file, each type's age as text and its name body_age_fuel."""
    data = pd.read_csv(path, comment="#")
    data["age"] = (1 + fleet_year - data["vehicle_year"]).astype(str)
    data["vehicle_type"] = data[["body_type", "age", "fuel_type"]].astype(str).agg("_".join, axis=1)
    return data


def make_vehicles(household_ids, auto_ownership) -> pd.DataFrame:
    """1.x's vehicles table: one row per household car, in household order."""
    households = pd.DataFrame({"auto_ownership": np.asarray(auto_ownership)},
                              index=pd.Index(np.asarray(household_ids), name="household_id"))
    vehicles = households.loc[households.index.repeat(households["auto_ownership"])]
    vehicles = vehicles.reset_index()[["household_id"]]
    vehicles["vehicle_num"] = vehicles.groupby("household_id").cumcount() + 1
    vehicles["vehicle_id"] = vehicles.household_id * 10 + vehicles.vehicle_num
    return vehicles.set_index("vehicle_id")


def model_alternatives(cats: dict, data: pd.DataFrame | None, require_all: bool):
    """1.x's construct_model_alternatives: (alts_wide, alts_long)."""
    alts_long = pd.DataFrame(list(itertools.product(*cats.values())), columns=list(cats)).astype(str)
    alts_wide = pd.concat([pd.get_dummies(alts_long), alts_long], axis=1)
    if data is not None:
        alts_wide = pd.merge(alts_wide, data, how="left", on=["body_type", "fuel_type", "age"], indicator=True)
        missing = alts_wide.loc[alts_wide._merge == "left_only", ["body_type", "fuel_type", "age"]]
        if require_all and len(missing):
            raise ValueError(f"{STEP}: no vehicle type data for alternatives {missing.head().to_dict('records')}")
        alts_wide = alts_wide[alts_wide._merge != "left_only"]
        alts_long = alts_long.set_index(["body_type", "age", "fuel_type"])
        alts_long = alts_long[alts_long.index.isin(alts_wide.set_index(["body_type", "age", "fuel_type"]).index)]
        alts_long = alts_long.reset_index()
        alts_long.index = alts_wide.index
        alts_wide = alts_wide.drop(columns="_merge")
    alts_wide["age"] = alts_wide["age"].astype(int)
    return alts_wide, alts_long


def vehicle_type_choice(configs_dirs: Sequence[str | Path], settings_file: str = "vehicle_type_choice.yaml",
                        max_rows: int = 2_000_000) -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    unsupported = []
    if settings.get("SIMULATION_TYPE", "interaction_simulate") != "interaction_simulate":
        unsupported.append(f"SIMULATION_TYPE {settings['SIMULATION_TYPE']}")
    for key in ("PROBS_SPEC", "COLS_TO_INCLUDE_IN_CHOOSER_TABLE", "annotate_persons", "annotate_vehicles"):
        if settings.get(key):
            unsupported.append(key)
    cats = settings.get("combinatorial_alts")
    if not cats or set(cats) != {"body_type", "age", "fuel_type"}:
        unsupported.append("combinatorial_alts other than body_type, age and fuel_type")
    if unsupported:
        raise NotImplementedError(f"{settings_file}: not supported yet: {', '.join(unsupported)}")
    if "FLEET_YEAR" not in settings:
        raise ValueError(f"{settings_file}: FLEET_YEAR is required")
    shift = not top.get("skip_failed_choices", True)
    data = None
    if settings.get("VEHICLE_TYPE_DATA_FILE"):
        data = vehicle_type_data(find_config_file(configs_dirs, settings["VEHICLE_TYPE_DATA_FILE"]),
                                 int(settings["FLEET_YEAR"]))
    alts_wide, alts_long = model_alternatives(cats, data, bool(settings.get("REQUIRE_DATA_FOR_ALL_ALTS")))
    type_cat = pd.CategoricalDtype(sorted(set(alts_wide["vehicle_type"])), ordered=False)
    # each alternative's name, as 1.x joins its long form's values
    alt_names = alts_long[alts_long.columns].astype(str).agg("_".join, axis=1).to_numpy()

    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    alts_spec, _ = annotate.load_preprocessor(configs_dirs, settings.get("alts_preprocessor"), constants, top, STEP,
                                              "alts_preprocessor")
    if alts_spec is not None:  # 1.x: once, on the alternatives
        bound = alts_spec.bind(set(alts_wide.columns), {})
        if bound.n_random or bound.skim_uses() or bound.tables_used():
            raise NotImplementedError(f"{STEP}: alts_preprocessor with random draws, skims or tables")
        c = {k: np.asarray(plain(alts_wide[k].to_numpy())) for k in bound.columns_used() - {INDEX}}
        c[INDEX] = alts_wide.index.to_numpy()
        with np.errstate(all="ignore"):
            v = bound.function(c, None, len(alts_wide), None, None, {})
        for target in bound.targets:
            alts_wide[target] = annotate._update(alts_wide[target].to_numpy() if target in alts_wide else None,
                                                 np.asarray(v[target]) if np.ndim(v[target])
                                                 else np.full(len(alts_wide), v[target]))
    alt_cols = list(settings.get("COLS_TO_INCLUDE_IN_ALTS_TABLE") or alts_wide.columns)
    alt_values = {c: np.asarray(plain(alts_wide[c].to_numpy())) for c in alt_cols}
    n_alts = len(alts_wide)

    model = load_interaction_model(configs_dirs, settings["SPEC"], settings["COEFFICIENTS"], constants,
                                   name=STEP)
    terms_fn, coefs, source = model.utility_terms()
    pre_spec, pre_tables = annotate.load_preprocessor(configs_dirs, settings.get("preprocessor"), constants, top,
                                                      STEP, "preprocessor")
    annotations = annotate.legacy_annotations(configs_dirs, settings, top, STEP)
    keep_cols = list(settings.get("COLS_TO_INCLUDE_IN_VEHICLE_TABLE") or [])
    if keep_cols and data is None:
        raise ValueError(f"{settings_file}: COLS_TO_INCLUDE_IN_VEHICLE_TABLE needs VEHICLE_TYPE_DATA_FILE")
    missing = [c for c in keep_cols if data is not None and c not in data.columns]
    if missing:
        raise ValueError(f"{settings_file}: the vehicle type data lacks {missing}")
    outputs = ["vehicle_type"] + [c for c in keep_cols if c != "vehicle_type"]
    resolved: dict = {}

    def resolve_needs(available):
        resolved["make"] = "vehicles" not in available
        extra: dict[str, set[str]] = {}
        if resolved["make"]:  # 1.x makes the table when a step first asks for it
            if "auto_ownership" not in available.get("households", set()):
                raise MissingInputError("households lack auto_ownership (to make the vehicles table)")
            extra["households"] = {"auto_ownership"}
            available = dict(available, vehicles={"household_id", "vehicle_num"})
        view_cols = VIEW.columns(available)
        if "vehicle_num" not in available.get("vehicles", set()):
            raise MissingInputError("vehicles lack vehicle_num")
        wanted = {"vehicle_num"}
        targets: set[str] = set()
        bound = None
        if pre_spec is not None:
            bound = pre_spec.bind(view_cols | {OWNED}, {t: available.get(t, set()) for t in pre_tables})
            if bound.n_random or bound.skim_uses():
                raise NotImplementedError(f"{STEP}: preprocessor with random draws or skims")
            targets = set(bound.targets)
            wanted |= bound.columns_used() - {INDEX, OWNED}
            for t, c in bound.tables_used():
                extra.setdefault(t, set()).add(c)
        resolved["pre"] = bound
        for c in model.columns_used():
            if c in alt_values or c in targets or c == OWNED:
                continue
            if c.endswith("_chooser") and c[:-len("_chooser")] in alt_values:
                c = c[:-len("_chooser")]
            if c not in view_cols:
                raise MissingInputError(f"{STEP}: the spec reads '{c}', which is neither a vehicle's "
                                        f"(vehicles_merged), an alternative's nor made by the preprocessor")
            wanted.add(c)
        resolved["view_needs"] = VIEW.resolve(wanted, available)
        made = {"vehicles": set(outputs)}
        bound_ann, ann_needs, _ = annotate.bind(annotations, available, made)  # (available: with vehicles)
        resolved["annotations"] = bound_ann
        needs = {t: set(c) for t, c in resolved["view_needs"].items()}
        for src in (extra, ann_needs):
            for t, c in src.items():
                needs[t] = needs.get(t, set()) | set(c)
        if resolved["make"]:  # made by the step (its columns read once made)
            needs.pop("vehicles", None)
        return {t: sorted(c) for t, c in needs.items()}

    def resolve_provides(available):
        made = "vehicles" not in available
        provides = {"vehicles": (["household_id", "vehicle_num"] if made else []) + list(outputs)}
        for a in annotations:
            for target in a.spec.targets:
                if target not in provides.setdefault(a.table, []):
                    provides[a.table].append(target)
        return provides

    def run(ctx: StepContext):
        vehicles = None
        if resolved["make"]:
            vehicles = make_vehicles(ctx.ids("households"), plain(ctx.column("households", "auto_ownership")))
            ctx.create_table(Table.from_pandas("vehicles", vehicles))
        ids = ctx.ids("vehicles")
        n = len(ids)
        cols = VIEW.gather(ctx, resolved["view_needs"])
        owned = np.full(n, np.nan, dtype=object)  # 1.x: "" as a type category, so missing
        veh_num = np.asarray(cols["vehicle_num"])
        chosen = np.full(n, -1, dtype=np.int64)
        bound = resolved["pre"]
        for k in range(1, int(veh_num.max()) + 1 if n else 1):
            ch = dict(cols)
            if bound is not None:  # 1.x: on every vehicle, before each round
                c = {key: (owned if key == OWNED else ch[key]) for key in bound.columns_used() - {INDEX}}
                c[INDEX] = ids
                with np.errstate(all="ignore"):
                    v = bound.function(c, None, n, TableLookup(ctx), None, {})
                for target in bound.targets:
                    ch[target] = annotate._update(ch.get(target), np.asarray(v[target]))
            ch[OWNED] = owned
            sel = np.flatnonzero(veh_num == k)
            per_batch = max(1, max_rows // n_alts)
            for b in range(0, len(sel), per_batch):
                batch = sel[b:b + per_batch]
                rows = _interaction_rows(ch, batch, alt_values, model.columns_used())
                m = len(batch) * n_alts
                with np.errstate(divide="ignore", invalid="ignore"):
                    utils = ctx.engine.interaction_utilities(FormulaValues(terms_fn, rows, m), coefs, m)
                utils = np.asarray(utils, dtype=np.float64).reshape(len(batch), n_alts)
                probs, bad = ctx.engine.probabilities(utils, shift=shift)
                if bad.any():  # 1.x: skipped with their households, or the step stops
                    ctx.failed_choices(f"{STEP}: {int(bad.sum())} vehicles have no usable probabilities, "
                                       f"e.g. {ids[batch][bad][:5].tolist()}", table="vehicles", ids=ids[batch][bad])
                chosen[batch] = np.where(bad, 0, ctx.engine.choose(probs, ctx.random.uniform(CHANNEL, ids[batch])))
            owned = owned.copy()
            owned[sel] = alt_names[chosen[sel]]
        if (chosen < 0).any():
            raise ValueError(f"{STEP}: vehicles without a vehicle_num from 1 up, e.g. {ids[chosen < 0][:5].tolist()}")
        types = pd.Categorical(alt_names[chosen], dtype=type_cat)
        out = {"vehicle_type": types}
        if keep_cols:  # 1.x: the choices merged with the type data
            d = data.copy()
            d["vehicle_type"] = d["vehicle_type"].astype(type_cat)
            merged = pd.DataFrame({"vehicle_type": types}).merge(d[[*keep_cols, "vehicle_type"]], how="left",
                                                                  on="vehicle_type")
            if len(merged) != n:
                raise ValueError(f"{STEP}: the vehicle type data repeats a vehicle type")
            for c in keep_cols:
                out[c] = merged[c].to_numpy()
        made = {"vehicles": out}
        annotate.run(ctx, resolved["annotations"], made)
        if vehicles is not None:  # the new table, whole
            for c, v in made.pop("vehicles").items():
                vehicles[c] = v
            table = Table.from_pandas("vehicles", vehicles)
            ctx.create_table(table)
            made["vehicles"] = table
        return made

    return Component(
        STEP, run, provides={"vehicles": outputs}, resolve_needs=resolve_needs, resolve_provides=resolve_provides,
        description=f"vehicle types: {n_alts} alternatives (body, age, fuel), one vehicle number at a time",
        info={"generated_source": source, "trace_table": "vehicles"},
    )
