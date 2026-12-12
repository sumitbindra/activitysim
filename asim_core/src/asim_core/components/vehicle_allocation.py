"""
Vehicle allocation: which household vehicle each tour uses, at each
occupancy level (1.x: ``abm/models/vehicle_allocation.py``; SANDAG runs it).

As 1.x: the choosers are the tours (1.x's ``tours_merged``), each with its
household's vehicles by number (``vehicles`` pivoted by ``vehicle_num``:
each column named after a spec alternative, holding the vehicle's type,
missing where the household has no such vehicle; the last alternative,
``non_hh_veh``, ""), its skim periods (``out_period`` from ``start``,
``in_period`` from ``end``) and the preprocessor's columns, which can look
up skims from the home zone to the destination (``odt_skims``, in the
outbound period) and back (``dot_skims``, inbound). The model runs once per
``OCCUPANCY_LEVELS`` value (the formulas' ``occup``), each run with its own
random draw per tour, and writes ``vehicle_occup_<level>``: the chosen
vehicle's type, or ``non_hh_veh``, as a category of the vehicle types and
``non_hh_veh``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, MissingInputError, StepContext
from ..logit import FormulaValues
from ..skims import time_periods_from_settings
from ..spec.legacy import load_choice_model, load_global_constants, load_top_settings, read_settings
from ..spec.translate import INDEX
from . import annotate
from .simple_choice import TOURS_MERGED
from .runtime import TableLookup, plain
from .tour_mode_choice import SkimLookup

STEP = "vehicle_allocation"
NON_HH = "non_hh_veh"
WRAPPERS = {"odt_skims": ("orig", "dest", "out_period"), "dot_skims": ("dest", "orig", "in_period")}
TOUR_COLUMNS = ["household_id", "home_zone_id", "destination", "start", "end"]


def vehicle_allocation(configs_dirs: Sequence[str | Path], settings_file: str = "vehicle_allocation.yaml") -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    for key in ("annotate_tours", "annotate_persons", "annotate_households"):
        if settings.get(key):
            raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
    levels = list(settings.get("OCCUPANCY_LEVELS") or [1])  # 1.x's default
    shift = not top.get("skip_failed_choices", True)
    periods = time_periods_from_settings(configs_dirs)
    models = [load_choice_model(configs_dirs, settings_file, name=f"{STEP}_{occ}", handled=["preprocessor"],
                                extra_constants={"occup": occ}) for occ in levels]
    alts = list(models[0].alternatives)
    if alts[-1] != NON_HH:
        raise ValueError(f"{settings_file}: the spec's last alternative must be {NON_HH} (as 1.x requires)")
    veh_cols = alts[:-1]  # vehicle number k's column is the k-th alternative
    compiled = []
    for d in models:
        coef = d.coefficient_matrix()
        keep = ~(coef == 0).all(axis=1)  # 1.x drops terms whose coefficients are all zero
        fn, source = d.utility_function(keep)
        nests = d.nest_tree()
        compiled.append((d, fn, coef[keep], nests, source, d.columns_used(keep)))
    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    pre_spec, pre_tables = annotate.load_preprocessor(configs_dirs, settings.get("preprocessor"), constants, top,
                                                      STEP, "preprocessor", skim_accessors=list(WRAPPERS))
    outputs = [f"vehicle_occup_{occ}" for occ in levels]
    made_cols = set(alts) | {"out_period", "in_period"}
    resolved: dict = {}

    def resolve_needs(available):
        if "vehicles" not in available or not {"household_id", "vehicle_num", "vehicle_type"} <= available["vehicles"]:
            raise MissingInputError("vehicles (household_id, vehicle_num, vehicle_type) are needed")
        view_cols = TOURS_MERGED.columns(available)
        missing = [c for c in TOUR_COLUMNS if c not in view_cols]
        if missing:
            raise MissingInputError(f"tours_merged lacks {missing}")
        wanted = set(TOUR_COLUMNS)
        needs: dict[str, set[str]] = {"vehicles": {"household_id", "vehicle_num", "vehicle_type"}}
        targets: set[str] = set()
        bound = None
        if pre_spec is not None:
            bound = pre_spec.bind(view_cols | made_cols, {t: available.get(t, set()) for t in pre_tables})
            if bound.n_random:
                raise NotImplementedError(f"{STEP}: preprocessor with random draws")
            targets = set(bound.targets)
            wanted |= bound.columns_used() - {INDEX} - made_cols
            for t, c in bound.tables_used():
                needs.setdefault(t, set()).add(c)
            skims = set()
            for accessor, key, how in bound.skim_uses():
                if accessor not in WRAPPERS or how != "get":
                    raise NotImplementedError(f"{STEP}: preprocessor skims other than odt_skims[...] and dot_skims[...]")
                skims |= {f"{key}__{label}" for label in periods.unique_labels}
            if skims:
                needs[SKIMS] = skims
        resolved["pre"] = bound
        for d, _, _, _, _, used in compiled:
            for c in used - targets - made_cols - {INDEX}:
                if c not in view_cols:
                    raise MissingInputError(f"{STEP}: the spec reads '{c}', which the tours (tours_merged) lack")
                wanted.add(c)
        resolved["view_needs"] = TOURS_MERGED.resolve(wanted, available)
        for t, c in resolved["view_needs"].items():
            needs[t] = needs.get(t, set()) | set(c)
        return {t: sorted(c) for t, c in needs.items()}

    def run(ctx: StepContext):
        ids = ctx.ids("tours")
        n = len(ids)
        cols = dict(TOURS_MERGED.gather(ctx, resolved["view_needs"]))
        vehicles = ctx.table_frame("vehicles")[["household_id", "vehicle_num", "vehicle_type"]]
        # 1.x: the vehicles side by side, a household per row, then merged onto the tours
        wide = vehicles.pivot_table(index="household_id", columns="vehicle_num", values="vehicle_type",
                                    aggfunc=lambda x: "".join(x))
        wide = wide.rename(columns={k: veh_cols[k - 1] for k in range(1, len(veh_cols) + 1)})
        for c in veh_cols:
            if c not in wide.columns:
                wide[c] = ""
        wide[NON_HH] = ""
        on_tours = wide.reindex(np.asarray(cols["household_id"]))
        for c in alts:
            cols[c] = on_tours[c].to_numpy()
        cols["out_period"] = periods.labels_for(np.asarray(cols["start"]))
        cols["in_period"] = periods.labels_for(np.asarray(cols["end"]))
        bound = resolved["pre"]
        if bound is not None and n:
            skims = SkimLookup(ctx, periods, ctx.skim_positions(np.asarray(cols["home_zone_id"])),
                               ctx.skim_positions(np.asarray(cols["destination"])),
                               {"out_period": cols["out_period"], "in_period": cols["in_period"]},
                               wrappers=WRAPPERS)
            c = {k: np.asarray(plain(cols[k])) for k in bound.columns_used() - {INDEX}}
            c[INDEX] = ids
            with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
                v = bound.function(c, skims, n, TableLookup(ctx), None, {})
            for target in bound.targets:
                cols[target] = annotate._update(cols.get(target), np.asarray(v[target]))
        types = vehicles["vehicle_type"]
        categories = list(types.cat.categories) if isinstance(types.dtype, pd.CategoricalDtype) \
            else sorted(set(types.dropna()))
        if NON_HH not in categories:
            categories.append(NON_HH)
        out = {}
        for occ, name, (d, fn, coef, nests, _, _) in zip(levels, outputs, compiled):
            with np.errstate(divide="ignore", invalid="ignore"):
                utils = ctx.engine.utilities(FormulaValues(fn, cols), coef, n)
            if nests is None:
                probs, bad = ctx.engine.probabilities(utils, shift=shift)
            else:
                probs, bad, _ = ctx.engine.nested_probabilities(utils, d.alternatives, nests)
            if bad.any():  # 1.x: skipped with their households, or the step stops
                ctx.failed_choices(f"{STEP}: {int(bad.sum())} tours have no usable probabilities (occupancy {occ}), "
                                   f"e.g. {ids[bad][:5].tolist()}", table="tours", ids=ids[bad])
            choices = ctx.engine.choose(probs, ctx.random.uniform("tours", ids))
            chosen = np.full(n, np.nan, dtype=object)
            for j, alt in enumerate(veh_cols):  # the vehicle in the chosen alternative's column
                sel = choices == j
                chosen[sel] = np.asarray(cols[alt], dtype=object)[sel]
            chosen[choices == len(alts) - 1] = NON_HH
            out[name] = pd.Categorical(chosen, categories=categories)
        return {"tours": out}

    return Component(
        STEP, run, provides={"tours": outputs}, resolve_needs=resolve_needs,
        description=f"vehicle allocation: {len(alts)} alternatives, occupancy levels {levels}",
        info={"generated_source": "\n\n".join(m[4] for m in compiled), "trace_table": "tours"},
    )
