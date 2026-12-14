"""
Joint tour frequency and composition: how many joint tours each household
makes, of which purposes and party types, in one choice (1.x:
``abm/models/joint_tour_frequency_composition.py``; SANDAG runs it).

As 1.x:

* the choosers are 1.x's ``households_merged`` (each household with its
  home zone's land use and accessibility) with ``participates_in_jtf_model``;
  the preprocessor (DF households) runs on them, with their persons' free
  time together (``hh_time_window_overlap``) and ``persons_merged``;
* the alternatives are ``joint_tour_frequency_composition_alternatives.csv``
  (up to two tours: their purposes and party types as codes), with
  ``ALTS_PREPROCESSOR``'s columns; an interaction choice, one draw per
  household on the households' stream;
* each chosen tour becomes a joint tour (``ALTS_TABLE_STRUCTURE`` maps the
  codes to tour types and compositions; code 0 is no tour), given to the
  household's first person (``PNUM == 1``) and starting from home, with
  1.x's tour IDs, added after the existing tours; the tours keep 1.x's
  ``tour_id_temp`` (the tour's place among the households' possible tours);
* the households table becomes 1.x's ``households_merged``: every household
  gets its home zone's land use and accessibility columns (1.x writes the
  merged table back, finding 27), with ``joint_tour_frequency_composition``
  (0 for households not in the model, as the smallest integer type that
  holds the choices) and ``num_hh_joint_tours``.
"""

from __future__ import annotations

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
from .auto_ownership import VIEW as HOUSEHOLDS_MERGED
from .non_mandatory_tour_frequency import _interaction_rows
from .runtime import TableLookup, plain
from .tours import canonical_tour_channels, extend_table, set_tour_index

STEP = "joint_tour_frequency_composition"
OUTPUT = "joint_tour_frequency_composition"
FILTER = "participates_in_jtf_model"
COMPOSITIONS = ["adults", "children", "mixed"]  # 1.x's category order
TOUR_CATEGORIES = ["mandatory", "joint", "non_mandatory", "atwork"]
PERSON_COLUMNS = ["household_id", "home_zone_id"]


def create_joint_tours(tour_counts: pd.DataFrame, structure: dict, parent_col: str = "household_id"
                       ) -> pd.DataFrame:
    """1.x's create_joint_tours: a row per chosen tour, its type and composition from the codes."""
    purpose, composition = structure.get("PURPOSE") or {}, structure.get("COMPOSITION") or {}
    tours_purp = tour_counts[list(purpose.get("COLUMNS") or [])].stack().reset_index()
    tours_purp.columns = [parent_col, "tour_id_temp", "tour_type"]
    tours_purp["tour_id_temp"] = range(1, 1 + len(tours_purp))
    tours_purp["tour_type"] = tours_purp["tour_type"].map(purpose.get("VALUE_MAP") or {})
    tours_comp = tour_counts[list(composition.get("COLUMNS") or [])].stack().reset_index()
    tours_comp.columns = [parent_col, "tour_id_temp", "composition"]
    tours_comp["tour_id_temp"] = range(1, 1 + len(tours_comp))
    tours_comp["composition"] = tours_comp["composition"].map(composition.get("VALUE_MAP") or {})
    tours_comp["composition"] = tours_comp["composition"].astype(pd.CategoricalDtype(COMPOSITIONS, ordered=False))
    tours = pd.merge(tours_purp, tours_comp, how="left", on=[parent_col, "tour_id_temp"])
    tours = tours[tours.tour_type.notnull()]
    grouped = tours.groupby([parent_col, "tour_type"], observed=False)
    tours["tour_type_num"] = grouped.cumcount() + 1
    tours["tour_type_count"] = tours["tour_type_num"] + grouped.cumcount(ascending=False)
    grouped = tours.groupby(parent_col)
    tours["tour_num"] = grouped.cumcount() + 1
    tours["tour_count"] = tours["tour_num"] + grouped.cumcount(ascending=False)
    tours["tour_category"] = pd.Series("joint", index=tours.index).astype(
        pd.CategoricalDtype(TOUR_CATEGORIES, ordered=False))
    tours["number_of_participants"] = 1
    tours = tours.reset_index(drop=True)
    for c in ("tour_count", "tour_num", "tour_type_num", "tour_type_count", "number_of_participants"):
        tours[c] = tours[c].astype("int8")
    tours["tour_type"] = tours["tour_type"].astype("category")
    return tours


def joint_tour_frequency_composition(configs_dirs: Sequence[str | Path],
                                     settings_file: str = "joint_tour_frequency_composition.yaml",
                                     max_rows: int = 2_000_000) -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    for key in ("annotate_households", "annotate_persons", "annotate_tours"):
        if settings.get(key):
            raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
    if settings.get("LOGIT_TYPE", "MNL") != "MNL":
        raise NotImplementedError(f"{settings_file}: LOGIT_TYPE {settings['LOGIT_TYPE']}")
    shift = not top.get("skip_failed_choices", True)
    structure = settings.get("ALTS_TABLE_STRUCTURE") or {}
    alts = pd.read_csv(find_config_file(configs_dirs, "joint_tour_frequency_composition_alternatives.csv"),
                       comment="#").set_index("alt")
    channels = canonical_tour_channels(configs_dirs, top.get("models"))
    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})

    alts_pre, _ = annotate.load_preprocessor(configs_dirs, settings.get("ALTS_PREPROCESSOR"), constants, top, STEP,
                                             "alts_preprocessor")
    alt_table = alts.copy()
    if alts_pre is not None:  # 1.x: once, on the alternatives
        bound = alts_pre.bind(set(alt_table.columns), {})
        if bound.n_random or bound.skim_uses() or bound.tables_used():
            raise NotImplementedError(f"{STEP}: ALTS_PREPROCESSOR with random draws, skims or tables")
        c = {k: alt_table[k].to_numpy() for k in bound.columns_used() - {INDEX}}
        c[INDEX] = alt_table.index.to_numpy()
        with np.errstate(all="ignore"):
            v = bound.function(c, None, len(alt_table), None, None, {})
        for target in bound.targets:
            alt_table[target] = annotate._update(alt_table[target].to_numpy() if target in alt_table else None,
                                                 np.asarray(v[target]))
    alt_values = {c: alt_table[c].to_numpy() for c in alt_table.columns}
    n_alts = len(alt_table)

    model = load_interaction_model(configs_dirs, settings["SPEC"], settings["COEFFICIENTS"], constants, name=STEP)
    terms_fn, coefs, source = model.utility_terms()
    pre = settings.get("preprocessor")
    if pre:  # 1.x also gives the preprocessor the households' persons and their time windows
        pre = dict(pre)
        pre["TABLES"] = list(pre.get("TABLES") or []) + ["persons", "person_windows"]
    pre_spec, pre_tables = annotate.load_preprocessor(configs_dirs, pre, constants, top, STEP, "preprocessor")
    resolved: dict = {}

    def merged_columns(available):
        """1.x's households_merged: the households' columns, then land use's and accessibility's others."""
        hh = list(available["households"])
        added = []
        for t in ("land_use", "accessibility"):
            added += [c for c in available.get(t, []) if c not in hh and c not in added]
        return added

    def resolve_needs(available):
        view_cols = HOUSEHOLDS_MERGED.columns(available)
        if FILTER not in available.get("households", set()):
            raise MissingInputError(f"households lack {FILTER}")
        missing = [c for c in PERSON_COLUMNS if c not in available.get("persons", set())]
        if missing:
            raise MissingInputError(f"persons lack {missing}")
        wanted = {FILTER, "home_zone_id"}
        needs: dict[str, set[str]] = {"persons": set(PERSON_COLUMNS)}
        targets: set[str] = set()
        bound = None
        if pre_spec is not None:
            from .simple_choice import table_columns, table_needs

            bound = pre_spec.bind(view_cols, table_columns(pre_tables, available))
            if bound.n_random or bound.skim_uses():
                raise NotImplementedError(f"{STEP}: preprocessor with random draws or skims")
            targets = set(bound.targets)
            wanted |= bound.columns_used() - {INDEX}
            for t, c in table_needs(bound.tables_used(), available).items():
                needs.setdefault(t, set()).update(c)
        resolved["pre"] = bound
        for c in model.columns_used():
            if c in alt_values or c in targets:
                continue
            if c.endswith("_chooser") and c[:-len("_chooser")] in alt_values:
                c = c[:-len("_chooser")]
            if c not in view_cols:
                raise MissingInputError(f"{STEP}: the spec reads '{c}', which is neither the households' "
                                        f"(households_merged), an alternative's nor made by the preprocessor")
            wanted.add(c)
        resolved["added"] = added = merged_columns(available)
        resolved["view_needs"] = HOUSEHOLDS_MERGED.resolve(wanted | set(added), available)
        for t, c in resolved["view_needs"].items():
            needs[t] = needs.get(t, set()) | set(c)
        point = "PNUM" if "PNUM" in available.get("persons", set()) else None
        if point:
            needs["persons"].add(point)
        resolved["point"] = point
        if "tours" in available:
            needs["tours"] = set(available["tours"])  # added to, as 1.x
        return {t: sorted(c) for t, c in needs.items()}

    def resolve_provides(available):
        tours = list(available.get("tours", []))
        new = ["household_id", "tour_id_temp", "tour_type", "composition", "tour_type_num", "tour_type_count",
               "tour_num", "tour_count", "tour_category", "number_of_participants", "person_id", "origin"]
        return {"households": merged_columns(available) + [OUTPUT, "num_hh_joint_tours"],
                "tours": tours + [c for c in new if c not in tours]}

    def run(ctx: StepContext):
        hh_ids = ctx.ids("households")
        cols = HOUSEHOLDS_MERGED.gather(ctx, resolved["view_needs"])
        rows = np.flatnonzero(np.asarray(plain(cols[FILTER])).astype(bool))
        ids = hh_ids[rows]
        ch = {c: (np.asarray(v)[rows] if np.ndim(v) else v) for c, v in cols.items()}
        bound = resolved["pre"]
        if bound is not None and len(ids):
            c = {k: np.asarray(plain(ch[k])) for k in bound.columns_used() - {INDEX}}
            c[INDEX] = ids
            with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
                v = bound.function(c, None, len(ids), TableLookup(ctx), None, {})
            for target in bound.targets:
                ch[target] = annotate._update(ch.get(target), np.asarray(v[target]))
        chosen = np.full(len(ids), -1, dtype=np.int64)
        per_batch = max(1, max_rows // n_alts)
        for b in range(0, len(ids), per_batch):
            batch = np.arange(b, min(b + per_batch, len(ids)))
            inter = _interaction_rows(ch, batch, alt_values, model.columns_used())
            m = len(batch) * n_alts
            with np.errstate(divide="ignore", invalid="ignore"):
                utils = ctx.engine.interaction_utilities(FormulaValues(terms_fn, inter, m), coefs, m)
            utils = np.asarray(utils, dtype=np.float64).reshape(len(batch), n_alts)
            probs, bad = ctx.engine.probabilities(utils, shift=shift)
            if bad.any():  # 1.x: skipped with their households, or the step stops
                ctx.failed_choices(f"{STEP}: {int(bad.sum())} households have no usable probabilities, "
                                   f"e.g. {ids[batch][bad][:5].tolist()}", household_ids=ids[batch][bad])
            chosen[batch] = np.where(bad, 0, ctx.engine.choose(probs, ctx.random.uniform("households", ids[batch])))
        choices = pd.Series(alt_table.index.to_numpy()[chosen], index=pd.Index(ids, name="household_id"))

        # the point person: PNUM 1, or the lowest person ID, of each household in the model
        persons = pd.DataFrame({c: np.asarray(ctx.column("persons", c)) for c in PERSON_COLUMNS
                                + ([resolved["point"]] if resolved["point"] else [])},
                               index=pd.Index(ctx.ids("persons"), name="person_id"))
        persons = persons[persons.household_id.isin(choices.index)]
        if resolved["point"]:
            point = persons.loc[persons.PNUM == 1]
        else:
            point = persons.sort_index().groupby("household_id", as_index=False).first()
        point = point.assign(person_id=point.index).set_index("household_id")[["person_id", "home_zone_id"]]

        counts = alts.loc[choices.to_numpy()]
        counts.index = choices.index
        tours = create_joint_tours(counts, structure)
        tours["person_id"] = point.person_id.reindex(tours.household_id).to_numpy()
        tours["origin"] = point.home_zone_id.reindex(tours.household_id).to_numpy()
        tours = set_tour_index(tours, channels, is_joint=True)
        old = ctx.table_frame("tours") if ctx.has("tours") else None
        all_tours = extend_table(old, tours)
        tours_table = Table.from_pandas("tours", all_tours)
        ctx.create_table(tours_table)

        # 1.x writes households_merged back: land use's columns, then accessibility's, in their tables' order
        added = set(resolved["added"])
        order = [c for t in ("land_use", "accessibility") if ctx.has(t) for c in ctx.column_names(t) if c in added]
        out = {c: cols[c] for c in dict.fromkeys(order)}
        out[OUTPUT] = pd.to_numeric(choices.reindex(hh_ids).fillna(0), downcast="integer").to_numpy()
        out["num_hh_joint_tours"] = (tours.groupby("household_id").size().reindex(hh_ids).fillna(0)
                                     .astype(np.int8).to_numpy())
        return {"households": out, "tours": tours_table}

    return Component(
        STEP, run, provides={"households": [OUTPUT, "num_hh_joint_tours"]}, resolve_needs=resolve_needs,
        resolve_provides=resolve_provides,
        description=f"joint tour frequency and composition: {n_alts} alternatives; the joint tours",
        info={"generated_source": source, "trace_table": "households", "tour_channels": channels},
    )
