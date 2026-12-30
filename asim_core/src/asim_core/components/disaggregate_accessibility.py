"""
Disaggregate accessibility (1.x: ``abm/models/disaggregate_accessibility.py``;
SANDAG runs it): a made-up population (the "proto" population) in every
zone, whose destination choice logsums become accessibility measures for
the real persons (initialize_households joins them on).

``initialize_proto_population``, as 1.x:

* the land use is read and annotated first (1.x calls initialize_landuse);
* ``CREATE_TABLES`` give the proto households, persons and tours: every
  combination of each table's ``VARIABLES`` (the households' also every
  origin zone: all zones when ``ORIGIN_SAMPLE_SIZE`` is 0 or more than the
  zones with ``ORIGIN_WEIGHTING_COLUMN``, else 1.x's default sample of them,
  ``origin_sample``), its ``mapped_fields`` added; every household gets every person combination,
  tours join persons by ``JOIN_ON`` (1.x's ``filter_rows`` has no effect:
  finding 28);
* or, with ``FROM_TEMPLATES``, ``CREATE_TABLES`` name template files of
  households, persons and tours, copied to every origin zone with new IDs
  (the zone's number, then the template's IDs, zero-padded), as 1.x's
  ``expand_template_zones``;
* ``ORIGIN_SAMPLE_SIZE`` and ``DESTINATION_SAMPLE_SIZE`` between 0 and 1
  are that share of the land use's zones, rounded (Python's ``round``), as
  1.x reads them;
* ``annotate_proto_tables`` annotate them, in order, each spec's formulas
  renamed for the proto tables as 1.x does (``persons`` -> ``proto_persons``
  ..., plain text replacement, root by root);
* ``proto_persons_merged``: the persons with their household's other
  columns and their zone's land use;
* the shadow pricing models' size tables (``<selector>_destination_size``),
  unscaled.

``compute_disaggregate_accessibility`` (see its docstring): the proto
population's destination choice logsums from workplace location, school
location and non-mandatory tour destination, run as those steps but without
the choice, then combined into ``proto_disaggregate_accessibility``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import replace
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, MissingInputError, StepContext
from ..spec.legacy import find_config_file, load_assignment_spec, load_global_constants, load_top_settings, read_settings
from ..spec.translate import INDEX
from ..store import Table
from . import annotate
from .initialize import initialize_landuse
from .runtime import plain
from .simple_choice import ChooserView
from .tour_destination import _choose, _logsums, _presample, _sample, _size_terms

SETTINGS = "disaggregate_accessibility.yaml"
DEFAULT_SUFFIXES = {"SUFFIX": "proto_", "ROOTS": ["persons", "households", "tours", "persons_merged", "person_id",
                                                  "household_id", "tour_id"]}
PROTO = ["proto_households", "proto_persons", "proto_tours"]


def named_product(**d):
    """1.x's util.named_product: every combination, the first variable slowest."""
    names = d.keys()
    for res in itertools.product(*d.values()):
        yield dict(zip(names, res))


def sample_size(value, n_zones: int) -> int:
    """1.x's read_disaggregate_accessibility_yaml: an ORIGIN_ or DESTINATION_SAMPLE_SIZE between 0 and 1 is
    that share of the zones (Python's round); otherwise the number given."""
    value = value or 0
    if 0 < value < 1:
        return round(value * n_zones)
    return int(value)


def _params(settings: dict, zone_ids: dict) -> dict:
    """1.x's read_table_settings: from templates or from the variables."""
    return _template_params(settings, zone_ids) if settings.get("FROM_TEMPLATES") else _table_params(settings, zone_ids)


def _template_params(settings: dict, zone_ids: dict) -> dict:
    """1.x's read_table_settings from templates: each table's file, its index ``<table less its s>_id``."""
    params = {k.lower(): {"file": v, "index_col": k.lower()[:-1] + "_id"}
              for k, v in (settings.get("CREATE_TABLES") or {}).items()}
    missing = [t for t in PROTO if t not in params]
    if missing:
        raise ValueError(f"{SETTINGS}: CREATE_TABLES lacks {[t.upper() for t in missing]}")
    if "zone_id" not in zone_ids:  # 1.x's expand_template_zones reads the zones as params["zone_id"]
        raise NotImplementedError(f"{SETTINGS}: FROM_TEMPLATES with zone_id_names' index_col other than zone_id")
    params = {**params, **zone_ids}
    params["proto_households"]["zone_col"] = "home_zone_id"
    return params


def read_templates(configs_dirs: Sequence[Path], settings: dict) -> dict[str, pd.DataFrame] | None:
    """With FROM_TEMPLATES, the households, persons and tours templates (CREATE_TABLES' files)."""
    if not settings.get("FROM_TEMPLATES"):
        return None
    params = _template_params(settings, {"zone_id": []})
    return {k: pd.read_csv(find_config_file(configs_dirs, params[k]["file"])) for k in PROTO}


def expand_template_zones(tables: dict[str, pd.DataFrame], zone_ids) -> list[pd.DataFrame]:
    """1.x's ProtoPop.expand_template_zones, ported literally: the templates joined into one table, copied to
    every zone, new IDs (zone, household, person, zero-padded, as numbers), split back into households,
    persons and tours (tours numbered by their row)."""
    if set(tables["proto_households"].proto_household_id).difference(tables["proto_persons"].proto_household_id):
        raise ValueError(f"{SETTINGS}: Unmatched template_household_id in households/persons templates")
    if set(tables["proto_persons"].proto_person_id).difference(tables["proto_tours"].proto_person_id):
        raise ValueError(f"{SETTINGS}: Unmatched template_household_id in persons/tours templates")
    master_template = (tables["proto_households"]
                       .merge(tables["proto_persons"], on="proto_household_id", how="left")
                       .merge(tables["proto_tours"], on=["proto_household_id", "proto_person_id"], how="left")
                       .reset_index(drop=True))
    index_params = {"index": master_template.index, "home_zone_id": zone_ids}
    _expanded = pd.DataFrame(named_product(**index_params)).set_index("index")
    ex_table = _expanded.join(master_template).sort_index().reset_index()
    cols = ["home_zone_id", "proto_household_id", "proto_person_id"]
    col_filler = {x: len(ex_table[x].unique().max().astype(str)) for x in ["proto_household_id", "proto_person_id"]}
    df_ids = ex_table[cols].astype(str)
    for col, fill in col_filler.items():
        df_ids[col] = df_ids[col].str.zfill(fill)
    ex_table["proto_person_id"] = df_ids[cols].apply("".join, axis=1).astype(np.int64)
    ex_table["proto_household_id"] = df_ids[cols[:-1]].apply("".join, axis=1).astype(np.int64)
    col_keys = {k: list(v.columns) for k, v in tables.items()}
    col_keys["proto_households"].append("home_zone_id")
    proto_tables = {k: ex_table[v].drop_duplicates() for k, v in col_keys.items()}
    proto_tables["proto_tours"] = proto_tables["proto_tours"].reset_index().rename(columns={"index": "proto_tour_id"})
    proto_tables["proto_tours"].index += 1
    return [x.copy() for x in proto_tables.values()]


def _table_params(settings: dict, zone_ids) -> dict:
    """1.x's read_table_settings (not from templates)."""
    params = {}
    for name, table in (settings.get("CREATE_TABLES") or {}).items():
        params[name.lower()] = {
            "variables": {k: (v if isinstance(v, list) else [v]) for k, v in (table.get("VARIABLES") or {}).items()},
            "mapped": table.get("mapped_fields") or {},
            "join_on": table.get("JOIN_ON") or {},
            "index_col": table.get("index_col") or "",
            "zone_col": table.get("zone_col"),
            "rename_columns": table.get("rename_columns") or {},
        }
    missing = [t for t in PROTO if t not in params]
    if missing:
        raise ValueError(f"{SETTINGS}: CREATE_TABLES lacks {[t.upper() for t in missing]}")
    params["proto_households"]["variables"] = {**params["proto_households"]["variables"], **zone_ids}
    return params


def _replicates(p: dict) -> pd.DataFrame:
    """1.x's generate_replicates (its filter_rows result is thrown away, so it does nothing)."""
    df = pd.DataFrame(named_product(**p["variables"]))
    for mapped_from, pairs in p["mapped"].items():
        for name, mapped_to in pairs.items():
            df[name] = df[mapped_from].map(mapped_to)
    return df


def create_proto_pop(params: dict, templates: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    """1.x's ProtoPop.create_proto_pop: from the ``templates`` (FROM_TEMPLATES) or from the variables."""
    hhid, perid, tourid = (params[x]["index_col"] or x + "_id" for x in PROTO)
    if templates is not None:
        households, persons, tours = expand_template_zones({k: templates[k] for k in PROTO}, params.get("zone_id"))
        households["household_serial_no"] = households[hhid]
    else:
        households, persons, tours = (_replicates(params[k]) for k in PROTO)
        households[hhid] = households.index + 1
        households["household_serial_no"] = households[hhid]
        rep = (pd.DataFrame(named_product(hhid=households[hhid], index=persons.index))
               .set_index("index").rename(columns={"hhid": hhid}))
        persons = rep.join(persons).sort_values([hhid, "index"]).reset_index(drop=True)
        persons[perid] = persons.index + 1
        tkey, pkey = list(params["proto_tours"]["join_on"].items())[0]
        tours = tours.merge(persons[[pkey, hhid, perid]], left_on=tkey, right_on=pkey)
        tours = tours.sort_values([hhid, perid, tkey]).reset_index(drop=True)
        tours.index = tours.index.set_names([tourid])
        tours.index += 1
        tours = tours.reset_index().drop(columns=[pkey])
    households.set_index(hhid, inplace=True, drop=False)
    persons.set_index(perid, inplace=True, drop=False)
    tours.set_index(tourid, inplace=True, drop=False)
    out = {"proto_households": households, "proto_persons": persons, "proto_tours": tours}
    for name, df in out.items():
        if params[name].get("rename_columns"):
            df.rename(columns=params[name]["rename_columns"], inplace=True)
    return out


def merge_persons(persons: pd.DataFrame, households: pd.DataFrame, land_use: pd.DataFrame, params: dict,
                  zone_index_col: str) -> pd.DataFrame:
    """1.x's ProtoPop.merge_persons: proto_persons_merged."""
    cols_to_use = households.columns.difference(persons.columns)
    merged = persons.join(households[cols_to_use], on=params["proto_households"]["index_col"]).merge(
        land_use, left_on=params["proto_households"]["zone_col"], right_on=zone_index_col)
    merged.set_index(params["proto_persons"]["index_col"], inplace=True, drop=True)
    return merged.sort_index()


def size_table(land_use: pd.DataFrame, size_terms: pd.DataFrame, selector: str) -> pd.DataFrame:
    """1.x's tour_destination_size_terms: each segment's size, a land use dot product."""
    if not land_use.index.is_monotonic_increasing:
        land_use = land_use.sort_index()
    terms = size_terms[size_terms.model_selector == selector].copy()
    del terms["model_selector"]
    df = pd.DataFrame({key: land_use[row.index].dot(row) for key, row in terms.iterrows()}, index=land_use.index)
    df.index.name = land_use.index.name
    return df


def _annotations(configs_dirs, entries, top, step, suffix_roots) -> list:
    """``annotate_proto_tables`` / ``postprocess_proto_tables``: each spec's formulas renamed for the
    proto tables as 1.x does (plain text replacement, root by root)."""
    constants = dict(load_global_constants(configs_dirs))
    out = []
    for a in entries or []:
        spec_settings = a["annotate"]
        spec_file = str(spec_settings["SPEC"])
        tables = list(spec_settings.get("TABLES") or [])
        spec = load_assignment_spec(configs_dirs, spec_file if spec_file.endswith(".csv") else spec_file + ".csv",
                                    constants, skim_accessors=[annotate.SKIM_ACCESSOR],
                                    name=f"{step}_{a['tablename']}_{Path(spec_file).stem}", tables=tables,
                                    settings=top, df_names=[spec_settings.get("DF", a["tablename"])],
                                    suffix_roots=suffix_roots)
        out.append(annotate.Annotation(a["tablename"], spec, tables))
    return out


def _suffix_roots(settings) -> tuple[str, list[str]]:
    suffixes = {**DEFAULT_SUFFIXES, **(settings.get("suffixes") or {})}
    return suffixes["SUFFIX"], list(suffixes["ROOTS"])


def origin_sample(land_use: pd.DataFrame, weight_col: str, n_samples: int, method, seed: int,
                  maz_taz: pd.DataFrame | None = None) -> list:
    """
    1.x's ProtoPop.zone_sampler, ported literally (pandas' seeded samples):
    the origin zones of the proto population. All zones when ``n_samples`` is
    0 or more than the zones with weight; otherwise 1.x's default method,
    weighted by ``weight_col``: for two-zone models (``maz_taz``: the MAZs'
    TAZs) a MAZ in every TAZ while enough samples remain, then a sample of
    TAZs and a MAZ in each, repeated until there are ``n_samples``; for
    one-zone models a sample with replacement. ``seed``: 1.x's
    BASE_RANDOM_SEED plus the number of zones.
    """
    zone_weights = land_use[weight_col].to_frame("weight")
    zone_weights = zone_weights[zone_weights.weight != 0]
    if n_samples == 0 or n_samples > len(zone_weights.index):
        n_samples = len(zone_weights.index)
        method = "full"
    if method == "full":
        return sorted(land_use.index)
    if method:
        raise NotImplementedError(f"{SETTINGS}: ORIGIN_SAMPLE_METHOD {method} is not supported yet")
    if maz_taz is not None:
        maz_candidates = zone_weights.merge(maz_taz, left_index=True, right_on="MAZ")
        taz_candidates = maz_candidates.groupby("TAZ").sum().drop(columns="MAZ")
        n_samples_remaining = n_samples
        maz_sample_idx: list = []
        while len(maz_candidates.index) > 0 and n_samples_remaining > 0:
            if n_samples_remaining >= len(maz_candidates.groupby("TAZ").size()):
                maz_sample_idx += list(maz_candidates.groupby("TAZ")
                                       .sample(n=1, weights="weight", replace=False, random_state=seed).MAZ)
            else:
                taz_sample_idx = list(taz_candidates.sample(n=n_samples_remaining, weights="weight", replace=False,
                                                            random_state=seed).index)
                maz_candidates = maz_candidates[maz_candidates.TAZ.isin(taz_sample_idx)]
                maz_sample_idx += list(maz_candidates.groupby("TAZ")
                                       .sample(n=1, weights="weight", replace=False, random_state=seed).MAZ)
            maz_candidates = maz_candidates[~maz_candidates.MAZ.isin(maz_sample_idx)]
            taz_candidates = taz_candidates[taz_candidates.index.isin(maz_candidates.TAZ)]
            n_samples_remaining = max(0, n_samples - len(maz_sample_idx))
        sample_idx = maz_sample_idx
    else:
        sample_idx = list(zone_weights.sample(n=n_samples, weights="weight", replace=True, random_state=seed).index)
    return sorted(sample_idx)


def _maz_taz(configs_dirs, data_dirs) -> pd.DataFrame | None:
    """Two-zone models: each MAZ's TAZ, by MAZ, from network_los.yaml's maz file (1.x's maz_taz_df)."""
    from .initialize import _zone_system

    if _zone_system(configs_dirs) != 2:
        return None
    from ..two_zone import maz_table, zone_numbers

    los = read_settings(configs_dirs, "network_los.yaml")
    return maz_table(los, data_dirs, zone_numbers(configs_dirs, data_dirs))


def initialize_proto_population(configs_dirs: Sequence[str | Path], data_dirs: Sequence[str | Path]) -> Component:
    step = "initialize_proto_population"
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = dict(read_settings(configs_dirs, SETTINGS))
    top = load_top_settings(configs_dirs)
    templates = read_templates(configs_dirs, settings)
    suffix_roots = _suffix_roots(settings)
    zone_index_col = (settings.get("zone_id_names") or {}).get("index_col", "zone_id")
    weight_col = settings.get("ORIGIN_WEIGHTING_COLUMN")
    origin_size = settings.get("ORIGIN_SAMPLE_SIZE") or 0
    method = settings.get("ORIGIN_SAMPLE_METHOD")
    if method not in (None, "full"):  # uniform and uniform-taz: unseeded in 1.x; kmeans: scikit-learn
        raise NotImplementedError(f"{SETTINGS}: ORIGIN_SAMPLE_METHOD {method} is not supported yet")
    if not weight_col:
        raise ValueError(f"{SETTINGS}: ORIGIN_WEIGHTING_COLUMN is needed (1.x reads it)")
    base_seed = int(settings.get("BASE_RANDOM_SEED") or 0)
    maz_taz = _maz_taz(configs_dirs, data_dirs)
    annotations = _annotations(configs_dirs, settings.get("annotate_proto_tables"), top, step, suffix_roots)
    sp = read_settings(configs_dirs, "shadow_pricing.yaml")
    size_models = dict(sp.get("shadow_pricing_models") or {})
    size_terms = pd.read_csv(find_config_file(configs_dirs, "destination_choice_size_terms.csv"), comment="#",
                             index_col="segment")
    land = initialize_landuse(configs_dirs, data_dirs)
    resolved: dict = {}

    def dummy_tables(land_columns) -> dict[str, list[str]]:
        """The proto tables' columns: the construction on one zone, then the annotations' targets and the
        merge with the land use (empty), as pandas names them."""
        made = create_proto_pop(_params(settings, {zone_index_col: [0]}), templates)
        cols = {t: list(df.columns) for t, df in made.items()}
        for a in annotations:
            cols[a.table] += [t for t in a.spec.targets if t not in cols[a.table]]
        empty = {t: pd.DataFrame(columns=c) for t, c in cols.items()}
        lu = pd.DataFrame(columns=list(land_columns), index=pd.Index([], name=zone_index_col))
        params = _params(settings, {zone_index_col: [0]})
        empty["proto_households"].index.name = params["proto_households"]["index_col"]
        cols["proto_persons_merged"] = list(merge_persons(empty["proto_persons"], empty["proto_households"], lu,
                                                          params, zone_index_col).columns)
        return cols

    def resolve_needs(available):
        resolved["land_needs"] = land.needs_given(available)
        return resolved["land_needs"]

    def resolve_provides(available):
        out = {t: list(c) for t, c in land.provides_given(available).items()}
        out.update(dummy_tables(out["land_use"]))
        for selector in size_models:
            out[f"{selector}_destination_size"] = [s for s in size_terms.index[size_terms.model_selector == selector]]
        return out

    def run(ctx: StepContext):
        out = dict(land.run(ctx))
        for t in out.values():
            if isinstance(t, Table):
                ctx.create_table(t)
        land_use = out["land_use"].to_pandas()
        n_samples = sample_size(origin_size, len(land_use.index))
        origins = origin_sample(land_use, weight_col, n_samples, method, base_seed + len(land_use.index), maz_taz)
        params = _params(settings, {zone_index_col: origins})
        frames = create_proto_pop(params, templates)
        for t, df in frames.items():
            ctx.create_table(Table.from_pandas(t, df))
        for a in annotations:  # 1.x: in order, each on the tables as the ones before left them
            available = {t: set(df.columns) for t, df in frames.items()}
            available["land_use"] = set(land_use.columns)
            bound, _, _ = annotate.bind([a], available, {})
            made: dict = {}
            annotate.run(ctx, bound, made)
            df = frames[a.table]
            for c, v in made.get(a.table, {}).items():
                df[c] = v
            ctx.create_table(Table.from_pandas(a.table, df))
        frames["proto_persons_merged"] = merge_persons(frames["proto_persons"], frames["proto_households"], land_use,
                                                       params, zone_index_col)
        for t, df in frames.items():
            out[t] = Table.from_pandas(t, df)
        for selector in size_models:
            name = f"{selector}_destination_size"
            out[name] = Table.from_pandas(name, size_table(land_use, size_terms, selector))
        return out

    return Component(
        step, run, resolve_needs=resolve_needs, resolve_provides=resolve_provides, provides={"land_use": []},
        description="the proto population: households, persons and tours in every zone, annotated; size tables",
        info={"trace_table": "proto_households"},
    )



# --- compute_disaggregate_accessibility -------------------------------------------------

PERSON_ID, HOUSEHOLD_ID, TOUR_ID = "proto_person_id", "proto_household_id", "proto_tour_id"  # 1.x hard-codes these
MERGED = "proto_persons_merged"
RESULT = "proto_disaggregate_accessibility"
LOCATION_MODELS = ("workplace_location", "school_location")
TOUR_MODEL = "non_mandatory_tour_destination"
PERSONS_CHANNEL, TOURS_CHANNEL = "proto_persons", "proto_tours"  # 1.x: the choosers' index names' channels
LS_ADDED = {"in_period", "out_period", "duration"}
MODE_CHOICE_LOGSUM = "mode_choice_logsum"


class _Rows:
    """proto_persons_merged's columns at some rows, looked up when asked for (the logsums' chooser columns)."""

    def __init__(self, ctx, positions):
        self.ctx, self.positions, self.columns = ctx, positions, set(ctx.declared(MERGED))

    def __contains__(self, column):
        return column in self.columns

    def __getitem__(self, column):
        return np.asarray(plain(self.ctx.column(MERGED, column)))[self.positions]


def _spec_columns(sample_defs, choice_defs, sample_known, choice_known):
    """The chooser columns and skims a destination model's sample and choice specs read."""
    temps = {t.target for d in [*sample_defs.values(), *choice_defs.values()] for t in d.terms if t.target}
    cols, skims = set(), set()
    for defs, known in ((sample_defs, sample_known), (choice_defs, choice_known)):
        for d in defs.values():
            cols |= d.columns_used() - known
            skims |= {k for _, k, _ in d.skim_uses()}
    return cols - temps, skims


def _size_weights(size_terms: pd.DataFrame, selector: str, segments, what: str):
    terms = size_terms[size_terms.model_selector == selector].drop(columns="model_selector")
    missing = [s for s in segments if s not in terms.index]
    if missing:
        raise ValueError(f"{what}: no size terms for segments {missing}")
    return {seg: terms.loc[seg] for seg in terms.index}, sorted(terms.columns)


def combine_accessibility(logsums: dict[str, pd.DataFrame], persons_merged: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """1.x's compute_disaggregate_accessibility after the models: each model's table named
    ``<model>_accessibility``; non-mandatory tour logsums one column per tour type
    (``<tour_type>_accessibility``), location logsums one column per model, merged by household
    (outer), then onto the proto persons by household (``proto_disaggregate_accessibility``)."""
    logsums = {k + "_accessibility": v for k, v in logsums.items()}
    access_list = []
    for k, df in logsums.items():
        if TOUR_MODEL in k:
            df = pd.pivot(df, index=[HOUSEHOLD_ID, PERSON_ID], columns="tour_type", values="logsums")
            df.columns = ["_".join([str(x), "accessibility"]) for x in df.columns]
            access_list.append(df)
        else:
            access_list.append(df[[HOUSEHOLD_ID, "logsums"]].rename(columns={"logsums": k}))
    if not access_list:
        raise ValueError("compute_disaggregate_accessibility: no model had choosers")
    access_df = reduce(lambda x, y: pd.merge(x, y, on=HOUSEHOLD_ID, how="outer"), access_list)
    access_df = access_df.merge(persons_merged.reset_index(), on=HOUSEHOLD_ID).set_index(PERSON_ID).sort_index()
    logsums[RESULT] = access_df
    return logsums


def compute_disaggregate_accessibility(configs_dirs: Sequence[str | Path], max_rows: int = 1_000_000) -> Component:
    """
    1.x's compute_disaggregate_accessibility: the proto population's logsums from workplace
    location, school location (persons_merged choosers, filtered by each model's
    ``CHOOSER_FILTER_COLUMN_NAME``) and non-mandatory tour destination (the non-mandatory proto
    tours), each as its step (sample, mode choice logsums, the choice spec's logsum over the
    sample) but without the choice (1.x's skip_choice: no random draw), ``SAMPLE_SIZE``
    ``DESTINATION_SAMPLE_SIZE`` and no shadow pricing (the location models' sizes unscaled, as
    initialize_proto_population's size tables). Random draws come from the proto_persons and
    proto_tours streams. Each model's logsums go on the persons_merged rows (non-mandatory: with
    their tour's columns, in the tours' column order; 1.x's order there follows a Python set);
    a model without choosers makes no table (1.x skips it). Then ``proto_disaggregate_accessibility``
    (``combine_accessibility``) and ``postprocess_proto_tables``' annotations.
    """
    from . import location_choice as lc
    from . import tour_destination as td
    from ..spec.model_file import is_model_file

    step = "compute_disaggregate_accessibility"
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = dict(read_settings(configs_dirs, SETTINGS))
    top = load_top_settings(configs_dirs)
    dest_size = settings.get("DESTINATION_SAMPLE_SIZE") or 0
    unsampled = bool(top.get("disable_destination_sampling"))
    if settings.get("compute_settings"):
        raise NotImplementedError(f"{SETTINGS}: compute_settings is not supported yet")
    templates = read_templates(configs_dirs, settings)
    # a share of the zones: worked out in the run
    n_sampled = None if 0 < dest_size < 1 else 0 if unsampled else sample_size(dest_size, 0)

    def sample_with(cfg, n):
        cfg.sampling = replace(cfg.sampling, size=n)

    presample = lc.wants_presampling(configs_dirs)  # two-zone models: sampled by TAZ, then MAZ
    size_terms = pd.read_csv(find_config_file(configs_dirs, "destination_choice_size_terms.csv"), comment="#",
                             index_col="segment")
    for name in (*LOCATION_MODELS, TOUR_MODEL):
        if is_model_file(find_config_file(configs_dirs, f"{name}.yaml")):
            raise NotImplementedError(f"{step}: {name} as a model file is not supported yet")
    locs = {}
    for name in LOCATION_MODELS:
        cfg = lc._load_legacy(configs_dirs, f"{name}.yaml", f"{step}_{name}")
        sample_with(cfg, n_sampled)
        locs[name] = (cfg, *_size_weights(size_terms, cfg.size_selector, cfg.segments, f"{name}.yaml"))
    tcfg = td._load_legacy(configs_dirs, f"{TOUR_MODEL}.yaml", f"{step}_{TOUR_MODEL}")
    sample_with(tcfg, n_sampled)
    tcfg.chooser_id = PERSON_ID  # 1.x sets CHOOSER_ID_COLUMN
    post = _annotations(configs_dirs, settings.get("postprocess_proto_tables"), top, step, _suffix_roots(settings))
    made_tables = {f"{m}_accessibility" for m in (*LOCATION_MODELS, TOUR_MODEL)} | {RESULT}
    for a in post:
        if a.table not in made_tables:
            raise NotImplementedError(f"{SETTINGS}: postprocess_proto_tables on {a.table} (only the tables this "
                                      f"step makes are supported)")
    # the non-mandatory proto tours' types (from the settings: the same in every zone)
    zone_index_col = (settings.get("zone_id_names") or {}).get("index_col", "zone_id")
    proto_tours = create_proto_pop(_params(settings, {zone_index_col: [0]}), templates)["proto_tours"]
    tour_types = sorted(set(proto_tours.loc[proto_tours.tour_category == td.CATEGORY, "tour_type"])
                        & set(tcfg.segments))

    persons_view = ChooserView(MERGED, [])
    tours_view = ChooserView("proto_tours", [(MERGED, PERSON_ID)])
    loc_sample_known = {"size_term", lc.ZONE_KEY} | set(lc.ALT_VALUES)
    resolved: dict = {}

    def predicted(available) -> dict[str, set[str]]:
        pm = set(available[MERGED])
        out = {f"{m}_accessibility": pm | {"logsums"} for m in LOCATION_MODELS}
        out[f"{TOUR_MODEL}_accessibility"] = {PERSON_ID} | pm | set(available["proto_tours"]) | {"logsums"}
        out[RESULT] = ({HOUSEHOLD_ID} | {f"{m}_accessibility" for m in LOCATION_MODELS}
                       | {f"{t}_accessibility" for t in tour_types} | (pm - {PERSON_ID}))
        return out

    def bind_post(available):
        avail = {**available, **predicted(available)}
        return annotate.bind(post, avail, {})

    def resolve_needs(available):
        for t in ("land_use", MERGED, "proto_tours"):
            if t not in available:
                raise MissingInputError(f"needs the {t} table (initialize_proto_population makes the proto tables)")
        pm = set(available[MERGED])
        needs: dict[str, set[str]] = {MERGED: set(pm), "proto_tours": set(available["proto_tours"]),
                                      "land_use": set()}
        skims: set[str] = set()
        bound, views = {}, {}
        for name, (cfg, _, size_cols) in locs.items():
            needs["land_use"] |= set(size_cols)
            sample_cols = {cfg.alt_col, "prob", "pick_count", PERSON_ID}
            cols, s = _spec_columns(cfg.sample_defs, cfg.choice_defs, loc_sample_known,
                                    sample_cols | {MODE_CHOICE_LOGSUM, "size_term"} | set(lc.ALT_VALUES))
            skims |= s
            views[name] = persons_view.resolve(cols | {cfg.orig_col, cfg.filter_col, cfg.segment_col}, available)
            if cfg.model is not None:
                df_cols = sample_cols | LS_ADDED | pm
                for seg in cfg.segments:
                    labels = cfg.model.fixed_period_labels(*cfg.periods_for(cfg.logsum_purpose(seg)))
                    bound[name, seg] = b = cfg.model.bind(df_cols, available, dest=cfg.alt_col, orig=cfg.orig_col,
                                                          period_labels=labels)
                    for t, c in b.tables:
                        needs.setdefault(t, set()).add(c)
                    skims |= b.skims
        sample_cols = {tcfg.alt_col, "prob", "pick_count", PERSON_ID}
        cols, s = _spec_columns(tcfg.sample_defs, tcfg.choice_defs, {"size_term", lc.ZONE_KEY},
                                sample_cols | {MODE_CHOICE_LOGSUM, "size_term"})
        skims |= s
        needs["land_use"] |= set(tcfg.size_columns)
        views[TOUR_MODEL] = tours_view.resolve(cols | {tcfg.orig_col}, available)
        for c in ("tour_category", PERSON_ID, tcfg.segment_col):
            if c and c not in available["proto_tours"]:
                raise MissingInputError(f"proto_tours lack '{c}'")
        if tcfg.model is not None:
            df_cols = sample_cols | LS_ADDED | pm
            for seg in tcfg.segments:
                labels = tcfg.model.fixed_period_labels(*tcfg.periods_for(seg))
                bound[TOUR_MODEL, seg] = b = tcfg.model.bind(df_cols, available, dest=tcfg.alt_col,
                                                             orig=tcfg.orig_col, period_labels=labels)
                for t, c in b.tables:
                    needs.setdefault(t, set()).add(c)
                skims |= b.skims
        for b in bound.values():
            missing = sorted(b.columns - (sample_cols | LS_ADDED | pm) - {INDEX})
            if missing:
                raise MissingInputError(f"{step}: the mode choice logsums read {missing}, which "
                                        f"proto_persons_merged lacks")
        _, post_needs, _ = bind_post(available)
        for t, c in post_needs.items():
            if t not in made_tables:
                needs.setdefault(t, set()).update(c)
        if skims:
            needs[SKIMS] = skims
        resolved.update(bound=bound, views=views)
        return {t: sorted(c) for t, c in needs.items()}

    def resolve_provides(available):
        out = {t: sorted(c) for t, c in predicted(available).items()}
        _, _, adds = bind_post(available)
        for t, c in adds.items():
            out[t] = sorted(set(out[t]) | set(c))
        return out

    def every_zone_at_once(ctx, cfg, kernel, ids, cols, sel, seg, purpose, bound, zone_values, channel):
        """The logsums with destination_kernel, in place of _sample, _logsums and _choose."""
        from ..every_zone.steps import tour_segment

        who = np.asarray(cols[PERSON_ID])[sel]
        merged = _Rows(ctx, ctx.positions(MERGED, who))
        persons = {**{c: merged[c] for c in bound.columns if c in merged}, PERSON_ID: who}
        return tour_segment(kernel, ctx, ids[sel], {k: np.asarray(v)[sel] for k, v in cols.items()}, persons,
                            np.asarray(cols[cfg.orig_col])[sel], zone_values, cfg.choice_fns[seg], cfg.model,
                            bound, purpose, cfg.periods_for(purpose), cfg.alt_col, channel, draw=False)[1]

    def location_logsums(ctx, name, zones, sizes, kernel=None) -> pd.DataFrame | None:
        """1.x's run_location_choice with skip_choice: each chooser's logsum, segment by segment."""
        cfg = locs[name][0]
        ids = ctx.ids(MERGED)
        view = {c: plain(v) for c, v in persons_view.gather(ctx, resolved["views"][name]).items()}
        rows = np.flatnonzero(np.asarray(view[cfg.filter_col]).astype(bool))
        rows = rows[np.argsort(ids[rows], kind="stable")]  # 1.x sorts persons_merged by person
        cols = {c: np.asarray(v)[rows] for c, v in view.items()}
        person_ids = ids[rows]
        cols[PERSON_ID] = person_ids
        seg_values = np.asarray(cols[cfg.segment_col])
        orig_pos = ctx.skim_positions(np.asarray(cols[cfg.orig_col]))
        frames = []
        for seg, seg_id in cfg.segments.items():
            sel = np.flatnonzero(seg_values == seg_id)
            if not len(sel):
                continue  # 1.x skips segments without choosers
            size = sizes[seg]
            alt_zones, alt_size = zones[size > 0], size[size > 0]
            if not len(alt_zones):
                raise ValueError(f"{step}: {name}: no zone has a size for segment '{seg}'")
            if kernel is not None:
                ls = every_zone_at_once(ctx, cfg, kernel, person_ids, cols, sel, seg, cfg.logsum_purpose(seg),
                                        resolved["bound"][name, seg], {"size_term": size, **lc.ALT_VALUES},
                                        PERSONS_CHANNEL)
                frames.append(pd.DataFrame({"logsums": ls}, index=pd.Index(person_ids[sel], name=PERSON_ID)))
                continue
            if presample:
                sample = _presample(ctx, sel, person_ids, cols, np.asarray(cols[cfg.orig_col]), alt_zones, alt_size,
                                    cfg.sample_fns[seg], cfg.sampling, cfg.shift, max_rows,
                                    channel=PERSONS_CHANNEL, step=step, alt_values=lc.ALT_VALUES, all_zones=zones)
            else:
                sample = _sample(ctx, sel, person_ids, cols, orig_pos, alt_zones, alt_size, cfg.sample_fns[seg],
                                 cfg.sampling, cfg.shift, max_rows, channel=PERSONS_CHANNEL, step=step,
                                 alt_values=lc.ALT_VALUES, all_zones=zones)
            if cfg.model is not None:
                purpose = cfg.logsum_purpose(seg)
                sample[MODE_CHOICE_LOGSUM] = _logsums(
                    ctx, cfg.model, resolved["bound"][name, seg], None, purpose, cfg.periods_for(purpose), sample,
                    person_ids, cols, cfg.alt_col, PERSON_ID, channel=PERSONS_CHANNEL,
                    gather=lambda p: _Rows(ctx, ctx.positions(MERGED, p)))
            else:
                sample[MODE_CHOICE_LOGSUM] = np.zeros(len(sample["tour"]))
            _, ls = _choose(ctx, sel, person_ids, cols, orig_pos, sample, pd.Series(alt_size, index=alt_zones),
                            cfg.choice_fns[seg], cfg.shift, max_rows, cfg.alt_col, PERSON_ID,
                            channel=PERSONS_CHANNEL, step=step, alt_values=lc.ALT_VALUES, draw=False)
            frames.append(pd.DataFrame({"logsums": cfg.sampling.logsums(ls)},
                                       index=pd.Index(person_ids[sel], name=PERSON_ID)))
        return pd.concat(frames) if frames else None

    def tour_logsums(ctx, zones, sizes, kernel=None) -> pd.DataFrame | None:
        """1.x's run_tour_destination with skip_choice, for the non-mandatory proto tours."""
        ids = ctx.ids("proto_tours")
        cat = np.asarray(plain(ctx.column("proto_tours", "tour_category")), dtype=object)
        rows = np.flatnonzero(cat == td.CATEGORY)
        rows = rows[np.argsort(ids[rows], kind="stable")]
        view = tours_view.gather(ctx, resolved["views"][TOUR_MODEL])
        cols = {c: np.asarray(plain(v))[rows] for c, v in view.items()}
        for c in (PERSON_ID, tcfg.segment_col):
            if c:
                cols[c] = np.asarray(plain(ctx.column("proto_tours", c)))[rows]
        tour_ids = ids[rows]
        seg_values = np.asarray(cols[tcfg.segment_col]) if tcfg.segment_col else None
        orig_pos = ctx.skim_positions(np.asarray(cols[tcfg.orig_col]))
        frames = []
        for seg in tcfg.segments:
            sel = np.flatnonzero(seg_values == seg) if tcfg.segment_col else np.arange(len(rows))
            if not len(sel):
                continue
            size = sizes[seg]
            alt_zones, alt_size = zones[size > 0], size[size > 0]
            if not len(alt_zones):
                raise ValueError(f"{step}: {TOUR_MODEL}: no zone has a size for segment '{seg}'")
            if kernel is not None:
                ls = every_zone_at_once(ctx, tcfg, kernel, tour_ids, cols, sel, seg, seg,
                                        resolved["bound"][TOUR_MODEL, seg], {"size_term": size}, TOURS_CHANNEL)
                frames.append(pd.DataFrame({"logsums": ls}, index=pd.Index(tour_ids[sel], name=TOUR_ID)))
                continue
            if presample:
                sample = _presample(ctx, sel, tour_ids, cols, np.asarray(cols[tcfg.orig_col]), alt_zones, alt_size,
                                    tcfg.sample_fns[seg], tcfg.sampling, tcfg.shift, max_rows,
                                    channel=TOURS_CHANNEL, step=step, all_zones=zones)
            else:
                sample = _sample(ctx, sel, tour_ids, cols, orig_pos, alt_zones, alt_size, tcfg.sample_fns[seg],
                                 tcfg.sampling, tcfg.shift, max_rows, channel=TOURS_CHANNEL, step=step,
                                 all_zones=zones)
            if tcfg.model is not None:
                sample[MODE_CHOICE_LOGSUM] = _logsums(
                    ctx, tcfg.model, resolved["bound"][TOUR_MODEL, seg], None, seg, tcfg.periods_for(seg), sample,
                    tour_ids, cols, tcfg.alt_col, PERSON_ID, channel=TOURS_CHANNEL,
                    gather=lambda p: _Rows(ctx, ctx.positions(MERGED, p)))
            else:
                sample[MODE_CHOICE_LOGSUM] = np.zeros(len(sample["tour"]), dtype=np.int64)
            _, ls = _choose(ctx, sel, tour_ids, cols, orig_pos, sample, pd.Series(alt_size, index=alt_zones),
                            tcfg.choice_fns[seg], tcfg.shift, max_rows, tcfg.alt_col, PERSON_ID,
                            channel=TOURS_CHANNEL, step=step, draw=False)
            frames.append(pd.DataFrame({"logsums": tcfg.sampling.logsums(ls)},
                                       index=pd.Index(tour_ids[sel], name=TOUR_ID)))
        return pd.concat(frames) if frames else None

    def run(ctx: StepContext):
        if n_sampled is None:  # 1.x: the share of the land use's zones
            n = sample_size(dest_size, len(ctx.ids("land_use")))
            for cfg in [c for c, _, _ in locs.values()] + [tcfg]:
                sample_with(cfg, 0 if unsampled else n)
        for name, cfg in [*((name, c) for name, (c, _, _) in locs.items()), (TOUR_MODEL, tcfg)]:
            cfg.sampling.warn(ctx, f"{name}: ")
        kernel = None
        if tcfg.sampling.kernel:
            if any(c.model is None for c in [tcfg, *(c for c, _, _ in locs.values())]):
                raise ValueError(f"{step}: destination_kernel needs mode choice logsums")
            from ..every_zone import steps as every_zone

            zones = _size_terms(ctx, tcfg.size_weights, tcfg.size_columns)[0]
            kernel = every_zone.Step(ctx, zones, tcfg.sampling, presample)
        persons_merged = ctx.table_frame(MERGED).sort_index()
        logsums: dict[str, pd.DataFrame] = {}
        for name, (_, weights, size_cols) in locs.items():
            zones, sizes = _size_terms(ctx, weights, size_cols)
            ls = location_logsums(ctx, name, zones, sizes, kernel)
            if ls is not None and len(ls.index) > 0:  # 1.x: onto the persons, by person
                logsums[name] = persons_merged.merge(ls[["logsums"]], on=PERSON_ID)
        zones, sizes = _size_terms(ctx, tcfg.size_weights, tcfg.size_columns)
        ls = tour_logsums(ctx, zones, sizes, kernel)
        if kernel is not None:
            kernel.log()
        if ls is not None and len(ls.index) > 0:  # 1.x: onto the tours, then the persons
            tours = ctx.table_frame("proto_tours")
            tours = tours[tours.tour_category == td.CATEGORY]
            with_logsums = tours.merge(ls["logsums"].to_frame(), left_index=True, right_index=True)
            keep = [c for c in with_logsums.columns if c not in set(persons_merged.columns)]
            logsums[TOUR_MODEL] = persons_merged.merge(with_logsums[keep], on=PERSON_ID)
        tables = combine_accessibility(logsums, persons_merged)
        for t, df in tables.items():  # 1.x adds them all, then annotates: the tables' order in the store
            ctx.create_table(Table.from_pandas(t, df))
        for a in post:  # 1.x: in order, each on the table as the ones before left it
            df = tables[a.table]
            ctx.create_table(Table.from_pandas(a.table, df))
            available = {a.table: set(df.columns), **{t: set(ctx.declared(t)) for t in a.tables}}
            bound, _, _ = annotate.bind([a], available, {})
            made: dict = {}
            annotate.run(ctx, bound, made)
            for c, v in made.get(a.table, {}).items():
                df[c] = v
        return {t: Table.from_pandas(t, df) for t, df in tables.items()}

    return Component(
        step, run, resolve_needs=resolve_needs, resolve_provides=resolve_provides,
        provides={RESULT: []},
        optional={**{f"{m}_accessibility": None for m in (*LOCATION_MODELS, TOUR_MODEL)},
                  RESULT: [f"{m}_accessibility" for m in LOCATION_MODELS]},
        description=f"disaggregate accessibility: the proto population's destination logsums "
                    f"({', '.join([*LOCATION_MODELS, TOUR_MODEL])}), "
                    + (f"{n_sampled} sampled zones each" if n_sampled is not None
                       else f"a sample of {dest_size:.0%} of the zones each"),
        info={"trace_table": MERGED, "resolved": resolved},
    )
