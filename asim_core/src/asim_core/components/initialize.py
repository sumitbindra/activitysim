"""
The first two steps of a 1.x model: reading the land use, households and
persons inputs, and annotating them.

``initialize_landuse`` (1.x: ``abm/models/initialize.py``, ``abm/tables/landuse.py``,
``abm/tables/accessibility.py``):

1. read the land use table as 1.x's ``read_input_table`` does (renames, kept
   columns, recodes; asim_core's reader, tested to give 1.x's tables), sorted
   by zone if it isn't;
2. annotate it (``initialize_landuse.yaml``'s ``annotate_tables``);
3. make the empty ``accessibility`` table (its index is the land use's), or read it if
   ``input_table_list`` has it (a table from an earlier run, for a model without ``compute_accessibility``).

``initialize_households`` (``abm/tables/households.py``, ``persons.py``,
``time_windows.py``, ``shadow_pricing.add_size_tables``):

1. read households and persons; sample households as 1.x does
   (``households_sample_size``: NumPy's RandomState seeded with the base seed
   and ``hash32('sample_households')``, ``choice`` without replacement, in the
   order drawn; or the households listed in ``hh_ids``), add ``sample_rate``, keep the persons of the sampled
   households (in file order) and check that every person has a household
   and every household a person;
2. ``households_skipped``: no rows, the households' columns;
3. annotate, in the order of ``initialize_households.yaml`` (1.x: persons,
   households, persons again);
4. ``person_windows``: every person's time windows, all free (one column per
   hour of the departure/duration alternatives, plus one at each end);
5. the size tables of the location models (``<selector>_destination_size``,
   from ``shadow_pricing.yaml``): each zone's size per segment, scaled to the
   sample only with shadow pricing on a full run, as 1.x.

Numbers in CSV files are read as 1.x reads them (pandas' parser) by
default, for results identical to 1.x's; ``csv_reader='exact'`` reads them
correctly rounded instead (1.x findings, #11).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, MissingInputError, StepContext
from ..inputs.reader import InputTable, input_tables_from_settings, read_frame, table_columns, to_pandas
from ..random import hash32
from ..spec.legacy import find_config_file, load_assignment_spec, load_global_constants, load_top_settings, read_settings
from ..store import Table
from . import annotate
from .annotate import Annotation
from .shadow_pricing import full_model_run

logger = logging.getLogger(__name__)


class InitializeError(ValueError):
    pass


CSV_READERS = {"asim1": True, "exact": False}  # -> read_table's like_asim1


def annotations_from_settings(configs_dirs, settings_file: str, step: str) -> list[Annotation]:
    """``annotate_tables`` of an initialize settings file, in its order."""
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    constants = dict(load_global_constants(configs_dirs))
    out = []
    for i, item in enumerate(settings.get("annotate_tables") or []):
        if item.get("column_map"):
            raise NotImplementedError(f"{settings_file}: column_map (renaming in annotate_tables)")
        table, a = item["tablename"], item.get("annotate")
        if not a:
            continue
        spec_file = str(a["SPEC"])
        spec_file = spec_file if spec_file.endswith(".csv") else spec_file + ".csv"
        tables = list(a.get("TABLES") or [])
        spec = load_assignment_spec(configs_dirs, spec_file, constants, skim_accessors=[annotate.SKIM_ACCESSOR],
                                    name=f"{step}_{i}_{table}", tables=tables, settings=top,
                                    df_names=[a.get("DF", table)])
        out.append(Annotation(table, spec, tables))
    return out


def _spec(specs: Sequence[InputTable], name: str) -> InputTable:
    for s in specs:
        if s.tablename == name:
            return s
    raise InitializeError(f"settings.yaml's input_table_list has no '{name}' table")


def _read(specs, names: set[str], data_dirs, csv_reader: str, recode: bool) -> dict[str, pd.DataFrame]:
    """Input tables as 1.x's read_input_table gives them (recodes applied, in table order).
    A table recoded from another (households' zones from land use, whose own TAZs may be recoded from
    land_use_taz) reads that one too."""
    frames, wanted = _read_frames(specs, names, data_dirs, csv_reader, recode)
    return to_pandas(frames, wanted, recode=recode)


def _read_frames(specs, names: set[str], data_dirs, csv_reader: str, recode: bool):
    """The files as read (renamed, kept columns), before recodes and IDs; and their specs."""
    wanted = [s for s in specs if s.tablename in names]
    if recode:
        waiting = list(wanted)
        while waiting:
            for how in (waiting.pop(0).recode_columns or {}).values():
                parent = how.split(".")[0] if how != "zero-based" else None
                if parent and parent not in {w.tablename for w in wanted}:
                    wanted.insert(0, _spec(specs, parent))
                    waiting.append(wanted[0])
    like_asim1 = CSV_READERS[csv_reader]
    return {s.tablename: read_frame(s, data_dirs, like_asim1)[0] for s in wanted}, wanted


def _zero_based(spec: InputTable, recode: bool) -> bool:
    """True if a recode of this table depends on all its rows (zero-based numbering)."""
    return recode and any(how == "zero-based" for how in (spec.recode_columns or {}).values())


def _targets(annotations: Sequence[Annotation], table: str) -> list[str]:
    out: list[str] = []
    for a in annotations:
        if a.table == table:
            out += [t for t in a.spec.targets if t not in out]
    return out


def _columns(base: list[str], annotations, table: str) -> list[str]:
    """A table's columns after annotating: its own, then new annotation targets in order."""
    return list(base) + [c for c in _targets(annotations, table) if c not in base]


def _final(df: pd.DataFrame, name: str, made: dict) -> Table:
    """The table with its annotations: replaced columns in place, new ones appended in order."""
    out = df.copy()
    for col, values in made.items():
        out[col] = values
    return Table.from_pandas(name, out)


def _bind(annotations, own: dict[str, list[str]], available):
    """Bind annotations of tables the step makes (``own``: their columns): what they read
    of other tables, and the bound annotations."""
    bound, needs, _ = annotate.bind(annotations, {**available, **{t: set(c) for t, c in own.items()}}, {})
    return bound, {t: sorted(c) for t, c in needs.items() if t not in own}


def _zone_system(configs_dirs) -> int:
    """network_los.yaml's zone_system (1 if there's no such file)."""
    try:
        return int(read_settings(configs_dirs, "network_los.yaml").get("zone_system", 1))
    except FileNotFoundError:
        return 1


def _in_land_use_order(accessibility: pd.DataFrame, land_use: pd.DataFrame) -> pd.DataFrame:
    """The rows of an accessibility file next to the land use's. As in 1.x, its zones can be
    those of the land use file or, if the model renumbers them, the new ones."""
    original = f"_original_{land_use.index.name}"
    for zones in (land_use.index, land_use[original] if original in land_use else None):
        if zones is not None and len(accessibility) == len(land_use) and accessibility.index.isin(zones).all() \
                and accessibility.index.is_unique:
            return accessibility.loc[zones.to_numpy()].set_axis(land_use.index)
    raise InitializeError("the zones of the accessibility input table are not those of the land use")


def initialize_landuse(configs_dirs: Sequence[str | Path], data_dirs: Sequence[str | Path],
                       settings_file: str = "initialize_landuse.yaml", csv_reader: str = "asim1") -> Component:
    configs_dirs = [Path(d) for d in configs_dirs]
    data_dirs = [Path(d) for d in data_dirs]
    step = "initialize_landuse"
    top = load_top_settings(configs_dirs)
    recode = bool(top.get("recode_pipeline_columns", False))
    specs = input_tables_from_settings(configs_dirs)
    columns = table_columns(_spec(specs, "land_use"), data_dirs, recode=recode)
    annotations = annotations_from_settings(configs_dirs, settings_file, step)
    if any(a.table != "land_use" for a in annotations):
        raise NotImplementedError(f"{settings_file}: annotating tables other than land_use")
    bound, needs = _bind(annotations, {"land_use": columns}, {})
    if needs:
        raise NotImplementedError(f"{settings_file}: annotations read other tables {sorted(needs)}")

    # two-zone models: 1.x makes land_use_taz when it first loads the zone system, right after the land
    # use: read from its own file if input_table_list has it (renames, kept columns, recodes, sorted by
    # TAZ), else the TAZs found in the land use's TAZ column
    two_zone = _zone_system(configs_dirs) != 1
    taz_from_file = two_zone and any(sp.tablename == "land_use_taz" for sp in specs)
    if taz_from_file:
        taz_columns = table_columns(_spec(specs, "land_use_taz"), data_dirs, recode=recode)
    else:
        taz_columns = ["_original_TAZ"] if recode else []
    # its zones renumbered from land_use_taz, 1.x reads that first (so its outputs list it first)
    taz_first = taz_from_file and recode and any(
        how.startswith("land_use_taz.") for how in (_spec(specs, "land_use").recode_columns or {}).values())
    if two_zone and "TAZ" not in _columns(columns, annotations, "land_use"):
        raise ValueError("a two-zone model's land use needs a TAZ column")
    from_file = next((s for s in specs if s.tablename == "accessibility"), None)
    accessibility_columns = table_columns(from_file, data_dirs, recode=recode) if from_file else []
    resolved: dict = {}

    def resolve_needs(available):
        # 1.x makes the accessibility table (empty, or from its file) the first time a step asks for it: here, unless an
        # earlier step did (SANDAG's initialize_proto_population), in which case it's left as it is
        resolved["make_accessibility"] = "accessibility" not in available
        resolved["make_taz"] = two_zone and "land_use_taz" not in available
        return {}

    def resolve_provides(available):
        out = {"land_use": _columns(columns, annotations, "land_use")}
        if two_zone and "land_use_taz" not in available:
            out["land_use_taz"] = taz_columns
            if taz_first:
                out = {"land_use_taz": taz_columns, **out}
        if "accessibility" not in available:
            out["accessibility"] = accessibility_columns
        return out

    provides = resolve_provides({})

    def run(ctx: StepContext):
        make_taz = resolved.get("make_taz", two_zone)
        names = {"land_use", "land_use_taz"} if make_taz and taz_from_file else {"land_use"}
        tables = _read(specs, names, data_dirs, csv_reader, recode)
        lu = tables["land_use"]
        if not lu.index.is_monotonic_increasing:  # 1.x sorts land use by zone
            lu = lu.sort_index()
        out: dict = {}
        if make_taz and taz_from_file:  # 1.x's land_use_taz table function, from the file
            taz = tables["land_use_taz"]
            taz = Table.from_pandas("land_use_taz", taz if taz.index.is_monotonic_increasing else taz.sort_index())
            if taz_first:
                ctx.create_table(taz)
                out["land_use_taz"] = taz
        ctx.create_table(Table.from_pandas("land_use", lu))
        made: dict = {}
        annotate.run(ctx, bound, made)
        out["land_use"] = _final(lu, "land_use", made.get("land_use", {}))
        if make_taz and taz_from_file:
            out["land_use_taz"] = taz
        elif make_taz:  # 1.x's land_use_taz table function: the TAZs the land use has
            tazs = np.unique(lu["_original_TAZ"] if recode and "_original_TAZ" in lu else lu["TAZ"])
            out["land_use_taz"] = (Table("land_use_taz", np.arange(len(tazs)), "TAZ", {"_original_TAZ": tazs})
                                   if recode else Table("land_use_taz", tazs, "TAZ", {}))
        if resolved.get("make_accessibility", True):
            if from_file:
                df = _read(specs, {"accessibility"}, data_dirs, csv_reader, recode)["accessibility"]
                out["accessibility"] = Table.from_pandas("accessibility", _in_land_use_order(df, lu))
            else:
                out["accessibility"] = Table("accessibility", lu.index.to_numpy(), lu.index.name or "zone_id")
        return out

    return Component(
        step, run, resolve_needs=resolve_needs, resolve_provides=resolve_provides, provides=provides,
        description="read and annotate the land use table; make the empty accessibility table, or read it",
        info={"annotations": annotations, "generated_source": "\n".join(b.bound.source for b in bound)},
    )


def initialize_households(configs_dirs: Sequence[str | Path], data_dirs: Sequence[str | Path],
                          settings_file: str = "initialize_households.yaml",
                          households_sample_size: int | None = None, trace_hh_id: int | None = None,
                          csv_reader: str = "asim1") -> Component:
    """
    ``households_sample_size`` and ``trace_hh_id`` default to settings.yaml's
    (1.x's command line can override the sample size: pass the same here).
    """
    configs_dirs = [Path(d) for d in configs_dirs]
    data_dirs = [Path(d) for d in data_dirs]
    step = "initialize_households"
    top = load_top_settings(configs_dirs)
    sample_size = int(top.get("households_sample_size") or 0) if households_sample_size is None \
        else int(households_sample_size)
    trace = top.get("trace_hh_id") if trace_hh_id is None else trace_hh_id
    base_seed = int(top.get("rng_base_seed") or 0)
    recode = bool(top.get("recode_pipeline_columns", False))
    specs = input_tables_from_settings(configs_dirs)
    hh_cols = table_columns(_spec(specs, "households"), data_dirs, recode=recode)
    if "sample_rate" not in hh_cols:
        hh_cols = hh_cols + ["sample_rate"]
    per_cols = table_columns(_spec(specs, "persons"), data_dirs, recode=recode)
    own = {"households": hh_cols, "persons": per_cols}
    annotations = annotations_from_settings(configs_dirs, settings_file, step)
    if any(a.table not in own for a in annotations):
        raise NotImplementedError(f"{settings_file}: annotating tables other than households and persons")
    windows = window_columns(configs_dirs)
    size_tables = size_table_settings(configs_dirs)
    # 1.x scales size tables to the choosers only with shadow pricing on a full run
    # (households_sample_size 0: not set is not a full run there, though it reads every household)
    full_run = full_model_run(top, households_sample_size)
    scaled = bool(top.get("use_shadow_pricing")) and full_run and any(st["scale"] for st in size_tables)
    if scaled:
        persons_after = set(_columns(per_cols, annotations, "persons"))
        for st in size_tables:
            wanted = {st["segment_col"], st["filter_col"]} - {None}
            if st["chooser_table"] not in ("persons", "persons_merged") or not wanted <= persons_after:
                raise NotImplementedError(f"{st['name']}: scaling to choosers in '{st['chooser_table']}' "
                                          f"by {sorted(wanted)} (asim_core reads them from persons)")
    bound_now: dict = {}
    disagg = disaggregate_settings(configs_dirs)

    def resolve_needs(available):
        bound, needs = _bind(annotations, own, available)
        for st in size_tables:
            needs.setdefault("land_use", [])
            needs["land_use"] = sorted(set(needs["land_use"]) | set(st["columns"]))
        bound_now["bound"] = bound
        # 1.x: with compute_disaggregate_accessibility's results, each person's (disaggregate_accessibility)
        bound_now["disagg"] = disagg is not None and "proto_disaggregate_accessibility" in available
        if bound_now["disagg"]:
            proto_cols = set(available["proto_disaggregate_accessibility"])
            keep = disagg["keep"] or sorted(c for c in proto_cols if "accessibility" in c)
            wanted = {"home_zone_id", *disagg["by"]} | set(keep)
            if not wanted <= proto_cols:
                raise MissingInputError(f"proto_disaggregate_accessibility lacks {sorted(wanted - proto_cols)}")
            needs["proto_disaggregate_accessibility"] = sorted(wanted)
            if disagg["nearest_method"] == "skims":
                needs[SKIMS] = sorted(set(needs.get(SKIMS, [])) | {"DIST"})
        return needs

    def resolve_provides(available):
        out = dict(provides)
        if disagg is not None and "proto_disaggregate_accessibility" in available:
            keep = disagg["keep"] or sorted(c for c in available["proto_disaggregate_accessibility"]
                                            if "accessibility" in c)
            out = {**{k: v for k, v in out.items() if k != "person_windows"},
                   "disaggregate_accessibility": list(keep), "person_windows": out["person_windows"]}
        return out

    def run(ctx: StepContext):
        frames, wanted = _read_frames(specs, {"households", "persons"}, data_dirs, csv_reader, recode)
        hh_spec, per_spec = _spec(specs, "households"), _spec(specs, "persons")
        total = len(frames["households"])
        listed, note = household_list(top, configs_dirs, data_dirs, sample_size)
        if note:
            (logger.info if listed is not None else logger.error)(f"{step}: {note}")
        rows = choose_households(frames["households"][hh_spec.id_column].to_numpy().astype(np.int64),
                                 sample_size, trace, base_seed, listed)
        if listed is not None and len(rows) < len(listed):
            logger.warning(f"{step}: {len(rows)} of the {len(listed)} households in {top['hh_ids']} are in the "
                           "households table")
        # the sample's rows are picked right after reading, so the rest works on them only; the
        # same rows as 1.x picks after its whole read (unless a recode numbers all rows)
        early, persons_done = rows is not None and not _zero_based(hh_spec, recode), False
        if early:
            frames["households"] = frames["households"].take(rows)
            p = frames["persons"]
            if not _zero_based(per_spec, recode) and "household_id" not in (per_spec.recode_columns or {}):
                kept = frames["households"][hh_spec.id_column].to_numpy().astype(np.int64)
                frames["persons"] = p[p.household_id.isin(kept)].copy()  # the sample only: small
                persons_done = True
        dfs = to_pandas(frames, wanted, recode=recode)
        hh = dfs["households"] if early or rows is None else dfs["households"].take(rows)
        hh, persons = finish_sample(hh, dfs["persons"], sample_size, total, rows is not None, persons_done)
        # the tables in 1.x's order (its checkpoints, data dictionary and outputs list them so)
        ctx.create_table(Table.from_pandas("households", hh))
        skipped = Table.from_pandas("households_skipped", hh.iloc[0:0])
        ctx.create_table(skipped)
        ctx.create_table(Table.from_pandas("persons", persons))
        made: dict = {}
        annotate.run(ctx, bound_now["bound"], made)
        out = {
            "households": _final(hh, "households", made.get("households", {})),
            "households_skipped": skipped,
            "persons": _final(persons, "persons", made.get("persons", {})),
        }
        for st in size_tables:
            out[st["name"]] = size_table(ctx, st, out["persons"] if scaled else None, scaled and st["scale"])
        if bound_now["disagg"]:
            table = disaggregate_accessibility_table(ctx, out["persons"], out["households"], disagg)
            if table is not None:
                out["disaggregate_accessibility"] = table
        out["person_windows"] = Table("person_windows", persons.index.to_numpy(), persons.index.name or "person_id",
                                      {w: np.zeros(len(persons), dtype=np.int8) for w in windows})
        return out

    provides = {"households": _columns(hh_cols, annotations, "households"), "households_skipped": hh_cols,
                "persons": _columns(per_cols, annotations, "persons")}  # 1.x's order, as the tables are made
    for st in size_tables:
        provides[st["name"]] = list(st["segments"])
    provides["person_windows"] = windows
    return Component(
        step, run, provides=provides, resolve_needs=resolve_needs, resolve_provides=resolve_provides,
        description="read, sample and annotate households and persons; time windows; size tables",
        info={"annotations": annotations, "households_sample_size": sample_size},
    )


# --- disaggregate accessibility, by person ---------------------------------------------------


def disaggregate_settings(configs_dirs) -> dict | None:
    """disaggregate_accessibility.yaml's merge settings (None without the file)."""
    try:
        settings = read_settings(configs_dirs, "disaggregate_accessibility.yaml")
    except FileNotFoundError:
        return None
    merge = settings.get("MERGE_ON") or {}
    if merge.get("method") == "soft" or merge.get("asof"):
        raise NotImplementedError("disaggregate_accessibility.yaml: MERGE_ON method soft or asof is not supported yet")
    method = settings.get("NEAREST_METHOD", "skims")
    if method != "skims":
        raise NotImplementedError(f"disaggregate_accessibility.yaml: NEAREST_METHOD {method} is not supported yet")
    return {"by": list(merge.get("by") or []), "keep": settings.get("KEEP_COLS"), "nearest_method": method}


def disaggregate_accessibility_table(ctx: StepContext, persons: Table, households: Table, disagg: dict):
    """
    1.x's disaggregate_accessibility table (abm/tables/disaggregate_accessibility.py), made as
    initialize_households ends: each person's accessibilities, from compute_disaggregate_accessibility's
    proto persons with the same MERGE_ON values (their home zone, or the nearest zone with results by
    the DIST skim, and e.g. income segment), averaged. Done with 1.x's own pandas steps.
    """
    proto = ctx.table_frame("proto_disaggregate_accessibility")
    if proto.empty:
        return None
    keep = list(disagg["keep"] or [c for c in proto.columns if "accessibility" in c])

    def person_column(c):  # persons_merged: the person's own column, else the household's
        if c in persons:
            return np.asarray(persons[c])
        if c in households:
            return pd.Series(np.asarray(households[c]), index=households.index).reindex(
                np.asarray(persons["household_id"])).to_numpy()
        raise MissingInputError(f"disaggregate accessibility merges on '{c}', which persons and households lack")

    if set(keep) <= set(persons.column_names):
        return None  # 1.x: already there
    by = [c for c in disagg["by"] if c != "home_zone_id"]
    choosers = pd.DataFrame({c: person_column(c) for c in ["home_zone_id", *by]},
                            index=pd.Index(persons.index, name="person_id"))

    # the nearest zone with accessibilities (1.x's find_nearest_accessibility_zone, by the skims)
    from .runtime import ZoneSkims

    unique_origin_zones = choosers["home_zone_id"].unique()
    accessibility_zones = list(set(proto["home_zone_id"]))
    matched_zones = list(set(unique_origin_zones).intersection(accessibility_zones))
    unmatched_zones = list(set(unique_origin_zones).difference(accessibility_zones))
    nearest = []
    if len(unmatched_zones) and len(accessibility_zones):
        origin_zones, dest_zones = np.asarray(unmatched_zones), np.asarray(accessibility_zones)
        batch_size = max(1, int(5_000_000 // len(dest_zones)))
        skims = ZoneSkims(ctx)
        for start in range(0, len(origin_zones), batch_size):
            batch_orig = origin_zones[start:start + batch_size]
            dists = np.asarray(skims.lookup("DIST", np.repeat(batch_orig, len(dest_zones)),
                                            np.tile(dest_zones, len(batch_orig))))
            nearest_indices = np.argmin(dists.reshape(len(batch_orig), len(dest_zones)), axis=1)
            nearest.extend(zip(batch_orig, dest_zones[nearest_indices]))
    matched = [(x, x) for x in matched_zones] + nearest
    matched_df = pd.DataFrame(matched, columns=["home_zone_id", "nearest_accessibility_zone_id"])
    idx = choosers.index
    choosers = choosers.reset_index().merge(matched_df, on="home_zone_id").set_index("person_id").loc[idx]

    # the proto persons' accessibilities, averaged by the merge columns, merged on to the persons
    proto = proto.copy()
    proto["nearest_accessibility_zone_id"] = proto.home_zone_id
    exact_cols = ["nearest_accessibility_zone_id", *by]
    right_df = proto.groupby(exact_cols)[keep].mean().sort_values([]).reset_index()
    left_df = choosers[exact_cols].sort_values([])
    for col in exact_cols:  # 1.x makes the integer types the same (merge_asof is particular)
        if left_df[col].dtype is not right_df[col].dtype:
            if not (pd.api.types.is_integer_dtype(left_df[col]) and pd.api.types.is_integer_dtype(right_df[col])):
                raise ValueError(f"disaggregate accessibility: merge column '{col}' types "
                                 f"{left_df[col].dtype} and {right_df[col].dtype}")
            datatype = np.max([left_df[col].dtype, right_df[col].dtype])
            left_df[col] = left_df[col].astype(datatype)
            right_df[col] = right_df[col].astype(datatype)
    merge_df = pd.merge(left=left_df.reset_index(), right=right_df, on=exact_cols, how="left").set_index("person_id")
    return Table.from_pandas("disaggregate_accessibility", merge_df[keep])


def sample_households(hh_full: pd.DataFrame, persons_full: pd.DataFrame, sample_size: int, trace=None,
                      base_seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1.x's households and persons tables: the sample, sample_rate, the sampled households' persons."""
    rows = choose_households(hh_full.index.to_numpy(), sample_size, trace, base_seed)
    hh = hh_full if rows is None else hh_full.take(rows)
    return finish_sample(hh, persons_full, sample_size, len(hh_full), rows is not None)


def household_list(top: dict, configs_dirs, data_dirs, sample_size: int) -> tuple[np.ndarray | None, str | None]:
    """
    The households to run (settings.yaml's ``hh_ids``: a CSV file with a ``household_id`` column, in a data
    or configs folder), and what to say about it. As 1.x, a list that can't be used is reported and the run
    goes on without it (None).
    """
    name = top.get("hh_ids")
    if not name:
        return None, None
    path = next((p for d in [*data_dirs, *configs_dirs] if (p := Path(d) / name).exists()), None)
    without = f"so the run uses households_sample_size ({sample_size})"
    if path is None:
        return None, f"hh_ids: {name} isn't in the data or configs folders, {without}"
    df = pd.read_csv(path, comment="#")
    if "household_id" not in df.columns:
        return None, f"hh_ids: {path} has no household_id column, {without}"
    ids = df.household_id.astype(int).unique()
    if not len(ids):
        return None, f"hh_ids: {path} lists no households, {without}"
    return ids, f"running the {len(ids)} households listed in {path} (hh_ids)"


def choose_households(household_ids: np.ndarray, sample_size: int, trace=None, base_seed: int = 0, listed=None):
    """
    The positions (in file order) of the households 1.x keeps, in its order;
    None for all. 1.x: the ``listed`` ones, if there is a list (``hh_ids``);
    else the traced household only, if ``households_sample_size`` is 1; else
    ``sample_size`` households drawn without replacement by NumPy's
    RandomState seeded with the base seed and ``hash32('sample_households')``,
    the traced household replacing the first one drawn if it wasn't.
    """
    total = len(household_ids)
    if listed is not None:
        rows = np.flatnonzero(np.isin(household_ids, listed))
        if not len(rows):
            raise InitializeError("none of the households in the hh_ids list are in the households table")
        return rows
    if trace and sample_size == 1:
        return np.flatnonzero(household_ids == trace)
    if total > sample_size > 0:
        prng = np.random.RandomState([base_seed, hash32("sample_households")])
        rows = prng.choice(total, size=sample_size, replace=False)
        if trace and trace not in household_ids[rows]:
            where = np.flatnonzero(household_ids == trace)
            if len(where):
                rows = np.concatenate([where, rows[1:]])
        return rows
    return None


def finish_sample(hh: pd.DataFrame, persons_full: pd.DataFrame, sample_size: int, total: int, sliced: bool,
                  persons_done: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """sample_rate, the sampled households' persons (in file order) and 1.x's checks."""
    if "sample_rate" not in hh.columns:
        hh = hh.copy()
        hh["sample_rate"] = 1 if sample_size == 0 else sample_size / total
    persons = persons_full[persons_full.household_id.isin(hh.index)] if sliced and not persons_done \
        else persons_full
    if hh.index.duplicated().any() or persons.index.duplicated().any():
        raise InitializeError("household or person IDs used more than once")
    without_hh = ~persons.household_id.isin(hh.index)
    if without_hh.any():
        raise InitializeError(f"{int(without_hh.sum())} persons with bad household_id")
    without_persons = persons.groupby("household_id").size().reindex(hh.index).isnull()
    if without_persons.any():
        raise InitializeError(f"{int(without_persons.sum())} households with no persons")
    return hh, persons


def window_columns(configs_dirs) -> list[str]:
    """1.x's create_timetable_windows: one column per hour of the alternatives, plus one at each end."""
    alts = pd.read_csv(find_config_file(configs_dirs, "tour_departure_and_duration_alternatives.csv"))
    return [str(w) for w in range(int(alts.start.min()) - 1, int(alts.end.max()) + 2)]


def size_table_settings(configs_dirs) -> list[dict]:
    """The location models whose size tables 1.x makes (shadow_pricing.yaml's shadow_pricing_models)."""
    try:
        sp = read_settings(configs_dirs, "shadow_pricing.yaml")
    except FileNotFoundError:
        return []
    models = sp.get("shadow_pricing_models")
    if not models:
        return []
    terms = pd.read_csv(find_config_file(configs_dirs, "destination_choice_size_terms.csv"), comment="#",
                        index_col="segment")
    out = []
    for selector, model_name in models.items():
        settings = read_settings(configs_dirs, f"{model_name}.yaml")
        if settings.get("MODEL_SELECTOR") != selector:
            raise InitializeError(f"shadow_pricing.yaml: {model_name}'s MODEL_SELECTOR is not '{selector}'")
        st = terms[terms.model_selector == selector].drop(columns="model_selector")
        segment_ids = settings.get("SEGMENT_IDS") or {}
        if set(st.index) != set(segment_ids):
            raise InitializeError(f"{model_name}: size term segments {sorted(st.index)} differ from SEGMENT_IDS "
                                  f"{sorted(segment_ids)}")
        out.append({"name": f"{selector}_destination_size", "selector": selector, "terms": st,
                    "segments": list(st.index), "columns": list(st.columns), "segment_ids": segment_ids,
                    "chooser_table": settings.get("CHOOSER_TABLE_NAME"),
                    "segment_col": settings.get("CHOOSER_SEGMENT_COLUMN_NAME"),
                    "filter_col": settings.get("CHOOSER_FILTER_COLUMN_NAME"),
                    "scale": bool(sp.get("SCALE_SIZE_TABLE", False))})
    return out


def size_table(ctx: StepContext, st: dict, choosers: Table, scale: bool) -> Table:
    """Each zone's size per segment (1.x's tour_destination_size_terms), land use sorted by zone;
    scaled to the choosers only with shadow pricing on a full run (1.x's add_size_tables)."""
    zones = ctx.ids("land_use")
    order = np.argsort(zones, kind="stable")
    land_use = pd.DataFrame({c: np.asarray(ctx.column("land_use", c))[order] for c in st["columns"]},
                            index=pd.Index(zones[order], name="zone_id"))
    sizes = pd.DataFrame({seg: land_use[row.index].dot(row) for seg, row in st["terms"].iterrows()},
                         index=land_use.index)
    if scale:
        segment = np.asarray(choosers[st["segment_col"]])
        if st["filter_col"]:
            segment = segment[np.asarray(choosers[st["filter_col"]]) != 0]
        factors = {}
        for c in sizes:
            desired = sizes[c].astype(np.float64).sum()
            factor = (segment == st["segment_ids"][c]).sum() / np.maximum(desired, 1)
            factors[c] = factor if factor > 0 else 1
        sizes = sizes * factors
    return Table.from_pandas(st["name"], sizes)
