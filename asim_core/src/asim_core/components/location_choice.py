"""
School and workplace location: a usual school zone for every student and a
usual work zone for every worker.

Reads today's school_location.yaml / workplace_location.yaml, their sample
spec, spec, coefficients, destination_choice_size_terms.csv and annotation
files unchanged, and follows ActivitySim 1.x (activitysim/abm/models/
location_choice.py), with its shadow pricing (``shadow_pricing.py``: the
step runs again until the zones' choosers match their sizes). Choosers are persons with their household, home zone and
accessibility (1.x's ``persons_merged``), filtered by
``CHOOSER_FILTER_COLUMN_NAME`` (e.g. ``is_worker``) and segmented by
``CHOOSER_SEGMENT_COLUMN_NAME`` (e.g. income segment). For each segment, in
the order of ``SEGMENT_IDS``, as non-mandatory tour destination does:

1. **Size terms**: each zone's size (land use columns times weights, for
   the segment); zones with size zero can't be chosen.
2. **Sample** zones per person (swappable piece: ``sample``).
3. **Logsums** from tour mode choice for each sampled zone, at the fixed
   periods ``OUT_PERIOD`` / ``IN_PERIOD``, with the segment's tour purpose
   (``LOGSUM_TOUR_PURPOSE``).
4. **Choice** of one sampled zone; its logsum over the sample is kept.

Then, as 1.x: the chosen zone goes to persons (``-1`` for everyone else),
the logsum too (missing for everyone else); the number of persons choosing
each zone, per segment, becomes a table (``MODELED_SIZE_TABLE``); and the
annotations run (``annotate_persons``, then ``annotate_households``).

Random numbers come from each person's stream: the sample's draws, the
mode choice preprocessor's (once per person), then the choice.

The alternatives carry 1.x's shadow price columns: without shadow pricing,
``shadow_price_size_term_adjustment`` 1 and ``shadow_price_utility_adjustment``
0; with it, each zone's (``shadow_pricing.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, MissingInputError, Needs, StepContext
from ..sampling import SamplePlan, sample_plan
from ..spec.legacy import (
    find_config_file,
    load_global_constants,
    load_interaction_model,
    load_top_settings,
    read_settings,
)
from ..store import Table
from . import annotate
from .shadow_pricing import ShadowPlan, ShadowPricer, shadow_plan
from ..spec.translate import INDEX
from .runtime import TableLookup, plain
from .segments import segment_problem
from .tour_destination import (
    PERSONS_VIEW,
    SKIM_ACCESSOR,
    _choose,
    _logsums,
    _presample,
    _sample,
    _size_terms,
    persons_view_gather,
)
from .tour_mode_choice import TourModeChoiceModel

CHANNEL = "persons"
NO_ZONE = -1  # 1.x: persons without a location
ALT_VALUES = {"shadow_price_size_term_adjustment": 1, "shadow_price_utility_adjustment": 0}
ZONE_KEY = "zone_id"  # 1.x's name for the sampled zone (land_use's index)
MODE_CHOICE_LOGSUM = "mode_choice_logsum"

_UNSUPPORTED = {
    "annotate_tours": "annotating tours",
    "annotate_trips": "annotating trips",
}


@dataclass
class _Config:
    """What the step runs, from either today's files or a model file."""

    segments: dict                 # segment name -> segment id
    segment_col: str
    filter_col: str
    orig_col: str
    alt_col: str
    sampling: SamplePlan
    size_selector: str
    sample_defs: dict
    choice_defs: dict
    sample_fns: dict
    choice_fns: dict
    model: object                  # TourModeChoiceModel or None
    logsum_purpose: object         # segment -> tour purpose
    periods_for: object            # tour purpose -> (out, in)
    dest_column: str
    logsum_column: str | None
    mode_logsum_column: str | None
    modeled_size_table: str | None
    annotations: list = field(default_factory=list)
    shift: bool = False
    language: str = "asim1"
    logsum_parameters: dict | None = None
    max_rows: int | None = None
    size_terms_file: str = "destination_choice_size_terms.csv"
    shadow: ShadowPlan | None = None  # shadow pricing, when on
    # 1.x's preprocessors, each (assignment spec, tables) or None: the choosers' (``preprocessor``,
    # run on the persons before the sample and again before the choice), and the alternatives' before
    # the sample (``alts_preprocessor_sample``: one row per zone) and the choice
    # (``alts_preprocessor_simulate``: one row per sampled zone)
    preprocessors: dict = field(default_factory=dict)


PREPROCESSORS = ("preprocessor", "alts_preprocessor_sample", "alts_preprocessor_simulate")
# the alternatives' columns when 1.x runs their preprocessors (what 'x' in df.columns tests see):
# the zones' sizes (ShadowPriceCalculator.dest_size_terms) before the sample, and the sample's rows
# with them before the choice
SAMPLE_ALT_COLUMNS = {"size_term", "shadow_price_size_term_adjustment", "shadow_price_utility_adjustment"}


def _bind_preprocessor(step, key, spec_tables, df_columns, available, allowed=None):
    """A preprocessor bound to the rows' columns, or None. ``allowed``: the only columns of the
    rows it may read (alternatives: their zone), else it isn't supported yet."""
    if not spec_tables:
        return None
    spec, tables = spec_tables
    bound = spec.bind(set(df_columns), {t: set(available.get(t, set())) for t in tables})
    if bound.n_random or bound.skim_uses():
        raise NotImplementedError(f"{step}: {key} with random draws or skims")
    if allowed is not None:
        other = sorted(bound.columns_used() - set(allowed))
        if other:
            raise NotImplementedError(f"{step}: {key} reads the alternatives' {other}; only their zone "
                                      f"({' or '.join(sorted(allowed))}) is supported yet")
    return bound


def _run_preprocessor(ctx, bound, columns: dict, n: int) -> dict:
    """The preprocessor's columns for ``n`` rows (``columns``: what it reads, INDEX the rows' IDs)."""
    with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
        v = bound.function(columns, None, n, TableLookup(ctx), None, {})
    out: dict = {}
    for target in bound.targets:
        value = np.asarray(v[target])
        out[target] = np.full(n, value, dtype=value.dtype) if value.ndim == 0 else value
    return out


def wants_presampling(configs_dirs) -> bool:
    """Whether destinations are sampled by TAZ first, then MAZs within them (1.x's
    destination presampling): for two-zone models, unless want_dest_choice_presampling
    (settings.yaml, on by default) is off."""
    try:
        los = read_settings(configs_dirs, "network_los.yaml")
    except FileNotFoundError:
        return False
    zone_system = int(los.get("zone_system", 1))
    if zone_system not in (1, 2):
        raise NotImplementedError(f"network_los.yaml: zone_system {zone_system} is not supported")
    return zone_system == 2 and bool(load_top_settings(configs_dirs).get("want_dest_choice_presampling", True))


def _load_legacy(configs_dirs, settings_file, step, data_dirs=(), households_sample_size=None) -> _Config:
    """Today's settings, specs, coefficients and annotations."""
    settings = read_settings(configs_dirs, settings_file)
    top = load_top_settings(configs_dirs)
    unsupported = [f"{k} ({why})" for k, why in _UNSUPPORTED.items() if settings.get(k)]
    if top.get("want_dest_choice_sample_tables") and settings.get("DEST_CHOICE_SAMPLE_TABLE_NAME"):
        unsupported.append("saving the destination sample table")
    if unsupported:
        raise NotImplementedError(f"{settings_file}: not supported yet: {', '.join(unsupported)}")

    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    segments = dict(settings["SEGMENT_IDS"])
    preprocessors = {}
    for key in PREPROCESSORS:
        pre = settings.get(key)
        if pre:
            # 1.x gives the rows as DF's name and as df (compute_columns)
            aliases = ("df",) if isinstance(pre, dict) and pre.get("DF", "df") != "df" else ()
            preprocessors[key] = annotate.load_preprocessor(configs_dirs, pre, constants, top, step, key,
                                                            df_aliases=aliases)
    if wants_presampling(configs_dirs) and (set(preprocessors) & {"alts_preprocessor_sample",
                                                                   "alts_preprocessor_simulate"}):
        raise NotImplementedError(f"{settings_file}: not supported yet: alternatives' preprocessors with "
                                  f"destination presampling (two-zone models)")

    def load(spec_key, seg):
        # the sample has no mode choice logsums yet (df.get('mode_choice_logsum', 0) is 0 there)
        return load_interaction_model(configs_dirs, settings[spec_key], settings["COEFFICIENTS"], constants,
                                      name=f"{step}_{spec_key.lower()}_{seg}", value_column=seg,
                                      skim_accessors=[SKIM_ACCESSOR],
                                      absent_columns=["mode_choice_logsum"] if spec_key == "SAMPLE_SPEC" else ())

    sample_defs = {seg: load("SAMPLE_SPEC", seg) for seg in segments}
    choice_defs = {seg: load("SPEC", seg) for seg in segments}

    model = None
    if settings.get("LOGSUM_SETTINGS"):
        model = TourModeChoiceModel(configs_dirs, str(settings["LOGSUM_SETTINGS"]))
        pre = settings.get("LOGSUM_PREPROCESSOR", "preprocessor")
        if pre != "preprocessor":
            ls_settings = read_settings(configs_dirs, str(settings["LOGSUM_SETTINGS"]))
            if (ls_settings.get(pre) or {}).get("SPEC") != (ls_settings.get("preprocessor") or {}).get("SPEC"):
                raise NotImplementedError(f"{settings_file}: LOGSUM_PREPROCESSOR {pre} with its own spec")
            # same spec as 'preprocessor'; only its TABLES differ, which the
            # model looks up only in branches these choosers don't take

    purpose = settings.get("LOGSUM_TOUR_PURPOSE")

    def periods_for(tour_purpose):
        out_p, in_p = settings.get("OUT_PERIOD"), settings.get("IN_PERIOD")
        if isinstance(out_p, dict):  # 1.x looks these up by tour purpose
            out_p, in_p = out_p[tour_purpose], in_p[tour_purpose]
        return int(out_p), int(in_p)

    return _Config(
        segments=segments, segment_col=settings["CHOOSER_SEGMENT_COLUMN_NAME"],
        filter_col=settings["CHOOSER_FILTER_COLUMN_NAME"], orig_col=settings["CHOOSER_ORIG_COL_NAME"],
        alt_col=settings["ALT_DEST_COL_NAME"], sampling=sample_plan(top, settings, settings_file),
        size_selector=settings["MODEL_SELECTOR"], sample_defs=sample_defs, choice_defs=choice_defs,
        sample_fns={seg: d.utility_terms() for seg, d in sample_defs.items()},
        choice_fns={seg: d.utility_terms() for seg, d in choice_defs.items()},
        model=model, logsum_purpose=(lambda seg: purpose[seg] if isinstance(purpose, dict) else purpose),
        periods_for=periods_for, dest_column=settings["DEST_CHOICE_COLUMN_NAME"],
        logsum_column=settings.get("DEST_CHOICE_LOGSUM_COLUMN_NAME"),
        mode_logsum_column=settings.get("MODE_CHOICE_LOGSUM_COLUMN_NAME"),
        modeled_size_table=settings.get("MODELED_SIZE_TABLE"),
        annotations=annotate.legacy_annotations(configs_dirs, settings, top, step),
        shift=not top.get("skip_failed_choices", True),  # as 1.x's utils_to_probs
        shadow=shadow_plan(configs_dirs, data_dirs, settings, top, step, households_sample_size),
        preprocessors=preprocessors,
    )


def school_location(configs_dirs: Sequence[str | Path], data_dirs: Sequence[str | Path] = (),
                    settings_file: str = "school_location.yaml", max_rows: int = 1_000_000,
                    households_sample_size: int | None = None) -> Component:
    """``data_dirs``: where saved shadow prices are; ``households_sample_size``: the run's,
    if not settings.yaml's (shadow pricing's ctramp and daysim methods need a full run)."""
    return location_choice_component(configs_dirs, "school_location", settings_file, max_rows, data_dirs,
                                     households_sample_size)


def workplace_location(configs_dirs: Sequence[str | Path], data_dirs: Sequence[str | Path] = (),
                       settings_file: str = "workplace_location.yaml", max_rows: int = 1_000_000,
                       households_sample_size: int | None = None) -> Component:
    return location_choice_component(configs_dirs, "workplace_location", settings_file, max_rows, data_dirs,
                                     households_sample_size)




def location_choice_component(configs_dirs: Sequence[str | Path], step: str, settings_file: str,
                              max_rows: int = 1_000_000, data_dirs: Sequence[str | Path] = (),
                              households_sample_size: int | None = None) -> Component:
    """``step``: the 1.x step name (random streams depend on it)."""
    configs_dirs = [Path(d) for d in configs_dirs]
    path = find_config_file(configs_dirs, settings_file)
    from ..spec.model_file import is_model_file

    if is_model_file(path):
        from .location_choice_files import load_model_file

        if load_top_settings(configs_dirs).get("use_shadow_pricing"):
            raise NotImplementedError(f"{settings_file}: shadow pricing with asim_core's model files")
        cfg = load_model_file(path, configs_dirs, step)
    else:
        cfg = _load_legacy(configs_dirs, settings_file, step, data_dirs, households_sample_size)
    max_rows = cfg.max_rows or max_rows
    new_format = cfg.language == "asim_core"
    presample = wants_presampling(configs_dirs)  # two-zone models: sampled by TAZ, then MAZ

    size_path = find_config_file(configs_dirs, cfg.size_terms_file)
    st = pd.read_csv(size_path, comment="#", index_col="segment")
    st = st[st.model_selector == cfg.size_selector].drop(columns="model_selector")
    missing = [s for s in cfg.segments if s not in st.index]
    if missing:
        raise ValueError(f"no size terms for segments {missing}")
    size_weights = {seg: st.loc[seg] for seg in st.index}  # all of the selector's segments, file order
    size_columns = sorted(st.columns)

    alt_values = set(ALT_VALUES)
    sample_cols = {cfg.alt_col, "prob", "pick_count", "person_id"}
    ls_added = {"in_period", "out_period", "duration"}
    made = {"persons": {cfg.dest_column} | {c for c in (cfg.logsum_column, cfg.mode_logsum_column) if c}}
    resolved: dict = {}

    def resolve_needs(available: Mapping[str, set[str]]) -> Needs:
        for t in ("land_use", "persons"):
            if t not in available:
                raise MissingInputError(f"needs the {t} table")
        missing = [c for c in size_columns if c not in available["land_use"]]
        if missing:
            raise MissingInputError(f"size terms use land_use columns {missing}, which don't exist")
        needs: dict[str, set[str]] = {"land_use": set(size_columns)}
        if cfg.shadow is not None:
            sp = cfg.shadow
            if sp.size_table not in available:
                raise MissingInputError(f"shadow pricing needs the {sp.size_table} table (initialize_households)")
            needs[sp.size_table] = set(size_weights)
            missing = sorted(set(sp.targets.values()) - set(available["land_use"]))
            if missing:
                raise MissingInputError(f"shadow pricing targets use land_use columns {missing}, which don't exist")
            needs["land_use"] |= set(sp.targets.values())
        skims: set[str] = set()
        temps = {t.target for d in [*cfg.sample_defs.values(), *cfg.choice_defs.values()] for t in d.terms
                 if t.target}
        view_cols = set(PERSONS_VIEW.columns(available))
        pre = cfg.preprocessors
        bound_pre = _bind_preprocessor(step, "preprocessor", pre.get("preprocessor"), view_cols, available)
        bound_alts_sample = _bind_preprocessor(step, "alts_preprocessor_sample",
                                               pre.get("alts_preprocessor_sample"),
                                               SAMPLE_ALT_COLUMNS | set(ALT_VALUES), available, allowed={INDEX})
        bound_alts_choice = _bind_preprocessor(step, "alts_preprocessor_simulate",
                                               pre.get("alts_preprocessor_simulate"),
                                               sample_cols - {"person_id"} | {MODE_CHOICE_LOGSUM} | SAMPLE_ALT_COLUMNS,
                                               available, allowed={cfg.alt_col})
        pre_targets = set(bound_pre.targets) if bound_pre else set()
        sample_alt_cols = set(bound_alts_sample.targets) if bound_alts_sample else set()
        choice_alt_cols = set(bound_alts_choice.targets) if bound_alts_choice else set()
        for key, made_cols in (("alts_preprocessor_sample", sample_alt_cols),
                               ("alts_preprocessor_simulate", choice_alt_cols)):
            clash = sorted(made_cols & (view_cols | pre_targets))
            if clash:  # 1.x would rename the choosers' column (interaction_dataset's '_chooser' suffix)
                raise NotImplementedError(f"{step}: {key} makes {clash}, which the choosers have too")
        for b in (bound_pre, bound_alts_sample, bound_alts_choice):
            for t, c in (b.tables_used() if b else ()):
                needs.setdefault(t, set()).add(c)
        columns = {cfg.orig_col, cfg.filter_col, cfg.segment_col}
        for d in cfg.sample_defs.values():
            columns |= d.columns_used() - {"size_term", ZONE_KEY} - alt_values - sample_alt_cols
            skims |= {k for _, k, _ in d.skim_uses()}
        for d in cfg.choice_defs.values():
            columns |= (d.columns_used() - sample_cols - {MODE_CHOICE_LOGSUM, "size_term"} - alt_values
                        - choice_alt_cols)
            skims |= {k for _, k, _ in d.skim_uses()}
        columns -= temps
        columns -= pre_targets  # the preprocessor makes them (or replaces them, as 1.x's assign_in_place)
        if bound_pre:
            columns |= bound_pre.columns_used() - {INDEX}
            columns |= pre_targets & view_cols  # a column it replaces: 1.x's old values decide its dtype
        if new_format:
            from .location_choice_files import check_terms

            check_terms(cfg, available)
        bound = {}
        if cfg.model is not None:
            df_cols = sample_cols | ls_added | PERSONS_VIEW.columns(available)
            for seg in cfg.segments:
                # logsums at the segment's fixed periods: only those periods' skims are read
                labels = cfg.model.fixed_period_labels(*cfg.periods_for(cfg.logsum_purpose(seg)))
                if new_format:
                    from .roles import PERSON_ROLES, context_roles

                    roles = context_roles(PERSONS_VIEW, PERSON_ROLES, available, df_cols)
                    b = cfg.model.bind(df_cols, available, dest=cfg.alt_col, orig=cfg.orig_col,
                                       parameters=cfg.logsum_parameters, roles=roles, period_labels=labels)
                else:
                    b = cfg.model.bind(df_cols, available, dest=cfg.alt_col, orig=cfg.orig_col,
                                       period_labels=labels)
                bound[seg] = b
                columns |= b.columns - sample_cols - ls_added
                for t, c in b.tables:
                    needs.setdefault(t, set()).add(c)
                skims |= b.skims
        view = PERSONS_VIEW.resolve(columns, available)
        for t, c in view.items():
            needs.setdefault(t, set()).update(c)
        bound_ann, ann_needs, ann_provides = annotate.bind(cfg.annotations, available, made)
        for t, c in ann_needs.items():
            needs.setdefault(t, set()).update(c)
        needs.setdefault(SKIMS, set()).update(skims)
        if not needs[SKIMS]:
            del needs[SKIMS]
        resolved.update(needs={t: sorted(c) for t, c in needs.items()}, view=view, bound=bound,
                        annotations=bound_ann, annotation_provides=ann_provides, bound_pre=bound_pre,
                        bound_alts_sample=bound_alts_sample, bound_alts_choice=bound_alts_choice)
        return resolved["needs"]

    def run(ctx: StepContext):
        ids = ctx.ids("persons")
        cols_all = {c: plain(v) for c, v in PERSONS_VIEW.gather(ctx, resolved["view"]).items()}
        chooser_rows = np.flatnonzero(np.asarray(cols_all[cfg.filter_col]).astype(bool))
        chooser_rows = chooser_rows[np.argsort(ids[chooser_rows], kind="stable")]  # 1.x sorts by person ID
        cols = {c: np.asarray(v)[chooser_rows] for c, v in cols_all.items()}
        person_ids = ids[chooser_rows]
        cols["person_id"] = person_ids
        logsum_cols = cols  # 1.x's mode choice logsums read the persons without the preprocessor's columns
        bound_pre = resolved["bound_pre"]
        if bound_pre is not None:  # 1.x: the same columns before the sample and before the choice
            reads = {k: cols[k] for k in bound_pre.columns_used() - {INDEX}}
            reads[INDEX] = person_ids
            cols = dict(cols)
            for target, values in _run_preprocessor(ctx, bound_pre, reads, len(person_ids)).items():
                cols[target] = annotate._update(cols.get(target), values)
        seg_values = np.asarray(cols[cfg.segment_col])
        problem = segment_problem("choosers", cfg.segment_col, seg_values, cfg.segments.values())
        if problem:
            ctx.warn(problem)
        orig_pos = ctx.skim_positions(np.asarray(cols[cfg.orig_col]))
        pricer = None
        if cfg.shadow is not None:
            # the desired size (initialize_households' table, scaled as 1.x scales it)
            sp = cfg.shadow
            desired = pd.DataFrame({seg: np.asarray(ctx.column(sp.size_table, seg)) for seg in size_weights},
                                   index=pd.Index(ctx.ids(sp.size_table), name="zone_id"))
            land_use = None
            if sp.targets:
                lu_ids = ctx.ids("land_use")
                land_use = pd.DataFrame({c: np.asarray(ctx.column("land_use", c)) for c in set(sp.targets.values())},
                                        index=pd.Index(lu_ids, name="zone_id")).sort_index()
            pricer = ShadowPricer(sp, cfg.segments, desired, land_use)
            zones = pricer.desired_size.index.to_numpy()
            sizes = {seg: pricer.desired_size[seg].to_numpy() for seg in size_weights}
        else:
            zones, sizes = _size_terms(ctx, size_weights, size_columns)
        segment_of = pd.Series(seg_values, index=pd.Index(person_ids, name="person_id"))
        procs = ctx.processes  # in worker processes, sizes are every process's added up (1.x)
        # 1.x's trace files, written by its first process only
        trace_dir = ctx.output_dir / "trace" if ctx.output_dir is not None and procs.speaks else None
        if pricer is not None and procs.count > 1 and cfg.shadow.settings["WRITE_ITERATION_CHOICES"]:
            raise NotImplementedError(f"{step}: shadow_pricing.yaml's WRITE_ITERATION_CHOICES in worker processes")

        # 1.x's make_choices, each person's next random number; with explicit error terms from streams of its
        # own, as the persons' start again each time
        pricing_channel = "shadow_pricing_persons" if ctx.explicit_error_terms else CHANNEL

        def choose(ids, probs):
            return ctx.engine.choose(probs, ctx.random.uniform(pricing_channel, ids))

        if cfg.logsum_column:
            cfg.sampling.warn(ctx)

        chosen = np.full(len(person_ids), np.nan)
        dc_logsums = np.full(len(person_ids), np.nan)
        mc_logsums = np.full(len(person_ids), np.nan)
        active = np.ones(len(person_ids), dtype=bool)  # who chooses in this run
        kernel = None
        if cfg.sampling.kernel:
            if cfg.model is None or cfg.mode_logsum_column:
                raise ValueError(f"{step}: destination_kernel needs mode choice logsums, and no "
                                 "MODE_CHOICE_LOGSUM_COLUMN_NAME")
            from ..every_zone import steps as every_zone

            kernel = every_zone.Step(ctx, zones, cfg.sampling, presample)
        for iteration in range(1, (pricer.max_iterations if pricer else 1) + 1):
            if pricer is not None and iteration > 1:
                pricer.update(segment_of, choose)
                if pricer.method == "simulation":  # only the persons drawn choose again
                    active = np.isin(person_ids, pricer.sampled_persons.index.to_numpy())
                if ctx.explicit_error_terms:  # 1.x: the same error terms each time
                    ctx.random.restart(CHANNEL, person_ids[active])
            for seg, seg_id in cfg.segments.items():
                sel = np.flatnonzero((seg_values == seg_id) & active)
                if not len(sel):
                    continue  # 1.x skips segments without choosers
                size = sizes[seg]
                can = size > 0
                alt_zones, alt_size = zones[can], size[can]
                if not len(alt_zones):
                    raise ValueError(f"{step}: no zone has a size for segment '{seg}'")
                alt_values, zone_values = ALT_VALUES, ALT_VALUES
                if pricer is not None:  # each zone's shadow price adjustments
                    size_adj, util_adj = pricer.adjustments(seg)
                    zone_values = {"shadow_price_size_term_adjustment": size_adj,
                                   "shadow_price_utility_adjustment": util_adj}
                    alt_values = {k: (v.reindex(alt_zones).to_numpy() if isinstance(v, pd.Series) else v)
                                  for k, v in zone_values.items()}
                if resolved["bound_alts_sample"] is not None:  # the zones sampled from, by zone ID
                    alt_values = dict(alt_values)
                    alt_values.update(_run_preprocessor(ctx, resolved["bound_alts_sample"], {INDEX: alt_zones},
                                                        len(alt_zones)))
                if resolved["bound_alts_choice"] is not None:  # each sampled zone's: by zone, one per zone
                    made_cols = _run_preprocessor(ctx, resolved["bound_alts_choice"], {cfg.alt_col: alt_zones},
                                                  len(alt_zones))
                    zone_values = dict(zone_values)
                    zone_values.update({k: pd.Series(v, index=alt_zones) for k, v in made_cols.items()})
                if kernel is not None:  # every zone at once, in place of the sample, its logsums and the choice
                    purpose, who = cfg.logsum_purpose(seg), person_ids[sel]
                    persons = {**persons_view_gather(ctx, resolved["view"], who), "person_id": who}
                    per_zone = {k: v.reindex(zones).to_numpy() if isinstance(v, pd.Series) else v
                                for k, v in zone_values.items()}
                    closing = pricer is not None and pricer.method == "simulation"
                    chosen[sel], dc_logsums[sel] = every_zone.tour_segment(
                        kernel, ctx, who, {k: np.asarray(v)[sel] for k, v in cols.items()}, persons,
                        np.asarray(cols[cfg.orig_col])[sel], {"size_term": size, **per_zone}, cfg.choice_fns[seg],
                        cfg.model, resolved["bound"][seg], purpose, cfg.periods_for(purpose), cfg.alt_col, CHANNEL,
                        closed=per_zone["shadow_price_utility_adjustment"] < 0 if closing else None)
                    continue
                if presample:  # two-zone models: by TAZ first, then MAZs within them
                    closing = pricer is not None and pricer.method == "simulation"
                    if pricer is not None:  # one value per MAZ, to average over each TAZ's
                        alt_values = {k: np.broadcast_to(np.asarray(v, dtype=float), alt_zones.shape).copy()
                                      for k, v in alt_values.items()}
                    sample = _presample(ctx, sel, person_ids, cols, np.asarray(cols[cfg.orig_col]), alt_zones,
                                        alt_size, cfg.sample_fns[seg], cfg.sampling, cfg.shift, max_rows,
                                        channel=CHANNEL, step=step, alt_values=alt_values, closing=closing,
                                        all_zones=zones)
                else:
                    sample = _sample(ctx, sel, person_ids, cols, orig_pos, alt_zones, alt_size, cfg.sample_fns[seg],
                                     cfg.sampling, cfg.shift, max_rows, channel=CHANNEL, step=step,
                                     alt_values=alt_values, all_zones=zones)
                if ctx.skipping_failed_choices:  # 1.x: those whose sampling failed get no logsums nor choice
                    sel = sel[np.isin(sel, sample["tour"])]
                    if not len(sel):
                        continue
                if cfg.model is not None:
                    purpose = cfg.logsum_purpose(seg)
                    sample[MODE_CHOICE_LOGSUM] = _logsums(
                        ctx, cfg.model, resolved["bound"][seg], resolved["view"], purpose, cfg.periods_for(purpose),
                        sample, person_ids, logsum_cols, cfg.alt_col, "person_id", channel=CHANNEL)
                else:
                    sample[MODE_CHOICE_LOGSUM] = np.zeros(len(sample["tour"]))  # 1.x: 0.0 without logsums
                zone_size = pd.Series(alt_size, index=alt_zones)
                seg_chosen, seg_logsums = _choose(ctx, sel, person_ids, cols, orig_pos, sample, zone_size,
                                                  cfg.choice_fns[seg], cfg.shift, max_rows, cfg.alt_col,
                                                  "person_id", channel=CHANNEL, step=step, alt_values=zone_values,
                                                  all_zones=zones)
                chosen[sel] = seg_chosen
                dc_logsums[sel] = cfg.sampling.logsums(seg_logsums)
                if cfg.mode_logsum_column:
                    key = pd.Series(sample[MODE_CHOICE_LOGSUM],
                                    index=pd.MultiIndex.from_arrays([sample["tour"], sample["zone"]]))
                    mc_logsums[sel] = key.reindex(pd.MultiIndex.from_arrays([sel, seg_chosen])).to_numpy()
            if pricer is None:
                break
            has = ~np.isnan(chosen)
            if ctx.skipped_households:  # 1.x: the skipped households' choices left out of the modeled sizes
                has &= ~ctx.in_skipped_households("persons", person_ids)
            choices = pd.Series(chosen[has].astype(np.int64), index=pd.Index(person_ids[has], name="person_id"),
                                name="choice")
            pricer.set_choices(choices, segment_of.reindex(choices.index), procs)
            pricer.write_trace_files(trace_dir, iteration)
            converged = pricer.check_fit(iteration)
            if converged or iteration == pricer.max_iterations:
                pricer.log_convergence()
                pricer.write_choices(trace_dir)
            if converged:
                break

        if kernel is not None:
            kernel.log()
        persons: dict[str, np.ndarray] = {}
        dest = np.full(len(ids), NO_ZONE, dtype=np.int64)
        dest[chooser_rows] = np.where(np.isnan(chosen), NO_ZONE, chosen).astype(np.int64)
        persons[cfg.dest_column] = dest
        for name, values in ((cfg.logsum_column, dc_logsums), (cfg.mode_logsum_column, mc_logsums)):
            if name:
                full = np.full(len(ids), np.nan)
                full[chooser_rows] = values
                persons[name] = full
        out: dict = {}
        if pricer is not None and cfg.shadow.price_table:  # before the modeled size, as 1.x adds them
            prices = pricer.shadow_prices
            out[cfg.shadow.price_table] = Table(cfg.shadow.price_table, prices.index.to_numpy(), "zone_id",
                                                {c: prices[c].to_numpy() for c in prices.columns})
        if cfg.modeled_size_table:
            if pricer is not None:  # the last run's, every process's added up
                columns = {seg: pricer.modeled_size[seg].to_numpy() for seg in size_weights}
            else:
                columns = {}
                for seg in size_weights:  # 1.x: every segment of the size terms, counts per zone
                    seg_id = cfg.segments.get(seg)
                    picks = chosen[seg_values == seg_id].astype(np.int64) if seg_id is not None \
                        else np.array([], int)
                    counts = pd.Series(picks).value_counts().reindex(zones, fill_value=0)
                    columns[seg] = counts.to_numpy().astype(int)
                if procs.count > 1:  # 1.x adds up every process's (synchronize_modeled_size)
                    total = procs.total(f"{step}_modeled_size", np.column_stack(list(columns.values())))
                    columns = {seg: total[:, i] for i, seg in enumerate(columns)}
            out[cfg.modeled_size_table] = Table(cfg.modeled_size_table, zones, "zone_id", columns)
        made_values = {"persons": persons}
        annotate.run(ctx, resolved["annotations"], made_values)
        out.update(made_values)
        return out

    provides: dict[str, list[str]] = {"persons": sorted(made["persons"])}
    info: dict = {}
    # annotations add columns; worked out from the files (their targets)
    for a in cfg.annotations:
        targets = a.spec.targets
        provides.setdefault(a.table, [])
        provides[a.table] += [t for t in targets if t not in provides[a.table]]
    if cfg.shadow is not None and cfg.shadow.price_table:
        provides[cfg.shadow.price_table] = list(size_weights)
    if cfg.modeled_size_table:
        provides[cfg.modeled_size_table] = list(size_weights)
    component = Component(
        name=step,
        run=run,
        provides=provides,
        resolve_needs=resolve_needs,
        description=f"{step.replace('_', ' ')}: {cfg.sampling.size or 'all'} sampled zones per person, "
                    f"{len(cfg.segments)} segments{', mode choice logsums' if cfg.model else ''}"
                    f"{f', shadow pricing ({cfg.shadow.method})' if cfg.shadow else ''}",
    )
    info.update(sample_specs=cfg.sample_defs, specs=cfg.choice_defs, logsum_model=cfg.model, trace_table="persons",
                resolved=resolved, annotations=cfg.annotations,
                generated_source="\n\n".join(src for _, _, src in cfg.choice_fns.values()),
                shadow_pricing=cfg.shadow.method if cfg.shadow else None)
    component.info = info
    return component
