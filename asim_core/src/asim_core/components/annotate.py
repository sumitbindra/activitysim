"""
Annotations after a model: columns worked out for whole tables once a step
has made its choices (1.x's ``annotate_persons``, ``annotate_households``, ...
settings, run by ``expressions.annotate_tables``).

Each annotation is an assignment list evaluated on one table (persons,
households, ...), in 1.x's order (trips, tours, vehicles, persons,
households), so a households annotation sees the persons annotation's
results. Formulas see the table's own columns (including the step's new
ones), other tables looked up by ID (1.x's ``TABLES``), skims by zone
(``skim_dict.lookup``), the global constants and ``setting()``.

A result for a column the table already has replaces it, except where the
new value is missing (1.x uses pandas ``update``).
"""

from __future__ import annotations

import warnings

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..component import MissingInputError, SKIMS, StepContext
from ..spec.definition import AssignmentSpec, BoundAssignments, LanguageScope
from ..spec.legacy import find_config_file, load_assignment_spec, load_global_constants
from ..spec.translate import INDEX
from .runtime import TableLookup, ZoneSkims, plain

ORDER = ["trips", "tours", "vehicles", "persons", "households"]  # 1.x: least to most aggregated
ROLE = {"trips": "trip", "tours": "tour", "vehicles": "vehicle", "persons": "person", "households": "household"}
SKIM_ACCESSOR = "skim_dict"


@dataclass
class Annotation:
    table: str
    spec: AssignmentSpec
    tables: list[str] = field(default_factory=list)  # other tables read by ID
    index_name: str | None = None                    # the table's ID column (model files)


def legacy_annotations(configs_dirs: Sequence[str | Path], settings: Mapping, top: Mapping,
                       step: str, skim_accessors: Sequence[str] = (),
                       model_constants: bool = False) -> list[Annotation]:
    """The ``annotate_<table>`` settings of a 1.x model settings file, in 1.x's order.
    ``skim_accessors``: skim wrappers the step gives them besides ``skim_dict`` (trip mode
    choice: odt_skims ...); ``model_constants``: the model's CONSTANTS too (1.x's trip mode
    choice passes them)."""
    constants = dict(load_global_constants([Path(d) for d in configs_dirs]))
    if model_constants:
        constants.update(settings.get("CONSTANTS") or {})
    out = []
    for table in ORDER:
        a = settings.get(f"annotate_{table}")
        if not a:
            continue
        spec_file = str(a["SPEC"])
        spec_file = spec_file if spec_file.endswith(".csv") else spec_file + ".csv"
        tables = list(a.get("TABLES") or [])
        spec = load_assignment_spec(configs_dirs, spec_file, constants,
                                    skim_accessors=[SKIM_ACCESSOR, *skim_accessors],
                                    name=f"{step}_annotate_{table}", tables=tables, settings=top,
                                    df_names=[a.get("DF", table)])
        out.append(Annotation(table, spec, tables))
    return out


def model_file_annotation(table: str, assignments, tables: list[str], constants: dict, top: Mapping,
                          step: str, source: str, index_name: str) -> Annotation:
    """An annotation in asim_core's language: ``<role>.<column>`` for the table, ``T.column[ids]`` for others."""
    scope = LanguageScope(roles=[ROLE[table]], tables=tables, skim_lookup=SKIM_ACCESSOR)
    spec = AssignmentSpec(name=f"{step}_annotate_{table}", assignments=assignments, constants=constants,
                          tables=tables, settings=dict(top), language="asim_core", scope=scope,
                          source_files=[source])
    return Annotation(table, spec, tables, index_name)


@dataclass
class BoundAnnotation:
    annotation: Annotation
    bound: BoundAssignments
    columns: list[str]   # the table's columns read (from the store or the step's results)
    replaced: list[str] = field(default_factory=list)  # targets the table already has (updated)


def bind(annotations: Sequence[Annotation], available: Mapping[str, set[str]],
         made: Mapping[str, set[str]]) -> tuple[list[BoundAnnotation], dict[str, set[str]], dict[str, list[str]]]:
    """
    Bind each annotation to the run's columns, in order. ``made``: columns
    the step itself writes before annotating. Returns the bound annotations,
    what they read from the store (needs) and what they add (provides).
    """
    made = {t: set(c) for t, c in made.items()}
    needs: dict[str, set[str]] = {}
    provides: dict[str, list[str]] = {}
    out = []
    problems: list[str] = []  # every annotation's, reported together
    for a in annotations:
        try:
            _bind_one(a, available, made, needs, provides, out)
        except MissingInputError:
            raise
        except ValueError as err:
            problems.append(str(err))
            for target in a.spec.targets:  # as if made, so the later annotations are checked too
                made.setdefault(a.table, set()).add(target)
    if problems:
        raise ValueError("\n".join(problems))
    return out, needs, provides


def _bind_one(a: Annotation, available, made, needs, provides, out) -> None:
    """One annotation bound to the run's columns (see bind): adds to needs, provides and out."""
    cols = set(available.get(a.table, set())) | made.get(a.table, set())
    if a.index_name:
        cols.add(a.index_name)
    from .simple_choice import table_columns, table_needs

    tables = {t: c | made.get(t, set()) for t, c in table_columns(a.tables, available).items()}
    if a.spec.language == "asim_core":
        from .roles import check_roles

        b = a.spec.bind(cols, tables, whole_table=True)
        check_roles(a.spec.name, b.translated, {ROLE[a.table]: cols})
    else:
        b = a.spec.bind(cols, tables, whole_table=True)  # every row at once, as 1.x's annotate_tables
    b.draws_per_call  # raises now, not mid-run, if the spec mixes how it draws
    read = sorted(b.columns_used() - {INDEX})
    needs.setdefault(a.table, set()).update(c for c in read if c not in made.get(a.table, set())
                                            and c != a.index_name)
    for t, c in table_needs([(t, c) for t, c in b.tables_used() if c not in made.get(t, set())],
                            available).items():
        needs.setdefault(t, set()).update(c)
    skims = {name for _, name, _ in b.skim_uses()}
    if skims:
        needs.setdefault(SKIMS, set()).update(skims)
    replaced = [t for t in b.targets if t in available.get(a.table, set()) and t not in made.get(a.table, set())]
    needs.setdefault(a.table, set()).update(replaced)
    for target in b.targets:
        if target not in provides.setdefault(a.table, []):
            provides[a.table].append(target)
        made.setdefault(a.table, set()).add(target)
    out.append(BoundAnnotation(a, b, read, replaced))


def run(ctx: StepContext, bound: Sequence[BoundAnnotation], made: dict[str, dict[str, np.ndarray]],
        skims=None) -> None:
    """Evaluate the annotations in order, adding their results to ``made`` (table -> column -> values).
    ``skims``: the skim lookups the step gives them (default: skim_dict lookups by zone ID)."""
    for ba in bound:
        a = ba.annotation
        ids = ctx.ids(a.table)
        own = made.setdefault(a.table, {})
        c = {}
        for col in ba.columns:
            if col in own:
                c[col] = own[col]
            elif col == a.index_name:
                c[col] = ids
            else:
                c[col] = plain(ctx.column(a.table, col))
        c[INDEX] = ids
        if a.index_name:
            c.setdefault(a.index_name, ids)
        draws = None
        if ba.bound.n_random:
            # rng.lognormal_for_df on the table's own stream (its index names the channel)
            if ba.bound.draws_per_call:  # one draw per row per call, in the rows' order (as 1.x)
                draws = np.column_stack([
                    np.asarray(ctx.random.uniform(a.table, ids, 1) if kind == "uniform"
                               else ctx.random.normal(a.table, ids, 1)).reshape(len(ids))
                    for kind in ba.bound.draw_kinds])
            else:
                draws = np.asarray(ctx.random.normal(a.table, ids, ba.bound.n_random)).reshape(len(ids), -1)
        with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
            v = ba.bound.function(c, skims if skims is not None else ZoneSkims(ctx), len(ids),
                                  TableLookup(ctx, made), draws, {})
        for target in ba.bound.targets:
            old = own.get(target)
            if old is None and target in ba.replaced:
                old = ctx.column(a.table, target)
            own[target] = _assigned(old, np.asarray(v[target]))


def _assigned(old, new):
    """
    1.x's assign_in_place for one annotated column: a new text column becomes
    categorical (its values, sorted, as categories); text for a categorical
    column joins the two sets of categories (sorted), the new values replacing
    the old except where they are missing; other columns as ``_update``.
    """
    if old is None:
        # text: object, or NumPy's own text type (np.where/np.select of texts), which 1.x's DataFrame makes object
        return pd.Categorical(new.astype(object)) if new.dtype == object or new.dtype.kind in "US" else new
    if isinstance(old, pd.Categorical):
        from pandas.api.types import union_categoricals

        new_cat = new if isinstance(new, pd.Categorical) else pd.Categorical(new)
        categories = union_categoricals([old, new_cat], sort_categories=True).categories
        out = pd.Categorical(old, categories=categories)
        new_cat = pd.Categorical(new_cat, categories=categories)
        given = new_cat.codes >= 0
        out[given] = new_cat[given]
        return out
    return _update(plain(old), new)


def _update(old, new, rows=None):
    """
    1.x's assign_in_place for a column the table already has, ported
    literally (pandas decides the dtype): DataFrame.update (the new value,
    except where it is missing; pandas keeps the old column's dtype where it
    can, e.g. integers written into a float column stay float), then 1.x's
    repairs (back to the old dtype when both had it, or when both were
    integers). ``rows``: the positions ``new`` is for (default: every row).
    """
    if old is None:
        return new
    old = plain(old)
    if np.ndim(new) == 0:  # a constant formula: every row
        new = np.full(len(old) if rows is None else len(rows), new, dtype=np.asarray(new).dtype)
    df = pd.DataFrame({"c": old})
    df2 = pd.DataFrame({"c": new}, index=None if rows is None else np.asarray(rows))
    old_dtype = df["c"].dtype
    with warnings.catch_warnings():  # pandas warns of the dtype changes 1.x lets happen
        warnings.simplefilter("ignore")
        df.update(df2)
        result = df["c"]
        if old_dtype == df2["c"].dtype and result.dtype != old_dtype:
            try:
                result = result.astype(old_dtype)
            except ValueError:
                pass  # (1.x logs it)
        if (np.issubdtype(old_dtype, np.integer) and np.issubdtype(df2["c"].dtype, np.integer)
                and not np.issubdtype(result.dtype, np.integer)):
            try:
                result = result.astype(old_dtype)
            except ValueError:
                pass
    return result.to_numpy()


def assign_rows(old, n: int, rows, new):
    """
    1.x's assign_in_place(table, choices) for one column, the choices being
    for the rows at positions ``rows`` of a table of ``n`` rows: a column the
    table has as ``_update``; a new one takes the values aligned to the table
    (their dtype if every row gets one, else as pandas fills the gaps, e.g.
    integers become float with NaN).
    """
    if old is not None:
        return _update(old, new, rows)
    df = pd.DataFrame(index=np.arange(n))
    df["c"] = pd.Series(new, index=np.asarray(rows))
    return df["c"].to_numpy()


def load_preprocessor(configs_dirs, settings, constants, top, step, label, skim_accessors=(), df_aliases=()):
    """A model's ``preprocessor`` setting (1.x: SPEC, DF, TABLES) as an assignment spec and the
    tables it reads; (None, []) if there is none. ``skim_accessors``: skim wrappers the step
    gives the preprocessor besides ``skim_dict`` (e.g. ``od_skims``); ``df_aliases``: other names
    the rows go by in the formulas (summarize: ``trips_merged``)."""
    if not settings:
        return None, []
    if isinstance(settings, list):
        raise NotImplementedError("more than one preprocessor is not supported yet")
    tables = list(settings.get("TABLES") or [])
    spec_file = str(settings["SPEC"])
    spec = load_assignment_spec(
        configs_dirs, spec_file if spec_file.endswith(".csv") else spec_file + ".csv",
        constants, skim_accessors=[SKIM_ACCESSOR, *skim_accessors], name=f"{step}_{label}",
        tables=tables, settings=top, df_names=[settings.get("DF", "df"), *df_aliases],
    )
    return spec, tables


def find_spec(configs_dirs, name: str) -> Path:
    return find_config_file([Path(d) for d in configs_dirs], name if name.endswith(".csv") else name + ".csv")


def row_by_row(bound, split=()) -> bool:
    """Whether a bound preprocessor's formulas each work row by row, so a worker process's rows give the
    whole table's values for those rows (multiprocess.py, outputs in workers): no totals or one-value flags,
    no random draws, no skim lookups the rows build, nothing evaluated as 1.x does. (Lookups by ID in a table
    split between the processes are a row's own household's, persons', tours': in the same process, as the
    household steps that ran there rely on.)"""
    if bound.wrappers or bound.n_random:
        return False
    return not any(tr.aggregates or tr.scalar or tr.fallback or tr.random_draws or tr.wrapper
                   for tr in bound.translated)
