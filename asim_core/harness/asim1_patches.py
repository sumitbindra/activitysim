"""
Optional changes to ActivitySim 1.x, applied at run time by the harness
(``run_asim1.py --patch NAME``), so improvements to 1.x can be tested against
an unpatched 1.x run with the same comparison and profiling tools. Nothing
in ActivitySim's own source files is changed.

Patches:

``logsum_dedupe``
    Tour scheduling computes mode choice logsums for every tour and
    departure-duration option. Without a ``tour_departure_and_duration_segments``
    file, 1.x computes one logsum per (tour, departure period, return period,
    duration). The logsum only depends on duration if a mode choice formula
    reads it. When none does, this patch computes one logsum per (tour,
    departure period, return period) instead, and uses it for every
    duration. The logsums are the same numbers, computed fewer times.

``no_numexpr``
    pandas arithmetic in NumPy at any size (see the function).

``numpy2_names``
    Names NumPy 2.0 removed, put back (see the function): 1.x's school
    escorting uses one, and runs only where another package puts it back.

``location_logsum_blocks``
    The location and tour destination choices compute a mode choice logsum
    for every sampled (chooser, destination) row. 1.x joins the persons
    table onto all of those rows and runs the logsum preprocessor on them at
    once; its chunk settings reach only the utilities after that (asim1
    findings, #33). This patch runs that part a block of choosers at a time,
    about ``LOGSUM_BLOCK_ROWS`` rows (250,000; the environment variable
    ``ASIM1_LOGSUM_BLOCK_ROWS`` sets another), and puts the logsums back in
    the rows' order. Each row's logsum is computed from its own row, so the
    numbers are the same.
"""

from __future__ import annotations

import inspect
import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

LOGSUM_BLOCK_ROWS = 250_000


def _logsum_files_mention(state, model_settings, word: str) -> bool:
    """True if any file of the logsum (mode choice) model mentions ``word``. Conservative: plain text search."""
    import yaml

    logsum_yaml = model_settings.LOGSUM_SETTINGS
    paths = [state.filesystem.get_config_file_path(logsum_yaml)]
    settings = yaml.safe_load(open(paths[0])) or {}
    names = [settings.get("SPEC"), settings.get("COEFFICIENTS"), settings.get("COEFFICIENT_TEMPLATE")]
    for key in ("preprocessor", "nontour_preprocessor"):
        pre = settings.get(key) or {}
        if isinstance(pre, dict) and pre.get("SPEC"):
            names.append(pre["SPEC"])
    for name in filter(None, names):
        name = str(name)
        if not name.endswith(".csv"):
            name += ".csv"
        p = state.filesystem.get_config_file_path(name, mandatory=False)
        if p:
            paths.append(p)
    return any(word in open(p).read() for p in paths)


def logsum_dedupe() -> None:
    import activitysim.abm.models.util.vectorize_tour_scheduling as vts

    original_dedupe = vts.dedupe_alt_tdd
    original_logsums = vts.compute_tour_scheduling_logsums
    current = {}

    def compute_tour_scheduling_logsums(state, alt_tdd, tours_merged, tour_purpose, model_settings,
                                        trace_label, *, chunk_sizer):
        current["model_settings"] = model_settings  # dedupe_alt_tdd isn't given the settings
        return original_logsums(state, alt_tdd, tours_merged, tour_purpose, model_settings,
                                trace_label, chunk_sizer=chunk_sizer)

    def dedupe_alt_tdd(state, alt_tdd, tour_purpose, trace_label):
        settings = current.get("model_settings")
        if (
            state.get_injectable("tdd_alt_segments", None) is not None
            or settings is None
            or _logsum_files_mention(state, settings, "duration")
        ):
            return original_dedupe(state, alt_tdd, tour_purpose, trace_label)
        key = alt_tdd.index.name
        periods = (
            alt_tdd[["out_period", "in_period", "duration"]]
            .reset_index()
            .drop_duplicates(subset=[key, "out_period", "in_period"])
            .set_index(key)
        )
        logger.info(f"{trace_label}: logsum_dedupe: {len(alt_tdd)} options -> {len(periods)} logsums")
        return periods, ["out_period", "in_period"]

    vts.compute_tour_scheduling_logsums = compute_tour_scheduling_logsums
    vts.dedupe_alt_tdd = dedupe_alt_tdd


def no_numexpr() -> None:
    """
    pandas evaluates Series arithmetic with numexpr above 1M elements, with
    other number rules than NumPy (asim1 findings, #3). Off: NumPy at any size.

    Only for arithmetic: 1.x's formulas evaluated with ``pd.eval`` keep using
    numexpr, as they do in 1.x by default. (Turning numexpr off with pandas'
    ``compute.use_numexpr`` option, as this patch first did, also switches
    ``pd.eval`` to plain pandas, which changes integer arithmetic: 8-bit
    columns overflow, e.g. 7 * 22 = -102 (asim1 findings, #14).)
    """
    from pandas.core.computation import eval as pandas_eval
    from pandas.core.computation import expressions

    expressions.set_use_numexpr(False)  # arithmetic: NumPy at any size
    # and it stays off: a model's compute_settings (SANDAG's joint and non-mandatory tour scheduling:
    # use_numexpr: true) set pandas' compute.use_numexpr option in a pd.option_context, whose callback
    # turns numexpr on, and on leaving "restores" the option (True), turning it on for the rest of the run
    if not getattr(expressions.set_use_numexpr, "_asim_core_patched", False):
        set_use = expressions.set_use_numexpr

        def keep_off(v=True):
            set_use(False)

        keep_off._asim_core_patched = True
        expressions.set_use_numexpr = keep_off
    original = pandas_eval._check_engine
    if getattr(original, "_asim_core_patched", False):
        return

    def check_engine(engine):  # pd.eval: numexpr unless asked otherwise, as by default
        return original("numexpr" if engine is None else engine)

    check_engine._asim_core_patched = True
    pandas_eval._check_engine = check_engine


def numpy2_names() -> None:
    """
    1.x's school escorting uses ``np.NaN`` (``school_escorting.py``,
    ``create_school_escorting_bundles_table``), which NumPy 2.0 removed. It runs
    only where another package puts the name back: pandera's
    ``_patch_numpy2``, which 1.x loads with its input checker, does in some
    pandera versions. Elsewhere 1.x stops in school escorting with
    ``AttributeError: `np.NaN` was removed in the NumPy 2.0 release`` (MTC
    extended, Windows, NumPy 2.4). This puts back the names that pandera does
    (only those missing), so the result doesn't depend on which versions are
    installed. ``np.NaN`` is ``np.nan``: the numbers are the same.
    """
    names = {"NaN": np.nan, "float_": np.float64, "string_": np.bytes_, "unicode_": np.str_}
    for name, value in names.items():
        if name not in np.__dict__:
            setattr(np, name, value)


def _in_blocks(original, sample_arg: str, rows: int):
    """``original`` (adds logsum columns to the sample table it's given and returns it), run on blocks of the
    sample's choosers (its index) of about ``rows`` rows each; the new columns put back in the sample's order."""
    signature = inspect.signature(original)

    def run(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        sample = bound.arguments[sample_arg]
        if len(sample) <= rows:
            return original(*args, **kwargs)
        ids = sample.index.to_numpy()
        choosers, first, counts = np.unique(ids, return_index=True, return_counts=True)
        order = np.argsort(first)  # the choosers in the order they first appear
        choosers, counts = choosers[order], counts[order]
        ends = np.searchsorted(np.cumsum(counts), np.arange(rows, len(sample), rows), side="left") + 1
        blocks = np.split(choosers, np.unique(np.minimum(ends, len(choosers))))
        logger.info(f"location_logsum_blocks: {len(sample)} rows, {len(choosers)} choosers, {len(blocks)} blocks")
        added = {}
        for block in filter(len, blocks):
            at = np.flatnonzero(np.isin(ids, block))
            bound.arguments[sample_arg] = sample.iloc[at].copy()
            part = original(*bound.args, **bound.kwargs)
            for col in part.columns.difference(sample.columns, sort=False):
                if col not in added:
                    added[col] = np.empty(len(sample), dtype=part[col].dtype)
                added[col][at] = part[col].to_numpy()
        for col, values in added.items():
            sample[col] = values
        return sample

    return run


def location_logsum_blocks() -> None:
    import activitysim.abm.models.location_choice as location_choice
    import activitysim.abm.models.util.tour_destination as tour_destination

    rows = int(os.environ.get("ASIM1_LOGSUM_BLOCK_ROWS", LOGSUM_BLOCK_ROWS))
    for module, name, sample_arg in ((location_choice, "run_location_logsums", "location_sample_df"),
                                     (tour_destination, "run_destination_logsums", "destination_sample")):
        original = getattr(module, name)
        if getattr(original, "_asim_core_patched", False):
            continue
        run = _in_blocks(original, sample_arg, rows)
        run._asim_core_patched = True
        setattr(module, name, run)


PATCHES = {"logsum_dedupe": logsum_dedupe, "no_numexpr": no_numexpr, "numpy2_names": numpy2_names,
           "location_logsum_blocks": location_logsum_blocks}


def apply(names) -> None:
    for name in names or []:
        if name not in PATCHES:
            raise KeyError(f"unknown patch '{name}'; available: {sorted(PATCHES)}")
        PATCHES[name]()
