"""
Shadow pricing for school and workplace location, as ActivitySim 1.x does it
(``activitysim/abm/tables/shadow_pricing.py``: ``ShadowPriceCalculator``;
``abm/models/location_choice.py``: ``iterate_location_choice``).

Location choice runs up to ``MAX_ITERATIONS`` times. After each run, the
persons choosing each zone, per segment (the modeled size), are compared with
each zone's size (the desired size: the ``<selector>_destination_size`` table
``initialize_households`` makes, scaled to the choosers when 1.x scales it);
the run stops when few enough zones are off. Before each later run, every
zone's shadow price is updated, by one of three methods
(``SHADOW_PRICE_METHOD``):

- ``ctramp``: the price multiplies the zone's size term
  (``shadow_price_size_term_adjustment``); each run, it's multiplied by the
  desired size over the modeled size (damped by ``DAMPING_FACTOR``); zones
  nobody chose keep theirs. Full runs only (``households_sample_size: 0``).
- ``daysim``: the price is added to the utility
  (``shadow_price_utility_adjustment``), moved by the log of how far the
  modeled size should move, within ``DAYSIM_PERCENT_TOLERANCE`` and
  ``DAYSIM_ABSOLUTE_TOLERANCE``. Full runs only.
- ``simulation``: zones whose share of the choosers is at or above their
  share of a land use target column (``<selector>_segmentation_targets``)
  are closed (price -999, never reopened), and some of the persons who chose
  them, drawn with each person's next random number, choose again; the
  others keep their choices. School and workplace only.

Every run of a person's choice uses that person's next random numbers, as
1.x's (its random offsets aren't reset between runs). Prices can start from
a saved file (``LOAD_SAVED_SHADOW_PRICES``, the model's
``SAVED_SHADOW_PRICE_TABLE_NAME`` in the data folder), then run
``MAX_ITERATIONS_SAVED`` times. The final prices become the model's
``SHADOW_PRICE_TABLE``.

The arithmetic is 1.x's, with pandas, so the prices and the convergence
checks are the same to the last bit; it's done once per run on a
zones x segments table, which costs nothing next to the choices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

METHODS = ("ctramp", "daysim", "simulation")

# 1.x's ShadowPriceSettings defaults
DEFAULTS = {
    "shadow_pricing_models": None,
    "LOAD_SAVED_SHADOW_PRICES": True,
    "MAX_ITERATIONS": 5,
    "MAX_ITERATIONS_SAVED": 1,
    "SIZE_THRESHOLD": 10,
    "PERCENT_TOLERANCE": 5,
    "FAIL_THRESHOLD": 10,
    "SHADOW_PRICE_METHOD": "ctramp",
    "DAMPING_FACTOR": 1,
    "SCALE_SIZE_TABLE": False,
    "DAYSIM_ABSOLUTE_TOLERANCE": 50,
    "DAYSIM_PERCENT_TOLERANCE": 10,
    "TARGET_THRESHOLD": 20,
    "workplace_segmentation_targets": None,
    "school_segmentation_targets": None,
    "WRITE_ITERATION_CHOICES": False,
    "SEGMENT_TO_NAME": None,  # deprecated in 1.x, ignored
}
CLOSED = -999  # simulation: a zone no longer open to the segment


@dataclass
class ShadowPlan:
    """What a location choice step's shadow pricing needs to know before running."""

    selector: str                 # MODEL_SELECTOR (school, workplace)
    settings: dict                # shadow_pricing.yaml with 1.x's defaults
    size_table: str               # <selector>_destination_size
    targets: dict = field(default_factory=dict)  # simulation: segment -> land use column
    saved_file: Path | None = None  # warm start: the saved prices' file
    price_table: str | None = None  # SHADOW_PRICE_TABLE

    @property
    def method(self) -> str:
        return self.settings["SHADOW_PRICE_METHOD"]


def shadow_settings(configs_dirs) -> dict:
    from ..spec.legacy import read_settings

    raw = read_settings(configs_dirs, "shadow_pricing.yaml") or {}
    unknown = sorted(set(raw) - set(DEFAULTS) - {"inherit_settings"})
    if unknown:
        raise ValueError(f"shadow_pricing.yaml: unknown settings {unknown}")  # 1.x: extra="forbid"
    return {**DEFAULTS, **raw}


def full_model_run(top: dict, households_sample_size: int | None) -> bool:
    """1.x: ``households_sample_size == 0`` (not set is not a full run)."""
    size = households_sample_size if households_sample_size is not None else top.get("households_sample_size")
    return size == 0


def shadow_plan(configs_dirs, data_dirs, step_settings: dict, top: dict, step: str,
                households_sample_size: int | None = None) -> ShadowPlan | None:
    """The step's shadow pricing, or None when 1.x wouldn't shadow price it (off in
    settings.yaml; ctramp or daysim on a sample of households; simulation for a model
    other than school or workplace: 1.x warns and runs without)."""
    if not top.get("use_shadow_pricing"):
        return None
    s = shadow_settings(configs_dirs)
    method = s["SHADOW_PRICE_METHOD"]
    if method not in METHODS:
        raise ValueError(f"shadow_pricing.yaml: SHADOW_PRICE_METHOD {method!r} is not one of {list(METHODS)}")
    selector = step_settings["MODEL_SELECTOR"]
    if method != "simulation" and not full_model_run(top, households_sample_size):
        logger.warning(f"{step}: only the 'simulation' shadow price method works on a sample of households; "
                       f"not shadow pricing {selector} (as 1.x)")
        return None
    if method == "simulation" and selector not in ("workplace", "school"):
        logger.warning(f"{step}: the 'simulation' shadow price method is only for workplace and school; "
                       f"not shadow pricing {selector} (as 1.x)")
        return None
    models = s.get("shadow_pricing_models") or {}
    if selector not in models:
        # 1.x makes the desired size table only for these models (add_size_tables)
        raise ValueError(f"shadow_pricing.yaml: shadow_pricing_models has no '{selector}' "
                         f"(1.x makes no {selector}_destination_size table without it)")
    targets = {}
    if method == "simulation":
        targets = dict(s.get(f"{selector}_segmentation_targets") or {})
        if not targets:
            raise ValueError(f"shadow_pricing.yaml: simulation needs {selector}_segmentation_targets")
        missing = [seg for seg in step_settings["SEGMENT_IDS"] if seg not in targets]
        if missing:  # 1.x's check_fit and update look up every segment's target
            raise ValueError(f"shadow_pricing.yaml: {selector}_segmentation_targets has no {missing}")
    saved = None
    name = step_settings.get("SAVED_SHADOW_PRICE_TABLE_NAME")
    if s["LOAD_SAVED_SHADOW_PRICES"] and name:
        for d in data_dirs:
            if (Path(d) / name).exists():
                saved = Path(d) / name
                break
        else:
            logger.warning(f"{step}: no saved shadow prices {name} in the data folders; starting cold (as 1.x)")
    return ShadowPlan(selector=selector, settings=s, size_table=f"{selector}_destination_size",
                      targets=targets, saved_file=saved, price_table=step_settings.get("SHADOW_PRICE_TABLE"))


class ShadowPricer:
    """One location choice step's shadow prices across its runs (1.x's ShadowPriceCalculator,
    one process)."""

    def __init__(self, plan: ShadowPlan, segment_ids: dict, desired: pd.DataFrame,
                 land_use: pd.DataFrame | None = None):
        self.plan = plan
        self.s = plan.settings
        self.method = plan.method
        self.segment_ids = dict(segment_ids)
        self.desired_size = desired.sort_index()
        self.target_threshold = self.s["TARGET_THRESHOLD"]
        prices = None
        if plan.saved_file is not None:
            prices = pd.read_csv(plan.saved_file, index_col=0)
            logger.info(f"loaded saved shadow prices from {plan.saved_file}")
        self.max_iterations = self.s["MAX_ITERATIONS"] if prices is None else self.s["MAX_ITERATIONS_SAVED"]
        if prices is None:
            initial = 1.0 if self.method == "ctramp" else 0.0
            prices = pd.DataFrame(data=initial, columns=self.desired_size.columns, index=self.desired_size.index)
        self.shadow_prices = prices
        self.modeled_size = None
        self.choices_synced = None
        self.num_fail = pd.DataFrame(index=self.desired_size.columns)
        self.max_abs_diff = pd.DataFrame(index=self.desired_size.columns)
        self.max_rel_diff = pd.DataFrame(index=self.desired_size.columns)
        self.choices_by_iteration = pd.DataFrame()
        self.global_pending_persons = 1  # one process: never 0 (1.x counts it only across processes)
        self.sampled_persons = pd.Series(dtype=np.int64)
        self.target = {}
        if self.method == "simulation":
            for segment, column in plan.targets.items():
                if segment not in self.shadow_prices.columns:
                    raise ValueError(f"{segment} is not in {list(self.shadow_prices.columns)}")
                self.target[segment] = land_use[column]

    # --- what location choice reads --------------------------------------------------------

    def adjustments(self, segment) -> tuple:
        """(size term adjustment, utility adjustment): a value each, or a Series by zone."""
        if self.method == "ctramp":
            return self.shadow_prices[segment], 0
        return 1, self.shadow_prices[segment]

    # --- after each run ---------------------------------------------------------------------

    def set_choices(self, choices: pd.Series, segment_ids: pd.Series, processes=None) -> None:
        """This process's choices (zone by person ID) and segments. ``processes``: the worker
        processes running the step side by side (``processes.py``): the modeled size becomes every
        process's added up, as 1.x's synchronize_modeled_size, and with it the count of processes
        that had persons to choose again (1.x's global_pending_persons; in one process, always 1)."""
        modeled_size = pd.DataFrame(index=self.desired_size.index)
        for seg_name in self.desired_size:
            segment_choices = choices[(segment_ids == self.segment_ids[seg_name])]
            modeled_size[seg_name] = segment_choices.value_counts()
        modeled_size = modeled_size.fillna(0).astype(int)
        if processes is not None and processes.count > 1:
            total = processes.total(f"{self.plan.selector}_modeled_size", modeled_size.to_numpy())
            modeled_size = pd.DataFrame(total, index=modeled_size.index, columns=modeled_size.columns)
            pending = processes.total(f"{self.plan.selector}_pending", np.int64(len(self.sampled_persons) > 0))
            self.global_pending_persons = int(pending)
        self.modeled_size = modeled_size
        self.choices_synced = choices.rename("choice")  # 1.x: choices_df['choice']

    def check_fit(self, iteration: int) -> bool:
        size_threshold = self.s["SIZE_THRESHOLD"]
        percent_tolerance = self.s["PERCENT_TOLERANCE"]
        fail_threshold = self.s["FAIL_THRESHOLD"]
        if self.s["WRITE_ITERATION_CHOICES"]:
            self.choices_by_iteration[iteration] = self.choices_synced
        if self.method != "simulation":
            modeled_size = self.modeled_size
            desired_size = self.desired_size
            abs_diff = (desired_size - modeled_size).abs()
            self.rel_diff = abs_diff / modeled_size
            self.rel_diff.where(desired_size >= size_threshold, 0, inplace=True)
            self.rel_diff.where(self.rel_diff > (percent_tolerance / 100.0), 0, inplace=True)
            self.num_fail["iter%s" % iteration] = (self.rel_diff > 0).sum()
            self.max_abs_diff["iter%s" % iteration] = abs_diff.max()
            self.max_rel_diff["iter%s" % iteration] = self.rel_diff.max()
            total_fails = (self.rel_diff > 0).values.sum()
            max_fail = (fail_threshold / 100.0) * int(np.prod(desired_size.shape))
            converged = total_fails <= max_fail
        else:
            rel_diff_df = pd.DataFrame(index=self.shadow_prices.index)
            abs_diff_df = pd.DataFrame(index=self.shadow_prices.index)
            for segment in self.segment_ids:
                desired_size = self.target[segment]
                modeled_size = self._modeled_for_target(segment)
                desired_share = desired_size / desired_size.sum()
                modeled_share = modeled_size / modeled_size.sum()
                abs_diff_df[segment] = (desired_size - modeled_size).abs()
                rel_diff = desired_share / modeled_share
                rel_diff = np.where((desired_size <= self.target_threshold)
                                    | (np.abs(1 - rel_diff) < (percent_tolerance / 100.0)), 0, rel_diff)
                rel_diff_df[segment] = rel_diff
            self.rel_diff = rel_diff_df.max(axis=1)
            abs_diff = abs_diff_df.max(axis=1)
            self.num_fail["iter%s" % iteration] = (self.rel_diff > 0).sum()
            self.max_abs_diff["iter%s" % iteration] = abs_diff.max()
            self.max_rel_diff["iter%s" % iteration] = rel_diff.max()
            total_fails = (self.rel_diff > 0).values.sum()
            max_fail = (fail_threshold / 100.0) * int(np.prod(desired_size.shape))
            converged = (total_fails <= np.ceil(max_fail)) | ((iteration > 1) & (self.global_pending_persons == 0))
        logger.info(f"check_fit {self.plan.selector} iteration: {iteration} converged: {converged} "
                    f"max_fail: {max_fail} total_fails: {total_fails}")
        return bool(converged)

    def _modeled_for_target(self, segment):
        """The segment's modeled size, plus every other segment's with the same target (1.x)."""
        modeled_size = self.modeled_size[segment]
        for other in self.segment_ids:
            if (segment != other) & (self.target[segment].equals(self.target[other])):
                modeled_size = modeled_size + self.modeled_size[other]
        return modeled_size

    # --- before the next run ----------------------------------------------------------------

    def update(self, segment_of: pd.Series, choose) -> None:
        """New shadow prices from the last run's modeled size. ``simulation``: also the persons
        who choose again (``sampled_persons``); ``segment_of``: every chooser's segment, by
        person ID; ``choose(ids, probs)``: a choice per person among the columns of ``probs``,
        with each person's next random number (1.x's make_choices)."""
        if self.method == "ctramp":
            damping_factor = self.s["DAMPING_FACTOR"]
            if not 0 < damping_factor <= 1:
                raise ValueError(f"shadow_pricing.yaml: DAMPING_FACTOR {damping_factor} is not in (0, 1]")
            new_scale_factor = self.desired_size / self.modeled_size
            damped_scale_factor = 1 + (new_scale_factor - 1) * damping_factor
            new_shadow_prices = self.shadow_prices * damped_scale_factor
            new_shadow_prices.where(self.modeled_size > 0, self.shadow_prices, inplace=True)
            self.shadow_prices = new_shadow_prices
        elif self.method == "daysim":
            absolute_tolerance = self.s["DAYSIM_ABSOLUTE_TOLERANCE"]
            percent_tolerance = self.s["DAYSIM_PERCENT_TOLERANCE"] / 100.0
            if not 0 <= percent_tolerance <= 1:
                raise ValueError("shadow_pricing.yaml: DAYSIM_PERCENT_TOLERANCE is not between 0 and 100")
            target = np.where(
                self.modeled_size > self.desired_size,
                np.minimum(self.modeled_size, np.minimum(self.desired_size * (1 + percent_tolerance),
                                                         self.desired_size + absolute_tolerance)),
                np.maximum(self.modeled_size, np.maximum(self.desired_size * (1 - percent_tolerance),
                                                         self.desired_size - absolute_tolerance)),
            )
            adjustment = np.log(np.maximum(target, 0.01) / np.maximum(self.modeled_size, 1))
            self.shadow_prices = self.shadow_prices + adjustment
        else:
            self._update_simulation(segment_of, choose)

    def _update_simulation(self, segment_of, choose):
        percent_tolerance = self.s["PERCENT_TOLERANCE"]
        sampled_persons = pd.Series(dtype=np.int64)
        choices_synced = self.choices_synced
        if not isinstance(choices_synced, pd.DataFrame):
            choices_synced = choices_synced.to_frame()
        segment_values = set(self.segment_ids.values())
        if not segment_values.intersection(set(segment_of.reindex(choices_synced.index).dropna().unique())):
            raise ValueError(f"no overlap between SEGMENT_IDS values ({sorted(segment_values)}) and the "
                             f"choosers' segments for {self.plan.selector} simulation shadow pricing")
        choices_synced = choices_synced.merge(segment_of.rename("segment"), how="left", left_index=True,
                                              right_index=True)
        for segment in self.segment_ids:
            desired_size = self.target[segment]
            modeled_size = self._modeled_for_target(segment)
            desired_share = desired_size / desired_size.sum()
            modeled_share = modeled_size / modeled_size.sum()
            sprice = desired_share / modeled_share
            sprice.fillna(0, inplace=True)
            sprice.replace([np.inf, -np.inf], 0, inplace=True)
            old_shadow_prices = self.shadow_prices[segment].values
            new_shadow_prices = np.where((sprice <= 1 + percent_tolerance / 100), CLOSED, 0)
            # zones closed stay closed
            new_shadow_prices = np.where((old_shadow_prices == CLOSED) & (new_shadow_prices != CLOSED),
                                         old_shadow_prices, new_shadow_prices)
            self.shadow_prices[segment] = new_shadow_prices
            zonal_sample_rate = 1 - sprice
            overpredicted_zones = self.shadow_prices[self.shadow_prices[segment] == CLOSED].index
            zones_outside_tol = zonal_sample_rate[zonal_sample_rate > percent_tolerance / 100].index
            small_zones = desired_size[desired_size <= self.target_threshold].index
            choices = choices_synced[
                (choices_synced["choice"].isin(overpredicted_zones))
                & (choices_synced["choice"].isin(zones_outside_tol))
                & ~(choices_synced["choice"].isin(small_zones))
                & (choices_synced["segment"] == self.segment_ids[segment])
            ]["choice"]
            converged = len(overpredicted_zones) == len(self.shadow_prices)
            if len(choices) > 0 and not converged:
                sample_rates = choices.map(zonal_sample_rate.to_dict())
                # 1.x: logit.make_choices on [1 - rate, rate], each person's next random number
                probs = np.column_stack([(1 - sample_rates).to_numpy(), sample_rates.to_numpy()])
                current = np.asarray(choose(choices.index.to_numpy(), probs))
                current_sample = pd.Series(current, index=choices.index)
                current_sample = current_sample[current_sample == 1]
                sampled_persons = current_sample if len(sampled_persons) == 0 else pd.concat(
                    [sampled_persons, current_sample])
        self.sampled_persons = sampled_persons

    # --- tables and trace files -------------------------------------------------------------

    def log_convergence(self) -> None:
        logger.info("\nshadow_pricing max_abs_diff\n%s" % self.max_abs_diff)
        logger.info("\nshadow_pricing max_rel_diff\n%s" % self.max_rel_diff)
        logger.info("\nshadow_pricing num_fail\n%s" % self.num_fail)

    def write_trace_files(self, trace_dir: Path | None, iteration: int) -> None:
        """1.x's write_trace_files: desired size (first run), modeled size and prices (each run)."""
        if trace_dir is None:
            return
        trace_dir.mkdir(parents=True, exist_ok=True)
        sel = self.plan.selector
        if iteration == 1:
            self.desired_size.to_csv(trace_dir / f"shadow_price_{sel}_desired_size.csv")
        self.modeled_size.to_csv(trace_dir / f"shadow_price_{sel}_modeled_size_{iteration}.csv")
        self.shadow_prices.to_csv(trace_dir / f"shadow_price_{sel}_shadow_prices_{iteration}.csv")

    def write_choices(self, trace_dir: Path | None) -> None:
        if trace_dir is not None and self.s["WRITE_ITERATION_CHOICES"]:
            trace_dir.mkdir(parents=True, exist_ok=True)
            self.choices_by_iteration.to_csv(trace_dir / f"{self.plan.selector}_choices_by_shadow_price_iteration.csv")
