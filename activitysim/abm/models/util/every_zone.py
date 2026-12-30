# ActivitySim
# See full license in LICENSE.txt.
"""
Destination choice over every zone with compiled loops (the destination_kernel setting).

It makes the choices that disable_destination_sampling makes, from the same settings,
specs and random numbers, but without a table that has a row for each chooser and zone:
activitysim.core.every_zone works out what depends only on zones once for everybody.
"""
from __future__ import annotations

import contextlib
import logging
import time

import numpy as np
import pandas as pd

from activitysim.abm.models.util import logsums as logsum
from activitysim.core import (
    config,
    expressions,
    logit,
    los,
    simulate,
    tracing,
    workflow,
)
from activitysim.core.configuration.logit import (
    TourLocationComponentSettings,
    TourModeComponentSettings,
)
from activitysim.core.every_zone import split
from activitysim.core.every_zone.formulas import Formulas
from activitysim.core.every_zone.split import LOT, CantSplit, Split, Table, intern
from activitysim.core.every_zone.tables import (
    AT_ONCE,
    Choosers,
    Kernel,
    Lots,
    Nests,
    SameLot,
    SmallZones,
)
from activitysim.core.interaction_sample import resolve_sample_method
from activitysim.core.random import SimpleChannel
from activitysim.core.util import reindex

logger = logging.getLogger(__name__)


def start(
    state: workflow.State,
    network_los: los.Network_LOS,
    trace_label: str,
    estimator=None,
    want_sample_table: bool = False,
    skip_choice: bool = False,
) -> EveryZone | None:
    """
    What chooses among every zone for a model component, if the settings ask for it.

    Estimation, and logsums without a choice (for disaggregate accessibilities), always
    use the regular code.
    """
    settings = state.settings
    if not settings.destination_kernel or estimator or skip_choice:
        return None
    if not settings.disable_destination_sampling:
        raise ValueError(
            "destination_kernel chooses among every zone: "
            "it needs disable_destination_sampling: True"
        )
    with explained(trace_label):
        if network_los.zone_system not in (los.ONE_ZONE, los.TWO_ZONE):
            raise CantSplit("a model with three zone systems")
        if want_sample_table:
            raise CantSplit("sample tables (want_dest_choice_sample_tables)")
    if settings.trace_hh_id:
        logger.warning(f"{trace_label}: destination_kernel writes no trace files")
    return EveryZone(state, network_los)


@contextlib.contextmanager
def explained(trace_label):
    try:
        yield
    except CantSplit as err:
        raise CantSplit(
            f"destination_kernel can't run {trace_label}: {err}. "
            f"Without it (destination_kernel: False) the regular code chooses "
            f"among every zone."
        ) from err


def _no_values(env):
    raise CantSplit(
        "a formula does more with a mode choice logsum than add it up or rule zones "
        "out by it"
    )


class EveryZone:
    """Chooses destinations for the segments of one model component."""

    def __init__(self, state: workflow.State, network_los: los.Network_LOS):
        self.state, self.network_los = state, network_los
        small = None
        if network_los.zone_system == los.TWO_ZONE:
            small = SmallZones(
                network_los.get_skim_dict("maz"),
                network_los.get_maz_to_taz_series(state),
                network_los.maz_to_maz_df,
                network_los.maz_ceiling,
            )
        self.kernel = Kernel(
            network_los.get_skim_dict("taz"),
            state.settings.destination_kernel_gigabytes,
            small,
            picking=small is not None and state.settings.want_dest_choice_presampling,
        )
        self.logsums = [Table(intern("logsum", j), _no_values) for j in range(2)]
        self.rows, self.periods = {}, {}
        self.picks, self.lots, self.once = None, None, {}

    def location_choices(
        self,
        segment_name: str,
        choosers: pd.DataFrame,
        dest_size_terms: pd.DataFrame,
        model_settings: TourLocationComponentSettings,
        want_logsums: bool,
        trace_label: str,
    ) -> pd.DataFrame:
        """What run_location_choice finds for a segment."""
        purpose = model_settings.LOGSUM_TOUR_PURPOSE
        if isinstance(purpose, dict):
            purpose = purpose[segment_name]
        names = {
            "segment_size": segment_name,
            "timeframe": "timeless",
            "reindex": reindex,
            "land_use": self.state.get_dataframe("land_use"),
        }
        return self._tour_choices(
            segment_name,
            purpose,
            choosers.copy(),
            choosers.copy(),
            dest_size_terms,
            "home_zone_id",
            names,
            model_settings,
            want_logsums,
            tracing.extend_trace_label(trace_label, segment_name),
        )

    def tour_choices(
        self,
        segment_name: str,
        tours: pd.DataFrame,
        persons_merged: pd.DataFrame,
        size_terms: pd.DataFrame,
        model_settings: TourLocationComponentSettings,
        want_logsums: bool,
        trace_label: str,
    ) -> pd.DataFrame:
        """What run_tour_destination finds for a segment."""
        person = model_settings.CHOOSER_ID_COLUMN
        tours = tours.sort_index()
        return self._tour_choices(
            segment_name,
            segment_name,
            tours.merge(persons_merged, left_on=person, right_index=True, how="left"),
            tours[[person]].merge(
                persons_merged, left_on=person, right_index=True, how="left"
            ),
            size_terms,
            model_settings.CHOOSER_ORIG_COL_NAME,
            {"timeframe": "timeless"},
            model_settings,
            want_logsums,
            trace_label,
        )

    def _tour_choices(
        self,
        segment_name,
        purpose,
        choosers,
        logsum_choosers,
        size_terms,
        orig_col,
        names,
        model_settings,
        want_logsums,
        trace_label,
    ):
        state, alt_col = self.state, model_settings.ALT_DEST_COL_NAME
        logger.info(f"Running {trace_label} with {len(choosers)} choosers")
        with explained(trace_label):
            self._offer(size_terms.index)
            if self.kernel.picking:
                self._pick_for_tours(choosers, size_terms.size_term, model_settings)

            nests, legs = Nests([alt_col]), []
            if model_settings.LOGSUM_SETTINGS:
                settings = TourModeComponentSettings.model_validate(
                    state.filesystem.read_model_settings(model_settings.LOGSUM_SETTINGS)
                )
                logsum.set_tour_periods(
                    logsum_choosers, purpose, model_settings, self.network_los
                )
                skims = logsum.setup_skims(
                    self.network_los,
                    logsum_choosers,
                    add_periods=False,
                    include_pnr_skims=settings.include_pnr_for_logsums,
                    orig_col_name=model_settings.CHOOSER_ORIG_COL_NAME,
                    dest_col_name=alt_col,
                )
                lot = {}
                if settings.include_pnr_for_logsums:
                    lot["pnr_zone_id"] = self._set_up_lots(
                        logsum_choosers,
                        size_terms.size_term > 0,
                        skims,
                        trace_label,
                    )
                nests, leg = self._mode_utilities(
                    self._formulas(logsum_choosers, alt_col, lot),
                    settings,
                    purpose,
                    getattr(settings, model_settings.LOGSUM_PREPROCESSOR, None),
                    skims,
                    trace_label,
                )
                legs = [leg]

            by_zone = {c: self._by_zone(size_terms[c]) for c in size_terms.columns}
            by_zone["mode_choice_logsum"] = (
                Split.table(self.logsums[0]) if legs else Split.single(0.0)
            )
            skims = self.network_los.get_default_skim_dict().wrap(orig_col, alt_col)
            names = {
                "skims": skims,
                "orig_col_name": skims.orig_key,
                "dest_col_name": skims.dest_key,
                **names,
                **(model_settings.CONSTANTS or {}),
            }
            formulas = self._formulas(choosers, alt_col, by_zone)
            for which in ("preprocessor", "alts_preprocessor_simulate"):
                formulas.annotate(
                    getattr(model_settings, which, None), names, trace_label
                )
            # the regular code offers only zones with a size, whatever the spec says
            lines = self._destination_utility(
                formulas, segment_name, names, model_settings
            )
            lines.append((-999.0, self._by_zone(~(size_terms.size_term > 0))))
            at, logsums, mode_logsums = self._choose(choosers, nests, legs, lines)

        if self.lots is not None and self.lots.failed:
            logit.report_bad_choices(
                state,
                choosers.index.isin(choosers.index[self.lots.failed]),
                choosers,
                skip_failed_choices=state.settings.skip_failed_choices,
                trace_label=trace_label,
                msg="no park and ride lot is possible",
            )
        bad = at < 0
        if bad.any():
            logit.report_bad_choices(
                state,
                pd.Series(bad, index=choosers.index),
                choosers,
                skip_failed_choices=state.settings.skip_failed_choices,
                trace_label=trace_label,
                msg="no destination is possible",
            )
            at = at.clip(0)  # their households are skipped
        choices = pd.DataFrame({"choice": self.kernel.zones[at]}, index=choosers.index)
        if want_logsums:
            choices["logsum"] = logsums
            choices["mode_choice_logsum"] = mode_logsums[:, 0] if legs else 0.0
        return choices

    def trip_choices(
        self,
        primary_purpose: str,
        trips: pd.DataFrame,
        tours_merged: pd.DataFrame,
        size_terms,
        model_settings,
        skim_hotel,
        want_logsums: bool,
        trace_label: str,
    ) -> pd.DataFrame:
        """What choose_trip_destination finds: trips with no possible zone are left out."""
        state, alt_col = self.state, model_settings.ALT_DEST_COL_NAME
        logger.info(f"Running {trace_label} with {len(trips)} trips")
        with explained(trace_label):
            self._offer(size_terms.df.index)
            nothing = self._pick_for_trips(trips, size_terms.df)

            nests, legs = Nests([alt_col]), []
            if model_settings.LOGSUM_SETTINGS:
                settings = state.filesystem.read_model_settings(
                    model_settings.LOGSUM_SETTINGS
                )
                merged = trips.merge(
                    tours_merged, left_on="tour_id", right_index=True, how="left"
                )
                # (the second leg sees the columns that were added for the first)
                formulas = self._formulas(merged, alt_col)
                for skims in skim_hotel.logsum_legs():
                    nests, leg = self._mode_utilities(
                        formulas,
                        settings,
                        primary_purpose,
                        settings.get("preprocessor"),
                        {"timeframe": "trip", **skims},
                        trace_label,
                    )
                    legs.append(leg)

            by_zone = {
                f"{name}_logsum": Split.table(self.logsums[j])
                if legs
                else Split.single(0.0)
                for j, name in enumerate(("od", "dp"))
            }
            names = {
                **model_settings.CONSTANTS,
                "size_terms": size_terms,
                "size_terms_array": size_terms.df.to_numpy(),
                "timeframe": "trip",
                "land_use": state.get_dataframe("land_use"),
                **skim_hotel.sample_skims(presample=False),
            }
            formulas = self._formulas(trips.copy(), alt_col, by_zone)
            formulas.annotate(
                model_settings.alts_preprocessor_simulate, names, trace_label
            )
            lines = self._destination_utility(
                formulas, primary_purpose, names, model_settings
            )
            lines += nothing
            at, logsums, _ = self._choose(trips, nests, legs, lines)

        choices = pd.DataFrame({"choice": self.kernel.zones[at]}, index=trips.index)
        if want_logsums:
            choices["logsum"] = logsums
        return choices[at >= 0]

    def finish(self, trace_label: str):
        """Say how long it took, and how much memory the zone tables."""
        kernel = self.kernel
        seconds = ", ".join(f"{k} {v:.1f} s" for k, v in kernel.seconds.items())
        logger.info(
            f"{trace_label} every zone: {seconds}, "
            f"zone tables of {kernel.most * 4 / 2**20:.0f} MB"
        )
        split.forget()

    # ------------------------------------------------------------------------------

    def _offer(self, zones):
        self.began = time.perf_counter()
        self.kernel.offer(zones)
        self.rows, self.periods, self.lots = {}, {}, None
        # every zone is there once, as in a sample of all: nothing to correct for
        self.once = {"prob": Split.single(1.0), "pick_count": Split.single(1)}

    def _pick_for_tours(self, choosers, size_term, model_settings):
        """In a two zone system: the MAZ in each TAZ, as tour_destination draws them."""
        zones = size_term.index
        tazs = self.network_los.map_maz_to_taz(zones)
        if self._by_taz(model_settings):
            tazs = pd.unique(tazs)
        else:
            tazs = np.unique(tazs[(size_term > 0).to_numpy()])
        self._pick(
            choosers,
            size_term.to_numpy()[:, None],
            np.zeros(len(choosers), int),
            np.argsort(zones.to_numpy(), kind="stable"),
            tazs,
        )

    def _pick_for_trips(self, trips, sizes):
        """
        In a two zone system: the MAZ in each TAZ, as trip_destination draws them.

        Returns lines of the destination utility for TAZs with nothing for the purpose.
        """
        if not self.kernel.picking:
            return []
        settings = self.state.settings
        if settings.sharrow or settings.use_explicit_error_terms:
            tazs = self.state.get_dataframe("land_use_taz").index
        else:
            tazs = np.unique(self.network_los.map_maz_to_taz(sizes.index))
        mazs = self.network_los.get_maz_to_taz_series(self.state).index
        kind, purposes = pd.factorize(trips.purpose)
        nothing = self._pick(
            trips,
            sizes[purposes].to_numpy(),
            kind,
            np.argsort(mazs.get_indexer(sizes.index)),
            np.asarray(tazs),
        )
        return [(-999.0, nothing)]

    def _by_taz(self, model_settings):
        """Whether each TAZ has a random number of its own, whichever are on offer."""
        return (
            self.state.settings.use_explicit_error_terms
            and resolve_sample_method(self.state, model_settings) == "poisson"
        )

    def _pick(self, choosers, sizes, kind, order, tazs):
        """Set up the draw; returns which zones have nothing for a chooser."""
        rng = self.state.get_rn_generator()
        rand = rng.reserve_for_df(pd.DataFrame(index=choosers.index), n=len(tazs))
        self.picks, shares = self.kernel.picks(sizes, kind, order, tazs, rand)
        # (nothing can be chosen where the share is 0)
        prob = np.where(shares > 0, shares, 1.0)
        self.once["prob"] = self._by_kind(prob, kind)
        return self._by_kind(shares == 0, kind)

    def _by_kind(self, values, kind):
        """A number for each zone, from the column for a chooser's kind."""
        kinds = [self._by_zone(column) for column in values.T]
        if len(kinds) == 1:
            return kinds[0]
        key = intern("kind", split.fingerprint(kind))
        total = sum(
            Split.column(intern("is kind", key, j), kind == j) * column
            for j, column in enumerate(kinds)
        )
        return Split(total.terms, values.dtype == bool)

    def _set_up_lots(self, choosers, offered, skims, trace_label):
        """
        Set up the choice of a park and ride lot on the way to every zone.

        It follows run_park_and_ride_lot_choice, which would have a row for each chooser
        and zone. Returns the number of the zone that the lot is in.
        """
        # (it imports logsums.py, which imports it: this file can't be the first to do so)
        from activitysim.abm.models.park_and_ride_lot_choice import (
            ParkAndRideLotChoiceSettings,
            filter_chooser_to_transit_accessible_destinations,
            remove_missing_tables,
            run_park_and_ride_lot_choice,
        )

        state, network_los = self.state, self.network_los
        settings = ParkAndRideLotChoiceSettings.read_settings_file(
            state.filesystem, "park_and_ride_lot_choice.yaml"
        )
        trace_label = tracing.extend_trace_label(trace_label, "pnr_lot_choice")
        orig_col, alt_col = skims["orig_col_name"], skims["dest_col_name"]
        land_use = state.get_dataframe("land_use")
        lots = land_use[land_use[settings.LANDUSE_PNR_SPACES_COLUMN] > 0].copy()
        lots["pnr_zone_id"], lots["pnr_lot_full"] = lots.index, 0
        zones, offered = self.kernel.zones, offered.to_numpy()
        number_of = np.append(lots.index.to_numpy(), -1)  # (at -1: none)
        number = Split.table(
            Table(
                intern("lot number"), lambda env: number_of[env.rows[LOT]], rows=(LOT,)
            )
        )

        names = {**state.get_global_constants(), **settings.CONSTANTS}
        n, count = len(choosers), int(offered.sum())
        if self.picks is not None:
            count = len(np.unique(self.kernel.column[offered]))
        eligible = filter_chooser_to_transit_accessible_destinations(
            state,
            pd.DataFrame({alt_col: zones}),
            land_use,
            lots,
            network_los,
            settings,
            alt_col,
        )
        if lots.empty or not count:
            if len(eligible) and count and not settings.ALLOW_ZERO_PROBS:
                raise CantSplit("a park and ride lot choice without any lots")
            self.lots = SameLot(np.full(n, -1))
            return number
        if count == 1:
            # one row for each chooser, whose own random numbers it takes
            lot = run_park_and_ride_lot_choice(
                state,
                choosers.assign(**{alt_col: self._only_zone(n, offered)}),
                land_use,
                network_los,
                choosers_dest_col_name=alt_col,
                choosers_origin_col_name=orig_col,
                trace_label=trace_label,
            )
            self.lots = SameLot(lots.index.get_indexer(lot))
            return number

        remove_missing_tables(state, settings)
        formulas = self._formulas(choosers.copy(), alt_col, random=False)
        formulas.annotate(settings.preprocessor, {**names, **skims}, trace_label)
        part = Split.single(True)
        if settings.CHOOSER_FILTER_EXPR:
            part = formulas.chosen(settings.CHOOSER_FILTER_EXPR)
        expressions.annotate_preprocessors(
            state,
            df=lots,
            locals_dict=names,
            skims=None,
            model_settings=settings,
            trace_label=trace_label,
            preprocessor_setting_name="alts_preprocessor",
        )
        formulas.join({name: self._by_lot(name, lots[name]) for name in lots})
        spec = simulate.eval_coefficients(
            state,
            state.filesystem.read_model_spec(file_name=settings.SPEC),
            state.filesystem.read_model_coefficients(settings),
            estimator=None,
        )
        lines = formulas.utilities(spec, {**names, **skims}, joined=True)

        # 1.x's rows, by chooser and then by zone, have a stream of random numbers each
        times = -(-count // 10) * 10
        rng = state.get_rn_generator()
        streams = pd.DataFrame(index=choosers.index.to_numpy() * times)
        streams = SimpleChannel("pnr_lot_choice", rng.base_seed, streams, rng.step_name)
        fails = settings.ALLOW_ZERO_PROBS or state.settings.skip_failed_choices
        self.lots = Lots(
            count=len(lots),
            utility=split.form(n, [(c[0], v) for c, v in lines], rules=False),
            part=split.form(n, [(1.0, part)], rules=False),
            offered=offered,
            eligible=np.isin(np.arange(len(zones)), eligible.index),
            seeds=streams.row_states.row_seed.to_numpy(np.int64),
            error_terms=state.settings.use_explicit_error_terms,
            shift=not fails,
            none_is_fine=settings.ALLOW_ZERO_PROBS,
        )
        return number

    def _only_zone(self, n, offered):
        """Each chooser's zone, when only one of those they get has a size."""
        if self.picks is None:
            return np.repeat(self.kernel.zones[offered], n)
        out, at_once = np.empty(n, np.int64), max(AT_ONCE // self.kernel.width, 1)
        for lo in range(0, n, at_once):
            who = np.arange(lo, min(lo + at_once, n))
            picked = self.picks.draw(self.kernel.compiled, who)
            at = np.argmax(offered[picked], axis=1)
            out[who] = self.kernel.zones[picked[np.arange(len(who)), at]]
        return out

    def _by_lot(self, name, column):
        values = np.asarray(column)
        key = intern("lot column", name, split.fingerprint(values))
        table = Table(key, lambda env: values[env.rows[LOT]], rows=(LOT,))
        return Split.table(table, values.dtype == bool)

    def _formulas(self, choosers, alt_col, by_zone=None, random=True):
        return Formulas(
            self.state,
            self.kernel,
            choosers,
            alt_col,
            {**self.once, **(by_zone or {})},
            self.rows,
            self.periods,
            random,
        )

    def _by_zone(self, column):
        values = np.asarray(column)
        key = intern("zone column", split.fingerprint(values))
        return Split.table(self.kernel.by_zone(key, values), values.dtype == bool)

    def _mode_utilities(
        self, formulas, settings, purpose, preprocessor, skims, trace_label
    ):
        """The utilities of a mode choice model, and its nests, for one leg."""
        files = self.state.filesystem
        spec_name = settings["SPEC"] if isinstance(settings, dict) else settings.SPEC
        coefficients = files.get_segment_coefficients(settings, purpose)
        spec = simulate.eval_coefficients(
            self.state,
            files.read_model_spec(file_name=spec_name),
            coefficients,
            estimator=None,
        )
        nest_spec = config.get_logit_model_settings(settings)
        if nest_spec is not None:
            nest_spec = simulate.eval_nest_coefficients(
                nest_spec, coefficients, trace_label
            )
        nests = Nests(list(spec.columns), nest_spec)

        names = {**config.get_model_constants(settings), **coefficients, **skims}
        formulas.annotate(preprocessor, names, trace_label)
        lines = formulas.utilities(spec, names)
        n = len(formulas)
        return nests, [
            split.form(n, [(c[mode], v) for c, v in lines if c[mode]], scale)
            for mode, scale in zip(nests.modes, nests.scale)
        ]

    def _destination_utility(self, formulas, segment_name, names, model_settings):
        spec = simulate.spec_for_segment(
            self.state,
            None,
            spec_id="SPEC",
            segment_name=segment_name,
            estimator=None,
            spec_file_name=model_settings.SPEC,
            coefficients_file_name=model_settings.COEFFICIENTS,
        )
        lines = formulas.utilities(spec, names, joined=True)
        return [(c[0], value) for c, value in lines]

    def _choose(self, choosers, nests, legs, lines):
        n = len(choosers)
        weight, least, lines = self._take_logsums(lines, n, len(legs))
        base = split.form(n, lines)
        self.kernel.seconds["formulas"] += time.perf_counter() - self.began
        return self.kernel.choose(
            Choosers(
                nests=nests,
                legs=legs,
                base=base,
                weight=weight,
                least=least,
                rows=self.rows,
                periods=self.periods,
                rand=self._random(choosers),
                picks=self.picks,
                lots=self.lots,
            )
        )

    def _take_logsums(self, lines, n, n_legs):
        """
        Take the mode choice logsums out of the terms of the destination utility.

        Returns their weights, the logsum below which a leg rules a zone out (a line such
        as "od_logsum < -100" with a coefficient of -999), and the rest of the lines.
        """
        weight, least, rest = np.zeros((n, n_legs)), np.full(n_legs, -np.inf), []
        legs = {self.logsums[j].key: j for j in range(n_legs)}
        alone = {split.Mix(0.0, [(1.0, self.logsums[j])]).key: j for j in range(n_legs)}

        def rule(t):
            if t.table is None or t.table.name not in ("less", "lt") or t.who:
                return None
            low, number = t.table.args
            leg = alone.get(low.key) if isinstance(low, split.Mix) else None
            return None if leg is None or not np.isscalar(number) else (leg, number)

        for coefficient, value in lines:
            keep = []
            for t in value.terms:
                w = coefficient * t.w
                leg = legs.get(t.table.key) if t.table is not None else None
                if leg is not None and coefficient > split.UNAVAILABLE:
                    weight[:, leg] += w * split.product(t.who)
                elif w <= split.UNAVAILABLE and rule(t):
                    leg, number = rule(t)
                    least[leg] = max(least[leg], number)
                else:
                    keep.append(t)
            rest.append((coefficient, Split(keep or [split.Term(0.0)], value.flag)))
        return weight, least, rest

    def _random(self, choosers):
        """A function from choosers to the random numbers that logit.make_choices uses."""
        rng, zones = self.state.get_rn_generator(), self.kernel.zones
        index = pd.DataFrame(index=choosers.index)
        if not self.state.settings.use_explicit_error_terms:
            return lambda who, picked: rng.random_for_df(index.iloc[who])

        # with explicit error terms, one for each zone number (see logit.AltsContext)
        numbers = int(zones.max()) + 1
        at_once = max(AT_ONCE // numbers, 1)

        def draw(who, picked):
            out = np.empty((len(who), self.kernel.width))
            for lo in range(0, len(who), at_once):
                some = slice(lo, lo + at_once)
                each = rng.random_for_df(index.iloc[who[some]], n=numbers)
                if picked is None:
                    out[some] = each[:, zones]
                else:
                    out[some] = np.take_along_axis(each, zones[picked[some]], axis=1)
            return out

        return draw
