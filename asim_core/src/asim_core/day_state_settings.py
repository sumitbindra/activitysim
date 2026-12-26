"""
``day_state.yaml``'s data model: every setting it may have, its type, its default or that it must be given,
and the rules between settings. A run and ``asim_core check`` both read the file through it, so a misspelled
setting, a missing one or a mode the region's models don't have stops the run instead of changing its results.

Nothing here names a mode: the region's file does, and ``mode_problems`` compares it with the region's own tour
and trip mode choice.
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SETTINGS_FILE = "day_state.yaml"
CAR_STEPS = {"household_vehicle_tracking": "tour_mode_choice_simulate",  # each: the step it follows
             "household_vehicle_tracking_trips": "trip_mode_choice"}

Minutes = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Number = Annotated[float, Field(allow_inf_nan=False)]
Treatment = Literal["unavailable"] | Number  # modes taken away, or a number added to their utility (a penalty)


class SettingsError(ValueError):
    """What is wrong with ``day_state.yaml``, every problem on its own line."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TravelTime(_Strict):
    """A mode's minutes: scale * (the sum of its skims) + plus; ``outbound`` and ``inbound`` skims where the two
    ways differ (drive to transit)."""

    skims: list[str] | None = Field(None, min_length=1)
    outbound: list[str] | None = Field(None, min_length=1)
    inbound: list[str] | None = Field(None, min_length=1)
    scale: Number = 1.0
    plus: Number = 0.0

    @model_validator(mode="after")
    def _one_way_to_say_it(self):
        both = self.outbound is not None and self.inbound is not None
        if (self.skims is not None) == both or (self.outbound is None) != (self.inbound is None):
            raise ValueError("takes skims, or both outbound and inbound")
        return self


class Vehicles(_Strict):
    """``VEHICLES``: the household's cars. The four lists of modes have no default: each region names its own."""

    TIMES: Literal["minutes", "hours"] = "minutes"
    USE_VEHICLE_MODELS: bool = False
    NON_HOUSEHOLD_VEHICLE: str = "non_hh_veh"
    MODES_NEEDING_A_HOUSEHOLD_CAR: list[str] = Field(
        min_length=1, description="the tour modes that need a household car: drive alone, drive to transit")
    SHARED_RIDE_MODES: list[str] = Field(description="the shared-ride modes ([]: none)")
    TRIP_MODES_DRIVING_THE_CAR: list[str] = Field(
        min_length=1, description="the trip modes in which the person drives the household car: drive alone")
    TRIP_MODES_DRIVING_TO_TRANSIT: list[str] = Field(description="the drive-to-transit trip modes ([]: none)")
    SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR: bool = True
    SHARED_CAR_DETOUR_MINUTES: Minutes | None = None  # the most a shared car goes out of its way (None: any distance)
    MINIMUM_DRIVING_AGE: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 16  # years; 0: the rule is off
    CHOOSE_MODE_AGAIN: bool = True
    CAR_MODES_WITHOUT_A_HOUSEHOLD_CAR: Treatment = "unavailable"
    TRIP_MODES_TOGETHER: bool = False
    SCHOOL_DROP_OFFS_BY_CAR: dict[Annotated[int, Field(ge=2)], str] | None = Field(None, min_length=1)
    TRIP_CAR_NOT_THERE: Treatment = "unavailable"
    TRIP_CAR_LEFT_BEHIND: Treatment = "unavailable"

    @model_validator(mode="after")
    def _shared_car(self):
        if self.SHARED_CAR_DETOUR_MINUTES is not None and not (
                self.SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR and self.TIMES == "minutes"):
            raise ValueError("SHARED_CAR_DETOUR_MINUTES needs SHARED_RIDES_LEAVING_TOGETHER_SHARE_A_CAR: True and "
                             "TIMES: minutes")
        return self

    @model_validator(mode="after")
    def _school_drop_offs(self):
        if self.SCHOOL_DROP_OFFS_BY_CAR is None:
            return self
        problems = [f"needs {k}: True" for k in ("TRIP_MODES_TOGETHER", "CHOOSE_MODE_AGAIN") if not getattr(self, k)]
        wrong = sorted(set(self.SCHOOL_DROP_OFFS_BY_CAR.values()) - set(self.SHARED_RIDE_MODES))
        if wrong:
            problems.append(f"takes SHARED_RIDE_MODES by the people in the car, not {', '.join(wrong)}")
        if problems:
            raise ValueError("SCHOOL_DROP_OFFS_BY_CAR " + ", and ".join(problems))
        return self


class DaySettings(_Strict):
    """``day_state.yaml``."""

    FEASIBLE_ONLY: bool = False
    CHECKS: bool = False
    DWELL_MINUTES: Minutes = 0.0
    MINUTES_PER_STOP: Minutes | dict[str, Minutes] | None = None
    LATE_TRIPS_LEAVE_LATER: bool = False
    FASTEST_MODES: list[str] | None = Field(None, min_length=1)  # DEFAULT_MODE unless given
    VEHICLES: Vehicles | None = None
    SKIMS_WITHOUT_PERIODS: list[str] = []
    DEFAULT_MODE: str | None = None
    TRAVEL_TIME: dict[str, TravelTime] = {}

    @property
    def on(self) -> bool:
        return self.FEASIBLE_ONLY or self.CHECKS or self.LATE_TRIPS_LEAVE_LATER or self.VEHICLES is not None

    @model_validator(mode="after")
    def _rules(self):
        problems = []
        if self.on:
            if self.DEFAULT_MODE is None:
                problems.append("DEFAULT_MODE: missing: the mode whose minutes stand in where a mode isn't known")
            needed = [m for m in [*(self.FASTEST_MODES or []), self.DEFAULT_MODE] if m is not None]
            without = sorted(set(needed) - set(self.TRAVEL_TIME))
            if without:
                problems.append(f"TRAVEL_TIME: missing for {', '.join(without)} (DEFAULT_MODE, FASTEST_MODES)")
        if self.MINUTES_PER_STOP is not None:
            if not self.FEASIBLE_ONLY:
                problems.append("MINUTES_PER_STOP: needs FEASIBLE_ONLY: True")
            if isinstance(self.MINUTES_PER_STOP, dict) and self.DEFAULT_MODE not in {None, *self.MINUTES_PER_STOP}:
                problems.append(f"MINUTES_PER_STOP: missing for DEFAULT_MODE ({self.DEFAULT_MODE}): a mode without "
                                "its own takes them")
        if problems:
            raise ValueError("\n".join(problems))
        return self


def read(configs_dirs: Sequence[str | Path]) -> DaySettings | None:
    """The configs folders' ``day_state.yaml`` (None: there is none); ``SettingsError`` lists what is wrong."""
    from .spec.legacy import read_settings

    s = read_settings([Path(d) for d in configs_dirs], SETTINGS_FILE, mandatory=False)
    return parse(s) if s else None


def missing(configs_dirs: Sequence[str | Path]) -> str | None:
    """What to tell someone whose configs folders have no ``day_state.yaml`` (None: one of them has it)."""
    if any((Path(d) / SETTINGS_FILE).exists() for d in configs_dirs):
        return None
    return (f"there is none in the configs folders ({', '.join(map(str, configs_dirs))}).\n"
            "    It turns on what this version adds: each household's people and cars kept on one timeline.\n"
            "    Start from an example in asim_core/docs (day_state.yaml, day_state_*.yaml), with your own modes and "
            "skims; asim_core/docs/day_state.md explains it.\n"
            f"    To run without it on purpose, as ActivitySim 1.x, put in a {SETTINGS_FILE} that says "
            "FEASIBLE_ONLY: False")


def parse(settings: dict) -> DaySettings:
    try:
        return DaySettings(**settings)
    except ValidationError as e:
        lines = list(dict.fromkeys(line for err in e.errors() for line in _said(err)))
        raise SettingsError(f"{SETTINGS_FILE}:\n" + "\n".join(f"  {line}" for line in lines)) from None


def _said(err: dict) -> list[str]:
    """One of pydantic's errors, in the file's words."""
    loc, given = [str(x) for x in err["loc"]], err["input"]
    model, depth = DaySettings, 1
    if loc[:1] == ["VEHICLES"] and len(loc) > 1:
        model, depth = Vehicles, 2
    elif loc[:1] == ["TRAVEL_TIME"] and len(loc) > 2:
        model, depth = TravelTime, 3
    names = model.model_fields
    if err["type"] == "extra_forbidden":
        close = difflib.get_close_matches(loc[-1], names, n=1)
        return [f"{'.'.join(loc)}: not a setting" + (f"; did you mean {close[0]}?" if close else
                                                     f" (settings: {', '.join(names)})")]
    if err["type"] == "value_error":  # the rules above, one a line
        where = "".join(f"{x}: " for x in [".".join(loc)] if x)
        return [where + line for line in str(err["ctx"]["error"]).splitlines()]
    if loc[0] == "MINUTES_PER_STOP" and len(loc) < 3:  # neither a number nor a map (a map's own minutes: below)
        return ([] if isinstance(given, dict) else
                [f"MINUTES_PER_STOP: is minutes, or minutes by tour mode, not {given!r}"])
    if loc[0] in ("MINUTES_PER_STOP", "TRAVEL_TIME") and len(loc) == 3:
        where = f"{loc[0]}.{loc[-1]}" if loc[0] == "MINUTES_PER_STOP" else ".".join(loc)
    else:  # past the setting's name: where in a list, or which of its types
        where = ".".join(loc[:depth])
    if err["type"] == "missing":
        what = names[loc[-1]].description
        return [f"{where}: missing" + (f": {what}" if what else "")]
    if loc[-1] == "float" or "literal[" in loc[-1]:  # Treatment
        return [f"{where}: is 'unavailable' or a number (a utility penalty), not {given!r}"]
    return [f"{where}: {err['msg']}, not {given!r}"]


def step_problems(s: DaySettings, models: Sequence[str]) -> list[str]:
    """The car steps ``VEHICLES`` needs that the settings' ``models`` list doesn't have: without them no car is
    followed. A list that ends before a mode choice step needs no car step after it."""
    if s.VEHICLES is None:
        return []
    return [f"VEHICLES: the settings' models list needs {step}, after {after}" for step, after in CAR_STEPS.items()
            if after in models and step not in models]


def last_to_change(step: str, models: Sequence[str]) -> int:
    """Where in ``models`` the results of ``step`` are final: at the step itself, or at the car step after it, which
    chooses the mode of some of its tours or trips again."""
    return max(i for i, m in enumerate(models) if m == step or CAR_STEPS.get(m) == step)


def mode_problems(s: DaySettings, tour_modes: Sequence[str] | None, trip_modes: Sequence[str] | None
                  ) -> tuple[list[str], list[str]]:
    """
    The file's modes against the region's own: (errors, notes). ``tour_modes``, ``trip_modes``: tour and trip mode
    choice's alternatives (None: not known, so not checked).
    """
    errors, notes = [], []
    tour, trip = (None if m is None else set(m) for m in (tour_modes, trip_modes))
    either = None if tour is None or trip is None else tour | trip
    v = s.VEHICLES

    def check(setting, modes, known, whose):
        for m in dict.fromkeys(modes or ()):
            if known is None or m in known:
                continue
            close = difflib.get_close_matches(m, sorted(known), n=1)
            errors.append(f"{setting}: {m} isn't a mode of the region's {whose}"
                          + (f"; did you mean {close[0]}?" if close else ""))

    any_choice = "tour or trip mode choice"
    check("DEFAULT_MODE", [s.DEFAULT_MODE] if s.DEFAULT_MODE else [], either, any_choice)
    check("FASTEST_MODES", s.FASTEST_MODES, either, any_choice)
    check("TRAVEL_TIME", s.TRAVEL_TIME, either, any_choice)
    if isinstance(s.MINUTES_PER_STOP, dict):
        check("MINUTES_PER_STOP", s.MINUTES_PER_STOP, either, any_choice)
    if v is not None:
        check("VEHICLES.MODES_NEEDING_A_HOUSEHOLD_CAR", v.MODES_NEEDING_A_HOUSEHOLD_CAR, tour, "tour mode choice")
        check("VEHICLES.SHARED_RIDE_MODES", v.SHARED_RIDE_MODES, either, any_choice)
        check("VEHICLES.SCHOOL_DROP_OFFS_BY_CAR", (v.SCHOOL_DROP_OFFS_BY_CAR or {}).values(), tour, "tour mode choice")
        check("VEHICLES.TRIP_MODES_DRIVING_THE_CAR", v.TRIP_MODES_DRIVING_THE_CAR, trip, "trip mode choice")
        check("VEHICLES.TRIP_MODES_DRIVING_TO_TRANSIT", v.TRIP_MODES_DRIVING_TO_TRANSIT, trip, "trip mode choice")
        drives = {*v.TRIP_MODES_DRIVING_THE_CAR, *v.TRIP_MODES_DRIVING_TO_TRANSIT}
        if left := [m for m in v.MODES_NEEDING_A_HOUSEHOLD_CAR if trip is not None and m in trip - drives]:
            notes.append("VEHICLES: MODES_NEEDING_A_HOUSEHOLD_CAR in neither TRIP_MODES_DRIVING_THE_CAR nor "
                         f"TRIP_MODES_DRIVING_TO_TRANSIT, so their trips move no car: {', '.join(left)}")
    if either is None:
        notes.append("modes not all checked: tour or trip mode choice doesn't run in asim_core")
    elif without := [m for m in dict.fromkeys([*tour_modes, *trip_modes]) if m not in s.TRAVEL_TIME]:
        notes.append(f"no TRAVEL_TIME for {', '.join(without)}: DEFAULT_MODE's minutes ({s.DEFAULT_MODE}) stand in")
    return errors, notes
