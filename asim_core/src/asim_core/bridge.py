"""
The bridge to ActivitySim 1.x: steps asim_core doesn't have, run with 1.x's own code.

A region's model can name steps asim_core hasn't ported: its own steps (from
its ``extensions`` folder, written against 1.x's API), 1.x steps asim_core
doesn't have, steps whose settings use an option asim_core doesn't support
yet, or steps a region's own build of 1.x changes. Each runs here, inside the
asim_core run, as 1.x would run it:

1. the run's tables go to a 1.x ``State`` (one per process, kept between
   steps, so 1.x reads its skims once);
2. 1.x's random number channels are set up for them, as 1.x does when it
   resumes from a checkpoint (the ``rng_channels`` tables), so the step draws
   exactly the numbers it draws in a 1.x run;
3. 1.x runs the step (``state.run.by_name``), without checkpointing;
4. the tables the step added or changed come back into the run, and the
   tables it dropped are dropped.

Every other step stays asim_core's. The bridged steps' results are 1.x's own
(the same code on the same tables), at 1.x's speed and memory: porting a step
to asim_core later only makes it faster.

1.x must be installed in the same environment (``uv pip install activitysim``,
or the region's own build). 1.x runs with sharrow off (asim_core reproduces
1.x's results without sharrow) and in one process per asim_core process: a
bridged step in worker processes runs on that process's share of the
households, as 1.x's workers do. A step that adds up values across worker
processes (1.x's shadow pricing, park-and-ride lot capacity) isn't bridged in
worker processes: asim_core has both natively.

Each process that runs a bridged step that reads skims loads 1.x's skims
itself (1.x's default skim factory unless the network settings say
otherwise).
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("asim_core")

# settings the bridge's 1.x State always runs with, whatever the region's settings say
FIXED_SETTINGS = {"sharrow": False, "multiprocess": False, "checkpoints": False}
# steps that describe the whole run from 1.x's checkpoints (the tables at each step, the skims each step
# read): only asim_core's runner has the whole run's history, so these are always asim_core's own
RUN_HISTORY_STEPS = frozenset({"write_tables", "write_data_dictionary", "track_skim_usage"})


class BridgeError(Exception):
    """A step needs the bridge, and the bridge can't run it (e.g. 1.x isn't installed)."""


@dataclass(frozen=True)
class BridgeSpec:
    """
    What a process needs to run bridged steps: plain values, so it pickles to
    worker processes. ``configs`` and ``data_dirs`` as 1.x reads them (in 1.x's
    order); ``ext``: the region's extension packages or modules (1.x's
    ``--ext``); ``output_dir``: where a bridged step writes its files (the
    run's output folder); ``steps``: steps to run in 1.x even where asim_core
    has them (e.g. those a region's own build of 1.x changes);
    ``settings``: other 1.x settings to set.
    """

    configs: tuple[str, ...]
    data_dirs: tuple[str, ...]
    ext: tuple[str, ...] = ()
    output_dir: str | None = None
    steps: tuple[str, ...] = ()
    households_sample_size: int | None = None
    settings: tuple[tuple[str, object], ...] = ()


def asim1_available() -> bool:
    """Whether ActivitySim 1.x can be imported here."""
    try:
        import activitysim.core.workflow  # noqa: F401
    except ImportError:
        return False
    return True


class Asim1Bridge:
    """A 1.x ``State`` for one process, made the first time a bridged step runs, and running bridged steps."""

    def __init__(self, spec: BridgeSpec):
        self.spec = spec
        self._state = None

    @property
    def state(self):
        if self._state is None:
            self._state = self._make_state()
        return self._state

    def _make_state(self):
        try:
            from activitysim.core import workflow
        except ImportError as err:
            raise BridgeError(
                "this model has steps asim_core runs with ActivitySim 1.x's own code (the bridge), "
                "but ActivitySim 1.x isn't installed in this environment: install it "
                "(uv pip install activitysim, or the region's own build)"
            ) from err
        import activitysim.abm  # noqa: F401  (registers 1.x's steps)

        t0 = time.perf_counter()
        settings = dict(self.spec.settings)
        settings.update(FIXED_SETTINGS)
        if self.spec.households_sample_size is not None:
            settings["households_sample_size"] = self.spec.households_sample_size
        output_dir = Path(self.spec.output_dir) if self.spec.output_dir else Path.cwd() / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        state = workflow.State.make_default(
            configs_dir=tuple(str(Path(c).resolve()) for c in self.spec.configs),
            data_dir=tuple(str(Path(d).resolve()) for d in self.spec.data_dirs),
            output_dir=str(output_dir.resolve()),
            settings={k: v for k, v in settings.items() if k in _settings_fields(workflow)},
        )
        if self.spec.ext:
            _import_extensions(state, self.spec.ext)
        logger.info("bridge: ActivitySim 1.x ready (%s) in %.1f s%s", _asim1_version(),
                    time.perf_counter() - t0,
                    f"; extensions {', '.join(Path(e).name for e in self.spec.ext)}" if self.spec.ext else "")
        return state

    def load(self, tables: Mapping[str, object]):
        """1.x's state with ``tables`` ({name: pandas DataFrame}, the run's tables now) and no others (e.g. a
        table an earlier bridged step saw and the run has since dropped)."""
        state = self.state
        for name in list(state.existing_table_names):
            if name not in tables:
                state.drop_table(name)
        for name, df in tables.items():
            state.add_table(name, df)
        if "land_use" in tables and "_original_zone_id" in getattr(tables["land_use"], "columns", ()):
            # zones renumbered from 0: 1.x's skim lookups then skip their offset, as when 1.x resumes
            state.settings.offset_preprocessing = True
        return state

    def run(self, step: str, tables: Mapping[str, object]) -> tuple[dict, list[str]]:
        """
        Run 1.x's ``step`` on ``tables`` ({name: pandas DataFrame}, the run's
        tables now). Returns the tables the step added or changed ({name:
        DataFrame}) and the names of the tables it dropped.
        """
        state = self.load(tables)
        # random numbers as in a 1.x run: a fresh generator with the run's base seed, a channel per table
        # 1.x draws for (the same streams: each step's draws depend only on the seed, the step's name and the
        # rows' IDs, as 1.x's offsets start again at every step)
        state._initialize_prng()
        for name in state.get_injectable("rng_channels", []):
            if name in tables:
                state.rng().add_channel(name, tables[name])
        if state.settings.trace_hh_id:
            for name in state.tracing.traceable_tables:
                if name in tables:
                    state.tracing.register_traceable_table(name, tables[name])
        before = {name: (id(df), tuple(df.columns), len(df)) for name, df in tables.items()}
        for name in list(state.existing_table_status):
            state.existing_table_status[name] = False
        state.run.by_name(step)
        changed = {}
        for name in state.existing_table_names:
            df = state.get(name)
            if (name not in before or state.existing_table_status.get(name)
                    or before[name] != (id(df), tuple(df.columns), len(df))):
                changed[name] = df
        dropped = [name for name in tables if name not in state.existing_table_names]
        return changed, dropped

    def skipped_households(self) -> set:
        """The households 1.x has skipped in this process's bridged steps (skip_failed_choices): 1.x has
        already dropped them from the tables it gave back, and put them in households_skipped."""
        import itertools

        state = self._state
        if state is None:
            return set()
        return set(itertools.chain.from_iterable(state.get("skipped_household_ids", dict()).values()))

    def skims_used(self) -> set[str]:
        """The skims 1.x's steps have looked up in this process so far, as asim_core names them ('DIST',
        'SOV_TIME__AM'; a lookup by each row's period: 'SOV_TIME'), for the run's skim usage report."""
        state = self._state
        if state is None or "network_los" not in state._context:  # 1.x loads its skims only when a step needs them
            return set()
        los = state.get_injectable("network_los")
        used = set()
        for skim_dict in getattr(los, "skim_dicts", {}).values():
            for key in skim_dict.get_skim_usage():
                used.add("__".join(map(str, key)) if isinstance(key, tuple) else str(key))
        return used


_BRIDGES: dict[BridgeSpec, Asim1Bridge] = {}


def bridge_for(spec: BridgeSpec) -> Asim1Bridge:
    """This process's bridge for ``spec`` (one State per process, shared by its bridged steps)."""
    bridge = _BRIDGES.get(spec)
    if bridge is None:
        bridge = _BRIDGES[spec] = Asim1Bridge(spec)
    return bridge


def bridged_step(step: str, spec: BridgeSpec, reason: str = ""):
    """
    A component that runs 1.x's ``step`` through the bridge. It reads every
    table there is, and what it writes is known once it has run (``dynamic``):
    the runner checks the later steps' inputs again then.
    """
    from .component import SKIMS, Component
    from .store import Table

    if step in RUN_HISTORY_STEPS:
        raise BridgeError(f"{step} describes the whole run (1.x reads it from its checkpoints): it is always "
                          f"asim_core's own, and can't run with 1.x's code")

    def needs(available):
        return {t: sorted(cols) for t, cols in available.items() if t != SKIMS}

    def run(ctx):
        tables = {t: ctx.table_frame(t) for t in ctx.table_names() if ctx.has(t)}
        bridge = bridge_for(spec)
        changed, dropped = bridge.run(step, tables)
        ctx.skims_read.update(bridge.skims_used())  # the run's skim usage report includes 1.x's lookups
        ctx.record_skipped(bridge.skipped_households())  # households 1.x skipped (and already dropped)
        outputs: dict = {name: Table.from_pandas(name, df) for name, df in changed.items()}
        outputs.update({name: None for name in dropped})
        return outputs

    return Component(name=step, run=run, needs={}, resolve_needs=needs, dynamic=True,
                     description=f"{step}: ActivitySim 1.x's own code, through the bridge"
                                 + (f" ({reason})" if reason else ""),
                     info={"bridged": True, "reason": reason})


def cross_process_reason(step: str, configs, models) -> str | None:
    """
    Why 1.x's code for ``step`` can't run in worker processes through the
    bridge, or None if it can. In a multiprocess run, 1.x adds up some steps'
    choices across every process while they run: shadow pricing's modeled
    sizes (location choice) and park-and-ride lots' use (tour mode choice's
    capacity iterations). Through the bridge each worker process runs 1.x on
    its own households alone, so those sums, and the results, would be wrong.
    Such a step must run in asim_core, or the model in one process.
    """
    from .components.shadow_pricing import shadow_settings
    from .spec.legacy import load_top_settings, read_settings

    top = load_top_settings(configs)
    if top.get("use_shadow_pricing"):
        try:
            priced = (shadow_settings(configs).get("shadow_pricing_models") or {}).values()
        except FileNotFoundError:
            priced = ()
        if step in priced:
            return "shadow pricing (1.x adds up every process's choices in each iteration)"
    if step == "tour_mode_choice" and "park_and_ride_lot_choice" in models:
        try:
            pnr = read_settings(configs, "park_and_ride_lot_choice.yaml") or {}
        except FileNotFoundError:
            pnr = {}
        if pnr.get("ITERATE_WITH_TOUR_MODE_CHOICE") and int(pnr.get("MAX_ITERATIONS", 1) or 0) > 0:
            return "park-and-ride lot capacity (1.x adds up every process's lot use in each iteration)"
    return None


def _settings_fields(workflow) -> set[str]:
    from activitysim.core.configuration import Settings

    fields = getattr(Settings, "model_fields", None) or getattr(Settings, "__fields__", {})
    return set(fields)


def _import_extensions(state, ext) -> None:
    """The region's extensions, as 1.x's ``--ext`` imports them (its registered steps then exist)."""
    if hasattr(state, "import_extensions"):
        state.import_extensions([str(e) for e in ext])
        return
    import importlib

    for e in ext:  # an older 1.x: a package folder or a module on the path
        path = Path(e)
        if path.exists():
            sys.path.insert(0, str(path.resolve().parent))
            importlib.import_module(path.stem)
        else:
            importlib.import_module(str(e))


def _asim1_version() -> str:
    try:
        import activitysim

        return f"ActivitySim {getattr(activitysim, '__version__', '?')}"
    except ImportError:
        return "?"

