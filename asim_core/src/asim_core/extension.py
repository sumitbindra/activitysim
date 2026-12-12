"""
A region's own steps written for asim_core, in the region's extensions folder.

1.x loads a region's steps with ``-e extensions``: it imports the package, and
each ``@workflow.step`` function becomes a step. asim_core takes the same
``-e extensions`` and runs those steps with 1.x's own code (the bridge,
``bridge.py``). A step rewritten for asim_core goes in the same folder, in a
module or package named ``asim_core_steps``::

    extensions/
        __init__.py            1.x's steps (activitysim run, and asim_core's bridge)
        lot_choice.py
        asim_core_steps.py     the same steps written for asim_core (or a folder asim_core_steps/)

``asim_core_steps`` registers each step with ``@step``: a function that gets
the model's folders (``ExtensionModel``) and returns a ``Component``, as
asim_core's own steps do::

    from asim_core.component import Component
    from asim_core.extension import ExtensionModel, step

    @step("lot_choice")
    def lot_choice(model: ExtensionModel) -> Component:
        settings = model.settings("lot_choice.yaml")
        ...
        return Component(name="lot_choice", run=..., needs=..., provides=...)

asim_core loads ``asim_core_steps`` from its file, without importing the
extensions package itself, so it needs no 1.x, and worker processes don't
load 1.x for it. A step it defines runs in asim_core instead of through the
bridge, in the main process and in worker processes alike; one with the
name of an asim_core step replaces asim_core's (a region's own version of a
core step). The folder stays a working 1.x extensions folder: 1.x doesn't
import ``asim_core_steps``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .component import Component

MODULE_NAME = "asim_core_steps"  # the module or package in a region's extensions folder

StepFactory = Callable[["ExtensionModel"], Component]


@dataclass(frozen=True)
class ExtensionModel:
    """What a region's step gets to build itself: the model's folders, in 1.x's order (the first configs
    folder that has a file wins), and the household sample."""

    configs: tuple[Path, ...]
    data_dirs: tuple[Path, ...] = ()
    households_sample_size: int | None = None

    def find(self, file_name: str) -> Path:
        """A configs file, as 1.x finds it: the first configs folder that has it."""
        from .spec.legacy import find_config_file

        return find_config_file(list(self.configs), file_name)

    def settings(self, file_name: str, mandatory: bool = True) -> dict:
        """A settings file, read as 1.x reads it (``inherit_settings`` included)."""
        from .spec.legacy import read_settings

        return read_settings(list(self.configs), file_name, mandatory=mandatory)


@dataclass(frozen=True)
class ExtensionStep:
    name: str
    factory: StepFactory
    source: str  # the file it came from


# the steps registered while asim_core loads a module (``step``)
_collecting: list[dict[str, StepFactory]] = []
_loaded: dict[str, dict[str, ExtensionStep]] = {}  # file -> its steps (each file is loaded once per process)


def step(name: str):
    """Register a function that builds a region's step for asim_core (see the module's docs)."""

    def register(factory: StepFactory) -> StepFactory:
        if _collecting:
            if name in _collecting[-1]:
                raise ValueError(f"extension step '{name}' is registered twice")
            _collecting[-1][name] = factory
        return factory

    return register


def extension_files(ext: Sequence[str | Path]) -> list[Path]:
    """The ``asim_core_steps`` module or package in each extensions folder that has one."""
    out = []
    for e in ext:
        folder = Path(e)
        if not folder.is_dir():  # a module name or a single file: 1.x's steps only
            continue
        package = folder / MODULE_NAME / "__init__.py"
        module = folder / f"{MODULE_NAME}.py"
        if package.is_file() and module.is_file():
            raise ValueError(f"{folder}: both {MODULE_NAME}.py and {MODULE_NAME}/; keep one")
        if package.is_file():
            out.append(package)
        elif module.is_file():
            out.append(module)
    return out


def load_steps(ext: Sequence[str | Path]) -> dict[str, ExtensionStep]:
    """Every step the extensions folders' ``asim_core_steps`` define, by name."""
    steps: dict[str, ExtensionStep] = {}
    for path in extension_files(ext):
        for name, s in _load(path).items():
            if name in steps:
                raise ValueError(f"extension step '{name}' is defined in both {steps[name].source} and {s.source}")
            steps[name] = s
    return steps


def _load(path: Path) -> dict[str, ExtensionStep]:
    key = str(path.resolve())
    if key in _loaded:
        return _loaded[key]
    module_name = f"_asim_core_extension_{hashlib.sha1(key.encode()).hexdigest()[:12]}"
    package = path.name == "__init__.py"
    spec = importlib.util.spec_from_file_location(
        module_name, path, submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # so the package's own relative imports work
    _collecting.append({})
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    finally:
        found = _collecting.pop()
    source = str(path.parent if package else path)
    _loaded[key] = {name: ExtensionStep(name, f, source) for name, f in found.items()}
    return _loaded[key]


# --- checking a region's steps against their 1.x versions ------------------------------------------


@dataclass
class Verification:
    """``verify_steps``'s result: the steps checked, and each output file's comparison (file, status, note)."""

    steps: list[str]
    files: list[tuple[str, str, str]] = field(default_factory=list)
    runs: dict[str, Path] = field(default_factory=dict)

    @property
    def same(self) -> bool:
        return bool(self.files) and all(status == "exact" for _, status, _ in self.files)

    def report(self) -> str:
        width = max((len(name) for name, _, _ in self.files), default=0)
        lines = [f"Steps checked (asim_core_steps against 1.x's code): {', '.join(self.steps)}", ""]
        lines += [f"{name:<{width}}  {status:<9}  {note}" for name, status, note in self.files]
        exact = sum(status == "exact" for _, status, _ in self.files)
        lines.append(f"\n{exact} of {len(self.files)} files the same"
                     + (": the steps give 1.x's results" if self.same else ""))
        return "\n".join(lines)


def verify_steps(model_args: Sequence[str], out: str | Path, steps: Sequence[str] | None = None,
                 ext: Sequence[str | Path] = (), models: Sequence[str] | None = None) -> Verification:
    """
    Run the model twice with ``asim_core run`` (``model_args``: its arguments, as for ``activitysim run``,
    without ``-o``): once with the region's steps from ``asim_core_steps``, once with those steps run by
    1.x's code (``--bridge``), and compare every output file. ``steps``: the steps to check (default:
    every step ``asim_core_steps`` defines that the ``models`` list runs). Each run writes to its own
    folder under ``out``. Needs ActivitySim 1.x (the reference).
    """
    import subprocess

    from .output_compare import compare_output_files

    defined = load_steps(ext)
    if steps is None:
        steps = [s for s in (models if models is not None else defined) if s in defined]
    if not steps:
        raise ValueError(f"no steps to check: no {MODULE_NAME} in the extensions folders, or none of its "
                         "steps in the models list")
    unknown = [s for s in steps if s not in defined]
    if unknown:
        raise ValueError(f"not defined in {MODULE_NAME}: {unknown}")
    out = Path(out)
    result = Verification(list(steps))
    for label, extra in (("asim_core_steps", []), ("with_1x_code", [a for s in steps for a in ("--bridge", s)])):
        folder = out / label
        cmd = [sys.executable, "-m", "asim_core", "run", *map(str, model_args), *extra, "-o", str(folder)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"the run {label} stopped (exit {res.returncode}):\n{res.stderr[-4000:]}")
        result.runs[label] = folder
    result.files = compare_output_files(result.runs["asim_core_steps"], result.runs["with_1x_code"])
    return result
