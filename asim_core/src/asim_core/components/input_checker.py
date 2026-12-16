"""
1.x's ``input_checker`` step (activitysim/abm/models/input_checker.py): the
model's input tables checked against the region's own rules before the run,
the findings written to ``input_checker.log``, and the run stopped if a check
fails.

The rules are the region's: a Python file in the data model folder
(``input_checker_code`` in ``input_checker.yaml``, default
``input_checks.py``, in ``data_model`` next to the configs unless
``--data_model`` says otherwise) with a pandera ``DataFrameModel`` (or a
pydantic model) per table. As in 1.x:

* each table in ``table_list`` is read: an ActivitySim input (``is_activitysim_input``)
  as the model reads it (input_table_list's renames, kept columns and recodes,
  every row, the index as a column), any other from its file (``path``, or the
  data folders);
* the file is imported once the tables are read: its code finds them in
  ``TABLE_STORE`` and adds notes with ``log_info``, imported from 1.x's module
  ``activitysim.abm.models.input_checker``, which this step fills in (with
  ``TABLE_STORE["state"]``, a 1.x state that only knows the model's folders,
  for code that reads settings or files through it);
* each table is validated (``lazy=True``), warnings caught, and the same
  report written: the counts in the run's log, the details in
  ``input_checker.log`` (in the output folder's ``log`` subfolder if there is
  one before the run, as 1.x);
* any error stops the run.

1.x itself isn't run: the tables are read by asim_core and nothing of 1.x's
pipeline or skims is loaded. The region's file is written against 1.x's module
and folders, so 1.x has to be installed for it to import; the startup check
(``asim_core check``) reports it when it isn't.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import warnings
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ..component import Component, MissingInputError, StepContext
from ..inputs.reader import find_data_file, input_tables_from_settings
from ..spec.legacy import load_top_settings, read_settings

STEP = "input_checker"
SETTINGS_FILE = "input_checker.yaml"
ASIM1_MODULE = "activitysim.abm.models.input_checker"

logger = logging.getLogger("asim_core")


class InputCheckError(ValueError):
    """A check of the region's failed (1.x: ModelConfigurationError)."""


def _data_model_dir(configs_dirs: Sequence[Path], data_model_dirs: Sequence[Path]) -> Path:
    """1.x's data_model_dir[0]: --data_model, else ``data_model`` in the model's folder."""
    if data_model_dirs:
        return Path(data_model_dirs[0])
    for c in configs_dirs:
        candidate = Path(c).resolve().parent / "data_model"
        if candidate.is_dir():
            return candidate
    return Path(configs_dirs[0]).resolve().parent / "data_model"


_NEEDS_ASIM1 = (f"the region's checks import {ASIM1_MODULE} (TABLE_STORE, log_info), so ActivitySim 1.x "
                "has to be installed in this Python environment: uv pip install activitysim, or from a copy of "
                "ActivitySim's code, uv pip install -e <that folder>")


def _asim1_installed() -> bool:
    """Whether ActivitySim 1.x can be imported here (looked up, not imported: importing it is slow)."""
    return importlib.util.find_spec("activitysim") is not None


def _shared_module():
    """1.x's input_checker module, whose TABLE_STORE and log_info the region's code imports."""
    try:
        import importlib

        return importlib.import_module(ASIM1_MODULE)
    except ImportError as err:
        raise InputCheckError(f"{STEP}: {_NEEDS_ASIM1} ({type(err).__name__}: {err})") from err


def _asim1_state(configs_dirs, data_dirs, output_dir: Path):
    """A 1.x state that knows the model's folders and settings only (no tables, no skims)."""
    from activitysim.core import workflow

    return workflow.State.make_default(
        configs_dir=tuple(str(Path(c).resolve()) for c in configs_dirs),
        data_dir=tuple(str(Path(d).resolve()) for d in data_dirs),
        output_dir=str(output_dir.resolve()),
    )


def _raw_table_file(table_settings: dict, data_dirs) -> Path | None:
    """Where 1.x's create_table_store reads a table that isn't an ActivitySim input: with ``path``, the
    file under it (absolute; else the working folder's, else each data folder's ``path``); without, the
    data folders' file of that name (as is, .csv, .csv.gz or .parquet). None: not there."""
    name, path = table_settings["name"], table_settings.get("path")
    if path:
        if os.path.isabs(path):
            file = Path(path) / (name + ".csv")
            return file if file.exists() else None
        if os.path.exists(os.path.join(os.getcwd(), name + ".csv")):
            return Path(os.getcwd()) / (name + ".csv")
        for directory in data_dirs:
            file = Path(directory) / path / (name + ".csv")
            if file.exists():
                return file
        return None
    for suffix in ("", ".csv", ".csv.gz", ".parquet"):
        try:
            return Path(find_data_file(name + suffix, data_dirs))
        except FileNotFoundError:
            continue
    return None


def _read_tables(settings: dict, configs_dirs, data_dirs, recode: bool) -> dict[str, pd.DataFrame]:
    """1.x's create_table_store: the tables to check, as 1.x reads them."""
    from .initialize import _read

    specs = input_tables_from_settings(configs_dirs)
    tables = {}
    for table_settings in settings["table_list"]:
        name = table_settings["name"]
        logger.info("%s: reading in table for input checking: %s", STEP, name)
        path = table_settings.get("path")
        if table_settings["is_activitysim_input"]:
            table = _read(specs, {name}, data_dirs, "asim1", recode)[name].reset_index()
        else:
            file = _raw_table_file(table_settings, data_dirs)
            if file is None:
                raise FileNotFoundError(f"Input table {name} could not be found" + (f"\nPath: {path}" if path else ""))
            table = pd.read_parquet(file) if file.suffix == ".parquet" else pd.read_csv(file)
        tables[name] = table
    return tables


def _validate_with_pandera(checks, table_name, table, validation_settings, v_errors, v_warnings):
    import pandera.pandas as pa

    validator_class = getattr(checks, validation_settings["class"])
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        try:
            validator_class.validate(table, lazy=True)
        except pa.errors.SchemaErrors as e:
            v_errors[table_name].append(e)
        for warning in caught_warnings:
            v_warnings[table_name].append(warning)


def _add_child_to_parent_list(store, pydantic_lists, parent_table_name, children_settings):
    child_table_name = children_settings["table_name"]
    child_variable_name = children_settings["child_name"]
    merge_variable = children_settings["merged_on"]
    if child_table_name not in pydantic_lists:
        pydantic_lists[child_table_name] = store[child_table_name].to_dict(orient="records")
    child_list = pydantic_lists[child_table_name]
    parent_list = pydantic_lists[parent_table_name]
    logger.info("%s: adding %s to %s based on %s", STEP, child_table_name, parent_table_name, merge_variable)
    parent_children = defaultdict(list)
    for child in child_list:
        parent_children[child[merge_variable]].append(child)
    for parent in parent_list:
        parent[child_variable_name] = parent_children.get(parent[merge_variable], [])
    pydantic_lists[parent_table_name] = parent_list
    return pydantic_lists


def _validate_with_pydantic(checks, store, table_name, validation_settings, v_errors, pydantic_lists):
    import pydantic

    if table_name not in pydantic_lists:
        pydantic_lists[table_name] = store[table_name].to_dict(orient="records")
    if validation_settings.get("children") is not None:
        pydantic_lists = _add_child_to_parent_list(store, pydantic_lists, table_name,
                                                   validation_settings["children"])
    attr = validation_settings["helper_class_attribute"]
    validator_class = getattr(checks, validation_settings["helper_class"])
    try:
        validator_class(**{attr: pydantic_lists[table_name]})
    except pydantic.ValidationError as e:  # (1.x names pydantic 1's error_wrappers, gone in pydantic 2)
        v_errors[table_name].append(e)
    return pydantic_lists


def _element_wise(text: str, table_name: str) -> str:
    if "DataFrameSchema" in text:
        return ("Failed element-wise validator: <" + text.split("\n")[0].split(" ")[1] + table_name + ")>\n\t"
                + text.split("failure cases:\n")[0].split("\n")[-2] + "\n\tfailure cases:\n\t"
                + "\n\t".join(text.split("failure cases:\n")[1].split("\n")))
    return ("Failed element-wise validator: <" + " ".join(text.split("\n")[0].split(" ")[1:3]) + "\n\t"
            + "\n\t".join(text.split("\n")[1:]))


def _report(settings, v_warnings, v_errors, log_infos, file_logger) -> bool:
    """1.x's report_errors: the counts in the run's log, the details in input_checker.log; whether a check
    failed."""
    for table_settings in settings["table_list"]:
        table_name = table_settings["name"]
        errors, warns = v_errors[table_name], v_warnings[table_name]
        msg = (f"Encountered {sum(len(entry.schema_errors) for entry in errors)} errors and {len(warns)} "
               f"warnings in table {table_name}")
        (logger.error if errors else logger.warning if warns else logger.info)("%s: %s", STEP, msg)
        file_logger.info(msg)
    file_logger.info("\n")

    failure = False
    for table_settings in settings["table_list"]:
        table_name = table_settings["name"]
        if v_errors[table_name] or v_warnings[table_name] or log_infos[table_name]:
            file_logger.info("#" * (len(table_name) + 4))
            file_logger.info("  " + table_name)
            file_logger.info("#" * (len(table_name) + 4))
        errors = v_errors[table_name]
        if errors:
            failure = True
            file_logger.error(f"\n{table_name} errors:\n" + ("-" * (8 + len(table_name))))
            for error_group in errors:
                file_logger.error("Error Counts\n------------")
                for error_type in error_group.error_counts:
                    file_logger.error(f"{error_type}\t{error_group.error_counts[error_type]}\n")
                for error in error_group.schema_errors:
                    text = str(error)
                    if "dataframe validator" in text:
                        file_logger.error("Failed dataframe validator: " + text.split("\n")[-1])
                    elif "element-wise validator" in text:
                        file_logger.error(_element_wise(text, table_name))
                    else:
                        file_logger.error(text)
                    file_logger.error("\n")
        warns = v_warnings[table_name]
        if warns:
            file_logger.warning(f"\n{table_name} warnings:\n" + ("-" * (10 + len(table_name))))
            for warn in warns:
                text = str(warn.message)
                if "dataframe validator" in text:
                    try:
                        file_logger.warning("Failed dataframe validator: " + text.split("\n")[-1])
                    except Exception:
                        file_logger.warning(warn)
                elif "element-wise validator" in text:
                    try:
                        file_logger.warning(_element_wise(text, table_name))
                    except Exception:
                        file_logger.warning(warn)
                else:
                    file_logger.warning(warn)
            file_logger.warning("\n")
        infos = log_infos[table_name]
        if infos:
            file_logger.info(f"\n{table_name} additional messages:\n" + ("-" * (21 + len(table_name))))
            for info in infos:
                file_logger.info(info)
            file_logger.info("\n")
    if v_warnings or v_errors:
        logger.info("%s: see the input_checker.log for full details on errors and warnings", STEP)
    return failure


def _log_file(output_dir: Path) -> Path:
    """1.x's get_log_file_path: the output folder's log subfolder if it has one, else the folder itself."""
    from ..log import log_file_path

    return log_file_path(output_dir, "input_checker.log")


def input_checker(configs_dirs: Sequence[str | Path], data_dirs: Sequence[str | Path],
                  data_model_dirs: Sequence[str | Path] = ()) -> Component:
    configs_dirs = [Path(c) for c in configs_dirs]
    data_dirs = [Path(d) for d in data_dirs]
    settings = read_settings(configs_dirs, SETTINGS_FILE, mandatory=True)
    code_file = settings.get("input_checker_code", "input_checks.py")
    data_model = _data_model_dir(configs_dirs, [Path(d) for d in data_model_dirs])
    for table_settings in settings.get("table_list") or []:
        method = table_settings["validation"]["method"]
        if method not in ("pandera", "pydantic"):
            raise ValueError(f"{SETTINGS_FILE}: table {table_settings['name']}: validation method must be "
                             f"pandera or pydantic, not {method!r}")
    recode = bool(load_top_settings(configs_dirs).get("recode_pipeline_columns", False))

    def run(ctx: StepContext):
        code_path = data_model / code_file
        if not code_path.exists():
            raise FileNotFoundError(f"Cannot find input checker file {code_file} in data_model_dir {data_model}")
        logger.info("%s: data model directory: %s", STEP, data_model)
        output_dir = ctx.output_dir if ctx.output_dir is not None else Path.cwd() / "output"
        out_log = _log_file(output_dir)
        out_log.parent.mkdir(parents=True, exist_ok=True)
        if out_log.exists():
            out_log.unlink()
        file_logger = logging.getLogger("asim_core.input_checker.logfile")
        file_logger.setLevel(logging.INFO)
        file_logger.propagate = False
        handler = logging.FileHandler(out_log)
        file_logger.addHandler(handler)

        shared = _shared_module()
        store = shared.TABLE_STORE
        store.clear()
        tables = _read_tables(settings, configs_dirs, data_dirs, recode)
        store.update(tables)
        log_infos = {name: [] for name in tables}
        shared._log_infos.clear()
        shared._log_infos.update(log_infos)  # (the lists log_info appends to)
        store["state"] = _asim1_state(configs_dirs, data_dirs, output_dir)
        # the region's file, imported once the tables are there (1.x: data_model on the path, for its own
        # modules such as enums.py)
        if str(data_model) not in sys.path:
            sys.path.append(str(data_model))
        module_name = Path(code_file).stem
        spec = importlib.util.spec_from_file_location(module_name, code_path)
        checks = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(code_path.parent))
        try:
            spec.loader.exec_module(checks)
        finally:
            sys.path.pop(0)

        v_errors: dict = {}
        v_warnings: dict = {}
        pydantic_lists: dict = {}
        try:
            for table_settings in settings["table_list"]:
                validation_settings = table_settings["validation"]
                table_name = table_settings["name"]
                shared.cur_table = table_name  # log_info's table
                v_errors[table_name] = []
                v_warnings[table_name] = []
                if validation_settings["method"] == "pandera":
                    logger.info("%s: performing Pandera check on %s", STEP, table_name)
                    _validate_with_pandera(checks, table_name, store[table_name], validation_settings,
                                           v_errors, v_warnings)
                else:
                    logger.info("%s: performing Pydantic check on %s", STEP, table_name)
                    logger.warning("%s: Pydantic validation is not fully implemented yet!!", STEP)
                    pydantic_lists = _validate_with_pydantic(checks, store, table_name, validation_settings,
                                                             v_errors, pydantic_lists)
            failure = _report(settings, v_warnings, v_errors, shared._log_infos, file_logger)
        finally:
            file_logger.removeHandler(handler)
            handler.close()
            store.clear()
        if failure:
            logger.error("%s: run is killed due to input checker failure!!", STEP)
            raise InputCheckError("Encountered error in input checker, see input_checker.log for details")
        return {}

    def resolve_needs(available):
        # the tables that aren't ActivitySim inputs are read from files when the step runs: there before then
        missing = [t["name"] for t in settings.get("table_list") or []
                   if not t["is_activitysim_input"] and _raw_table_file(t, data_dirs) is None]
        if missing:
            raise MissingInputError(f"input tables {missing} (table_list) are not in the data folders "
                                    f"{[str(d) for d in data_dirs]}")
        if not _asim1_installed():  # reported by asim_core check, not an hour into the run
            raise MissingInputError(_NEEDS_ASIM1)
        return {}

    return Component(
        name=STEP,
        run=run,
        needs={},
        provides={},
        resolve_needs=resolve_needs,
        description="the input tables checked against the region's own rules (input_checker.log)",
    )
