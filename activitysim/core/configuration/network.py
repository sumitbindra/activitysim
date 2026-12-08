from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

from pydantic import PositiveInt, root_validator

from activitysim.core.configuration.base import (
    Any,
    PydanticBase,
    PydanticReadable,
    Union,
)


class DigitalEncoding(PydanticBase):
    """Digital encoding instructions for skim tables.

    These encoding instructions are used to digitally encode data prior
    to writing that data back to disk in the `zarr` file format.

    See :ref:`digital-encoding` documentation for details.

    .. versionadded:: 1.2
    """

    name: str = None
    """The name of an individual matrix skim to encode.

    Use this setting to encode specific individual skims.  To encode
    a group of related skims with the same encoding, or together with
    a joint encoding, use `regex` instead.  You cannot specify both
    `name` and `regex` at the same time.
    """

    regex: str = None
    """A regular expression for matching skim matrix names.

    All skims with names that match under typical regular expression rules
    for Python will be processed using the rules defined in this
    DigitalEncoding instruction.  To encode one specific skim,
    use `name` instead. You cannot specify both `name` and `regex` at
    the same time.
    """

    joint_dict: str = None
    """The name of the joint dictionary for this group.

    This must be a unique name for this set of skims, and a new array
    will be added to the Dataset with this name.  It will be an integer-
    type array indicating the position of each element in the jointly
    encoded dictionary.

    If the `joint_dict` name is given, then all other instructions in this
    DigitalEncoding are ignored, except `regex`.
    """

    missing_value: Any = None
    """
    Use this value to indicate "missing" values.

    For float variables, it is possible to use NaN to represent missing values,
    but other data types do not have a native missing value, so it will need
    to be given explicitly.
    """

    bitwidth: int = 16
    """Number of bits to use in encoded integers, either 8, 16 or 32.

    For basic fixed point encoding, it is usually sufficient to simply define
    the target bitwidth, and the `missing value` if applicable.  The other
    necessary parameters can then be inferred from the data.
    """

    min_value: Union[int, float] = None
    """
    Explicitly give the minimum value represented in the array.
    If not given, it is inferred from the data. It is useful to give
    these values if the array does not necessarily include all the values that
    might need to be inserted later.
    """

    max_value: Union[int, float] = None
    """
    Explicitly give the maximum value represented in the array.
    If not given, it is inferred from the data. It is useful to give
    these values if the array does not necessarily include all the values that
    might need to be inserted later.
    """

    scale: Union[int, float] = None
    """
    An explicitly defined scaling factor.

    The scaling factor can be inferred from the min and max values if not provided.
    """

    offset: Union[int, float] = None
    """
    An explicitly defined offset factor.

    The offset factor can be inferred from the min and max values if not provided.
    """

    by_dict: Union[int, bool] = None
    """
    Encode by dictionary, using a bitwidth from {8, 16, 32}, or `True`.

    If given, all arguments other settings for this data are ignored. If given
    as `True`, the bitwidth setting is not ignored, but everything else still
    is.
    """


class TAZ_Settings(PydanticBase):
    """
    Complex settings for TAZ skims that are not just OMX file(s).

    .. versionadded:: 1.2
    """

    omx: str = None
    """The filename of the data stored in OMX format.

    This is treated as a fallback for the raw input data, if ZARR format data
    is not available.

    As an alternative to OMX, skim files can instead be provided in Parquet
    format (using a ``.parquet`` or ``.pq`` file extension). The input format is
    auto-detected from the file extension, so no other settings need to
    change to use Parquet input. Parquet skim files should have an origin
    column and a destination column (the first two columns in the file),
    followed by one column for each named skim matrix (matching the naming
    conventions used for OMX skims, including double-underscore delimited
    time periods). Parquet skim data may be dense (one row for every
    origin-destination combination, sorted in row-major or column-major order
    using any stable zone-ID order) or sparse (only some origin-destination
    combinations present, in any order). Parquet inputs are supported by both
    the legacy skim-dictionary loaders and Sharrow when Sharrow 2.16 or newer
    is installed.
    """

    zarr: str = None
    """The filename of the data stored in ZARR format.

    Reading ZARR data can be much faster than reading OMX format data, so if
    this filename is given, the ZARR file format is preferred if it exists. If
    it does not exist, then OMX data is read in and then ZARR data is written
    out for future usage.

    .. versionadded:: 1.2
    """

    zarr_digital_encoding: list[DigitalEncoding] = None
    """
    A list of encodings to apply before saving skims in ZARR format.

    .. versionadded:: 1.2

    Digital encodings transform how data is stored in memory and on disk,
    potentially reducing storage requirements without fundamentally changing
    the underlying data.
    """


class MazToMazSettings(PydanticBase, extra="forbid"):
    tables: list[str] = []

    max_blend_distance: dict[str, float] = None

    blend_distance_skim_name: str | None = None
    """The name of the skim table used to blend distances for MAZs."""


class TimeSettings(PydanticReadable, extra="forbid"):
    """
    Settings to describe discrete time.
    """

    time_window: PositiveInt = 1440
    """total duration (in minutes) of the modeled time span."""

    period_minutes: PositiveInt = 60
    """length of time (in minutes) each model time period represents.

    Must be whole factor of ``time_window``."""

    periods: list[int]
    """Breakpoints that define the aggregate periods for skims and assignment.

    The first value should be zero and the last value should equal `time_window`
    divided by `period_minutes`.  The intervals between these various values
    represent the skimmed time periods, so this list should be one longer than
    that of `labels`.
    """

    labels: list[str]
    """Labels to define names for aggregate periods for skims and assignment"""

    @root_validator(pre=True)
    def hours_deprecated(cls, data):
        if "hours" in data:
            data["periods"] = data.pop("hours")
            warnings.warn(
                "support for `skim_time_periods` key `hours` will be removed in "
                "future verions. Use `periods` instead",
                FutureWarning,
                stacklevel=2,
            )
        return data


class NetworkSettings(PydanticReadable, extra="forbid"):
    """
    Network level of service and skims settings

    The input for these settings is typically stored in one YAML file,
    usually called ``network_los.yaml``.
    """

    name: str = None
    """Name of this network, not used for anything?"""

    zone_system: int
    """Which zone system type is used.

    * 1 - TAZ only.
    * 2 - MAZ and TAZ.
    """

    taz_skims: Union[str, list[str], TAZ_Settings] = None
    """Instructions for how to load and pre-process skim matrices.

    If given as a string or a list of strings, it is interpreted as the location
    for OMX or Parquet skim file(s), either as a single file or as a glob-matching
    pattern for multiple files. Formats are detected from each file's extension
    and may be mixed. The time period for the matrix must be represented at the
    end of the matrix name and be separated by a double underscore (e.g.
    `BUS_IVT__AM` indicates base skim BUS_IVT with a time period of AM).

    Alternatively, this can be given as a nested dictionary defined via the
    TAZ_Settings class, which allows for ZARR transformation and pre-processing.
    """

    skim_time_periods: TimeSettings
    """How to discretize time in this model."""

    read_skim_cache: bool = False
    """Read cached skims (using numpy memmap) from output directory.

    Reading from memmap is much faster than omx, but the memmap is a huge
    uncompressed file.
    """

    write_skim_cache: bool = False
    """Write memmapped cached skims to output directory.

    This is needed if you want to use the cached skims to speed up subsequent
    runs.
    """

    network_cache_dir: str = None
    """alternate dir to read/write cache files (defaults to output_dir)"""

    #### 2 ZONE ####

    maz: str = None
    """Filename for the MAZ data file.

    This file should contain the MAZ ID, TAZ, and land use and other MAZ attributes
    """

    maz_to_maz: MazToMazSettings | None = None
    """Settings to manage maz-to-maz level of service in 2- and 3-zone models."""

    skim_dict_factory: Literal[
        "NumpyArraySkimFactory",
        "MemMapSkimFactory",
    ] = "NumpyArraySkimFactory"
    """The skim dict factory to use.

    The MemMapSkimFactory is strictly experimental.
    """

    memmap_skim_access: Literal["map_once", "jit", "flipped"] = "map_once"
    """How the MemMapSkimFactory reads its skim cache file.

    * ``map_once`` - map the file once for the run. Each lookup reads the
      pages it needs; they stay in the operating system's file cache, which
      processes reading the same file share and which is given back when
      memory is needed. Memory logs (``mem.csv``'s ``rss``) and tools that
      show a process's resident memory or working set count these pages as
      the process's, though they are that shared cache, not its own copy.
    * ``jit`` - map the file again at every skim lookup and close it after.
      The resident memory reported stays lower, but every lookup pays for
      mapping the file again.
    * ``flipped`` - for skims bigger than the memory available. The skims
      are copied from their OMX files, the first time, into a file for each
      time period (and one for skims without a period) that holds all of
      that period's skims side by side for each origin and destination. A
      trip's values for a period are then read from disk together, and each
      batch of zone pairs' pages is asked of the operating system at once.
      The files are in the cache directory's ``flipped_<skim tag>`` folder
      and take as much disk as the skim cache file, which isn't made (skims
      in parquet files still go through it). Lookups of a skim for every
      destination of a set of origins (or every origin of a set of
      destinations), as accessibility makes, read that skim whole instead
      (``memmap_whole_skims_mb``). When the OMX (or parquet) files are
      rewritten, as a feedback loop rewrites them, the next run builds new
      flipped files from them and deletes the earlier ones.

    Results are the same either way. Not used by the NumpyArraySkimFactory.
    """

    memmap_whole_skims_mb: float = 2048
    """Memory (MB) for skims read whole, with ``memmap_skim_access: flipped``.

    A lookup of a skim for every destination of a set of origins, or every
    origin of a set of destinations (accessibility, or sampling from every
    destination), would read each of those zone pairs' rows of the flipped
    files, holding all of a period's skims, to use one value from each. It
    reads the skim whole instead, from the OMX files (or the skim cache
    file, for skims in parquet files), and keeps it for later lookups, up to
    this much memory in each process: a skim takes zones x zones x 4 bytes
    (98 MB at 4,947 zones). Set it to 0 to read those lookups from the
    flipped files too.
    Results are the same either way.
    """

    memmap_whole_skims: Literal["private", "shared"] = "private"
    """Where skims read whole (``memmap_whole_skims_mb``) are kept.

    * ``private`` - in each process's own memory, up to
      ``memmap_whole_skims_mb``, the most recently used kept.
    * ``shared`` - written, the first time, to a file of its own in the
      flipped files' ``whole`` folder, which every process maps: the
      operating system keeps one copy for all the processes of a
      multiprocess run, given back when memory is needed, and later runs use
      the files as they are, until the skims' OMX (or parquet) files are
      rewritten: then new ones are written, and the earlier ones deleted. For runs in many processes, which would each
      keep their own copies otherwise. A skim takes zones x zones x 4 bytes
      of disk (98 MB at 4,947 zones). A file is written only if 10 GB of the
      drive stays free; past that, skims are kept as ``private`` keeps them.

    Results are the same either way.
    """

    source_file_paths: list[Path] = None
    """
    A list of source files from which these settings were loaded.

    This value should not be set by the user within the YAML settings files,
    instead it is populated as those files are loaded.  It is primarily
    provided for debugging purposes, and does not actually affect the operation
    of the model.
    """
