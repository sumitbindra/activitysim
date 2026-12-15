"""
School escorting: which household members drive which school children,
in bundles, on the way to school and back (1.x:
``abm/models/school_escorting.py`` and
``abm/models/util/school_escort_tours_trips.py``; SANDAG runs it).

As 1.x:

* the choosers are the households (1.x's ``households_merged``) with
  children who go to school today (students under ``ESCORTEE_AGE_CUTOFF``
  with a mandatory day), each with its chauffeurs (adults over
  ``CHAPERONE_AGE_CUTOFF``, ranked by person type, sex and age) and
  escortees (youngest first);
* three interaction choices among ``ALTS`` (who escorts whom, bundled
  how): outbound, inbound and outbound again conditional on inbound, each
  with its preprocessor and spec, one draw per household each on the
  households' stream; ``households.school_escorting_<stage>`` (1 for the
  others);
* the inbound and conditional outbound choices become bundles
  (``escort_bundles``); pure escort bundles become new non-mandatory
  escort tours (``school_escort_tours``, added to the tours); school and
  chauffeur tours get their escort type, start and end; every tour's
  ``tdd`` is worked out again; the escort trips are made
  (``school_escort_trips``); every tour is booked into the persons' time
  windows again.

The pandas functions below marked "1.x" are literal ports of 1.x's, so the
tables come out the same, row for row.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..component import SKIMS, Component, MissingInputError, StepContext
from ..logit import FormulaValues
from ..spec.legacy import (
    find_config_file,
    load_global_constants,
    load_interaction_model,
    load_top_settings,
    read_settings,
)
from ..spec.translate import INDEX
from ..store import Table
from ..timetable import TimeTable, read_tdd_alternatives
from . import annotate
from .auto_ownership import VIEW as HOUSEHOLDS_MERGED
from .non_mandatory_tour_frequency import _interaction_rows
from .runtime import TableLookup, ZoneSkims, plain
from .tours import canonical_tour_channels, set_tour_index

logger = logging.getLogger(__name__)

STEP = "school_escorting"
STAGES = ["outbound", "inbound", "outbound_cond"]
NUM_ESCORTEES = 3  # set from the settings (1.x keeps them as module globals too)
NUM_CHAPERONES = 2
PERSON_COLUMNS = ["household_id", "is_student", "cdap_activity"]
TOUR_COLUMNS = ["person_id", "tour_type", "tour_num", "tour_category", "start", "end", "destination", "origin"]
DEFAULTS = {"NUM_ESCORTEES": 3, "NUM_CHAPERONES": 2, "PERSONTYPE_COLUMN": "ptype", "GENDER_COLUMN": "sex",
            "AGE_COLUMN": "age", "ESCORTEE_AGE_CUTOFF": 16, "CHAPERONE_AGE_CUTOFF": 18, "PERSON_WEIGHT": 100.0,
            "GENDER_WEIGHT": 10.0, "AGE_WEIGHT": 1.0, "no_escorting_alterative": 1}


def reindex(series1, series2):
    """1.x's util.reindex: series1's values for series2's values, with series2's index."""
    result = series1.reindex(series2)
    try:
        result.index = series2.index
    except AttributeError:
        pass
    return result


# --- 1.x's functions, ported literally -------------------------------------------------


def determine_escorting_participants(
    choosers: pd.DataFrame, persons: pd.DataFrame, model_settings
):
    """
    Determining which persons correspond to chauffer 1..n and escortee 1..n.
    Chauffers are those with the highest weight given by:
    weight = 100 * person type +  10 * gender + 1*(age > 25)
    and escortees are selected youngest to oldest.

    Choosers are only those households with escortees.
    """
    global NUM_ESCORTEES, NUM_CHAPERONES
    NUM_ESCORTEES = model_settings.NUM_ESCORTEES
    NUM_CHAPERONES = model_settings.NUM_CHAPERONES

    ptype_col = model_settings.PERSONTYPE_COLUMN
    sex_col = model_settings.GENDER_COLUMN
    age_col = model_settings.AGE_COLUMN

    escortee_age_cutoff = model_settings.ESCORTEE_AGE_CUTOFF
    chaperone_age_cutoff = model_settings.CHAPERONE_AGE_CUTOFF

    escortees = persons[
        persons.is_student
        & (persons[age_col] < escortee_age_cutoff)
        & (persons.cdap_activity == "M")
    ]
    households_with_escortees = escortees["household_id"]
    if len(households_with_escortees) == 0:
        logger.warning("No households with escortees found!")
    else:
        tot_households = len(choosers)
        choosers = choosers[choosers.index.isin(households_with_escortees)]
        logger.info(
            f"Proceeding with {len(choosers)} households with escortees out of {tot_households} total households"
        )

    # can specify different weights to determine chaperones
    persontype_weight = model_settings.PERSON_WEIGHT
    gender_weight = model_settings.GENDER_WEIGHT
    age_weight = model_settings.AGE_WEIGHT

    # can we move all of these to a config file?
    chaperones = persons[
        (persons[age_col] > chaperone_age_cutoff)
        & persons.household_id.isin(households_with_escortees)
    ]

    chaperones["chaperone_weight"] = (
        (persontype_weight * chaperones[ptype_col].astype("int64"))
        + (gender_weight * np.where(chaperones[sex_col].astype("int64") == 1, 1, 2))
        + (age_weight * np.where(chaperones[age_col].astype("int64") > 25, 1, 0))
    )

    chaperones["chaperone_num"] = (
        chaperones.sort_values(
            ["chaperone_weight", "person_id"], ascending=[False, True]
        )
        .groupby("household_id")
        .cumcount()
        + 1
    )
    escortees["escortee_num"] = (
        escortees.sort_values([age_col, "person_id"], ascending=[True, True])
        .groupby("household_id")
        .cumcount()
        + 1
    )

    participant_columns = []
    for i in range(1, NUM_CHAPERONES + 1):
        choosers["chauf_id" + str(i)] = (
            chaperones[chaperones["chaperone_num"] == i]
            .reset_index()
            .set_index("household_id")
            .reindex(choosers.index)["person_id"]
        )
        participant_columns.append("chauf_id" + str(i))
    for i in range(1, NUM_ESCORTEES + 1):
        choosers["child_id" + str(i)] = (
            escortees[escortees["escortee_num"] == i]
            .reset_index()
            .set_index("household_id")
            .reindex(choosers.index)["person_id"]
        )
        participant_columns.append("child_id" + str(i))

    return choosers, participant_columns


def add_prev_choices_to_choosers(
    choosers: pd.DataFrame, choices: pd.Series, alts: pd.DataFrame, stage: str
) -> pd.DataFrame:
    # adding choice details to chooser table
    escorting_choice = "school_escorting_" + stage
    choosers[escorting_choice] = choices

    stage_alts = alts.copy()
    stage_alts.columns = stage_alts.columns + "_" + stage

    choosers = (
        choosers.reset_index()
        .merge(
            stage_alts,
            how="left",
            left_on=escorting_choice,
            right_index=True,
        )
        .set_index("household_id")
    )

    return choosers


def create_school_escorting_bundles_table(choosers, tours, stage):
    """
    Creates a table that has one row for every school escorting bundle.
    Additional calculations are performed to help facilitate tour and
    trip creation including escortee order, times, etc.

    Parameters
    ----------
    choosers : pd.DataFrame
        households pre-processed for the school escorting model
    tours : pd.Dataframe
        mandatory tours
    stage : str
        inbound or outbound_cond

    Returns
    -------
    bundles : pd.DataFrame
        one school escorting bundle per row
    """
    # want to keep household_id in columns, which is already there if running in estimation mode
    if "household_id" in choosers.columns:
        choosers = choosers.reset_index(drop=True)
    else:
        choosers = choosers.reset_index()
    # creating a row for every school escorting bundle
    choosers = choosers.loc[choosers.index.repeat(choosers["nbundles"])]

    bundles = pd.DataFrame()
    # bundles.index = choosers.index
    bundles["household_id"] = choosers["household_id"]
    bundles["home_zone_id"] = choosers["home_zone_id"]
    bundles["school_escort_direction"] = (
        "outbound" if "outbound" in stage else "inbound"
    )
    bundles["bundle_num"] = bundles.groupby("household_id").cumcount() + 1

    # school escorting direction category
    escort_direction_cat = pd.api.types.CategoricalDtype(
        ["outbound", "inbound"], ordered=False
    )
    bundles["school_escort_direction"] = bundles["school_escort_direction"].astype(
        escort_direction_cat
    )

    # initialize values
    bundles["chauf_type_num"] = 0

    # getting bundle school start times and locations
    school_tours = tours[(tours.tour_type == "school") & (tours.tour_num == 1)]

    school_starts = school_tours.set_index("person_id").start
    school_ends = school_tours.set_index("person_id").end
    school_destinations = school_tours.set_index("person_id").destination
    school_origins = school_tours.set_index("person_id").origin
    school_tour_ids = school_tours.reset_index().set_index("person_id").tour_id

    for child_num in range(1, NUM_ESCORTEES + 1):
        i = str(child_num)
        bundles["bundle_child" + i] = np.where(
            choosers["bundle" + i] == bundles["bundle_num"],
            choosers["child_id" + i],
            -1,
        )
        bundles["chauf_type_num"] = np.where(
            (choosers["bundle" + i] == bundles["bundle_num"]),
            choosers["chauf" + i],
            bundles["chauf_type_num"],
        )
        bundles["time_home_to_school" + i] = np.where(
            (choosers["bundle" + i] == bundles["bundle_num"]),
            choosers["time_home_to_school" + i],
            np.nan,
        )

        bundles["school_destination_child" + i] = reindex(
            school_destinations, bundles["bundle_child" + i]
        )
        bundles["school_origin_child" + i] = reindex(
            school_origins, bundles["bundle_child" + i]
        )
        bundles["school_start_child" + i] = reindex(
            school_starts, bundles["bundle_child" + i]
        )
        bundles["school_end_child" + i] = reindex(
            school_ends, bundles["bundle_child" + i]
        )
        bundles["school_tour_id_child" + i] = reindex(
            school_tour_ids, bundles["bundle_child" + i]
        )

    # each chauffeur option has ride share or pure escort
    bundles["chauf_num"] = ((bundles["chauf_type_num"] + 1) // 2).astype("int64")

    # getting bundle chauffeur id based on the chauffeur num
    bundles["chauf_id"] = -1
    for i in range(1, NUM_CHAPERONES + 1):
        bundles["chauf_id"] = np.where(
            bundles["chauf_num"] == i,
            choosers["chauf_id" + str(i)],
            bundles["chauf_id"],
        )
    bundles["chauf_id"] = bundles["chauf_id"].astype("int64")
    assert (
        bundles["chauf_id"] > 0
    ).all(), "Invalid chauf_id's for school escort bundles!"

    # odd chauf_type_num means ride share, even means pure escort
    # this comes from the way the alternatives file is constructed where chauf_id is
    # incremented for each possible chauffeur and for each tour type
    escort_type_cat = pd.api.types.CategoricalDtype(
        ["pure_escort", "ride_share"], ordered=False
    )
    bundles["escort_type"] = np.where(
        bundles["chauf_type_num"].mod(2) == 1, "ride_share", "pure_escort"
    )
    bundles["escort_type"] = bundles["escort_type"].astype(escort_type_cat)

    # This is just pulled from the pre-processor. Will break if removed or renamed in pre-processor
    # I think this is still a better implmentation than re-calculating here...
    school_time_cols = [
        "time_home_to_school" + str(i) for i in range(1, NUM_ESCORTEES + 1)
    ]
    # Child number is the deterministic tie-breaker when siblings have the same
    # home-to-school time, so preserve the order of the child-number columns.
    bundles["outbound_order"] = list(
        bundles[school_time_cols].values.argsort(kind="stable") + 1
    )
    bundles["inbound_order"] = list(
        (-1 * bundles[school_time_cols]).values.argsort(kind="stable") + 1
    )  # inbound gets reverse order
    bundles["child_order"] = np.where(
        bundles["school_escort_direction"] == "outbound",
        bundles["outbound_order"],
        bundles["inbound_order"],
    )

    # putting the bundle attributes in order of child pickup/dropoff
    bundles = create_bundle_attributes(bundles)

    # getting chauffer mandatory times
    mandatory_escort_tours = tours[
        (tours.tour_category == "mandatory") & (tours.tour_num == 1)
    ]
    bundles["first_mand_tour_id"] = reindex(
        mandatory_escort_tours.reset_index().set_index("person_id").tour_id,
        bundles["chauf_id"],
    )
    bundles["first_mand_tour_dest"] = reindex(
        mandatory_escort_tours.reset_index().set_index("person_id").destination,
        bundles["chauf_id"],
    )
    bundles["first_mand_tour_purpose"] = reindex(
        mandatory_escort_tours.reset_index().set_index("person_id").tour_type,
        bundles["chauf_id"],
    )

    bundles["alt"] = choosers["alt"]
    bundles["Description"] = choosers["Description"]

    return bundles


def assign_school_escort_bundle_ids(escort_bundles: pd.DataFrame) -> pd.DataFrame:
    """Sort bundles by semantic keys and assign deterministic, unique IDs."""
    bundle_key_columns = [
        "household_id",
        "school_escort_direction",
        "bundle_num",
    ]
    duplicate_keys = escort_bundles.duplicated(bundle_key_columns, keep=False)
    if duplicate_keys.any():
        duplicates = escort_bundles.loc[duplicate_keys, bundle_key_columns]
        raise ValueError(f"Duplicate school escort bundle keys:\n{duplicates}")

    # Inbound bundles were historically appended first and therefore received
    # the lower IDs. Use an explicit direction rank to preserve that behavior
    # without depending on categorical or input row ordering.
    direction = escort_bundles["school_escort_direction"]
    direction_order = np.select(
        [direction == "inbound", direction == "outbound"], [0, 1], default=-1
    )
    if (direction_order < 0).any():
        invalid_directions = direction[direction_order < 0].unique().tolist()
        raise ValueError(
            f"Invalid school escort bundle directions: {invalid_directions}"
        )

    escort_bundles = (
        escort_bundles.assign(_school_escort_direction_order=direction_order)
        .sort_values(
            by=[
                "household_id",
                "_school_escort_direction_order",
                "bundle_num",
            ]
        )
        .drop(columns="_school_escort_direction_order")
    )
    escort_bundles["bundle_id"] = (
        escort_bundles["household_id"].astype("int64") * 10
        + escort_bundles.groupby("household_id").cumcount()
        + 1
    ).astype("int64")

    if not escort_bundles["bundle_id"].is_unique:
        raise ValueError("Generated school escort bundle IDs are not unique")

    return escort_bundles


def create_bundle_attributes(bundles):
    """
    Create attributes for school escorting bundles.
    Majority of the code is to handle the different combinations of child order.
    Structure is optimized for speed
    (readability would be much better with pd.apply(), but this is too slow!)

    Parameters
    ----------
    bundles : pandas.DataFrame
        School escorting bundles

    Returns
    -------
    pandas.DataFrame

    """

    # Initialize columns
    bundles["escortees"] = ""
    bundles["escortee_nums"] = ""
    bundles["num_escortees"] = ""
    bundles["school_destinations"] = ""
    bundles["school_starts"] = ""
    bundles["school_ends"] = ""
    bundles["school_tour_ids"] = ""

    if len(bundles) == 0:
        return bundles

    bundles[["first_child", "second_child", "third_child"]] = pd.DataFrame(
        bundles["child_order"].to_list(), index=bundles.index
    ).astype(int)

    # index needs to be unique for filtering below
    original_idx = bundles.index
    bundles = bundles.reset_index(drop=True)

    def join_attributes(df, column_names):
        """
        Concatenate the values of the columns in column_names into a single string.

        e.g. bundle_child[1,2,3] contains person_ids of children in the bundle with -1 filled in for no child escorted,
        Passing these into the function would return a series with the person_ids concatenated with '_' and leading and trailing underscores removed.
        So if the first child escorted has id 200 and the second child escorted has id 300, the output would be "200_300"

        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame containing the columns to be concatenated
        column_names : list
            List of column names to be concatenated

        Returns
        -------
        pandas.Series
        """

        # intialize series with empty strings
        out_series = pd.Series("", index=df.index)
        # loop through all columns and concatenate the values
        for col in column_names:
            series = (
                df[col]
                .fillna(-1)
                .astype("int64")
                .astype(str)
                .replace("-1", "", regex=False)
            )
            out_series = out_series.str.cat(series, sep="_")

        # return series with leading and trailing underscores removed
        return out_series.str.replace(r"^_+", "", regex=True).str.replace(
            r"_+$", "", regex=True
        )

    # Loop through all possible combinations of child order
    # once the order is known, we can fill in the escorting information in the child order
    for first_child in [1, 2, 3]:
        for second_child in [1, 2, 3]:
            for third_child in [1, 2, 3]:
                if (
                    (first_child == second_child)
                    | (first_child == third_child)
                    | (second_child == third_child)
                ):
                    # children order is not unique
                    continue

                filtered_bundles = bundles[
                    (bundles.first_child == first_child)
                    & (bundles.second_child == second_child)
                    & (bundles.third_child == third_child)
                ]

                if len(filtered_bundles) == 0:
                    # no bundles for this combination of child order
                    continue

                bundles.loc[filtered_bundles.index, "escortees"] = join_attributes(
                    filtered_bundles,
                    [
                        f"bundle_child{first_child}",
                        f"bundle_child{second_child}",
                        f"bundle_child{third_child}",
                    ],
                )

                # escortee_nums contain the child number of the escortees concatenated with '_'
                escortee_num1 = pd.Series(
                    np.where(
                        filtered_bundles[f"bundle_child{first_child}"] > 0,
                        str(first_child),
                        "",
                    ),
                    index=filtered_bundles.index,
                ).astype(str)
                escortee_num2 = pd.Series(
                    np.where(
                        filtered_bundles[f"bundle_child{second_child}"] > 0,
                        str(second_child),
                        "",
                    ),
                    index=filtered_bundles.index,
                ).astype(str)
                escortee_num3 = pd.Series(
                    np.where(
                        filtered_bundles[f"bundle_child{third_child}"] > 0,
                        str(third_child),
                        "",
                    ),
                    index=filtered_bundles.index,
                ).astype(str)
                bundles.loc[filtered_bundles.index, "escortee_nums"] = (
                    (escortee_num1 + "_" + escortee_num2 + "_" + escortee_num3)
                    .str.replace(r"^_+", "", regex=True)
                    .str.replace(r"_+$", "", regex=True)
                )

                # num_escortees contain the number of escortees
                bundles.loc[filtered_bundles.index, "num_escortees"] = (
                    filtered_bundles[
                        [
                            f"bundle_child{first_child}",
                            f"bundle_child{second_child}",
                            f"bundle_child{third_child}",
                        ]
                    ]
                    > 0
                ).sum(axis=1)

                # school_destinations, school_starts, school_ends, and school_tour_ids are concatenated
                bundles.loc[
                    filtered_bundles.index, "school_destinations"
                ] = join_attributes(
                    filtered_bundles,
                    [
                        f"school_destination_child{first_child}",
                        f"school_destination_child{second_child}",
                        f"school_destination_child{third_child}",
                    ],
                )

                bundles.loc[filtered_bundles.index, "school_starts"] = join_attributes(
                    filtered_bundles,
                    [
                        f"school_start_child{first_child}",
                        f"school_start_child{second_child}",
                        f"school_start_child{third_child}",
                    ],
                )

                bundles.loc[filtered_bundles.index, "school_ends"] = join_attributes(
                    filtered_bundles,
                    [
                        f"school_end_child{first_child}",
                        f"school_end_child{second_child}",
                        f"school_end_child{third_child}",
                    ],
                )

                bundles.loc[
                    filtered_bundles.index, "school_tour_ids"
                ] = join_attributes(
                    filtered_bundles,
                    [
                        f"school_tour_id_child{first_child}",
                        f"school_tour_id_child{second_child}",
                        f"school_tour_id_child{third_child}",
                    ],
                )

    bundles.drop(columns=["first_child", "second_child", "third_child"], inplace=True)

    return bundles.set_index(original_idx)


def create_column_as_concatenated_list(bundles, col_dict):
    for col, data in col_dict.items():
        df = pd.concat(
            [df.dropna() for df in data], axis=1, ignore_index=False
        ).reindex(bundles.index)
        bundles[col] = [row.dropna().values.tolist() for _, row in df.iterrows()]
    return bundles


def create_chauf_trip_table(bundles):
    bundles["dropoff"] = bundles["school_escort_direction"] == "outbound"
    bundles["person_id"] = bundles["chauf_id"]

    original_index = bundles.index
    bundles.reset_index(drop=True, inplace=True)

    participants = []
    school_escort_trip_num = []
    outbound = []
    purposes = []
    destinations = []

    for i in range(bundles["num_escortees"].max()):
        dropoff_mask = (bundles["dropoff"] == True) & (
            bundles["num_escortees"] >= (i + 1)
        )
        pickup_mask = (bundles["dropoff"] == False) & (
            bundles["num_escortees"] >= (i + 1)
        )
        participants.append(
            bundles.loc[dropoff_mask, "escortees"].str.split("_").str[i:].str.join("_")
        )
        participants.append(
            bundles.loc[pickup_mask, "escortees"]
            .str.split("_")
            .str[: i + 1]
            .str.join("_")
        )
        school_escort_trip_num.append(
            pd.Series(index=bundles.loc[dropoff_mask | pickup_mask].index, data=(i + 1))
        )

        outbound_flag = np.where(
            # is outbound trip
            (
                bundles.loc[dropoff_mask | pickup_mask, "school_escort_direction"]
                == "outbound"
            )
            # or chauf is going back to pick up the first child
            | (
                (i == 0)
                & (
                    bundles.loc[dropoff_mask | pickup_mask, "escort_type"]
                    == "pure_escort"
                )
                & (
                    bundles.loc[dropoff_mask | pickup_mask, "school_escort_direction"]
                    == "inbound"
                )
            ),
            True,
            # chauf is inbound and has already picked up a child or taken their mandatory tour
            False,
        )
        outbound.append(
            pd.Series(
                index=bundles.loc[dropoff_mask | pickup_mask].index, data=outbound_flag
            )
        )

        purposes.append(
            pd.Series(
                index=bundles.loc[dropoff_mask | pickup_mask].index, data="escort"
            )
        )
        destinations.append(
            bundles.loc[dropoff_mask | pickup_mask, "school_destinations"]
            .str.split("_")
            .str[i]
        )

    # adding trip home for inbound
    inbound_mask = bundles["dropoff"] == False
    outbound.append(pd.Series(index=bundles.loc[inbound_mask].index, data=False))
    school_escort_trip_num.append(bundles.loc[inbound_mask, "num_escortees"] + 1)
    purposes.append(pd.Series(index=bundles.loc[inbound_mask].index, data="home"))
    destinations.append(bundles.loc[inbound_mask, "home_zone_id"])
    # kids aren't in the car until after they are picked up, inserting empty car for first trip
    participants.insert(0, pd.Series(index=bundles.loc[inbound_mask].index, data=""))

    # adding trip to work
    to_work_mask = (bundles["dropoff"] == True) & (
        bundles["escort_type"] == "ride_share"
    )
    outbound.append(pd.Series(index=bundles.loc[to_work_mask].index, data=True))
    school_escort_trip_num.append(bundles.loc[to_work_mask, "num_escortees"] + 1)
    purposes.append(bundles.loc[to_work_mask, "first_mand_tour_purpose"])
    destinations.append(bundles.loc[to_work_mask, "first_mand_tour_dest"])
    # kids have already been dropped off
    participants.append(pd.Series(index=bundles.loc[to_work_mask].index, data=""))

    bundles = create_column_as_concatenated_list(
        bundles,
        {
            "destination": destinations,
            "escort_participants": participants,
            "school_escort_trip_num": school_escort_trip_num,
            "outbound": outbound,
            "purpose": purposes,
        },
    )

    bundles.drop(columns=["dropoff"], inplace=True)
    bundles["person_id"] = bundles["person_id"].fillna(-1).astype("int64")

    bundles.index = original_index
    return bundles


def create_chauf_escort_trips(bundles):
    chauf_trip_bundles = create_chauf_trip_table(bundles.copy())
    chauf_trip_bundles["tour_id"] = bundles["chauf_tour_id"].astype("int64")

    # departure time is the first school start in the outbound school_escort_direction and the last school end in the inbound school_escort_direction
    starts = (
        chauf_trip_bundles["school_starts"].str.split("_", expand=True).astype(float)
    )
    ends = chauf_trip_bundles["school_ends"].str.split("_", expand=True).astype(float)
    chauf_trip_bundles["depart"] = np.where(
        chauf_trip_bundles["school_escort_direction"] == "outbound",
        starts.min(axis=1),
        ends.max(axis=1),
    )

    # create a new trip for each escortee destination
    chauf_trips = chauf_trip_bundles.explode(
        [
            "destination",
            "escort_participants",
            "school_escort_trip_num",
            "outbound",
            "purpose",
        ]
    ).reset_index(drop=True)

    # numbering trips such that outbound escorting trips must come first and inbound trips must come last
    outbound_trip_num = -1 * (
        chauf_trips.groupby(["tour_id", "outbound"]).cumcount(ascending=False) + 1
    )
    inbound_trip_num = 100 + chauf_trips.groupby(["tour_id", "outbound"]).cumcount(
        ascending=True
    )
    chauf_trips["trip_num"] = np.where(
        chauf_trips.outbound == True, outbound_trip_num, inbound_trip_num
    )

    # --- determining trip origin
    # origin is previous destination
    chauf_trips["origin"] = chauf_trips.groupby("tour_id")["destination"].shift()
    # outbound trips start at home
    first_outbound_trips = (chauf_trips["outbound"] == True) & (
        chauf_trips["school_escort_trip_num"] == 1
    )
    chauf_trips.loc[first_outbound_trips, "origin"] = chauf_trips.loc[
        first_outbound_trips, "home_zone_id"
    ]
    # inbound school escort ride sharing trips start at work
    first_rs_inb = (
        (chauf_trips["outbound"] == False)
        & (chauf_trips["school_escort_trip_num"] == 1)
        & (chauf_trips["escort_type"] == "ride_share")
    )
    chauf_trips.loc[first_rs_inb, "origin"] = chauf_trips.loc[
        first_rs_inb, "first_mand_tour_dest"
    ]

    assert all(
        ~chauf_trips["origin"].isna()
    ), f"Missing trip origins for {chauf_trips[chauf_trips['origin'].isna()]}"

    chauf_trips["primary_purpose"] = np.where(
        chauf_trips["escort_type"] == "pure_escort",
        "escort",
        chauf_trips["first_mand_tour_purpose"],
    )
    assert all(
        ~chauf_trips["primary_purpose"].isna()
    ), f"Missing tour purpose for {chauf_trips[chauf_trips['primary_purpose'].isna()]}"

    chauf_trips.loc[
        chauf_trips["purpose"] == "home", "trip_num"
    ] = 999  # trips home are always last
    chauf_trips.sort_values(
        by=["household_id", "tour_id", "outbound", "trip_num"],
        ascending=[True, True, False, True],
        inplace=True,
    )

    return chauf_trips


def create_child_escorting_stops(bundles, escortee_num):
    bundles["num_escortees"] = bundles["escortees"].str.split("_").str.len()

    # only want the escortee bundles where the escortee_num is less than the number of escortees
    if (escortee_num > (bundles["num_escortees"] - 1)).all():
        return bundles
    bundles = bundles[escortee_num <= (bundles["num_escortees"] - 1)]
    original_index = bundles.index
    bundles.reset_index(drop=True, inplace=True)

    # intializing variables
    bundles["dropoff"] = bundles["school_escort_direction"] == "outbound"
    bundles["person_id"] = bundles["escortees"].str.split("_").str[escortee_num]
    bundles["tour_id"] = bundles["school_tour_ids"].str.split("_").str[escortee_num]
    participants = []
    purposes = []
    destinations = []
    school_escort_trip_num = []

    # looping up through the current escorting destination
    for i in range(escortee_num + 1):
        # dropping off children
        dropoff_mask = (bundles["dropoff"] == True) & (
            bundles["num_escortees"] >= (i + 1)
        )
        participants.append(
            bundles.loc[dropoff_mask, "escortees"].str.split("_").str[i:].str.join("_")
        )
        destinations.append(
            bundles.loc[dropoff_mask, "school_destinations"].str.split("_").str[i]
        )
        purposes.append(
            pd.Series(
                index=bundles.loc[dropoff_mask].index,
                data=np.where(
                    bundles.loc[dropoff_mask, "person_id"]
                    == bundles.loc[dropoff_mask, "escortees"].str.split("_").str[i],
                    "school",
                    "escort",
                ),
            )
        )
        school_escort_trip_num.append(
            pd.Series(index=bundles.loc[dropoff_mask].index, data=(i + 1))
        )

    # picking up children after the current child, i.e. escortees[escortee_num:]
    bundles["pickup_count"] = np.where(
        bundles["num_escortees"] >= escortee_num,
        bundles["escortees"].str.split("_").str[escortee_num:],
        0,
    )
    for i in range(bundles["pickup_count"].str.len().max()):
        pickup_mask = (bundles["dropoff"] == False) & (
            bundles["pickup_count"].str[i].isna() == False
        )
        participants.append(
            bundles.loc[pickup_mask, "escortees"]
            .str.split("_")
            .str[: escortee_num + i + 1]
            .str.join("_")
        )
        is_last_stop = i == (bundles.loc[pickup_mask, "pickup_count"].str.len() - 1)
        destinations.append(
            pd.Series(
                index=bundles.loc[pickup_mask].index,
                data=np.where(
                    is_last_stop,
                    bundles.loc[pickup_mask, "home_zone_id"],
                    bundles.loc[pickup_mask, "school_destinations"]
                    .str.split("_")
                    .str[escortee_num + i + 1],
                ),
            )
        )
        purposes.append(
            pd.Series(
                index=bundles.loc[pickup_mask].index,
                data=np.where(is_last_stop, "home", "escort"),
            )
        )

        school_escort_trip_num.append(
            pd.Series(index=bundles.loc[pickup_mask].index, data=(i + 1))
        )

    bundles = create_column_as_concatenated_list(
        bundles,
        {
            "escort_participants": participants,
            "school_escort_trip_num": school_escort_trip_num,
            "purpose": purposes,
            "destination": destinations,
        },
    )

    bundles.drop(columns=["dropoff", "pickup_count"], inplace=True)
    bundles["person_id"] = bundles["person_id"].fillna(-1).astype("int64")

    bundles.index = original_index
    return bundles


def create_escortee_trips(bundles):
    escortee_trips = []
    for escortee_num in range(0, int(bundles.num_escortees.max()) + 1):
        escortee_bundles = create_child_escorting_stops(bundles.copy(), escortee_num)
        escortee_trips.append(escortee_bundles)

    escortee_trips = pd.concat(escortee_trips)
    escortee_trips = escortee_trips[escortee_trips.person_id > 0]

    # departure time is the first school start in the outbound direction and the last school end in the inbound direction
    starts = escortee_trips["school_starts"].str.split("_", expand=True).astype(float)
    ends = escortee_trips["school_ends"].str.split("_", expand=True).astype(float)
    escortee_trips["outbound"] = np.where(
        escortee_trips["school_escort_direction"] == "outbound", True, False
    )
    escortee_trips["depart"] = np.where(
        escortee_trips["school_escort_direction"] == "outbound",
        starts.min(axis=1),
        ends.max(axis=1),
    ).astype(int)
    escortee_trips["primary_purpose"] = "school"

    # create a new trip for each escortee destination
    escortee_trips = escortee_trips.explode(
        ["destination", "escort_participants", "school_escort_trip_num", "purpose"]
    ).reset_index(drop=True)

    # numbering trips such that outbound escorting trips must come first and inbound trips must come last
    # this comes in handy when merging trips to others in the tour decided downstream
    outbound_trip_num = -1 * (
        escortee_trips.groupby(["tour_id", "outbound"]).cumcount(ascending=False) + 1
    )
    inbound_trip_num = 100 + escortee_trips.groupby(["tour_id", "outbound"]).cumcount(
        ascending=True
    )
    escortee_trips["trip_num"] = np.where(
        escortee_trips.outbound == True, outbound_trip_num, inbound_trip_num
    )
    escortee_trips["trip_count"] = escortee_trips["trip_num"] + escortee_trips.groupby(
        ["tour_id", "outbound"]
    ).trip_num.transform("count")

    id_cols = ["household_id", "person_id", "tour_id"]
    escortee_trips[id_cols] = escortee_trips[id_cols].astype("int64")

    escortee_trips.loc[
        escortee_trips["purpose"] == "home", "trip_num"
    ] = 999  # trips home are always last
    escortee_trips.sort_values(
        by=["household_id", "tour_id", "outbound", "trip_num"],
        ascending=[True, True, False, True],
        inplace=True,
    )
    escortee_trips["origin"] = escortee_trips.groupby("tour_id")["destination"].shift()
    # first trips on tour start from home (except for atwork subtours, but school escorting doesn't happen on those tours)
    escortee_trips["origin"] = np.where(
        escortee_trips["origin"].isna(),
        escortee_trips["home_zone_id"],
        escortee_trips["origin"],
    )

    return escortee_trips


def create_school_escort_trips(escort_bundles):
    chauf_trips = create_chauf_escort_trips(escort_bundles)
    escortee_trips = create_escortee_trips(escort_bundles)
    school_escort_trips = pd.concat([chauf_trips, escortee_trips], axis=0)

    # Can't assign a true trip id yet because they are numbered based on the number of stops in each direction.
    # This isn't decided until after the stop frequency model runs.
    # Creating this temporary school_escort_trip_id column to match them downstream
    school_escort_trips["school_escort_trip_id"] = (
        school_escort_trips["tour_id"].astype("int64") * 10
        + school_escort_trips.groupby("tour_id")["trip_num"].cumcount()
    )

    return school_escort_trips


def add_pure_escort_tours(tours, school_escort_tours):
    missing_cols = [
        col for col in tours.columns if col not in school_escort_tours.columns
    ]
    assert (
        len(missing_cols) == 0
    ), f"missing columns {missing_cols} in school_escort_tours"
    if len(missing_cols) > 0:
        logger.warning(f"Columns {missing_cols} are missing from school escort tours")
        school_escort_tours[missing_cols] = pd.NA

    tours_to_add = school_escort_tours[~school_escort_tours.index.isin(tours.index)]
    tours = pd.concat([tours, tours_to_add[tours.columns]])

    return tours


def add_school_escorting_type_to_tours_table(escort_bundles, tours):
    school_tour = (tours.tour_type == "school") & (tours.tour_num == 1)

    escort_type_cat = pd.api.types.CategoricalDtype(
        ["pure_escort", "ride_share"], ordered=False
    )
    tours["school_esc_outbound"] = pd.NA
    tours["school_esc_inbound"] = pd.NA
    tours["school_esc_outbound"] = tours["school_esc_outbound"].astype(escort_type_cat)
    tours["school_esc_inbound"] = tours["school_esc_inbound"].astype(escort_type_cat)

    for school_escort_direction in ["outbound", "inbound"]:
        for escort_type in ["ride_share", "pure_escort"]:
            bundles = escort_bundles[
                (escort_bundles.school_escort_direction == school_escort_direction)
                & (escort_bundles.escort_type == escort_type)
            ]
            # Setting for child school tours
            for child_num in range(1, NUM_ESCORTEES + 1):
                i = str(child_num)
                filter = school_tour & tours["person_id"].isin(
                    bundles["bundle_child" + i]
                )
                tours.loc[filter, "school_esc_" + school_escort_direction] = escort_type

            tours.loc[
                bundles.chauf_tour_id, "school_esc_" + school_escort_direction
            ] = escort_type

    return tours


# --- 1.x's functions that use its state, adapted ------------------------------------------


def process_tours_after_escorting_model(escort_bundles, tours, tdd_alts: pd.DataFrame):
    """1.x's process_tours_after_escorting_model (``tdd_alts``: the scheduling options, by tdd)."""
    tours = add_school_escorting_type_to_tours_table(escort_bundles, tours)
    num_escortees = (
        escort_bundles.drop_duplicates("chauf_tour_id")
        .set_index("chauf_tour_id")["num_escortees"]
        .astype("int64")
    )
    tours.loc[num_escortees.index, "num_escortees"] = num_escortees
    tour_segment_id_cols = [
        "school_tour_id_child" + str(i) for i in range(1, NUM_ESCORTEES + 1)
    ] + ["chauf_tour_id"]
    for id_col in tour_segment_id_cols:
        out_segment_bundles = escort_bundles[
            (escort_bundles[id_col] > 1)
            & (escort_bundles.school_escort_direction == "outbound")
        ].set_index(id_col)
        starts = out_segment_bundles["school_starts"].str.split("_").str[0].astype(int)
        tours.loc[starts.index, "start"] = starts
        inb_segment_bundles = escort_bundles[
            (escort_bundles[id_col] > 1)
            & (escort_bundles.school_escort_direction == "inbound")
        ].set_index(id_col)
        ends = inb_segment_bundles["school_ends"].str.split("_").str[-1].astype(int)
        tours.loc[ends.index, "end"] = ends
    bad_end_times = tours["start"] > tours["end"]
    tours.loc[bad_end_times, "end"] = tours.loc[bad_end_times, "start"]
    tdd_alts = tdd_alts.copy()
    tdd_alts["tdd"] = tdd_alts.index
    tours = tours.drop(columns="tdd")
    tours["tdd"] = pd.merge(tours.reset_index(), tdd_alts, how="left", on=["start", "end"]).set_index("tour_id")["tdd"]
    if tours.tdd.isna().any():
        raise ValueError(f"{STEP}: tours with no scheduling option for their start and end, e.g. "
                         f"{tours.index[tours.tdd.isna()][:5].tolist()}")
    return tours


def create_pure_school_escort_tours(bundles, tours_dtypes, channels):
    """1.x's create_pure_school_escort_tours (``tours_dtypes``: the tours' tour_category and tour_type
    types; ``channels``: the possible tours, for 1.x's tour IDs)."""
    pe_tours = bundles[bundles["escort_type"] == "pure_escort"].copy()
    pe_tours["origin"] = pe_tours["home_zone_id"]
    pe_tours["destination"] = pe_tours["school_destinations"].str.split("_").str[-1].astype(int)
    starts = pe_tours["school_starts"].str.split("_").str[0].astype(int)
    ends = pe_tours["school_ends"].str.split("_").str[-1].astype(int)
    pe_tours["start"] = np.where(pe_tours["school_escort_direction"] == "outbound", starts, ends)
    pe_tours["end"] = pe_tours["start"]
    pe_tours["duration"] = pe_tours["end"] - pe_tours["start"]
    pe_tours["tdd"] = pd.NA  # updated with full tours table
    pe_tours["person_id"] = pe_tours["chauf_id"]
    pe_tours["tour_category"] = "non_mandatory"
    pe_tours["tour_category"] = pe_tours["tour_category"].astype(tours_dtypes["tour_category"])
    pe_tours["number_of_participants"] = 1
    pe_tours["tour_type"] = "escort"
    pe_tours["tour_type"] = pe_tours["tour_type"].astype(tours_dtypes["tour_type"])
    pe_tours["school_esc_outbound"] = np.where(pe_tours["school_escort_direction"] == "outbound", "pure_escort",
                                               pd.NA)
    pe_tours["school_esc_inbound"] = np.where(pe_tours["school_escort_direction"] == "inbound", "pure_escort",
                                              pd.NA)
    if not pe_tours["bundle_id"].is_unique:
        raise ValueError("Pure school escort bundle IDs are not unique")
    pe_tours = pe_tours.sort_values(by=["household_id", "person_id", "start", "bundle_id"])
    pe_tours["next_pure_escort_start"] = pe_tours.groupby("person_id")["start"].shift(-1).fillna(0)
    grouped = pe_tours.groupby(["person_id", "tour_type"], observed=False)
    pe_tours["tour_type_num"] = grouped.cumcount() + 1
    pe_tours["tour_type_count"] = pe_tours["tour_type_num"] + grouped.cumcount(ascending=False)
    grouped = pe_tours.groupby("person_id")
    pe_tours["tour_num"] = grouped.cumcount() + 1
    pe_tours["tour_count"] = pe_tours["tour_num"] + grouped.cumcount(ascending=False)
    return set_tour_index(pe_tours, channels, is_school_escorting=True)


# --- the step --------------------------------------------------------------------------


def school_escorting(configs_dirs: Sequence[str | Path], settings_file: str = "school_escorting.yaml",
                     max_rows: int = 2_000_000) -> Component:
    global NUM_ESCORTEES, NUM_CHAPERONES
    configs_dirs = [Path(d) for d in configs_dirs]
    settings = dict(read_settings(configs_dirs, settings_file))
    top = load_top_settings(configs_dirs)
    for key in ("alts_preprocessor", "annotate_households", "annotate_persons", "annotate_tours"):
        if settings.get(key):
            raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
    if settings.get("LOGIT_TYPE", "MNL") != "MNL":
        raise NotImplementedError(f"{settings_file}: LOGIT_TYPE {settings['LOGIT_TYPE']}")
    ms = SimpleNamespace(**{k: settings.get(k, v) for k, v in DEFAULTS.items()})
    NUM_ESCORTEES, NUM_CHAPERONES = int(ms.NUM_ESCORTEES), int(ms.NUM_CHAPERONES)
    shift = not top.get("skip_failed_choices", True)
    alts = pd.read_csv(find_config_file(configs_dirs, settings["ALTS"]), comment="#")
    alts = alts.rename(columns={"Alt": "alt"}).set_index("alt")  # 1.x's read_model_alts
    for i in range(1, NUM_ESCORTEES + 1):  # 1.x's check_alts_consistency
        if f"chauf{i}" not in alts.columns or alts[f"chauf{i}"].max() != NUM_CHAPERONES * 2:
            raise ValueError(f"{settings['ALTS']}: chauf{i} must run up to {NUM_CHAPERONES * 2}")
    alt_values = {c: alts[c].to_numpy() for c in alts.columns}
    n_alts = len(alts)
    tdd_path = find_config_file(configs_dirs, "tour_departure_and_duration_alternatives.csv")
    tdd_alts = pd.read_csv(tdd_path)
    tdd_arrays = read_tdd_alternatives(tdd_path)
    channels = canonical_tour_channels(configs_dirs, top.get("models"))
    constants = dict(load_global_constants(configs_dirs))
    constants.update(settings.get("CONSTANTS") or {})
    models, pres = {}, {}
    for stage in STAGES:
        spec = settings.get(f"{stage.upper()}_SPEC", f"school_escorting_{stage}.csv")
        coefs = settings.get(f"{stage.upper()}_COEFFICIENTS", f"school_escorting_coefficients_{stage}.csv")
        d = load_interaction_model(configs_dirs, spec, coefs, constants, name=f"{STEP}_{stage}")
        models[stage] = (d, *d.utility_terms())
        pres[stage] = annotate.load_preprocessor(configs_dirs, settings.get(f"preprocessor_{stage}"), constants, top,
                                                 STEP, f"preprocessor_{stage}", skim_accessors=[])
    person_cols = PERSON_COLUMNS + [ms.PERSONTYPE_COLUMN, ms.GENDER_COLUMN, ms.AGE_COLUMN]
    participants = [f"chauf_id{i}" for i in range(1, NUM_CHAPERONES + 1)] + \
                   [f"child_id{i}" for i in range(1, NUM_ESCORTEES + 1)]
    outputs = [f"{STEP}_{stage}" for stage in STAGES]
    resolved: dict = {}

    def resolve_needs(available):
        from .simple_choice import table_columns, table_needs

        missing = [c for c in person_cols if c not in available.get("persons", set())]
        if missing:
            raise MissingInputError(f"persons lack {missing}")
        missing = [c for c in TOUR_COLUMNS + ["tdd"] if c not in available.get("tours", set())]
        if missing:
            raise MissingInputError(f"tours lack {missing}")
        view_cols = HOUSEHOLDS_MERGED.columns(available)
        needs: dict[str, set[str]] = {"persons": set(person_cols), "tours": set(available["tours"]),
                                      "person_windows": set(available.get("person_windows", set()))}
        if not needs["person_windows"]:
            raise MissingInputError("needs the person_windows table")
        wanted = {"home_zone_id"}
        made = set(participants)
        bound = {}
        skims: set[str] = set()
        for k, stage in enumerate(STAGES):
            if k:  # 1.x: the previous stage's choice and its alternative's columns
                prev = STAGES[k - 1]
                made |= {f"{STEP}_{prev}"} | {f"{c}_{prev}" for c in alts.columns}
            spec, tables = pres[stage]
            targets: set[str] = set()
            if spec is not None:
                b = spec.bind(view_cols | made, table_columns(tables, available))
                if b.n_random:
                    raise NotImplementedError(f"{STEP}: preprocessor with random draws")
                other = sorted({f"{a}.{how}" for a, _, how in b.skim_uses() if how != "lookup"})
                if other:
                    raise NotImplementedError(f"{STEP}: preprocessor skims other than skim_dict.lookup: {other}")
                skims |= b.skims_used()
                wanted |= b.columns_used() - {INDEX} - made
                for t, c in table_needs(b.tables_used(), available).items():
                    needs.setdefault(t, set()).update(c)
                targets = set(b.targets)
                bound[stage] = b
            d = models[stage][0]
            for c in d.columns_used():
                if c in alt_values or c in targets or c in made:
                    continue
                if c.endswith("_chooser") and c[:-len("_chooser")] in alt_values:
                    c = c[:-len("_chooser")]
                if c not in view_cols:
                    raise MissingInputError(f"{STEP} ({stage}): the spec reads '{c}', which the households lack")
                wanted.add(c)
            made |= targets
        resolved["bound"] = bound
        resolved["view_needs"] = HOUSEHOLDS_MERGED.resolve(wanted, available)
        for t, c in resolved["view_needs"].items():
            needs[t] = needs.get(t, set()) | set(c)
        if skims:
            needs[SKIMS] = skims
        return {t: sorted(c) for t, c in needs.items()}

    # the new tables' columns, as 1.x's functions make them
    bundle_cols = ["household_id", "home_zone_id", "school_escort_direction", "bundle_num", "chauf_type_num"]
    for i in range(1, NUM_ESCORTEES + 1):
        bundle_cols += [f"bundle_child{i}", f"time_home_to_school{i}", f"school_destination_child{i}",
                        f"school_origin_child{i}", f"school_start_child{i}", f"school_end_child{i}",
                        f"school_tour_id_child{i}"]
    bundle_cols += ["chauf_num", "chauf_id", "escort_type", "outbound_order", "inbound_order", "child_order",
                    "escortees", "escortee_nums", "num_escortees", "school_destinations", "school_starts",
                    "school_ends", "school_tour_ids", "first_mand_tour_id", "first_mand_tour_dest",
                    "first_mand_tour_purpose", "alt", "Description", "bundle_id"]
    new_tables = {
        "escort_bundles": bundle_cols + ["chauf_tour_id"],
        "school_escort_tours": bundle_cols + ["origin", "destination", "start", "end", "duration", "tdd", "person_id",
                                              "tour_category", "number_of_participants", "tour_type",
                                              "school_esc_outbound", "school_esc_inbound", "next_pure_escort_start",
                                              "tour_type_num", "tour_type_count", "tour_num", "tour_count"],
        "school_escort_trips": bundle_cols + ["chauf_tour_id", "person_id", "destination", "escort_participants",
                                              "school_escort_trip_num", "outbound", "purpose", "tour_id", "depart",
                                              "trip_num", "origin", "primary_purpose", "trip_count",
                                              "school_escort_trip_id"],
    }

    def resolve_provides(available):
        tours = list(available.get("tours", []))
        return {"households": outputs,
                "tours": tours + [c for c in ("school_esc_outbound", "school_esc_inbound", "num_escortees")
                                  if c not in tours],
                **{t: list(c) for t, c in new_tables.items()},
                "person_windows": sorted(available.get("person_windows", []), key=int)}

    def run(ctx: StepContext):
        with pd.option_context("mode.chained_assignment", None):  # 1.x's functions write to slices, as in 1.x
            return _run(ctx)

    def _run(ctx: StepContext):
        hh_ids = ctx.ids("households")
        cols = HOUSEHOLDS_MERGED.gather(ctx, resolved["view_needs"])
        households = pd.DataFrame({c: plain(v) for c, v in cols.items()},
                                  index=pd.Index(hh_ids, name="household_id"))
        persons = pd.DataFrame({c: plain(ctx.column("persons", c)) for c in person_cols},
                               index=pd.Index(ctx.ids("persons"), name="person_id"))
        tours = ctx.table_frame("tours")
        choosers, _ = determine_escorting_participants(households, persons, ms)
        choices = None
        escort_bundles = []
        out_hh = {}
        for k, stage in enumerate(STAGES):
            if k:
                choosers = add_prev_choices_to_choosers(choosers, choices, alts, STAGES[k - 1])
            b = resolved["bound"].get(stage)
            ids = choosers.index.to_numpy()
            if b is not None and len(ids):
                c = {key: np.asarray(plain(choosers[key].to_numpy())) for key in b.columns_used() - {INDEX}}
                c[INDEX] = ids
                with np.errstate(all="ignore"):  # 1.x logs numpy warnings and carries on
                    v = b.function(c, ZoneSkims(ctx), len(ids), TableLookup(ctx), None, {})
                for target in b.targets:
                    values = np.asarray(v[target]) if np.ndim(v[target]) else np.full(len(ids), v[target])
                    old = choosers[target].to_numpy() if target in choosers else None
                    choosers[target] = annotate._update(old, values)
            d, terms_fn, coefs, _ = models[stage]
            ch = {c: choosers[c].to_numpy() for c in choosers.columns}
            chosen = np.full(len(ids), -1, dtype=np.int64)
            per_batch = max(1, max_rows // n_alts)
            for start in range(0, len(ids), per_batch):
                batch = np.arange(start, min(start + per_batch, len(ids)))
                rows = _interaction_rows(ch, batch, alt_values, d.columns_used())
                m = len(batch) * n_alts
                with np.errstate(divide="ignore", invalid="ignore"):
                    utils = ctx.engine.interaction_utilities(FormulaValues(terms_fn, rows, m), coefs, m)
                utils = np.asarray(utils, dtype=np.float64).reshape(len(batch), n_alts)
                probs, bad = ctx.engine.probabilities(utils, shift=shift)
                if bad.any():  # 1.x: skipped with their households, or the step stops
                    ctx.failed_choices(f"{STEP} ({stage}): {int(bad.sum())} households have no usable "
                                       f"probabilities, e.g. {ids[batch][bad][:5].tolist()}",
                                       household_ids=ids[batch][bad])
                chosen[batch] = np.where(bad, 0, ctx.engine.choose(probs, ctx.random.uniform("households", ids[batch])))
            choices = pd.Series(alts.index.to_numpy()[chosen], index=choosers.index)
            name = f"{STEP}_{stage}"
            out_hh[name] = choices.reindex(hh_ids).fillna(ms.no_escorting_alterative).to_numpy()
            if k:
                bundle_choosers = choosers.assign(alt=choices).join(alts, how="left", on="alt")
                escort_bundles.append(create_school_escorting_bundles_table(
                    bundle_choosers[bundle_choosers["alt"] > 1], tours, stage))
        escort_bundles = pd.concat(escort_bundles)
        if not len(escort_bundles):
            raise NotImplementedError(f"{STEP}: no household escorts (1.x's empty tables are not supported yet)")
        escort_bundles = assign_school_escort_bundle_ids(escort_bundles)
        school_escort_tours = create_pure_school_escort_tours(
            escort_bundles, {"tour_category": tours.tour_category.dtype, "tour_type": tours.tour_type.dtype}, channels)
        chauf_tour_id_map = {v: k for k, v in school_escort_tours["bundle_id"].to_dict().items()}
        escort_bundles["chauf_tour_id"] = np.where(escort_bundles["escort_type"] == "ride_share",
                                                   escort_bundles["first_mand_tour_id"],
                                                   escort_bundles["bundle_id"].map(chauf_tour_id_map))
        if escort_bundles["chauf_tour_id"].isnull().any():
            raise ValueError(f"{STEP}: bundles without a chauffeur tour (check the availability conditions)")
        tours = add_pure_escort_tours(tours, school_escort_tours)
        tours = process_tours_after_escorting_model(escort_bundles, tours, tdd_alts)
        school_escort_trips = create_school_escort_trips(escort_bundles)
        school_escort_trips["primary_purpose"] = school_escort_trips["primary_purpose"].astype(tours["tour_type"].dtype)
        school_escort_trips["purpose"] = school_escort_trips["purpose"].astype(tours["tour_type"].dtype)

        # every tour booked into the persons' time windows again (1.x: by category, then tour number)
        tt = TimeTable.from_columns(ctx.ids("person_windows"),
                                    {p: ctx.column("person_windows", p) for p in ctx.declared("person_windows")},
                                    tdd_arrays)
        for category in tours.tour_category.unique():
            for _, nth in tours[tours.tour_category == category].groupby("tour_num", sort=True):
                tt.assign(tt.rows(nth["person_id"].to_numpy()), nth["tdd"].to_numpy().astype(int))

        out = {"households": out_hh}
        for name, df in (("tours", tours), ("escort_bundles", escort_bundles.reset_index(drop=True)),
                         ("school_escort_tours", school_escort_tours), ("school_escort_trips", school_escort_trips)):
            table = Table.from_pandas(name, df)
            ctx.create_table(table)
            out[name] = table
        out["person_windows"] = tt.to_columns()
        return out

    return Component(
        STEP, run, provides={"households": outputs}, resolve_needs=resolve_needs, resolve_provides=resolve_provides,
        description=f"school escorting: {n_alts} alternatives, three choices; bundles, escort tours and trips",
        info={"generated_source": "\n\n".join(m[3] for m in models.values()), "trace_table": "households",
              "tour_channels": channels},
    )
