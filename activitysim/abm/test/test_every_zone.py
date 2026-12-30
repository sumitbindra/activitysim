# ActivitySim
# See full license in LICENSE.txt.
"""destination_kernel makes the choices that disable_destination_sampling makes alone."""
from __future__ import annotations

from importlib.resources import files

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
import yaml

import activitysim.abm  # noqa: F401
from activitysim.core import workflow
from activitysim.core.every_zone.split import CantSplit

EXAMPLES = files("activitysim.examples")
ONE_ZONE, TWO_ZONES = "prototype_mtc", "placeholder_psrc"
MODELS = """
    initialize_landuse initialize_households compute_accessibility
    school_location workplace_location auto_ownership_simulate free_parking
    cdap_simulate mandatory_tour_frequency mandatory_tour_scheduling
    joint_tour_frequency joint_tour_composition joint_tour_participation
    joint_tour_destination joint_tour_scheduling
    non_mandatory_tour_frequency non_mandatory_tour_destination
    non_mandatory_tour_scheduling tour_mode_choice_simulate
    atwork_subtour_frequency atwork_subtour_destination
    atwork_subtour_scheduling atwork_subtour_mode_choice
    stop_frequency trip_purpose trip_destination
""".split()
UP_TO_TOURS = MODELS[: MODELS.index("non_mandatory_tour_scheduling")]


# a park and ride lot choice, and what a mode choice reads of it
LOTS = {
    "park_and_ride_lot_choice.yaml": """
SPEC: park_and_ride_lot_choice.csv
COEFFICIENTS: park_and_ride_lot_choice_coefficients.csv
LANDUSE_PNR_SPACES_COLUMN: pnr_spaces
LANDUSE_COL_FOR_PNR_ELIGIBLE_DEST: by_lot
CHOOSER_FILTER_EXPR: auto_ownership > 0 or age < 40
ALLOW_ZERO_PROBS: True
compute_settings:
  drop_unused_columns: False
preprocessor:
  SPEC: annotate_lot_choosers
  DF: df
alts_preprocessor:
  SPEC: annotate_lots
  DF: df
""",
    "annotate_lot_choosers.csv": """
Description,Target,Expression
,is_worker,df.is_worker
,third,df[dest_col_name] % 3 == 0
""",
    "annotate_lots.csv": """
Description,Target,Expression
,log_spaces,np.log(df.pnr_spaces)
""",
    "park_and_ride_lot_choice.csv": """
Label,Description,Expression,coefficient
,,@olt_skims['SOV_TIME'] + lot_skims['SOV_TIME'],coef_time
,,@df.is_worker * ldt_skims['SOV_TIME'],coef_time
,,@np.log1p(ol_skims['DIST'] + ld_skims['DIST']),coef_distance
,,@ld_skims['DIST'] > 9,coef_unavailable
,,@df.third & (df.pnr_zone_id % 2 == 0),coef_third
,,log_spaces,coef_spaces
""",
    "park_and_ride_lot_choice_coefficients.csv": """
coefficient_name,value,constrain
coef_time,-0.04,F
coef_distance,-0.3,F
coef_unavailable,-999,T
coef_third,0.2,F
coef_spaces,0.4,F
""",
}
LOT_LINES = {
    "@df.pnr_zone_id < 0": -0.8,
    "@np.where(df.pnr_zone_id >= 0, olt_skims['SOV_TIME'], 0)": -0.03,
    "@np.where(df.pnr_zone_id >= 0, ldt_skims['SOV_TIME'], 0)": -0.05,
    "@np.where(df.pnr_zone_id >= 0, ld_skims.max('DIST'), 0)": -0.04,
}


def make_state(folder, example=ONE_ZONE, no_work_from=None, lots=False, **settings):
    """An example with some settings, and without work for people from one zone."""
    configs, example = folder / "configs", EXAMPLES / example
    configs.mkdir(parents=True)
    (folder / "output").mkdir()
    settings = {
        "households_sample_size": 60,
        "trace_hh_id": None,
        "disable_destination_sampling": True,
        "want_dest_choice_presampling": True,
        "inherit_settings": True,
        **settings,
    }
    (configs / "settings.yaml").write_text(yaml.safe_dump(settings))
    if no_work_from is not None:
        spec = pd.read_csv(str(example / "configs" / "workplace_location.csv"))
        spec.loc[len(spec), "Expression"] = f"@df.home_zone_id=={no_work_from}"
        spec.iloc[-1, 3:] = -999.0
        spec.to_csv(configs / "workplace_location.csv", index=False)
    if lots:
        for name, text in LOTS.items():
            (configs / name).write_text(text.lstrip())
        text = (example / "configs" / "tour_mode_choice.yaml").read_text()
        text += "\ninclude_pnr_for_logsums: True\n"
        (configs / "tour_mode_choice.yaml").write_text(text)
        spec = pd.read_csv(str(example / "configs" / "tour_mode_choice.csv"))
        rows = pd.DataFrame(
            {"Expression": list(LOT_LINES), "DRIVEALONEFREE": list(LOT_LINES.values())}
        )
        pd.concat([spec, rows]).to_csv(configs / "tour_mode_choice.csv", index=False)
    return workflow.State.make_default(
        configs_dir=(configs, str(example / "configs")),
        data_dir=str(example / "data"),
        output_dir=folder / "output",
    )


def add_lots(state, by_lot):
    """Park and ride lots in some zones, for the way to those that `by_lot` tells."""
    land_use = state.get_dataframe("land_use")
    at = np.arange(len(land_use))
    land_use["pnr_spaces"] = np.where(at % 7 == 3, 10 + at, 0)
    land_use["by_lot"] = by_lot(at)
    state.add_table("land_use", land_use)


@pytest.mark.parametrize(
    "models, settings",
    [
        (MODELS, {"use_explicit_error_terms": False}),
        (MODELS, {"use_explicit_error_terms": True}),
        (
            UP_TO_TOURS,
            {
                "use_explicit_error_terms": False,
                "skip_failed_choices": True,
                "fraction_of_failed_choices_allowed": 1.0,
                "no_work_from": 7,
            },
        ),
        (MODELS, {"example": TWO_ZONES, "use_explicit_error_terms": False}),
        (UP_TO_TOURS, {"example": TWO_ZONES, "use_explicit_error_terms": True}),
        (
            UP_TO_TOURS,
            {
                "example": TWO_ZONES,
                "use_explicit_error_terms": False,
                "want_dest_choice_presampling": False,
            },
        ),
    ],
    ids=[
        "mc",
        "eet",
        "failed choices",
        "two zones, mc",
        "two zones, eet",
        "every small zone",
    ],
)
def test_same_destinations(tmp_path, models, settings):
    tables, names = [], ["persons", "tours", "trips"][: 2 + (models == MODELS)]
    for kernel in (False, True):
        state = make_state(
            tmp_path / str(kernel), destination_kernel=kernel, **settings
        )
        state.run(models=models, resume_after=None)
        tables.append(
            [state.get_dataframe(t) for t in names]
            + [state.get("num_skipped_households", 0)]
        )
        state.close_pipeline()
    *expected, expected_skipped = tables[0]
    *found, skipped = tables[1]
    assert skipped == expected_skipped
    assert (skipped > 0) == ("no_work_from" in settings)
    for x, y in zip(found, expected):
        pdt.assert_frame_equal(x, y, rtol=1e-4, atol=1e-4)
    if models == MODELS:
        trips = found[-1]
        assert (trips.trip_num < trips.trip_count).sum() > 20


@pytest.mark.parametrize(
    "example, explicit_error_terms, by_lot",
    [
        (ONE_ZONE, False, lambda at: at % 5 > 0),
        (ONE_ZONE, True, lambda at: at % 5 > 0),
        (ONE_ZONE, False, lambda at: at < 0),
        (TWO_ZONES, False, lambda at: at % 5 > 0),
        (TWO_ZONES, True, lambda at: at % 5 > 0),
    ],
    ids=["mc", "eet", "no zone by lot", "two zones, mc", "two zones, eet"],
)
def test_same_destinations_by_lot(tmp_path, example, explicit_error_terms, by_lot):
    """With park and ride lots in the logsums of the mode choice."""
    tables = []
    for kernel in (False, True):
        state = make_state(
            tmp_path / str(kernel),
            example,
            lots=True,
            destination_kernel=kernel,
            use_explicit_error_terms=explicit_error_terms,
        )
        for model in UP_TO_TOURS:
            state.run.by_name(model)
            if model == "initialize_landuse":
                add_lots(state, by_lot)
        tables.append([state.get_dataframe(t) for t in ("persons", "tours")])
        state.close_pipeline()
    for x, y in zip(tables[1], tables[0]):
        pdt.assert_frame_equal(x, y, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "settings, error, message",
    [
        (
            {"disable_destination_sampling": False},
            ValueError,
            "needs disable_destination_sampling",
        ),
        ({"want_dest_choice_sample_tables": True}, CantSplit, "sample tables"),
    ],
)
def test_says_what_it_cannot_run(tmp_path, settings, error, message):
    state = make_state(tmp_path, destination_kernel=True, **settings)
    with pytest.raises(error, match=message):
        state.run(models=MODELS[:4], resume_after=None)
