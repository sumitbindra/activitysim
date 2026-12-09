# ActivitySim
# See full license in LICENSE.txt.

from __future__ import annotations

import pandas as pd
import pandas.testing as pdt
import pytest

from activitysim.abm.models.util.vectorize_tour_scheduling import (
    TourSchedulingSettings,
    dedupe_alt_tdd,
    get_previous_tour_by_tourid,
    logsums_use_duration,
    vectorize_tour_scheduling,
)
from activitysim.core import workflow
from activitysim.core.configuration.base import ComputeSettings


def test_vts():
    state = workflow.State.make_default(__file__)

    # note: need 0 duration tour on one end of day to guarantee at least one available tour
    alts = pd.DataFrame({"start": [1, 1, 2, 3], "end": [1, 4, 5, 6]})
    alts["duration"] = alts.end - alts.start
    state.add_injectable("tdd_alts", alts)

    current_tour_person_ids = pd.Series(["b", "c"], index=["d", "e"])

    previous_tour_by_personid = pd.Series([2, 2, 1], index=["a", "b", "c"])

    prev_tour_attrs = get_previous_tour_by_tourid(
        current_tour_person_ids, previous_tour_by_personid, alts
    )

    pdt.assert_series_equal(
        prev_tour_attrs.start_previous,
        pd.Series([2, 1], index=["d", "e"], name="start_previous"),
    )

    pdt.assert_series_equal(
        prev_tour_attrs.end_previous,
        pd.Series([5, 4], index=["d", "e"], name="end_previous"),
    )

    tours = pd.DataFrame(
        {
            "person_id": [1, 1, 2, 3, 3],
            "tour_num": [1, 2, 1, 1, 2],
            "tour_type": ["x", "x", "x", "x", "x"],
        }
    )

    persons = pd.DataFrame({"income": [20, 30, 25]}, index=[1, 2, 3])

    state.add_table("persons", persons)

    spec = pd.DataFrame({"Coefficient": [1.2]}, index=["income"])
    spec.index.name = "Expression"

    state.settings.check_for_variability = True

    timetable = state.get_injectable("timetable")

    tdd_choices = vectorize_tour_scheduling(
        state,
        tours,
        persons,
        alts,
        timetable,
        tour_segments={"spec": spec},
        tour_segment_col=None,
        model_settings=TourSchedulingSettings(),
        chunk_size=0,
        trace_label="test_vts",
    )

    # FIXME - dead reckoning regression
    # there's no real logic here - this is just what came out of the monte carlo
    # note that the result comes out ordered by the nth trips and not ordered
    # by the trip index.  shrug?
    expected = [2, 2, 2, 0, 0]
    assert (tdd_choices.values == expected).all()


def test_dedupe_alt_tdd_shares_logsums_across_durations():
    state = workflow.State.make_default(__file__)
    assert state.get_injectable("tdd_alt_segments", None) is None

    periods = pd.CategoricalDtype(["EA", "AM", "MD"], ordered=True)
    alt_tdd = pd.DataFrame(
        {
            "out_period": pd.Categorical(["AM", "AM", "AM", "MD", "AM"], dtype=periods),
            "in_period": pd.Categorical(["MD", "MD", "MD", "MD", "MD"], dtype=periods),
            "duration": [1, 2, 1, 0, 3],
        },
        index=pd.Index([7, 7, 7, 7, 8], name="tour_id"),
    )

    by_duration, columns = dedupe_alt_tdd(state, alt_tdd, "work", "test")
    assert columns == ["out_period", "in_period", "duration"]
    assert by_duration.index.tolist() == [7, 7, 7, 8]
    assert by_duration.duration.tolist() == [1, 2, 0, 3]

    shared, columns = dedupe_alt_tdd(
        state, alt_tdd, "work", "test", share_across_durations=True
    )
    assert columns == ["out_period", "in_period"]
    assert shared.index.tolist() == [7, 7, 8]
    assert shared.out_period.tolist() == ["AM", "MD", "AM"]
    assert shared.duration.tolist() == [1, 0, 3]  # each kept option's first duration
    assert shared.dtypes.equals(by_duration.dtypes)


def _write_logsum_configs(root, spec_expression, preprocessor_expression, extra=""):
    configs = root / "configs"
    for d in (configs, root / "data", root / "output"):
        d.mkdir(exist_ok=True)
    (configs / "settings.yaml").write_text("input_table_list: []\n")
    (configs / "tour_mode_choice.yaml").write_text(
        "SPEC: tour_mode_choice.csv\n"
        "COEFFICIENTS: tour_mode_choice_coefficients.csv\n"
        "preprocessor:\n"
        "  SPEC: tour_mode_choice_annotate_choosers_preprocessor\n"
        "  DF: choosers\n" + extra
    )
    (configs / "tour_mode_choice.csv").write_text(
        "Label,Description,Expression,DRIVE,WALK\n"
        f"util_time,time,{spec_expression},coef_time,\n"
    )
    (configs / "tour_mode_choice_coefficients.csv").write_text(
        "coefficient_name,value,constrain\ncoef_time,-1.0,F\n"
    )
    (configs / "tour_mode_choice_annotate_choosers_preprocessor.csv").write_text(
        "Description,Target,Expression\n" f"cost,_cost,{preprocessor_expression}\n"
    )
    return workflow.State.make_default(root)


@pytest.mark.parametrize(
    "spec_expression, preprocessor_expression, extra, uses_duration",
    [
        ("@df.out_period == 'AM'", "df.income * 2", "", False),
        ("@df.duration > 4", "df.income * 2", "", True),
        ("@df.out_period == 'AM'", "df.duration * 2", "", True),
        ("@df.out_period == 'AM'", "df['duration'] * 2", "", True),
        ("@df.tour_duration > 4", "df.income * 2", "", False),
        (
            "@df.out_period == 'AM'",
            "df.income * 2",
            "include_pnr_for_logsums: True\n",
            True,
        ),
    ],
)
def test_logsums_use_duration(
    tmp_path, spec_expression, preprocessor_expression, extra, uses_duration
):
    state = _write_logsum_configs(
        tmp_path, spec_expression, preprocessor_expression, extra
    )
    settings = TourSchedulingSettings(LOGSUM_SETTINGS="tour_mode_choice.yaml")
    assert logsums_use_duration(state, settings) == uses_duration


@pytest.mark.parametrize(
    "compute_settings",
    [
        ComputeSettings(protect_columns=["duration"]),
        ComputeSettings(drop_unused_columns=False),
    ],
)
def test_logsums_use_duration_compute_settings(tmp_path, compute_settings):
    state = _write_logsum_configs(tmp_path, "@df.out_period == 'AM'", "df.income * 2")
    settings = TourSchedulingSettings(LOGSUM_SETTINGS="tour_mode_choice.yaml")
    assert not logsums_use_duration(state, settings)
    settings.compute_settings = compute_settings
    assert logsums_use_duration(state, settings)
