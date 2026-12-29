import datetime as dt

import numpy as np
import pandas as pd
import pytest

from pyam import compare, compare_data
from pyam.comparison import compare_series
from pyam.utils import IAMC_IDX


def test_compare_data(test_df):
    clone = test_df.copy()
    clone._data.iloc[0] = 2
    clone.rename(variable={"Primary Energy|Coal": "Primary Energy|Gas"}, inplace=True)

    obs = compare_data(test_df, clone, left_label="test_df", right_label="clone")

    exp = pd.DataFrame(
        [
            ["Primary Energy", "EJ/yr", dt.datetime(2005, 6, 17), 1, 2],
            ["Primary Energy|Coal", "EJ/yr", dt.datetime(2005, 6, 17), 0.5, np.nan],
            ["Primary Energy|Coal", "EJ/yr", dt.datetime(2010, 7, 21), 3, np.nan],
            ["Primary Energy|Gas", "EJ/yr", dt.datetime(2005, 6, 17), np.nan, 0.5],
            ["Primary Energy|Gas", "EJ/yr", dt.datetime(2010, 7, 21), np.nan, 3],
        ],
        columns=["variable", "unit", "time", "test_df", "clone"],
    )
    exp["model"] = "model_a"
    exp["scenario"] = "scen_a"
    exp["region"] = "World"
    time_col = "time"
    if test_df.time_col == "year":
        exp["year"] = exp["time"].apply(lambda x: x.year)
        exp = exp.drop("time", axis="columns")
        time_col = "year"
    else:
        obs = obs.reset_index()
        obs.time = obs.time.dt.normalize()
        obs = obs.set_index(IAMC_IDX + [time_col])

    exp = exp.set_index(IAMC_IDX + [time_col])
    pd.testing.assert_frame_equal(obs, exp)


def test_compare_relative_difference(test_df):
    clone = test_df.copy()
    clone._data.iloc[0] = 2

    obs = compare_data(test_df, clone, include_relative_difference=True)
    obs_swapped = compare_data(clone, test_df, include_relative_difference=True)

    assert obs["rel_diff"].to_list() == pytest.approx([-2 / 3])
    assert obs_swapped["rel_diff"].to_list() == pytest.approx([2 / 3])


def test_compare_relative_difference_zero_values():
    index = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("a", 3)])
    left = pd.Series([0.0, 0.0, 1.0], index=index)
    right = pd.Series([0.0, 1.0, np.nan], index=index)

    obs = compare_series(
        left, right, drop_close=False, include_relative_difference=True
    )

    assert obs["rel_diff"].to_list() == [0, -2, pytest.approx(np.nan, nan_ok=True)]


def test_compare_ignore_columns(test_df):
    clone = test_df.rename(model={"model_a": "model_b"})
    clone._data.iloc[0] = 2

    obs = compare_data(
        test_df, clone, ignore_columns=["model"], include_relative_difference=True
    )

    assert obs.index.names == [
        "scenario",
        "region",
        "variable",
        "unit",
        test_df.time_col,
    ]
    assert obs["rel_diff"].to_list() == pytest.approx([-2 / 3])


def test_compare_ignore_columns_not_unique_raises(test_df):
    with pytest.raises(ValueError, match="not unique"):
        compare_data(test_df, test_df, ignore_columns=["variable"])


def test_compare_not_iamdataframe_raises(test_df):
    with pytest.raises(TypeError, match="must be IamDataFrame"):
        compare_data(test_df, test_df.timeseries())


def test_compare_deprecated(test_df):
    with pytest.warns(DeprecationWarning, match="Use `compare_data\\(\\)` instead"):
        obs = compare(test_df, test_df)
    assert obs.empty


def test_compare_series_close_is_symmetric():
    index = pd.MultiIndex.from_tuples([("a", i) for i in range(4)])
    left = pd.Series([1.0, 1.0, 0.0, np.inf], index=index)
    right = pd.Series([1.000001, 1.1, 1e-9, np.inf], index=index)

    obs = compare_series(left, right)
    obs_swapped = compare_series(right, left)

    assert obs.index.to_list() == obs_swapped.index.to_list() == [("a", 1)]
    assert compare_series(left, right, rtol=0.2).empty
