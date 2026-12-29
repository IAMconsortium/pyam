import copy

import numpy as np
import pandas as pd
import pytest
from numpy import testing as npt
from pandas import testing as pdt

from pyam import IamDataFrame, compare_data
from pyam.testing import assert_iamframe_equal
from pyam.utils import IAMC_IDX, META_IDX

from .conftest import META_COLS

RENAME_DF = IamDataFrame(
    pd.DataFrame(
        [
            ["model", "scen", "region_a", "test_1", "unit", 1, 5],
            ["model", "scen", "region_a", "test_2", "unit", 2, 6],
            ["model", "scen", "region_a", "test_3", "unit", 3, 7],
            ["model", "scen", "region_b", "test_3", "unit", 4, 8],
        ],
        columns=IAMC_IDX + [2005, 2010],
    )
)

# expected output
EXP_RENAME_DF = (
    IamDataFrame(
        pd.DataFrame(
            [
                ["model", "scen", "region_c", "test", "unit", 4, 12],
                ["model", "scen", "region_a", "test_2", "unit", 2, 6],
                ["model", "scen", "region_b", "test_3", "unit", 4, 8],
            ],
            columns=IAMC_IDX + [2005, 2010],
        )
    )
    .data.sort_values(by="region")
    .reset_index(drop=True)
)


def test_append_other_scenario(test_df):
    other = test_df.filter(scenario="scen_b").rename({"scenario": {"scen_b": "scen_c"}})

    test_df.set_meta([0, 1], name="col1")
    test_df.set_meta(["a", "b"], name="col2")

    other.set_meta(2, name="col1")
    other.set_meta("x", name="col3")

    df = test_df.append(other)

    # check that the original meta dataframe is not updated
    obs = test_df.meta.index.get_level_values(1)
    npt.assert_array_equal(obs, ["scen_a", "scen_b"])

    # assert that merging of meta works as expected
    exp = pd.DataFrame(
        [
            ["model_a", "scen_a", 0, "a", np.nan],
            ["model_a", "scen_b", 1, "b", np.nan],
            ["model_a", "scen_c", 2, np.nan, "x"],
        ],
        columns=["model", "scenario", "col1", "col2", "col3"],
    ).set_index(["model", "scenario"])

    # sort columns for assertion in older pandas versions
    df.meta = df.meta.reindex(columns=exp.columns)
    pdt.assert_frame_equal(df.meta, exp)

    # assert that appending data works as expected
    ts = df.timeseries()
    npt.assert_array_equal(ts.iloc[2].values, ts.iloc[3].values)


def test_append_reconstructed_time(test_df):
    # check appending dfs with equal time cols created by different methods
    other = test_df.filter(scenario="scen_b").rename({"scenario": {"scen_b": "scen_c"}})
    other.time_col = other.time_col[0:1] + other.time_col[1:]
    test_df.append(other, inplace=True)
    assert "scen_c" in test_df.scenario


def test_append_same_scenario(test_df):
    other = test_df.filter(scenario="scen_b").rename(
        {"variable": {"Primary Energy": "Primary Energy clone"}}
    )

    test_df.set_meta([0, 1], name="col1")

    other.set_meta(2, name="col1")
    other.set_meta("b", name="col2")

    # check that non-matching meta raise an error
    pytest.raises(ValueError, test_df.append, other=other)

    # check that ignoring meta conflict works as expected
    df = test_df.append(other, ignore_meta_conflict=True)

    # check that the new meta.index is updated, but not the original one
    npt.assert_array_equal(test_df.meta.columns, META_COLS + ["col1"])

    # assert that merging of meta works as expected
    exp = test_df.meta.copy()
    exp["col2"] = [np.nan, "b"]
    pdt.assert_frame_equal(df.meta, exp[df.meta.columns])  # ensure order of columns

    # assert that appending data works as expected
    ts = df.timeseries()
    npt.assert_array_equal(ts.iloc[2], ts.iloc[3])


@pytest.mark.parametrize("shuffle_cols", [True, False])
def test_append_extra_col(test_df, shuffle_cols):
    base_data = test_df.data.copy()

    base_data["col_1"] = "hi"
    base_data["col_2"] = "bye"
    base_df = IamDataFrame(base_data)

    other_data = base_data[base_data["variable"] == "Primary Energy"].copy()
    other_data["variable"] = "Primary Energy|Gas"
    other_df = IamDataFrame(other_data)

    if shuffle_cols:
        c1_idx = other_df.dimensions.index("col_1")
        c2_idx = other_df.dimensions.index("col_2")
        other_df.dimensions[c1_idx] = "col_2"
        other_df.dimensions[c2_idx] = "col_1"

    res = base_df.append(other_df)

    def check_meta_is(iamdf, meta_col, val):
        for checker in [iamdf.timeseries().reset_index(), iamdf.data]:
            meta_vals = checker[meta_col].unique()
            assert len(meta_vals) == 1, meta_vals
            assert meta_vals[0] == val, meta_vals

    # ensure meta merged correctly
    check_meta_is(res, "col_1", "hi")
    check_meta_is(res, "col_2", "bye")


@pytest.mark.parametrize("inplace", (True, False))
def test_append_duplicates_raises(test_df_year, inplace):
    # Merging objects with overlapping values (merge conflict) raises an error
    other = copy.deepcopy(test_df_year)
    with pytest.raises(ValueError, match="Timeseries data has overlapping values:"):
        test_df_year.append(other=other, inplace=inplace)


@pytest.mark.parametrize("inplace", (True, False))
def test_append_incompatible_col_raises(test_pd_df, inplace):
    # Merging objects with different data index dimensions raises an error
    df = IamDataFrame(test_pd_df)
    test_pd_df["foo"] = "baz"
    other = IamDataFrame(test_pd_df)
    with pytest.raises(ValueError, match="Incompatible timeseries data index"):
        df.append(other=other, inplace=inplace)


def test_rename_data_cols_by_dict():
    mapping = dict(
        variable={"test_1": "test", "test_3": "test"}, region={"region_a": "region_c"}
    )
    obs = RENAME_DF.rename(mapping, check_duplicates=False).data.reset_index(drop=True)
    pdt.assert_frame_equal(obs, EXP_RENAME_DF, check_index_type=False)


def test_rename_data_cols_by_kwargs():
    args = {
        "variable": {"test_1": "test", "test_3": "test"},
        "region": {"region_a": "region_c"},
    }
    obs = RENAME_DF.rename(**args, check_duplicates=False).data.reset_index(drop=True)
    pdt.assert_frame_equal(obs, EXP_RENAME_DF, check_index_type=False)


def test_rename_data_cols_by_mixed():
    args = {
        "mapping": {"variable": {"test_1": "test", "test_3": "test"}},
        "region": {"region_a": "region_c"},
    }
    obs = RENAME_DF.rename(**args, check_duplicates=False).data.reset_index(drop=True)
    pdt.assert_frame_equal(obs, EXP_RENAME_DF, check_index_type=False)


def test_rename_conflict(test_df):
    mapping = {"scenario": {"scen_a": "scen_b"}}
    pytest.raises(ValueError, test_df.rename, mapping, **mapping)


def test_rename_empty(test_df_year):
    """Check that renaming an empty IamDataFrame does not raise an error"""
    empty_df = test_df_year.filter(model="foo")
    assert_iamframe_equal(empty_df, empty_df.rename(model={"model_a": "model_b"}))


@pytest.mark.parametrize("append", (False, True))
@pytest.mark.parametrize("inplace", (False, True))
def test_rename_no_change(test_df_year, append, inplace):
    """Check that renaming with an "irrelevant" mapping works as expected"""

    df = test_df_year.copy()

    mapping = dict(variable={"Primary Energy": "Other Variable"}, unit={"foo": "bar"})
    obs = df.rename(**mapping, append=append, inplace=inplace)

    if inplace:
        assert obs is None
        assert_iamframe_equal(df, test_df_year)
    else:
        assert_iamframe_equal(obs, test_df_year)


def test_rename_index_data_fail(test_df):
    mapping = {
        "scenario": {"scen_a": "scen_c"},
        "variable": {"Primary Energy|Coal": "Primary Energy|Gas"},
    }
    pytest.raises(NotImplementedError, test_df.rename, mapping)


def test_rename_index_fail_duplicates(test_df):
    mapping = {"scenario": {"scen_a": "scen_b"}}
    pytest.raises(ValueError, test_df.rename, mapping)


def test_rename_index(test_df):
    obs = test_df.rename(model={"model_a": "model_c"}, scenario={"scen_a": "scen_b"})

    # test data changes
    exp = pd.DataFrame(
        [
            ["model_a", "scen_b", "World", "Primary Energy", "EJ/yr", 2, 7],
            ["model_c", "scen_b", "World", "Primary Energy", "EJ/yr", 1, 6.0],
            ["model_c", "scen_b", "World", "Primary Energy|Coal", "EJ/yr", 0.5, 3],
        ],
        columns=IAMC_IDX + list(obs.time),
    ).set_index(IAMC_IDX)
    if test_df.time_col == "year":
        exp.columns = list(map(int, exp.columns))
    else:
        exp.columns = pd.to_datetime(exp.columns)
    pdt.assert_frame_equal(obs.timeseries(), exp)

    # test meta changes
    exp = pd.DataFrame(
        [
            ["model_a", "scen_b", 2, np.nan],
            ["model_c", "scen_b", 1, "foo"],
        ],
        columns=["model", "scenario"] + META_COLS,
    ).set_index(META_IDX)
    pdt.assert_frame_equal(obs.meta, exp, check_dtype=False)

    # check that the attributes are ordered correctly
    assert obs.model == ["model_a", "model_c"]

    # test 'exclude' changes
    exp = pd.Series([False, False], index=exp.index)
    pdt.assert_series_equal(obs.exclude, exp)


def test_rename_append(test_df):
    obs = test_df.rename(
        model={"model_a": "model_b"}, scenario={"scen_a": "scen_c"}, append=True
    )

    # test data changes
    exp = pd.DataFrame(
        [
            ["model_a", "scen_a", "World", "Primary Energy", "EJ/yr", 1, 6.0],
            ["model_a", "scen_a", "World", "Primary Energy|Coal", "EJ/yr", 0.5, 3],
            ["model_a", "scen_b", "World", "Primary Energy", "EJ/yr", 2, 7],
            ["model_b", "scen_c", "World", "Primary Energy", "EJ/yr", 1, 6.0],
            ["model_b", "scen_c", "World", "Primary Energy|Coal", "EJ/yr", 0.5, 3],
        ],
        columns=IAMC_IDX + list(obs.time),
    ).set_index(IAMC_IDX)
    if test_df.time_col == "year":
        exp.columns = list(map(int, exp.columns))
    else:
        exp.columns = pd.to_datetime(exp.columns)
    pdt.assert_frame_equal(obs.timeseries().sort_index(), exp)

    # test meta changes
    exp = pd.DataFrame(
        [
            ["model_a", "scen_a", 1.0, "foo"],
            ["model_a", "scen_b", 2, np.nan],
            ["model_b", "scen_c", 1, "foo"],
        ],
        columns=["model", "scenario"] + META_COLS,
    ).set_index(META_IDX)
    pdt.assert_frame_equal(obs.meta, exp, check_dtype=False)

    # test 'exclude' changes
    exp = pd.Series([False, False, False], index=exp.index)
    pdt.assert_series_equal(obs.exclude, exp)


@pytest.mark.parametrize("append", [False, True])
def test_rename_year(test_df_year, append):
    original = test_df_year.timeseries()
    result = test_df_year.rename(year={2005: 2015}, append=append)

    expected = original.copy()
    expected[2015] = expected[2005]
    if not append:
        expected = expected.drop(columns=2005)

    pdt.assert_frame_equal(result.timeseries(), expected.sort_index(axis=1))
    assert result.year == sorted(expected.columns)
    pdt.assert_frame_equal(test_df_year.timeseries(), original)


def test_rename_missing_year(test_df_year):
    result = test_df_year.rename(year={1995: 2015})
    pdt.assert_frame_equal(result.timeseries(), test_df_year.timeseries())


def test_rename_year_collision(test_df_year):
    with pytest.raises(ValueError, match="Conflicting data rows"):
        test_df_year.rename(year={2005: 2010})


def test_rename_duplicates():
    mapping = {"variable": {"test_1": "test_3"}}
    pytest.raises(ValueError, RENAME_DF.rename, **mapping)

    obs = RENAME_DF.rename(check_duplicates=False, **mapping)

    exp = IamDataFrame(
        pd.DataFrame(
            [
                ["model", "scen", "region_a", "test_2", "unit", 2, 6],
                ["model", "scen", "region_a", "test_3", "unit", 4, 12],
                ["model", "scen", "region_b", "test_3", "unit", 4, 8],
            ],
            columns=IAMC_IDX + [2005, 2010],
        )
    )

    assert compare_data(obs, exp).empty
    pdt.assert_frame_equal(obs.data, exp.data)
