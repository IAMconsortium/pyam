import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from pyam import IamDataFrame
from pyam.utils import META_IDX

EXP_IDX = pd.MultiIndex(
    levels=[["model_a"], ["scen_a", "scen_b"]],
    codes=[[0, 0], [0, 1]],
    names=["model", "scenario"],
)


def test_set_meta_no_name(test_df):
    idx = pd.MultiIndex(
        levels=[["a_scenario"], ["a_model"], ["some_region"]],
        codes=[[0], [0], [0]],
        names=["scenario", "model", "region"],
    )
    s = pd.Series(data=[0.3], index=idx)
    pytest.raises(ValueError, test_df.set_meta, s)


def test_set_meta_as_named_series(test_df):
    idx = pd.MultiIndex(
        levels=[["scen_a"], ["model_a"], ["some_region"]],
        codes=[[0], [0], [0]],
        names=["scenario", "model", "region"],
    )

    s = pd.Series(data=[0.3], index=idx, name="meta_values")
    test_df.set_meta(s)

    exp = pd.Series(data=[0.3, np.nan], index=EXP_IDX, name="meta_values")
    pdt.assert_series_equal(test_df["meta_values"], exp)


def test_set_meta_as_unnamed_series(test_df):
    idx = pd.MultiIndex(
        levels=[["scen_a"], ["model_a"], ["some_region"]],
        codes=[[0], [0], [0]],
        names=["scenario", "model", "region"],
    )

    s = pd.Series(data=[0.3], index=idx)
    test_df.set_meta(s, name="meta_values")

    exp = pd.Series(data=[0.3, np.nan], index=EXP_IDX, name="meta_values")
    pdt.assert_series_equal(test_df["meta_values"], exp)


def test_set_meta_non_unique_index_fail(test_df):
    idx = pd.MultiIndex(
        levels=[["model_a"], ["scen_a"], ["reg_a", "reg_b"]],
        codes=[[0, 0], [0, 0], [0, 1]],
        names=["model", "scenario", "region"],
    )
    s = pd.Series([0.4, 0.5], idx)
    pytest.raises(ValueError, test_df.set_meta, s)


def test_set_meta_non_existing_index_fail(test_df):
    idx = pd.MultiIndex(
        levels=[["model_a", "fail_model"], ["scen_a", "fail_scenario"]],
        codes=[[0, 1], [0, 1]],
        names=["model", "scenario"],
    )
    s = pd.Series([0.4, 0.5], idx)
    pytest.raises(ValueError, test_df.set_meta, s)


def test_set_meta_by_df(test_df):
    df = pd.DataFrame(
        [
            ["model_a", "scen_a", "some_region", 1],
        ],
        columns=["model", "scenario", "region", "col"],
    )

    test_df.set_meta(meta=0.3, name="meta_values", index=df)

    exp = pd.Series(data=[0.3, np.nan], index=EXP_IDX, name="meta_values")
    pdt.assert_series_equal(test_df["meta_values"], exp)


def test_set_meta_as_series(test_df):
    s = pd.Series([0.3, 0.4])
    test_df.set_meta(s, "meta_series")

    exp = pd.Series(data=[0.3, 0.4], index=EXP_IDX, name="meta_series")
    pdt.assert_series_equal(test_df["meta_series"], exp)


def test_set_meta_as_int(test_df):
    test_df.set_meta(3.2, "meta_int")

    exp = pd.Series(data=[3.2, 3.2], index=EXP_IDX, name="meta_int")

    obs = test_df["meta_int"]
    pdt.assert_series_equal(obs, exp)


def test_set_meta_as_str(test_df):
    test_df.set_meta("testing", name="meta_str")

    exp = pd.Series(data=["testing"] * 2, index=EXP_IDX, name="meta_str")
    pdt.assert_series_equal(test_df["meta_str"], exp)


def test_set_meta_as_str_list(test_df):
    test_df.set_meta(["testing", "testing2"], name="category")
    obs = test_df.filter(category="testing")
    assert obs["scenario"].unique() == "scen_a"


def test_set_meta_as_str_by_index(test_df):
    idx = pd.MultiIndex(
        levels=[["model_a"], ["scen_a"]], codes=[[0], [0]], names=["model", "scenario"]
    )

    test_df.set_meta("foo", "meta_str", idx)

    exp = pd.Series(data=["foo", None], index=EXP_IDX, name="meta_str")
    pdt.assert_series_equal(test_df["meta_str"], exp, check_dtype=False)


def test_set_meta_from_data(test_df):
    test_df.set_meta_from_data("pe_2005", variable="Primary Energy", year=2005)
    exp = pd.Series(data=[1.0, 2.0], index=EXP_IDX, name="pe_2005")
    pdt.assert_series_equal(test_df["pe_2005"], exp)


def test_set_meta_from_data_max(test_df):
    test_df.set_meta_from_data("pe_max_yr", variable="Primary Energy", method=np.max)
    exp = pd.Series(data=[6.0, 7.0], index=EXP_IDX, name="pe_max_yr")
    pdt.assert_series_equal(test_df["pe_max_yr"], exp)


def test_set_meta_from_data_mean(test_df):
    test_df.set_meta_from_data("pe_mean", variable="Primary Energy", method=np.mean)
    exp = pd.Series(data=[3.5, 4.5], index=EXP_IDX, name="pe_mean")
    pdt.assert_series_equal(test_df["pe_mean"], exp)


def test_set_meta_from_data_method_other_column(test_df):
    if "year" in test_df.data.columns:
        col, value = "year", 2010
    else:
        col, value = "time", max(test_df.data.time)
    test_df.set_meta_from_data(
        "pe_max_yr", variable="Primary Energy", method=np.max, column=col
    )
    exp = pd.Series(data=[value] * 2, index=EXP_IDX, name="pe_max_yr")
    pdt.assert_series_equal(test_df["pe_max_yr"], exp)


def test_set_meta_from_data_nonunique(test_df):
    # the filtered `data` dataframe is not unique with regard to META_IDX
    pytest.raises(
        ValueError, test_df.set_meta_from_data, "fail", variable="Primary Energy"
    )


@pytest.mark.parametrize(
    "filter_args, description",
    [
        (
            dict(variable="Primary Energy"),
            "model    scenario  year\nmodel_a  scen_a    2005",
        ),
        (
            dict(year=2010),
            "model    scenario  variable.*\nmodel_a  scen_a    Primary Energy",
        ),
    ],
)
def test_set_meta_from_data_nonunique_informative_error(
    test_df_year, filter_args, description
):
    # the error message names the dimension(s) that are not unique
    match = r"not unique .*\n" + description
    with pytest.raises(ValueError, match=match):
        test_df_year.set_meta_from_data("fail", **filter_args)


@pytest.mark.parametrize("char", ["\n", "\t", "\r"])
def test_set_meta_name_with_formatting_chars_raises(test_df, char):
    # line breaks and tabs are not allowed in meta column names (see issue #958)
    with pytest.raises(ValueError, match="Formatting characters"):
        test_df.set_meta(1, f"foo{char}bar")


def test_set_meta_dataframe_with_formatting_chars_raises(test_df):
    meta = pd.DataFrame({"foo\nbar": [1, 2]}, index=test_df.meta.index)
    with pytest.raises(ValueError, match="Formatting characters"):
        test_df.set_meta(meta)


@pytest.mark.parametrize("char", ["\n", "\t", "\r"])
def test_set_meta_str_value_with_formatting_chars_raises(test_df, char):
    with pytest.raises(ValueError, match="Formatting characters"):
        test_df.set_meta(f"foo{char}bar", "col")
    assert "col" not in test_df.meta.columns


@pytest.mark.parametrize("char", ["\n", "\t", "\r"])
def test_set_meta_list_value_with_formatting_chars_raises(test_df, char):
    with pytest.raises(ValueError, match="Formatting characters"):
        test_df.set_meta(["ok", f"foo{char}bar"], "col")
    assert "col" not in test_df.meta.columns


@pytest.mark.parametrize("char", ["\n", "\t", "\r"])
def test_set_meta_series_with_index_formatting_chars_raises(test_df, char):
    s = pd.Series(["ok", f"foo{char}bar"], index=test_df.meta.index)
    with pytest.raises(ValueError, match="Formatting characters"):
        test_df.set_meta(s, "col", index=test_df.meta.index)
    assert "col" not in test_df.meta.columns


@pytest.mark.parametrize("char", ["\n", "\t", "\r"])
def test_set_meta_dataframe_value_with_formatting_chars_raises(test_df, char):
    meta = pd.DataFrame({"col": ["ok", f"foo{char}bar"]}, index=test_df.meta.index)
    with pytest.raises(ValueError, match="Formatting characters"):
        test_df.set_meta(meta)
    assert "col" not in test_df.meta.columns


def test_init_iamdf_with_meta_formatting_chars_in_col_name_raises(test_pd_df):
    idx = pd.MultiIndex.from_tuples(
        [("model_a", "scen_a"), ("model_a", "scen_b")], names=META_IDX
    )
    meta = pd.DataFrame({"foo\nbar": [1, 2]}, index=idx)
    with pytest.raises(ValueError, match="Formatting characters"):
        IamDataFrame(test_pd_df, meta=meta)


def test_init_iamdf_with_meta_formatting_chars_in_value_raises(test_pd_df):
    idx = pd.MultiIndex.from_tuples(
        [("model_a", "scen_a"), ("model_a", "scen_b")], names=META_IDX
    )
    meta = pd.DataFrame({"col": ["ok", "foo\tbar"]}, index=idx)
    with pytest.raises(ValueError, match="Formatting characters"):
        IamDataFrame(test_pd_df, meta=meta)


def test_set_meta_valid_str_and_numeric_values(test_df):
    test_df.set_meta("normal string", "str_col")
    test_df.set_meta([1, 2.5], "num_col")
    meta = pd.DataFrame(
        {"mixed": ["valid", np.nan], "flag": [True, False]}, index=test_df.meta.index
    )
    test_df.set_meta(meta)
    assert (test_df.meta["str_col"] == "normal string").all()
    assert list(test_df.meta["num_col"]) == [1, 2.5]
