import pandas as pd
import pytest

from pyam import IamDataFrame
from pyam.testing import assert_iamframe_equal


def test_quantile_one_variable(test_pd_df):
    """Tests interquartile range of standard test df

    Because it is only two datapoints, the only 'new' computation
    is the median
    """
    df = IamDataFrame(test_pd_df)
    quantiles = (0.25, 0.5, 0.75)
    obs = df.filter(variable="Primary Energy").compute.quantiles(quantiles)
    exp = IamDataFrame(
        pd.DataFrame(
            {
                "scenario": [str(q) for q in quantiles],
                "2005": [1, (1.0 + 2) / 2, 2],
                "2010": [6, (6 + 7) / 2, 7],
            }
        ),
        model="Quantiles",
        region="World",
        variable="Primary Energy",
        unit="EJ/yr",
    )
    assert_iamframe_equal(exp, obs)


def test_quantile_missing_variable(test_pd_df):
    df = IamDataFrame(test_pd_df)
    with pytest.raises(ValueError):
        df.compute.quantiles((0.25, 0.5))


def make_df(rows):
    return IamDataFrame(
        pd.DataFrame(rows, columns=["scenario", "region", "year", "value"]),
        model="model_a",
        variable="Primary Energy",
        unit="EJ/yr",
    )


def test_quantile_ignores_missing_years():
    """Scenarios without a value for a year must not affect the result of that year"""
    df = make_df(
        [
            [f"scen_{i}", "World", year, float(i)]
            for i in range(1, 11)
            for year in (2030, 2035)
            if not (year == 2035 and i in (5, 10))
        ]
    )
    quantiles = (0.1, 0.5, 0.9)
    obs = df.compute.quantiles(quantiles)

    assert_iamframe_equal(
        df.filter(year=2035).compute.quantiles(quantiles), obs.filter(year=2035)
    )
    assert obs.filter(year=2035, scenario="0.5").data.value.item() == 5


def test_quantile_missing_year_with_weights():
    """The weight of a scenario without a value for a year is ignored in that year"""
    df = make_df(
        [
            ["scen_a", "World", 2030, 1.0],
            ["scen_b", "World", 2030, 2.0],
            ["scen_a", "World", 2035, 3.0],
        ]
    )
    weights = pd.Series([1.0, 9.0], index=df.index, name="weight")
    obs = df.compute.quantiles([0.5], weights=weights)
    assert obs.filter(year=2035).data.value.item() == 3


def test_quantile_multiple_regions():
    """Quantiles are computed separately by region, also if years are missing"""
    df = make_df(
        [
            ["scen_a", "reg_a", 2030, 1.0],
            ["scen_b", "reg_a", 2030, 3.0],
            ["scen_a", "reg_b", 2030, 10.0],
            ["scen_a", "reg_b", 2035, 20.0],
        ]
    )
    obs = df.compute.quantiles([0.5]).data
    assert obs[["region", "year", "value"]].values.tolist() == [
        ["reg_a", 2030, 2.0],
        ["reg_b", 2030, 10.0],
        ["reg_b", 2035, 20.0],
    ]
