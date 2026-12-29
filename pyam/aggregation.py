import logging
from itertools import compress

import numpy as np
import pandas as pd

from pyam.comparison import compare_series
from pyam.exceptions import format_log_message
from pyam.index import replace_index_values
from pyam.str import find_depth, is_str, reduce_hierarchy
from pyam.utils import adjust_log_level, is_list_like, to_list

logger = logging.getLogger(__name__)


def aggregate_data(df, variable, components=None, method="sum"):
    """Internal implementation of the `aggregate` function"""

    if components is not None:
        # ensure that components is a proper list (not a dictionary)
        if not is_list_like(components) or isinstance(components, dict):
            raise ValueError(
                f"Value for `components` must be a list, found: {components}"
            )

        # list of variables require default components (no manual list)
        if is_list_like(variable):
            raise NotImplementedError(
                "Aggregating by list of variables does not support `components`."
            )

    mapping = {}
    msg = "Cannot aggregate variable '{}' because it has no components."
    # if single variable
    if is_str(variable):
        # default components to all variables one level below `variable`
        components = components or df._variable_components(variable)

        if not len(components):
            logger.warning(msg.format(variable))
            return

        for c in components:
            mapping[c] = variable

    # else, use all variables one level below `variable` as components
    else:
        for v in variable if is_list_like(variable) else [variable]:
            _components = df._variable_components(v)
            if not len(_components):
                logger.warning(msg.format(v))
                continue

            for c in _components:
                mapping[c] = v

    # rename all components to `variable` and aggregate
    _df = df._data[df._apply_filters(variable=mapping.keys())]
    _df.index = replace_index_values(_df, "variable", mapping)
    return _group_and_agg(_df, [], method)


def _aggregate_recursive(df, variable, recursive):
    """Recursive aggregation along the variable tree"""

    # downselect to components of `variable`, initialize list for aggregated (new) data
    # keep variable at highest level if it exists
    _df = df.filter(variable=[variable, variable + "|*"])
    data_list = []

    # iterate over variables (bottom-up) and aggregate all components up to `variable`
    for d in reversed(range(find_depth(variable), max(find_depth(_df.variable)))):
        components = compress(_df.variable, find_depth(_df.variable, level=d + 1))
        var_list = {reduce_hierarchy(v, -1) for v in components}

        # a temporary dataframe allows to distinguish between full data and new data
        _data_agg = aggregate_data(_df, variable=var_list)

        # check if data for intermediate variables already exists
        with adjust_log_level("pyam.core"):
            _data_self = _df.filter(variable=var_list)._data
        _overlap = _data_agg.index.intersection(_data_self.index)
        _new = _data_agg.index.difference(_data_self.index)

        # assert that aggregated values are consistent with existing data (optional)
        if recursive != "skip-validate" and not _overlap.empty:
            conflict = compare_series(
                _data_self, _data_agg[_overlap], "self", "aggregate"
            )
            if not conflict.empty:
                raise ValueError(
                    "Aggregated values are inconsistent with existing data:\n"
                    + str(conflict)
                )

        # append aggregated values that are not already in data
        _df.append(_data_agg[_new], inplace=True)
        data_list.append(_data_agg[_new])

    return pd.concat(data_list)


def _aggregate_region(  # noqa: C901
    df,
    variable,
    region,
    subregions=None,
    components=False,
    method="sum",
    weight=None,
    drop_negative_weights=True,
):
    """Internal implementation for aggregating data over subregions"""
    if not is_str(variable) and components is not False:
        raise ValueError(
            "Aggregating by list of variables with components is not supported."
        )

    # default subregions to all regions other than `region`
    if weight is None:
        subregions = subregions or df._all_other_regions(region, variable)
    else:
        if components is not False:
            raise ValueError(
                "Using weights and components in one operation not supported."
            )
        if not is_str(variable):
            raise ValueError(
                "Using multiple variables and weights in one operation not supported."
            )
        subregions = subregions or df._all_other_regions(region, [variable, weight])

    if not len(subregions):
        logger.warning(
            f"Cannot aggregate variable '{variable}' to '{region}' "
            "because it does not exist in any subregion."
        )
        return

    # compute aggregate over all subregions, select rows without copying `df`
    subregion_rows = df._apply_filters(region=subregions)
    rows = subregion_rows & df._apply_filters(variable=variable)
    if weight is None:
        if drop_negative_weights is False:
            raise ValueError(
                "Dropping negative weights can only be used with `weights`."
            )

        _data = _group_and_agg(df._data[rows], "region", method=method)
    else:
        weight_rows = subregion_rows & df._apply_filters(variable=weight)
        _data = _agg_weight(
            df._data[rows],
            df._data[weight_rows],
            method,
            drop_negative_weights,
        )

    # if not `components=False`, add components at the `region` level
    if components:
        region_rows = df._apply_filters(region=region)

        # if `True`, auto-detect `components` at the `region` level,
        # defaults to variables below `variable` only present in `region`
        if components is True:
            with adjust_log_level("pyam.core"):
                region_df = df.filter(region=region)
                subregion_df = df.filter(region=subregions)
            level = dict(level=None)
            r_comps = region_df._variable_components(variable, **level)
            sr_comps = subregion_df._variable_components(variable, **level)
            components = set(r_comps).difference(sr_comps)

        if len(components):
            # rename all components to `variable` and aggregate
            rows = region_rows & df._apply_filters(variable=components)
            _df = df._data[rows]
            mapping = {c: variable for c in components}
            _df.index = replace_index_values(_df.index, "variable", mapping)
            _data = _data.add(_group_and_agg(_df, "region"), fill_value=0)

    return _data.dropna()


def _aggregate_time(df, variable, column, value, components, method="sum"):
    """Internal implementation for aggregating data over subannual time"""
    # default `components` to all entries in `column` other than `value`
    if components is None:
        components = list(set(df.data.subannual.unique()) - {value})

    # compute aggregate over time
    filter_args = dict(variable=variable)
    filter_args[column] = components
    index = [d for d in df.dimensions if d != column]

    _data = pd.concat(
        [
            df.filter(**filter_args)
            .data.pivot_table(index=index, columns=column)
            .value.rename_axis(None, axis=1)
            .apply(method, axis=1)
        ],
        names=[column] + index,
        keys=[value],
    )

    # reset index-level order to original IamDataFrame
    _data.index = _data.index.reorder_levels(df.dimensions)

    # set name of series
    _data.name = "value"

    return _data


def _group_and_agg(df, by, method="sum"):
    """Group-by & aggregate `pd.Series` by index names on `by`"""
    cols = df.index.names.difference(to_list(by))
    # pick aggregator func (default: sum)
    return df.groupby(cols).agg(method)


def _agg_weight(data, weight, method, drop_negative_weights):
    """Aggregate `data` by regions with weights, return indexed `pd.Series`"""

    # only summation allowed with weights
    if method not in ["sum", np.sum]:
        raise ValueError("Only method 'np.sum' allowed for weighted average.")

    weight = weight.droplevel(["variable", "unit"])
    data_index = data.droplevel(["variable", "unit"]).index

    # check that weights exist for all data rows
    missing_weights = data_index.difference(weight.index)
    if not missing_weights.empty:
        raise ValueError(
            format_log_message(
                "Missing weights for the following data rows", missing_weights
            )
        )

    # warn if no data exists for available weights
    missing_data = weight.index.difference(data_index)
    if not missing_data.empty:
        logger.warning(
            format_log_message(
                "Ignoring weights for the following missing data rows", missing_data
            )
        )
        weight[missing_data] = np.nan

    # remove (and warn) negative values from weights due to strange behavior
    if drop_negative_weights is True:
        if any(weight < 0):
            logger.warning(
                "Some weights are negative. Data weighted by negative values will be "
                "dropped. To use both positive and negative weights, "
                "please use the keyword argument `drop_negative_weights=False`."
            )
            # drop negative weights
            weight[weight < 0] = None

    col1 = data.index.names.difference(["region"])
    col2 = data.index.names.difference(["region", "variable", "unit"])
    # sum of weighted data, NaN if any value in the group is NaN (`skipna=False`);
    # `groupby.sum()` is vectorized, unlike `groupby.apply(pd.Series.sum, ...)`
    grouped = (data * weight).groupby(col1)
    # TODO use `sum(skipna=False)` instead of `where()` when pandas>3.0 required
    weighted_sum = grouped.sum().where(grouped.count() == grouped.size())
    return weighted_sum / weight.groupby(col2).sum()
