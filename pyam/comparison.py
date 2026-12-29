import numpy as np
import pandas as pd

from pyam.exceptions import deprecation_warning


def compare_series(
    left,
    right,
    left_label="left",
    right_label="right",
    drop_close=True,
    include_relative_difference=False,
    ignore_columns=None,
    **kwargs,
):
    """Internal implementation of comparison of two pd.Series"""

    def drop_columns(s):
        if ignore_columns:
            s = s.droplevel(ignore_columns)
            if not s.index.is_unique:
                raise ValueError(
                    f"Index not unique after ignoring columns {ignore_columns}"
                )
        return s

    ret = pd.merge(
        left=drop_columns(left).rename(index=left_label),
        right=drop_columns(right).rename(index=right_label),
        how="outer",
        left_index=True,
        right_index=True,
    ).dropna(axis=0, how="all")
    if drop_close:
        ret = ret[~np.isclose(ret[left_label], ret[right_label], **kwargs)]
    if include_relative_difference:
        ret["rel_diff"] = (ret[left_label] - ret[right_label]) / ret[right_label]
    return ret


def compare(
    left,
    right,
    left_label="left",
    right_label="right",
    drop_close=True,
    **kwargs,
):
    """Deprecated alias of :func:`compare_data`"""
    # TODO: deprecated, remove for release >= 5.0
    deprecation_warning("Use `compare_data()` instead.", "The function `compare()`")
    return compare_data(left, right, left_label, right_label, drop_close, **kwargs)


def compare_data(
    left,
    right,
    left_label="left",
    right_label="right",
    drop_close=True,
    include_relative_difference=False,
    ignore_columns=None,
    **kwargs,
):
    """Compare the data in two IamDataFrames and return a pandas.DataFrame

    Parameters
    ----------
    left, right : IamDataFrames
        Two :class:`IamDataFrame` instances to be compared
    left_label, right_label : str, optional
        Column names of the returned :class:`pandas.DataFrame`
    drop_close : bool, optional
        Remove all data where `left` and `right` are close
    include_relative_difference : bool, optional
        Add a column "rel_diff", computed as
        `(left - right) / right`
    ignore_columns : list of str, optional
        Index columns (e.g., "model" or "scenario") that are removed from `left` and
        `right` before the comparison. The remaining index of both must be unique.
    **kwargs : arguments for comparison of values
        Passed to :func:`numpy.isclose`

    Raises
    ------
    TypeError
        If `left` or `right` is not an :class:`IamDataFrame`.
    ValueError
        If the index of `left` or `right` is not unique after removing
        `ignore_columns`.
    """
    from pyam.core import IamDataFrame  # avoid circular import

    if not isinstance(left, IamDataFrame) or not isinstance(right, IamDataFrame):
        raise TypeError("`left` and `right` must be IamDataFrame instances")

    return compare_series(
        left.series,
        right.series,
        left_label,
        right_label,
        drop_close=drop_close,
        include_relative_difference=include_relative_difference,
        ignore_columns=ignore_columns,
        **kwargs,
    )
