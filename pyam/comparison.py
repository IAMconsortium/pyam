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
        left_values, right_values = ret[left_label], ret[right_label]
        magnitude = left_values.abs() + right_values.abs()
        # symmetric up to the sign; two zeros have no difference
        ret["rel_diff"] = (2 * (left_values - right_values) / magnitude).where(
            magnitude != 0, 0.0
        )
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
        Add a column "rel_diff", computed as the symmetric relative difference
        `2 * (left - right) / (abs(left) + abs(right))`, which is bounded by [-2, 2]
        and only changes its sign when `left` and `right` are swapped.
        The difference of two zero values is zero.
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
