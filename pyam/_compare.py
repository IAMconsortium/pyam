import numpy as np
import pandas as pd


def _compare(
    left,
    right,
    left_label="left",
    right_label="right",
    drop_close=True,
    include_relative_difference=False,
    ignore_columns=None,
    **kwargs,
):
    """Internal implementation of comparison of IamDataFrames or pd.Series"""

    def as_series(s):
        s = s if isinstance(s, pd.Series) else s._data
        if ignore_columns:
            s = s.droplevel(ignore_columns)
            if not s.index.is_unique:
                raise ValueError(
                    f"Index not unique after ignoring columns {ignore_columns}"
                )
        return s

    ret = pd.merge(
        left=as_series(left).rename(index=left_label),
        right=as_series(right).rename(index=right_label),
        how="outer",
        left_index=True,
        right_index=True,
    ).dropna(axis=0, how="all")
    if drop_close:
        ret = ret[~np.isclose(ret[left_label], ret[right_label], **kwargs)]
    if include_relative_difference:
        ret["relative difference"] = (ret[left_label] - ret[right_label]) / ret[
            right_label
        ]
    return ret
