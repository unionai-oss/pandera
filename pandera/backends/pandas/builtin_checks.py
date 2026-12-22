"""Built-in checks for pandas."""

import math
import numbers
import operator
import re
import sys
from collections.abc import Iterable
from typing import Any, Optional, TypeVar, Union, cast

import numpy as np
import pandas as pd

import pandera.strategies.pandas_constraints as cn
import pandera.strategies.pandas_strategies as st
from pandera.api.extensions import register_builtin_check

MODIN_IMPORTED = "modin" in sys.modules
PYSPARK_IMPORTED = "pyspark" in sys.modules

# Try to import modin if it's in sys.modules
# but handle the case where modin is incompatible with the current pandas version
if MODIN_IMPORTED:  # pragma: no cover
    try:
        import modin.pandas as mpd

        MODIN_USABLE = True
    except (ImportError, AttributeError):
        MODIN_USABLE = False
else:
    MODIN_USABLE = False

# Try to import pyspark if it's in sys.modules
# but handle the case where pyspark is incompatible with the current pandas version
if PYSPARK_IMPORTED:  # pragma: no cover
    try:
        import pyspark.pandas as ppd

        PYSPARK_USABLE = True
    except (ImportError, AttributeError):
        PYSPARK_USABLE = False
else:
    PYSPARK_USABLE = False


# TODO: create a separate module for each framework: dask, modin, pyspark
# so checks are registered for the correct framework.
if MODIN_USABLE and not PYSPARK_USABLE:  # pragma: no cover
    PandasData = Union[pd.Series, pd.DataFrame, mpd.Series, mpd.DataFrame]
elif not MODIN_USABLE and PYSPARK_USABLE:  # pragma: no cover
    PandasData = Union[pd.Series, pd.DataFrame, ppd.Series, ppd.DataFrame]  # type: ignore[misc]
elif MODIN_USABLE and PYSPARK_USABLE:  # pragma: no cover
    PandasData = Union[  # type: ignore[misc]
        pd.Series,
        pd.DataFrame,
        mpd.Series,
        mpd.DataFrame,
        ppd.Series,
        ppd.DataFrame,
    ]
else:  # pragma: no cover
    PandasData = Union[pd.Series, pd.DataFrame]  # type: ignore[misc]


T = TypeVar("T")


# TODO: remove aliases, it's not needed anymore since aliases are defined in the
# Check class.
@register_builtin_check(
    aliases=["eq"],
    strategy=st.eq_strategy,
    constraint=cn.eq_constraint,
    error="equal_to({value})",
)
def equal_to(data: PandasData, value: Any) -> PandasData:
    """Ensure all elements of a column equal a certain value.

    :param value: Values in this pandas data structure must be
        equal to this value.
    """
    return data == value


@register_builtin_check(
    aliases=["ne"],
    strategy=st.ne_strategy,
    constraint=cn.ne_constraint,
    error="not_equal_to({value})",
)
def not_equal_to(data: PandasData, value: Any) -> PandasData:
    """Ensure no element of a column equals a certain value.

    :param value: This value must not occur in the checked
        :class:`pandas.Series`.
    """
    return data != value


@register_builtin_check(
    aliases=["gt"],
    strategy=st.gt_strategy,
    constraint=cn.gt_constraint,
    error="greater_than({min_value})",
)
def greater_than(data: PandasData, min_value: Any) -> PandasData:
    """Ensure values of a column are strictly greater than a minimum
    value.

    :param min_value: Lower bound to be exceeded. Must be a type comparable
        to the dtype of the :class:`pandas.Series` to be validated.
    """
    return data > min_value


@register_builtin_check(
    aliases=["ge"],
    strategy=st.ge_strategy,
    constraint=cn.ge_constraint,
    error="greater_than_or_equal_to({min_value})",
)
def greater_than_or_equal_to(data: PandasData, min_value: Any) -> PandasData:
    """Ensure all values are greater than or equal to a minimum value.

    :param min_value: Allowed minimum value. Must be a type comparable
        to the dtype of the :class:`pandas.Series` to be validated.
    """
    return data >= min_value


@register_builtin_check(
    aliases=["lt"],
    strategy=st.lt_strategy,
    constraint=cn.lt_constraint,
    error="less_than({max_value})",
)
def less_than(data: PandasData, max_value: Any) -> PandasData:
    """Ensure values of a column are strictly less than a maximum value.

    :param max_value: All elements of a series must be strictly smaller
        than this. Must be a type comparable to the dtype of the
        :class:`pandas.Series` to be validated.
    """
    if max_value is None:
        raise ValueError("max_value must not be None")
    return data < max_value


@register_builtin_check(
    aliases=["le"],
    strategy=st.le_strategy,
    constraint=cn.le_constraint,
    error="less_than_or_equal_to({max_value})",
)
def less_than_or_equal_to(data: PandasData, max_value: Any) -> PandasData:
    """Ensure all values are less than or equal to a maximum value.

    :param max_value: Upper bound not to be exceeded. Must be a type comparable to the dtype of the
        :class:`pandas.Series` to be validated.
    """
    if max_value is None:
        raise ValueError("max_value must not be None")
    return data <= max_value


@register_builtin_check(
    aliases=["between"],
    strategy=st.in_range_strategy,
    constraint=cn.in_range_constraint,
    error="in_range({min_value}, {max_value})",
)
def in_range(
    data: PandasData,
    min_value: T,
    max_value: T,
    include_min: bool = True,
    include_max: bool = True,
):
    """Ensure all values of a series are within an interval.

    Both endpoints must be a type comparable to the dtype of the
    :class:`pandas.Series` to be validated.

    :param min_value: Left / lower endpoint of the interval.
    :param max_value: Right / upper endpoint of the interval. Must not be
        smaller than min_value.
    :param include_min: Defines whether min_value is also an allowed value
        (the default) or whether all values must be strictly greater than
        min_value.
    :param include_max: Defines whether min_value is also an allowed value
        (the default) or whether all values must be strictly smaller than
        max_value.
    """
    # Using functions from operator module to keep conditions out of the
    # closure
    left_op = operator.le if include_min else operator.lt
    right_op = operator.ge if include_max else operator.gt
    return left_op(min_value, data) & right_op(max_value, data)  # type: ignore


@register_builtin_check(
    strategy=st.isin_strategy,
    constraint=cn.isin_constraint,
    error="isin({allowed_values})",
)
def isin(data: PandasData, allowed_values: Iterable) -> PandasData:
    """Ensure only allowed values occur within a series.

    This checks whether all elements of a :class:`pandas.Series`
    are part of the set of elements of allowed values. If allowed
    values is a string, the set of elements consists of all distinct
    characters of the string. Thus only single characters which occur
    in allowed_values at least once can meet this condition. If you
    want to check for substrings use :meth:`Check.str_contains`.

    :param allowed_values: The set of allowed values. May be any iterable.
    """
    return data.isin(allowed_values)


@register_builtin_check(
    strategy=st.notin_strategy,
    constraint=cn.notin_constraint,
    error="notin({forbidden_values})",
)
def notin(data: PandasData, forbidden_values: Iterable) -> PandasData:
    """Ensure some defined values don't occur within a series.

    Like :meth:`Check.isin`, this check operates on single characters if
    it is applied on strings. If forbidden_values is a string, it is understood
    as set of prohibited characters. Any string of length > 1 can't be in it by
    design.

    :param forbidden_values: The set of values which should not occur. May
        be any iterable.
    """
    return ~data.isin(forbidden_values)


@register_builtin_check(
    strategy=st.str_matches_strategy,
    constraint=cn.str_matches_constraint,
    error="str_matches('{pattern}')",
)
def str_matches(
    data: PandasData,
    pattern: Union[str, re.Pattern],
) -> PandasData:
    """Ensure that all values start with a match of a regular expression pattern.

    :param pattern: Regular expression pattern to use for matching.
    """
    return data.str.match(cast(str, pattern), na=False)


@register_builtin_check(
    strategy=st.str_contains_strategy,
    constraint=cn.str_contains_constraint,
    error="str_contains('{pattern}')",
)
def str_contains(
    data: PandasData,
    pattern: Union[str, re.Pattern],
) -> PandasData:
    """Ensure that a pattern can be found within each row.

    :param pattern: Regular expression pattern to use for searching.
    """
    return data.str.contains(cast(str, pattern), na=False)


@register_builtin_check(
    strategy=st.str_startswith_strategy,
    constraint=cn.str_startswith_constraint,
    error="str_startswith('{string}')",
)
def str_startswith(data: PandasData, string: str) -> PandasData:
    """Ensure that all values start with a certain string.

    :param string: String all values should start with.
    """
    return data.str.startswith(string, na=False)


@register_builtin_check(
    strategy=st.str_endswith_strategy,
    constraint=cn.str_endswith_constraint,
    error="str_endswith('{string}')",
)
def str_endswith(data: PandasData, string: str) -> PandasData:
    """Ensure that all values end with a certain string.

    :param string: String all values should end with.
    """
    return data.str.endswith(string, na=False)


@register_builtin_check(
    strategy=st.str_length_strategy,
    constraint=cn.str_length_constraint,
)
def str_length(
    data: PandasData,
    min_value: int | None = None,
    max_value: int | None = None,
    exact_value: int | None = None,
) -> PandasData:
    """Ensure that the length of strings is within a specified range.

    :param min_value: Minimum length of strings (inclusive). (default: no minimum)
    :param max_value: Maximum length of strings (inclusive). (default: no maximum)
    """
    str_len = data.str.len()
    if exact_value is not None:
        return str_len == exact_value

    if min_value is None and max_value is None:
        raise ValueError(
            "Must provide at least one of 'min_value' and 'max_value'"
        )
    if max_value is None:
        return str_len >= min_value  # type: ignore[operator]
    elif min_value is None:
        return str_len <= max_value
    return (str_len <= max_value) & (str_len >= min_value)


def _compare_with_previous(series: pd.Series, compare) -> pd.Series:
    """Compare each non-null value with the previous non-null value.

    The first non-null value and all null values pass, so nulls are left to
    the ``nullable`` setting of the column. Values are paired by position
    without shifting, so no missing value is introduced and the data keep
    their dtype: large integers are never converted to floats.
    """
    result = pd.Series(True, index=series.index)
    mask = series.notna().to_numpy()
    values = series[mask]
    if len(values) > 1:
        current = values.iloc[1:].reset_index(drop=True)
        previous = values.iloc[:-1].reset_index(drop=True)
        passed = np.asarray(compare(current, previous), dtype=bool)
        result.iloc[np.flatnonzero(mask)[1:]] = passed
    return result


def _integer_gap_within(
    current: pd.Series, previous: pd.Series, gap: Any
) -> np.ndarray:
    """Exact ``current - previous <= gap`` for integer data.

    Works for any 8- to 64-bit, signed or unsigned, NumPy or nullable integer
    data, without converting to float and without overflow. When
    ``current >= previous`` the true difference lies in ``[0, 2**64 - 1]``,
    so subtracting in unsigned 64-bit arithmetic gives it exactly; when
    ``current < previous`` the difference is negative and the gap is not
    exceeded.
    """
    # differences are integers, so diff <= gap exactly when
    # diff <= floor(gap); int() keeps integer thresholds exact
    if isinstance(gap, numbers.Integral):
        limit = int(gap)
    elif math.isfinite(gap):
        limit = math.floor(gap)
    else:
        return np.ones(len(current), dtype=bool)
    if limit >= 2**64 - 1:
        return np.ones(len(current), dtype=bool)
    dtype = (
        "int64" if pd.api.types.is_signed_integer_dtype(current) else "uint64"
    )
    cur = current.to_numpy(dtype=dtype)
    prev = previous.to_numpy(dtype=dtype)
    ahead = cur >= prev
    diff = cur.view("uint64") - prev.view("uint64")
    return ~ahead | (diff <= np.uint64(limit))


def _gap_within(current: pd.Series, previous: pd.Series, gap: Any):
    is_number = isinstance(gap, numbers.Real) and not isinstance(gap, bool)
    if is_number and pd.api.types.is_integer_dtype(current):
        non_negative = (
            int(gap) >= 0
            if isinstance(gap, numbers.Integral)
            else float(gap) >= 0
        )
        if non_negative:
            return _integer_gap_within(current, previous, gap)
    if (
        is_number
        and isinstance(gap, numbers.Integral)
        and pd.api.types.is_float_dtype(current)
        and int(gap) > sys.float_info.max
    ):
        # pandas cannot compare float data with an integer this large; only
        # an infinite (or undefined) difference can exceed it
        return (current - previous) < np.inf
    return (current - previous) <= gap


def _by_column(data: PandasData, fn) -> PandasData:
    if isinstance(data, pd.DataFrame):
        return data.apply(fn)
    return fn(data)


@register_builtin_check(
    error="is_sorted(ascending={ascending}, strict={strict})",
)
def is_sorted(
    data: PandasData, ascending: bool = True, strict: bool = False
) -> PandasData:
    """Ensure values are in sorted order, comparing each value with the
    previous non-null value.

    :param ascending: whether values should increase (the default) or
        decrease.
    :param strict: if True, consecutive values must not be equal.
    """
    if ascending:
        compare = operator.gt if strict else operator.ge
    else:
        compare = operator.lt if strict else operator.le
    return _by_column(data, lambda s: _compare_with_previous(s, compare))


@register_builtin_check(
    error="max_gap({gap})",
)
def max_gap(data: PandasData, gap: Any) -> PandasData:
    """Ensure the difference between each value and the previous non-null
    value does not exceed ``gap``.

    For datetime data, ``gap`` can be a :class:`pandas.Timedelta` or a string
    such as ``"15min"``. A failing value is the first value after the gap.
    This check assumes the data are in order; combine it with
    :func:`is_sorted` to enforce that.

    :param gap: the largest allowed difference between consecutive values.
    """
    if isinstance(gap, (str, np.timedelta64)):
        gap = pd.Timedelta(gap)
    return _by_column(
        data,
        lambda s: _compare_with_previous(
            s, lambda current, previous: _gap_within(current, previous, gap)
        ),
    )


@register_builtin_check(
    error="unique_values_eq({values})",
)
def unique_values_eq(data: PandasData, values: Iterable):
    """Ensure that unique values in the data object contain all values.

    .. note::
        In contrast with :func:`isin`, this check makes sure that all the items
        in the ``values`` iterable are contained within the series.

    :param values: The set of values that must be present. May be any iterable.
    """
    return set(data.unique()) == values  # type: ignore[return-value,operator]
