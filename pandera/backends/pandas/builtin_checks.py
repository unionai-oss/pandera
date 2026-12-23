"""Built-in checks for pandas."""

import operator
import re
import sys
from collections.abc import Iterable
from typing import Any, Optional, TypeVar, Union, cast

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


_FLAG_CHARS = {
    "a": re.A,
    "i": re.I,
    "L": re.L,
    "m": re.M,
    "s": re.S,
    "u": re.U,
    "x": re.X,
}


def _read_flags(p: str, i: int) -> tuple[int, int, int, str | None]:
    add = remove = 0
    j = i
    neg = False
    seen = False
    while j < len(p) and p[j] in _FLAG_CHARS:
        seen = True
        if neg:
            remove |= _FLAG_CHARS[p[j]]
        else:
            add |= _FLAG_CHARS[p[j]]
        j += 1
    if j < len(p) and p[j] == "-" and not neg:
        neg = True
        j += 1
        while j < len(p) and p[j] in _FLAG_CHARS:
            seen = True
            remove |= _FLAG_CHARS[p[j]]
            j += 1
    if not seen or j >= len(p):
        return 0, 0, i, None
    if p[j] == ")":
        return add, remove, j + 1, "global"
    if p[j] == ":":
        return add, remove, j + 1, "scoped"
    return 0, 0, i, None


def _strict_end_anchor_pattern(
    pattern: Union[str, re.Pattern],
) -> Union[str, re.Pattern]:
    r"""Rewrite non-multiline ``$`` anchors to ``\Z``.

    In Python's :mod:`re`, ``$`` matches at the end of the string *or* just
    before a newline at the end of the string, so a pattern such as
    ``^\d{3}$`` also matches ``"123\n"``. The polars backend uses a regex
    engine where ``$`` only matches at the very end of the string. ``\Z``
    matches only at the very end of the string, so rewriting non-multiline
    ``$`` anchors makes the pandas backend agree with polars.

    ``$`` anchors inside a MULTILINE scope keep their meaning, as do literal
    ``$`` characters (escaped or inside a character class). If there is
    nothing to rewrite, the pattern is returned unchanged.
    """
    original = pattern
    compiled_flags = 0
    if isinstance(pattern, re.Pattern):
        compiled_flags = pattern.flags
        source = pattern.pattern
    else:
        source = pattern
    if "$" not in source:
        return original
    out = []
    stack = []
    flags = compiled_flags
    i, n = 0, len(source)
    changed = False
    while i < n:
        c = source[i]
        verbose = bool(flags & re.X)
        if c == "\\":
            out.append(source[i : i + 2])
            i += 2
            continue
        if verbose and c == "#":
            j = source.find("\n", i)
            j = n if j == -1 else j
            out.append(source[i:j])
            i = j
            continue
        if c == "[":
            j = i + 1
            if j < n and source[j] == "^":
                j += 1
            if j < n and source[j] == "]":
                j += 1
            while j < n and source[j] != "]":
                j += 2 if source[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(source[i:j])
            i = j
            continue
        if c == "(":
            if source.startswith("(?#", i):
                j = source.find(")", i + 3)
                j = n if j == -1 else j + 1
                out.append(source[i:j])
                i = j
                continue
            if source.startswith("(?", i) and not source.startswith(
                ("(?P<", "(?P="), i
            ):
                add, remove, j, kind = _read_flags(source, i + 2)
                if kind == "global":
                    flags = (flags | add) & ~remove
                    out.append(source[i:j])
                    i = j
                    continue
                if kind == "scoped":
                    stack.append(flags)
                    flags = (flags | add) & ~remove
                    out.append(source[i:j])
                    i = j
                    continue
            stack.append(flags)
            out.append(c)
            i += 1
            continue
        if c == ")":
            if stack:
                flags = stack.pop()
            out.append(c)
            i += 1
            continue
        if c == "$" and not flags & re.M:
            out.append(r"\Z")
            changed = True
        else:
            out.append(c)
        i += 1
    if not changed:
        return original
    new = "".join(out)
    if isinstance(original, re.Pattern):
        return re.compile(new, compiled_flags)
    return new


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
    pattern = _strict_end_anchor_pattern(pattern)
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
    pattern = _strict_end_anchor_pattern(pattern)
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
