"""Tests for builtin checks in pandera.api.checks.Check"""

import datetime
import fractions
import pickle
from collections.abc import Iterable

import numpy as np
import pandas as pd
import pytest

# Register pandas backends before running tests
from pandera.backends.pandas.register import register_pandas_backends

register_pandas_backends("pandera.typing.pandas.Series")

from pandera.api.checks import Check
from pandera.api.pandas.array import SeriesSchema
from pandera.api.pandas.components import Column, Index
from pandera.api.pandas.container import DataFrameSchema
from pandera.errors import SchemaError, SchemaErrors, SchemaWarning


def check_values(
    values, check, passes: bool, expected_failure_cases: Iterable
) -> None:
    """
    Creates a pd.Series from the given values and validates it with the check
    """
    series = pd.Series(values)
    check_result = check(series)
    expected_check_obj = series.dropna() if check.ignore_na else series

    n_failure_cases = len(expected_failure_cases)  # type: ignore

    # Assert that the check only fails if we expect it to
    assert check_result.check_passed == passes, (
        f"Check {check} returned result {check_result} although "
        f"{n_failure_cases} failure cases were expected"
    )

    # Assert that the returned check object is what was passed in
    assert (check_result.checked_object == expected_check_obj).all(), (
        "Wrong checked_object returned"
    )

    # Assert that the failure cases are correct
    check_result_failures = set(
        []
        if check_result.failure_cases is None
        else check_result.failure_cases
    )
    assert check_result_failures == set(expected_failure_cases), (
        "Unexpected failure cases returned by Check.__call__()"
    )


def check_none_failures(values, check) -> None:
    """Like check_values but expects a failure and due to Null values.

    Asserts that the check fails on the given values and that the only
    failures are Null values.
    """
    series = pd.Series(values)
    check_result = check(series)
    assert not check_result.check_passed, "Check should fail due to None value"
    assert check_result.checked_object is series, (
        "Wrong checked_object returned"
    )
    assert check_result.failure_cases.isnull().all(), (
        "Only null values should be failure cases"
    )


def check_raise_error_or_warning(failure_values, check) -> None:
    """
    Check that Series and DataFrameSchemas raise warnings instead of exceptions

    NOTE: it's not ideal that we have to import schema and schema_components
    modules into this test module to test this functionality, this doesn't
    separate the units under test very well.
    """
    failure_series = pd.Series(failure_values)
    failure_df = pd.DataFrame({"failure_column": failure_values})
    check.raise_warning = False

    with pytest.raises(SchemaError):
        SeriesSchema(checks=check)(failure_series)
        DataFrameSchema({"failure_column": Column(checks=check)})(failure_df)

    check.raise_warning = True
    with pytest.warns(SchemaWarning):
        SeriesSchema(checks=check)(failure_series)
        DataFrameSchema({"failure_column": Column(checks=check)})(failure_df)

    # For compatibility with old behaviour of raise_warning to give UserWarning
    with pytest.warns(UserWarning):
        SeriesSchema(checks=check)(failure_series)
        DataFrameSchema({"failure_column": Column(checks=check)})(failure_df)


class TestGreaterThan:
    """Tests for Check.greater_than"""

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.greater_than, Check.gt])
    def test_argument_check(check_fn):
        """Test if None is accepted as boundary"""
        with pytest.raises(ValueError):
            check_fn(min_value=None)

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.greater_than, Check.gt])
    @pytest.mark.parametrize(
        "values, min_val",
        [
            ((1, 2, 3), 0),
            ((1, 2, 3), -1),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                pd.Timestamp("2015-01-01"),
            ),
            (("b", "c"), "a"),
        ],
    )
    def test_succeeding(check_fn, values, min_val):
        """Run checks which should succeed"""
        check_values(values, check_fn(min_val), True, {})

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.greater_than, Check.gt])
    @pytest.mark.parametrize(
        "values, min_val, failure_cases",
        [
            ((1, 2, 3), 1, {1}),
            ((3, 2, 1), 1, {1}),
            ((1, 2, 3), 2, {1, 2}),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                pd.Timestamp("2015-02-02"),
                {pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-02")},
            ),
            (("b", "c"), "b", {"b"}),
        ],
    )
    def test_failing(check_fn, values, min_val, failure_cases):
        """Run checks which should fail"""
        check_values(values, check_fn(min_val), False, failure_cases)
        check_raise_error_or_warning(values, check_fn(min_val))

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.greater_than, Check.gt])
    @pytest.mark.parametrize(
        "values, min_val",
        [
            [(2, None), 1],
            [(pd.Timestamp("2015-02-02"), None), pd.Timestamp("2015-02-01")],
            [("b", None), "a"],
        ],
    )
    def test_failing_with_none(check_fn, values, min_val):
        """Validate the check works also on dataframes with None values"""
        check_none_failures(values, check_fn(min_val, ignore_na=False))


class TestGreaterThanOrEqualTo:
    """Tests for Check.greater_than_or_equal_to"""

    @staticmethod
    @pytest.mark.parametrize(
        "check_fn", [Check.greater_than_or_equal_to, Check.ge]
    )
    def test_argument_check(check_fn):
        """Test if None is accepted as boundary"""
        with pytest.raises(ValueError):
            check_fn(min_value=None)

    @staticmethod
    @pytest.mark.parametrize(
        "check_fn", [Check.greater_than_or_equal_to, Check.ge]
    )
    @pytest.mark.parametrize(
        "values, min_val",
        [
            ((1, 2, 3), 1),
            ((1, 2, 3), -1),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                pd.Timestamp("2015-02-01"),
            ),
            (("b", "a"), "a"),
        ],
    )
    def test_succeeding(check_fn, values, min_val):
        """Run checks which should succeed"""
        check_values(values, check_fn(min_val), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "check_fn", [Check.greater_than_or_equal_to, Check.ge]
    )
    @pytest.mark.parametrize(
        "values, min_val, failure_cases",
        [
            ((1, 2, 3), 2, {1}),
            ((3, 2, 1), 2, {1}),
            ((1, 2, 3), 3, {1, 2}),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                pd.Timestamp("2015-02-02"),
                {pd.Timestamp("2015-02-01")},
            ),
            (("b", "c"), "c", {"b"}),
        ],
    )
    def test_failing(check_fn, values, min_val, failure_cases):
        """Run checks which should fail"""
        check_values(values, check_fn(min_val), False, failure_cases)
        check_raise_error_or_warning(values, check_fn(min_val))

    @staticmethod
    @pytest.mark.parametrize(
        "check_fn", [Check.greater_than_or_equal_to, Check.ge]
    )
    @pytest.mark.parametrize(
        "values, min_val",
        [
            [(2, None), 1],
            [(pd.Timestamp("2015-02-02"), None), pd.Timestamp("2015-02-01")],
            [("b", None), "a"],
        ],
    )
    def test_failing_with_none(check_fn, values, min_val):
        """Validate the check works also on dataframes with None values"""
        check_none_failures(values, check_fn(min_val, ignore_na=False))


class TestLessThan:
    """Tests for Check.less_than"""

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.less_than, Check.lt])
    def test_argument_check(check_fn):
        """Test if None is accepted as boundary"""
        with pytest.raises(ValueError):
            check_fn(max_value=None)

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.less_than, Check.lt])
    @pytest.mark.parametrize(
        "values, max_value",
        [
            ((1, 2, 3), 4),
            ((-1, 2, 3), 4),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                pd.Timestamp("2015-02-04"),
            ),
            (("b", "c"), "d"),
        ],
    )
    def test_succeeding(check_fn, values, max_value):
        """Run checks which should succeed"""
        check_values(values, check_fn(max_value), True, {})

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.less_than, Check.lt])
    @pytest.mark.parametrize(
        "values, max_value, failure_cases",
        [
            ((1, 2, 3), 3, {3}),
            ((3, 2, 1), 3, {3}),
            ((1, 2, 3), 2, {3, 2}),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                pd.Timestamp("2015-02-02"),
                {pd.Timestamp("2015-02-02"), pd.Timestamp("2015-02-03")},
            ),
            (("b", "c"), "c", {"c"}),
        ],
    )
    def test_failing(check_fn, values, max_value, failure_cases):
        """Run checks which should fail"""
        check_values(values, check_fn(max_value), False, failure_cases)
        check_raise_error_or_warning(values, check_fn(max_value))

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.less_than, Check.lt])
    @pytest.mark.parametrize(
        "values, max_value",
        [
            [(2, None), 3],
            [(pd.Timestamp("2015-02-02"), None), pd.Timestamp("2015-02-03")],
            [("b", None), "c"],
        ],
    )
    def test_failing_with_none(check_fn, values, max_value):
        """Validate the check works also on dataframes with None values"""
        check_none_failures(values, check_fn(max_value, ignore_na=False))


class TestLessThanOrEqualTo:
    """Tests for Check.less_than_or_equal_to"""

    @staticmethod
    @pytest.mark.parametrize(
        "check_fn", [Check.less_than_or_equal_to, Check.le]
    )
    def test_argument_check(check_fn):
        """Test if None is accepted as boundary"""
        with pytest.raises(ValueError):
            check_fn(max_value=None)

    @staticmethod
    @pytest.mark.parametrize(
        "check_fn", [Check.less_than_or_equal_to, Check.le]
    )
    @pytest.mark.parametrize(
        "values, max_value",
        [
            ((1, 2, 3), 3),
            ((-1, 2, 3), 3),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                pd.Timestamp("2015-02-03"),
            ),
            (("b", "a"), "b"),
        ],
    )
    def test_succeeding(check_fn, values, max_value):
        """Run checks which should succeed"""
        check_values(values, check_fn(max_value), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "check_fn", [Check.less_than_or_equal_to, Check.le]
    )
    @pytest.mark.parametrize(
        "values, max_value, failure_cases",
        [
            ((1, 2, 3), 2, {3}),
            ((3, 2, 1), 2, {3}),
            ((1, 2, 3), 1, {2, 3}),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                pd.Timestamp("2015-02-02"),
                {pd.Timestamp("2015-02-03")},
            ),
            (("b", "c"), "b", {"c"}),
        ],
    )
    def test_failing(check_fn, values, max_value, failure_cases):
        """Run checks which should fail"""
        check_values(values, check_fn(max_value), False, failure_cases)
        check_raise_error_or_warning(values, check_fn(max_value))

    @staticmethod
    @pytest.mark.parametrize(
        "check_fn", [Check.less_than_or_equal_to, Check.le]
    )
    @pytest.mark.parametrize(
        "values, max_value",
        [
            [(2, None), 2],
            [(pd.Timestamp("2015-02-02"), None), pd.Timestamp("2015-02-02")],
            [("b", None), "b"],
        ],
    )
    def test_failing_with_none(check_fn, values, max_value):
        """Validate the check works also on dataframes with None values"""
        check_none_failures(values, check_fn(max_value, ignore_na=False))


class TestStrLengthArguments:
    """Tests for Check.str_length argument validation"""

    @staticmethod
    @pytest.mark.parametrize("args", [(3, 1), (5, 0)])
    def test_reversed_bounds_are_rejected(args):
        """A max below the min can never match, so refuse it at construction.

        Without this the check builds and then fails every string, which
        reads as a data problem rather than a transposed argument pair.
        """
        with pytest.raises(ValueError, match="empty interval"):
            Check.str_length(*args)

    @staticmethod
    @pytest.mark.parametrize(
        "args, kwargs",
        [
            ((1, 5), {}),
            ((2, 2), {}),
            ((5,), {}),
            ((), {"min_value": 2}),
            ((), {"max_value": 2}),
        ],
    )
    def test_valid_bounds_still_build(args, kwargs):
        """The guard must not catch any form that was already accepted."""
        assert Check.str_length(*args, **kwargs) is not None

    @staticmethod
    @pytest.mark.parametrize(
        "args, kwargs",
        [
            ((3,), {"min_value": 5}),
            ((1, 4), {"max_value": 10}),
            ((), {"exact_value": 3, "max_value": 2}),
            ((), {"exact_value": 3, "min_value": 1}),
        ],
    )
    def test_conflicting_length_arguments_are_rejected(args, kwargs):
        """Lengths given twice must not be silently dropped.

        Previously positional arguments overwrote the keywords, and
        exact_value made min_value/max_value disappear, so the check that
        ran was not the one the user wrote.
        """
        with pytest.raises(ValueError):
            Check.str_length(*args, **kwargs)

    @staticmethod
    def test_matches_the_in_range_message():
        """The same mistake reports the same way in both checks."""
        with pytest.raises(ValueError) as str_length_error:
            Check.str_length(3, 1)
        with pytest.raises(ValueError) as in_range_error:
            Check.in_range(3, 1)
        assert str(str_length_error.value) == str(in_range_error.value)


class TestInRange:
    """Tests for Check.in_range"""

    @staticmethod
    @pytest.mark.parametrize(
        "args",
        [(None, 1), (1, None), (2, 1), (1, 1, False), (1, 1, True, False)],
    )
    def test_argument_check(args):
        """Test invalid arguments"""
        with pytest.raises(ValueError):
            Check.in_range(*args)

    @staticmethod
    def test_positional_and_keyword_args():
        """Test that positional and keyword arguments produce equivalent checks."""
        # Test with positional args
        check_positional = Check.in_range(0, 1)
        check_keyword = Check.in_range(min_value=0, max_value=1)

        series = pd.Series([0, 0.5, 1])
        assert check_positional(series).check_passed
        assert check_keyword(series).check_passed

        # Both should fail on the same invalid data
        invalid_series = pd.Series([0, 0.5, 2])
        assert not check_positional(invalid_series).check_passed
        assert not check_keyword(invalid_series).check_passed

    @staticmethod
    def test_mixed_positional_and_keyword_args():
        """Test mixing positional and keyword arguments."""
        # Min value as positional, max value as keyword should also work
        # by first setting min via positional, then using keyword for include options
        check = Check.in_range(0, 10, include_min=True, include_max=False)
        series = pd.Series([0, 5, 9])
        assert check(series).check_passed

        # 10 should fail since include_max=False
        invalid_series = pd.Series([0, 5, 10])
        assert not check(invalid_series).check_passed

    @staticmethod
    @pytest.mark.parametrize(
        "values, check_args",
        [
            ((1, 2, 3), (0, 4)),
            ((1, 2, 3), (0, 4, False, False)),
            ((1, 2, 3), (1, 3)),
            ((-1, 2, 3), (-1, 3)),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-03")),
            ),
            (("b", "c"), ("b", "c")),
            (("b", "c"), ("a", "d", False, False)),
        ],
    )
    def test_succeeding(values, check_args):
        """Run checks which should succeed"""
        check_values(values, Check.in_range(*check_args), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "values, check_args, failure_cases",
        [
            ((1, 2, 3), (0, 2), {3}),
            ((1, 2, 3), (2, 3), {1}),
            ((1, 2, 3), (1, 3, True, False), {3}),
            ((1, 2, 3), (1, 3, False, True), {1}),
            ((-1, 2, 3), (-1, 3, False), {-1}),
            (
                (
                    pd.Timestamp("2015-02-01"),
                    pd.Timestamp("2015-02-02"),
                    pd.Timestamp("2015-02-03"),
                ),
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-02")),
                {pd.Timestamp("2015-02-03")},
            ),
            (("a", "c"), ("b", "c"), {"a"}),
            (("b", "c"), ("b", "c", False, True), {"b"}),
            (("b", "c"), ("b", "c", True, False), {"c"}),
        ],
    )
    def test_failing(values, check_args, failure_cases):
        """Run checks which should fail"""
        check_values(values, Check.in_range(*check_args), False, failure_cases)
        check_raise_error_or_warning(values, Check.in_range(*check_args))

    @staticmethod
    @pytest.mark.parametrize(
        "values, check_args",
        [
            [(2, None), (0, 4)],
            [
                (pd.Timestamp("2015-02-02"), None),
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-03")),
            ],
            [("b", None), ("a", "c")],
        ],
    )
    def test_failing_with_none(values, check_args):
        """Validate the check works also on dataframes with None values"""
        check_none_failures(
            values, Check.in_range(*check_args, ignore_na=False)
        )


class TestEqualTo:
    """Tests for Check.equal_to"""

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.equal_to, Check.eq])
    @pytest.mark.parametrize(
        "series_values, value",
        [
            ((1, 1), 1),
            ((-1, -1, -1), -1),
            (
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-01")),
                pd.Timestamp("2015-02-01"),
            ),
            (("foo", "foo"), "foo"),
        ],
    )
    def test_succeeding(check_fn, series_values, value):
        """Run checks which should succeed"""
        check_values(series_values, check_fn(value), True, {})

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.equal_to, Check.eq])
    @pytest.mark.parametrize(
        "values, value, failure_cases",
        [
            ((1, 2), 1, {2}),
            ((-1, -2, 3), -1, {-2, 3}),
            (
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-02")),
                pd.Timestamp("2015-02-01"),
                {pd.Timestamp("2015-02-02")},
            ),
            (("foo", "bar"), "foo", {"bar"}),
        ],
    )
    def test_failing(check_fn, values, value, failure_cases):
        """Run checks which should fail"""
        check_values(values, check_fn(value), False, failure_cases)
        check_raise_error_or_warning(values, check_fn(value))

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.equal_to, Check.eq])
    @pytest.mark.parametrize(
        "series_values, value",
        [
            [(1, None), 1],
            [(-1, None, -1), -1],
            [(pd.Timestamp("2015-02-01"), None), pd.Timestamp("2015-02-01")],
            [("foo", None), "foo"],
        ],
    )
    def test_failing_with_none(check_fn, series_values, value):
        """Validate the check works also on dataframes with None values"""
        check_none_failures(series_values, check_fn(value, ignore_na=False))


class TestNotEqualTo:
    """Tests for Check.not_equal_to"""

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.not_equal_to, Check.ne])
    @pytest.mark.parametrize(
        "series_values, value",
        [
            ((1, 1), 2),
            ((-1, -1, -1), -2),
            (
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-01")),
                pd.Timestamp("2015-02-02"),
            ),
            (("foo", "foo"), "bar"),
        ],
    )
    def test_succeeding(check_fn, series_values, value):
        """Run checks which should succeed"""
        check_values(series_values, check_fn(value), True, {})

    @staticmethod
    @pytest.mark.parametrize("check_fn", [Check.not_equal_to, Check.ne])
    @pytest.mark.parametrize(
        "values, value, failure_cases",
        [
            ((1, 2), 1, {1}),
            ((-1, -2, 3), -1, {-1}),
            (
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-02")),
                pd.Timestamp("2015-02-01"),
                {pd.Timestamp("2015-02-01")},
            ),
            (("foo", "bar"), "foo", {"foo"}),
        ],
    )
    def test_failing(check_fn, values, value, failure_cases):
        """Run checks which should fail"""
        check_values(values, check_fn(value), False, failure_cases)
        check_raise_error_or_warning(values, check_fn(value))


class TestIsin:
    """Tests for Check.isin"""

    @staticmethod
    def test_no_argument_check():
        """Test that calling isin with no arguments raises ValueError"""
        with pytest.raises(ValueError):
            Check.isin()

    @staticmethod
    def test_positional_and_keyword_args():
        """Test that positional and keyword arguments produce equivalent checks."""
        # Test with list as positional arg
        check_positional = Check.isin([1, 2, 3])
        check_keyword = Check.isin(allowed_values=[1, 2, 3])

        series = pd.Series([1, 2, 3])
        assert check_positional(series).check_passed
        assert check_keyword(series).check_passed

        # Both should fail on the same invalid data
        invalid_series = pd.Series([1, 2, 4])
        assert not check_positional(invalid_series).check_passed
        assert not check_keyword(invalid_series).check_passed

    @staticmethod
    def test_tuple_as_allowed_values():
        """Test that tuples work as allowed values."""
        check = Check.isin((1, 2, 3))
        series = pd.Series([1, 2, 3])
        assert check(series).check_passed

        invalid_series = pd.Series([1, 2, 4])
        assert not check(invalid_series).check_passed

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, allowed",
        [
            ((1, 1), (1, 2, 3)),
            ((-1, -1, -1), {-2, -1}),
            ((-1, -1, -1), pd.Series((-2, -1))),
            (
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-01")),
                [pd.Timestamp("2015-02-01")],
            ),
            (("foo", "foo"), {"foo", "bar"}),
            (("f", "o"), "foobar"),
        ],
    )
    def test_succeeding(series_values, allowed):
        """Run checks which should succeed"""
        check_values(series_values, Check.isin(allowed), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "values, allowed, failure_cases",
        [
            ((1, 2), [2], {1}),
            ((-1, -2, 3), (-2, -3), {-1, 3}),
            ((-1, -2, 3), pd.Series((-2, 3)), {-1}),
            (
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-02")),
                {pd.Timestamp("2015-02-01")},
                {pd.Timestamp("2015-02-02")},
            ),
            (("foo", "bar"), {"foo"}, {"bar"}),
            (("foo", "f"), "foobar", {"foo"}),
        ],
    )
    def test_failing(values, allowed, failure_cases):
        """Run checks which should fail"""
        check_values(values, Check.isin(allowed), False, failure_cases)
        check_raise_error_or_warning(values, Check.isin(allowed))

    @staticmethod
    @pytest.mark.parametrize(
        "values, allowed",
        [
            [(2, None), {2}],
            [(pd.Timestamp("2015-02-02"), None), {pd.Timestamp("2015-02-02")}],
            [("b", None), {"b"}],
            [("f", None), "foo"],
        ],
    )
    def test_failing_with_none(values, allowed):
        """Validate the check works also on dataframes with None values"""
        check_none_failures(values, Check.isin(allowed, ignore_na=False))

    @staticmethod
    def test_ignore_mutable_arg():
        """
        Check if a mutable argument passed by reference can be changed from
        outside
        """
        series_values = (1, 1)
        df = pd.DataFrame({"allowed": (1, 2)})
        check = Check.isin(df["allowed"])
        # Up to here the test should succeed
        check_values(series_values, check, True, {})
        # When the Series with the allowed values is changed it should still
        # succeed
        df["allowed"] = 2
        check_values(series_values, check, True, {})


class TestNotin:
    """Tests for Check.notin"""

    @staticmethod
    def test_no_argument_check():
        """Test that calling notin with no arguments raises ValueError"""
        with pytest.raises(ValueError):
            Check.notin()

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, forbidden",
        [
            ((1, 1), (2, 3)),
            ((-1, -1, -1), {-2, 1}),
            ((-1, -1, -1), pd.Series((-2, 1))),
            (
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-01")),
                [pd.Timestamp("2015-02-02")],
            ),
            (("foo", "foo"), {"foobar", "bar"}),
            (("f", "o"), "bar"),
        ],
    )
    def test_succeeding(series_values, forbidden):
        """Run checks which should succeed"""
        check_values(series_values, Check.notin(forbidden), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, forbidden, failure_cases",
        [
            ((1, 2), [2], {2}),
            ((-1, -2, 3), (-2, -3), {-2}),
            ((-1, -2, 3), pd.Series((-2, 3)), {-2, 3}),
            (
                (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-02-02")),
                {pd.Timestamp("2015-02-01")},
                {pd.Timestamp("2015-02-01")},
            ),
            (("foo", "bar"), {"foo"}, {"foo"}),
            (("foo", "f"), "foobar", {"f"}),
        ],
    )
    def test_failing(series_values, forbidden, failure_cases):
        """Run checks which should fail"""
        check_values(
            series_values, Check.notin(forbidden), False, failure_cases
        )
        check_raise_error_or_warning(series_values, Check.notin(forbidden))

    @staticmethod
    def test_ignore_mutable_arg():
        """
        Check if a mutable argument passed by reference can be changed from
        outside
        """
        series_values = (1, 1)
        df = pd.DataFrame({"forbidden": (0, 2)})
        check = Check.notin(df["forbidden"])
        # Up to here the test should succeed
        check_values(series_values, check, True, {})
        # When the Series with the allowed values is changed it should still
        # succeed
        df["forbidden"] = 1
        check_values(series_values, check, True, {})


class TestStrMatches:
    """Tests for Check.str_matches"""

    @staticmethod
    @pytest.mark.parametrize("pattern", [(1,), (None,)])
    def test_argument_check(pattern):
        """Test invalid arguments"""
        with pytest.raises(ValueError):
            Check.str_matches(pattern)

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern",
        [
            (("foo", "fooo"), r"fo"),  # Plain string as pattern
            (("foo", "bar"), r"[a-z]+"),  # Character sets
            (("24.55", "24"), r"(\d+)\.?(\d+)?"),  # Groups and quantifiers
            (("abcdef", "abcccdef"), r"abc+(?=def)"),  # Lookahead
        ],
    )
    def test_succeeding(series_values, pattern):
        """Run checks which should succeed"""
        check_values(series_values, Check.str_matches(pattern), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern, failure_cases",
        [
            (("foo", "_foo"), r"fo", ("_foo",)),
            (("foo", "bar", "lamp"), r"[a-k]+", ("lamp",)),
            (("24.55", "24.5.6"), r"(\d+)\.?(\d+)?$", ("24.5.6",)),
        ],
    )
    def test_failing(series_values, pattern, failure_cases):
        """Run checks which should fail"""
        check_values(
            series_values, Check.str_matches(pattern), False, failure_cases
        )
        check_raise_error_or_warning(series_values, Check.str_matches(pattern))

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern",
        [
            (("foo", None, "fooo"), r"fo"),
            (("foo", "bar", None), r"[a-z]+"),
        ],
    )
    def test_failing_with_none(series_values, pattern):
        """Validate the check works also on dataframes with None values"""
        check_none_failures(
            series_values, Check.str_matches(pattern, ignore_na=False)
        )


class TestStrContains:
    """Tests for Check.str_contains"""

    @staticmethod
    @pytest.mark.parametrize("pattern", [(1,), (None,)])
    def test_argument_check(pattern):
        """Test invalid arguments"""
        with pytest.raises(ValueError):
            Check.str_contains(pattern)

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern",
        [
            (("foo", "fooo", "barfoo"), r"fo"),  # Plain string as pattern
            (("foo", "bar", "5abc"), r"[a-z]+"),  # Character sets
            (("24.55", "24", "-24.55-"), r"\d+\.?\d+?"),  # Quantifiers
            (("abcdef", "abcccdef", "-abcdef-"), r"abc+(?=def)"),  # Lookahead
        ],
    )
    def test_succeeding(series_values, pattern):
        """Run checks which should succeed"""
        check_values(series_values, Check.str_contains(pattern), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern, failure_cases",
        [
            (("foo", "_foo", "f-o"), r"fo", ("f-o",)),
            (("foo", "xyz", "lamp"), r"[a-k]+", ("xyz",)),
            (("24.55", "24.5.6"), r"^\d+\.?\d+?$", ("24.5.6",)),
        ],
    )
    def test_failing(series_values, pattern, failure_cases):
        """Run checks which should fail"""
        check_values(
            series_values, Check.str_contains(pattern), False, failure_cases
        )
        check_raise_error_or_warning(
            series_values, Check.str_contains(pattern)
        )

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern",
        [((None, "fooo"), r"fo"), (("foo", None, "5abc"), r"[a-z]+")],
    )
    def test_failing_with_none(series_values, pattern):
        """Validate the check works also on dataframes with None values"""
        check_none_failures(
            series_values, Check.str_contains(pattern, ignore_na=False)
        )


class TestStrStartsWith:
    """Tests for Check.str_startswith"""

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern",
        [
            (("abc", "abcdef"), "ab"),
            # Ensure regex patterns are ignored
            ((r"$a\dbc", r"$a\dbcdef"), r"$a\d"),
        ],
    )
    def test_succeeding(series_values, pattern):
        """Run checks which should succeed"""
        check_values(series_values, Check.str_startswith(pattern), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern, failure_cases",
        [
            (("abc", "abcdef", " abc"), "ab", {" abc"}),
            ((r"abc def", r"def abc"), "def", {"abc def"}),
        ],
    )
    def test_failing(series_values, pattern, failure_cases):
        """Run checks which should fail"""
        check_values(
            series_values, Check.str_startswith(pattern), False, failure_cases
        )
        check_raise_error_or_warning(
            series_values, Check.str_startswith(pattern)
        )

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern",
        [
            ((None, "abc", "abcdef"), "ab"),
        ],
    )
    def test_failing_with_none(series_values, pattern):
        """Run checks which should succeed"""
        check_none_failures(
            series_values, Check.str_startswith(pattern, ignore_na=False)
        )


class TestStrEndsWith:
    """Tests for Check.str_endswith"""

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern",
        [
            (("abc", "defabc"), "bc"),
            # Ensure regex patterns are ignored
            ((r"bc^a\d", r"abc^a\d"), r"^a\d"),
        ],
    )
    def test_succeeding(series_values, pattern):
        """Run checks which should succeed"""
        check_values(series_values, Check.str_endswith(pattern), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern, failure_cases",
        [
            (("abc", "abcdef", " abc"), "bc", {"abcdef"}),
            (("abc", "abc "), "bc", {"abc "}),
            ((r"abc def", r"def abc"), "def", {"def abc"}),
        ],
    )
    def test_failing(series_values, pattern, failure_cases):
        """Run checks which should fail"""
        check_values(
            series_values, Check.str_endswith(pattern), False, failure_cases
        )
        check_raise_error_or_warning(
            series_values, Check.str_endswith(pattern)
        )

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, pattern",
        [
            ((None, "abc", "defabc"), "bc"),
        ],
    )
    def test_failing_with_none(series_values, pattern):
        """Run checks which should succeed"""
        check_none_failures(
            series_values, Check.str_endswith(pattern, ignore_na=False)
        )


class TestStrLength:
    """Tests for Check.str_length"""

    @staticmethod
    def test_argument_check():
        """Test if at least one argument is enforced"""
        with pytest.raises(ValueError):
            Check.str_length()

    @staticmethod
    def test_too_many_args():
        """Test that too many positional args raises error"""
        with pytest.raises(ValueError, match="at most 2 positional arguments"):
            Check.str_length(1, 2, 3)

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, min_len, max_len",
        [
            (("abc", "defabc"), 1, 6),
            (("abc", "defabc"), None, 6),
            (("abc", "defabc"), 1, None),
        ],
    )
    def test_succeeding(series_values, min_len, max_len):
        """Run checks which should succeed"""
        check_values(
            series_values, Check.str_length(min_len, max_len), True, {}
        )

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, exact_len",
        [
            (("abc", "def"), 3),  # exact length with single positional arg
            (("ab", "cd"), 2),
        ],
    )
    def test_exact_length_succeeding(series_values, exact_len):
        """Test exact length matching with single positional arg"""
        check_values(series_values, Check.str_length(exact_len), True, {})

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, exact_len, failure_cases",
        [
            (("abc", "defabc"), 3, {"defabc"}),  # "defabc" is 6 chars
            (("ab", "abc"), 2, {"abc"}),
        ],
    )
    def test_exact_length_failing(series_values, exact_len, failure_cases):
        """Test exact length matching failures"""
        check_values(
            series_values, Check.str_length(exact_len), False, failure_cases
        )
        check_raise_error_or_warning(
            series_values, Check.str_length(exact_len)
        )

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, min_len, max_len, failure_cases",
        [
            (("abc", "defabc"), 1, 5, {"defabc"}),
            (("abc", "defabc"), None, 5, {"defabc"}),
            (("abc", "defabc"), 4, None, {"abc"}),
        ],
    )
    def test_failing(series_values, min_len, max_len, failure_cases):
        """Run checks which should fail"""
        check_values(
            series_values,
            Check.str_length(min_len, max_len),
            False,
            failure_cases,
        )
        check_raise_error_or_warning(
            series_values, Check.str_length(min_len, max_len)
        )

    @staticmethod
    @pytest.mark.parametrize(
        "series_values, min_len, max_len",
        [
            ((None, "defabc"), 1, 6),
            ((None, "defabc"), None, 6),
            ((None, "defabc"), 1, None),
        ],
    )
    def test_failing_with_none(series_values, min_len, max_len):
        """Run checks which should succeed"""
        check_none_failures(
            series_values, Check.str_length(min_len, max_len, ignore_na=False)
        )


@pytest.mark.parametrize(
    "series_values, check_arg, passes, failure_cases",
    [
        # check passes
        [["a", "b", "c"] * 10, ["a", "b", "c"], True, {}],
        [["a", "b", "c"] * 10, "abc", True, {}],
        [["a", "b", "c"] * 10, {"a", "b", "c"}, True, {}],
        [["a", "b", "c"] * 10, ("a", "b", "c"), True, {}],
        [[1, 2, 3] * 10, [1, 2, 3], True, {}],
        [[1.0, 2.0, 3.0] * 10, [1.0, 2.0, 3.0], True, {}],
        # check fails
        [["a", "b", "c"] * 10, ["a", "b"], False, {}],
        [["a", "b", "c"] * 10, ["a", "b", "c", "d"], False, {}],
        [[1, 2, 3] * 10, [1, 2], False, {}],
        [[1, 2, 3] * 10, [1, 2, 3, 4], False, {}],
        [[1.0, 2.0, 3.0] * 10, [1.0, 2.0], False, {}],
        [[1.0, 2.0, 3.0] * 10, [1.0, 2.0, 3.0, 4.0], False, {}],
    ],
)
def test_unique_values_eq(series_values, check_arg, passes, failure_cases):
    """Test that unique_values_eq works as expected."""
    check_values(
        pd.Series(series_values),
        Check.unique_values_eq(check_arg),
        passes,
        failure_cases,
    )


@pytest.mark.parametrize("values", [1, 1.0])
def test_unique_values_eq_raise_error(values):
    """Test that unique_values_eq raises an error arg is not iterable."""
    with pytest.raises((TypeError, ValueError)):
        Check.unique_values_eq(values)


def test_check_pickling(tmp_path):
    """Test that built-in checks can be pickled/unpickled correctly."""
    check = Check.gt(0)
    valid_data = pd.Series([1, 2, 3])
    invalid_data = valid_data * -1

    fp = tmp_path / "check.pickle"
    with fp.open("wb") as f:
        pickle.dump(check, f)

    with fp.open("rb") as f:
        loaded_check = pickle.load(f)

    assert check == loaded_check
    assert check(valid_data).check_passed
    assert loaded_check(valid_data).check_passed
    assert not check(invalid_data).check_passed
    assert not loaded_check(invalid_data).check_passed


class TestTimeOrderedChecks:
    """Tests for Check.is_sorted and Check.max_gap"""

    readings = pd.to_datetime(
        [
            "2025-06-01 00:00",
            "2025-06-01 00:05",
            "2025-06-01 00:10",
            "2025-06-01 00:40",
            "2025-06-01 00:45",
        ]
    )

    @staticmethod
    @pytest.mark.parametrize(
        "values, kwargs",
        [
            ([1, 2, 2, 3], {}),
            ([1, 2, 3], {"strict": True}),
            ([3, 2, 2, 1], {"ascending": False}),
            ([1.0, None, 2.0, None, 5.0], {"strict": True}),
            ([], {}),
        ],
    )
    def test_is_sorted_passes(values, kwargs):
        """Ordered data pass, and nulls are skipped rather than compared."""
        SeriesSchema(checks=Check.is_sorted(**kwargs), nullable=True).validate(
            pd.Series(values, dtype="float64")
        )

    @staticmethod
    @pytest.mark.parametrize(
        "values, kwargs, failure_case",
        [
            ([1, 3, 2, 4], {}, 2),
            ([1, 2, 2, 3], {"strict": True}, 2),
            ([3, 1, 2], {"ascending": False}, 2),
            ([1.0, None, 0.5], {}, 0.5),
        ],
    )
    def test_is_sorted_fails(values, kwargs, failure_case):
        """The value that breaks the order is reported as the failure case."""
        with pytest.raises(SchemaError) as exc:
            SeriesSchema(
                checks=Check.is_sorted(**kwargs), nullable=True
            ).validate(pd.Series(values, dtype="float64"))
        assert exc.value.failure_cases["failure_case"].tolist() == [
            failure_case
        ]

    def test_max_gap_reports_first_reading_after_gap(self):
        """A 30-minute dropout in 5-minute data fails at the reading after it."""
        schema = SeriesSchema(checks=Check.max_gap("15min"))
        with pytest.raises(SchemaError) as exc:
            schema.validate(pd.Series(self.readings))
        assert exc.value.failure_cases["failure_case"].tolist() == [
            self.readings[3]
        ]
        SeriesSchema(checks=Check.max_gap(pd.Timedelta("1h"))).validate(
            pd.Series(self.readings)
        )

    @staticmethod
    def test_max_gap_numeric_and_nulls():
        """Numeric gaps work, and nulls are skipped when measuring gaps."""
        schema = SeriesSchema(checks=Check.max_gap(2), nullable=True)
        schema.validate(pd.Series([1.0, None, 3.0, 4.0]))
        with pytest.raises(SchemaError):
            schema.validate(pd.Series([1.0, 2.0, 5.0]))

    @staticmethod
    @pytest.mark.parametrize(
        "gap, match",
        [
            (None, "gap must not be None"),
            (-1, "gap must not be negative"),
            (pd.Timedelta("-5min"), "gap must not be negative"),
            ("-15min", "gap must not be negative"),
            (np.int64(-1), "gap must not be negative"),
            (-(10**400), "gap must not be negative"),
            (np.float64(-0.5), "gap must not be negative"),
            (np.timedelta64(-5, "m"), "gap must not be negative"),
            (float("nan"), "gap must not be NaN"),
            ("NaT", "gap must not be missing"),
            ("fifteen minutes", "gap must be a number or a timedelta"),
        ],
    )
    def test_max_gap_rejects_invalid_gap(gap, match):
        """A missing, NaN, negative, or unparseable gap is a usage error,
        not a check that passes or fails every value."""
        with pytest.raises(ValueError, match=match):
            Check.max_gap(gap)

    @staticmethod
    @pytest.mark.parametrize("dtype", ["int64", "Int64"])
    def test_is_sorted_keeps_integer_precision(dtype):
        """Large integers are compared exactly, not as floats."""
        data = pd.Series([2**53, 2**53 + 1], dtype=dtype)
        assert Check.is_sorted(strict=True)(data).check_passed
        assert not Check.is_sorted()(data.iloc[::-1]).check_passed

    @staticmethod
    @pytest.mark.parametrize(
        "values, dtype, gap, expected",
        [
            # beyond float64 precision: the difference is 1, not 0
            ([2**53, 2**53 + 1], "int64", 0, [True, False]),
            ([2**53, 2**53 + 1], "int64", 1, [True, True]),
            ([2**64 - 2, 2**64 - 1], "uint64", 0, [True, False]),
            # differences that overflow fixed-width subtraction
            ([0, 2**64 - 1], "uint64", 2**63, [True, False]),
            ([-(2**63), 2**63 - 1], "int64", 1, [True, False]),
            ([-(2**63), 2**63 - 1], "int64", 2**64 - 1, [True, True]),
            ([-128, 127], "int8", 254, [True, False]),
            ([-128, 127], "int8", 255, [True, True]),
            # a fractional gap on integer data
            ([1, 2, 4], "int64", 1.9, [True, True, False]),
        ],
    )
    def test_max_gap_integer_arithmetic_is_exact(values, dtype, gap, expected):
        """Integer gaps are computed without float conversion or overflow."""
        result = Check.max_gap(gap)(pd.Series(values, dtype=dtype))
        assert result.check_output.tolist() == expected

    @staticmethod
    @pytest.mark.parametrize("fmt", [None, "yaml", "json"])
    @pytest.mark.parametrize(
        "values, dtype, gap, expected",
        [
            # integer thresholds beyond float64 precision stay exact
            ([0, 2**53 + 1], "int64", np.uint64(2**53 + 1), [True, True]),
            ([0, 2**53 + 2], "int64", np.uint64(2**53 + 1), [True, False]),
            ([0, 2**53 + 1], "int64", np.int64(2**53 + 1), [True, True]),
            ([0, 2**64 - 2], "uint64", np.uint64(2**64 - 3), [True, False]),
            # integer thresholds beyond the float64 range
            ([-(2**63), 2**63 - 1], "int64", 10**400, [True, True]),
            ([0.0, 1e308, np.inf], "float64", 10**400, [True, True, False]),
            # other real thresholds are stored and evaluated as floats
            (
                [1, 2, 4],
                "int64",
                fractions.Fraction(3, 2),
                [True, True, False],
            ),
            ([0.0, 0.5, 2.0], "float64", np.float32(0.5), [True, True, False]),
        ],
    )
    def test_max_gap_large_integer_thresholds(
        values, dtype, gap, expected, fmt
    ):
        """Large integer thresholds are compared exactly, with the same
        result before and after a yaml or json round trip."""
        schema = DataFrameSchema({"x": Column(dtype, Check.max_gap(gap))})
        if fmt == "yaml":
            schema = DataFrameSchema.from_yaml(schema.to_yaml())
        elif fmt == "json":
            schema = DataFrameSchema.from_json(schema.to_json())
        check = schema.columns["x"].checks[0]
        result = check(pd.Series(values, dtype=dtype))
        assert result.check_output.tolist() == expected

    @staticmethod
    def test_max_gap_nullable_integer_overflow_and_failure_row():
        """The value after an overflowing gap fails, and nulls are skipped."""
        data = pd.Series([-(2**63), None, 2**63 - 1], dtype="Int64")
        schema = SeriesSchema("Int64", checks=Check.max_gap(1), nullable=True)
        with pytest.raises(SchemaError) as exc:
            schema.validate(data)
        assert exc.value.failure_cases["index"].tolist() == [2]

    @staticmethod
    def test_max_gap_rejects_threshold_beyond_float_range():
        """A non-integer threshold too large for a float is a usage error."""
        with pytest.raises(ValueError, match="gap is too large"):
            Check.max_gap(fractions.Fraction(10**400, 3))

    @staticmethod
    @pytest.mark.parametrize(
        "gap",
        [
            fractions.Fraction(-1, 10**400),
            fractions.Fraction(-(10**400), 3),
        ],
    )
    def test_max_gap_rejects_negative_fraction_beyond_float_range(gap):
        """A negative fraction is rejected even when it would round to -0.0
        or overflow as a float."""
        with pytest.raises(ValueError, match="gap must not be negative"):
            Check.max_gap(gap)

    @staticmethod
    def test_max_gap_infinite_threshold_on_integer_data():
        """An infinite threshold never fails integer data."""
        data = pd.Series([-(2**63), 2**63 - 1], dtype="int64")
        result = Check.max_gap(float("inf"))(data)
        assert result.check_output.tolist() == [True, True]

    @staticmethod
    def test_dataframe_level_checks_apply_per_column():
        """A dataframe-level check is evaluated for each column."""
        schema = DataFrameSchema(
            {"a": Column(int), "b": Column(int)},
            checks=[Check.is_sorted(), Check.max_gap(2)],
        )
        schema.validate(pd.DataFrame({"a": [1, 2, 3], "b": [0, 2, 4]}))
        with pytest.raises(SchemaError):
            schema.validate(pd.DataFrame({"a": [1, 2, 3], "b": [0, 5, 4]}))

    def test_checks_on_datetime_index(self):
        """Both checks can be attached to a DatetimeIndex."""
        schema = DataFrameSchema(
            {"do_mg_l": Column(float)},
            index=Index(
                "datetime64[ns]",
                checks=[Check.is_sorted(), Check.max_gap("15min")],
            ),
        )
        data = pd.DataFrame(
            {"do_mg_l": [5.1, 5.0, 4.9, 4.8, 4.7]}, index=self.readings
        )
        with pytest.raises(SchemaErrors) as exc:
            schema.validate(data, lazy=True)
        failures = exc.value.failure_cases
        assert failures["check"].tolist() == ["max_gap(15min)"]
        assert failures["failure_case"].tolist() == [self.readings[3]]
        schema.validate(data.iloc[:3])

    @staticmethod
    @pytest.mark.parametrize("fmt", ["yaml", "json"])
    @pytest.mark.parametrize(
        "check, passes",
        [
            (Check.is_sorted(strict=True), True),
            (Check.max_gap("15min"), False),
            (Check.max_gap(pd.Timedelta("1h")), True),
            (Check.max_gap(datetime.timedelta(minutes=15)), False),
            (Check.max_gap(np.timedelta64(15, "m")), False),
        ],
    )
    def test_checks_survive_serialization(check, passes, fmt):
        """Schemas using these checks can be written to yaml or json and read
        back with the same behavior."""
        schema = DataFrameSchema({"t": Column(checks=check)})
        if fmt == "yaml":
            restored = DataFrameSchema.from_yaml(schema.to_yaml())
        else:
            restored = DataFrameSchema.from_json(schema.to_json())
        data = pd.DataFrame({"t": TestTimeOrderedChecks.readings})
        if passes:
            restored.validate(data)
        else:
            with pytest.raises(SchemaError):
                restored.validate(data)
