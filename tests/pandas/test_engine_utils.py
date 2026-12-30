"""Unit tests for engine module utility functions."""

import datetime

import numpy as np
import pandas as pd
import pytest

from pandera.engines import pandas_engine, utils


@pytest.mark.parametrize(
    "data_container, data_type, expected_failure_cases",
    [
        [pd.Series(list("ab1cd3")), int, [False, False, True] * 2],
        [pd.Series(list("12345")), int, [True] * 5],
        [pd.Series([1, 2, "foo", "bar"]), float, [True, True, False, False]],
    ],
)
def test_numpy_pandas_coercible(
    data_container, data_type, expected_failure_cases
):
    """Test that the correct boolean Series outputs are returned."""
    assert (
        expected_failure_cases
        == utils.numpy_pandas_coercible(data_container, data_type).tolist()
    )


@pytest.mark.parametrize(
    "data_container, data_type, expected_coercible",
    [
        [
            pd.Series([1, pd.NA, "x"], dtype=object),
            "Int64",
            [True, True, False],
        ],
        [
            pd.Series([1, pd.NA, "x"], dtype=object),
            "UInt8",
            [True, True, False],
        ],
        [
            pd.Series([1.0, pd.NA, "x"], dtype=object),
            "Float64",
            [True, True, False],
        ],
        [
            pd.Series([True, pd.NA, "A"], dtype=object),
            "boolean",
            [True, True, False],
        ],
        # plain numpy dtypes still treat NA values as uncoercible
        [pd.Series([pd.NA], dtype=object), "int64", [False]],
    ],
)
def test_numpy_pandas_coercible_masked_nullable_na(
    data_container, data_type, expected_coercible
):
    """Test that NA values are coercible for masked nullable dtypes."""
    assert (
        expected_coercible
        == utils.numpy_pandas_coercible(data_container, data_type).tolist()
    )


@pytest.mark.parametrize(
    "data_container",
    [
        pd.Series([1, 2, 3, 4]),
        np.array([1, 2, 3, 4]),
        pd.DataFrame({0: [1, 2, 3, 4]}),
        np.array([[1], [2], [3], [4]]),
    ],
)
def test_numpy_pandas_coerce_failure_cases(data_container):
    """
    Test that different data container types can be checked for coerce failure
    cases.
    """
    failure_cases = utils.numpy_pandas_coerce_failure_cases(
        data_container, int
    )
    assert failure_cases is None


@pytest.mark.parametrize(
    "invalid_data_container, exception_type",
    [
        [1, TypeError],
        [5.1, TypeError],
        ["foobar", TypeError],
        [[1, 2, 3], TypeError],
        [{0: 1}, TypeError],
        # pylint: disable=too-many-function-args
        [np.array([1]).reshape(1, 1, 1), ValueError],
    ],
)
def test_numpy_pandas_coerce_failure_cases_exceptions(
    invalid_data_container, exception_type
):
    """
    Test exceptions of trying to get failure cases for invalid input types.
    """
    error_msg = {
        TypeError: "type of data_container .+ not understood",
        ValueError: "only numpy arrays of 1 or 2 dimensions are supported",
    }[exception_type]
    with pytest.raises(exception_type, match=error_msg):
        utils.numpy_pandas_coerce_failure_cases(invalid_data_container, int)


@pytest.mark.parametrize(
    "data_type",
    [
        pandas_engine.DateTime(),  # type: ignore[call-arg]
        pandas_engine.DateTime(tz="UTC"),  # type: ignore[call-arg]
        pandas_engine.DateTime(  # type: ignore[call-arg]
            to_datetime_kwargs={"dayfirst": True}
        ),
        pandas_engine.DateTime(  # type: ignore[call-arg]
            to_datetime_kwargs={"format": "%Y-%m-%d"}
        ),
        pandas_engine.Date(),
    ],
    ids=repr,
)
@pytest.mark.parametrize(
    "values",
    [
        ["2020-01-01", "invalid", None, np.nan, "2020-01-03"],
        # different formats
        ["2020-01-01", "02/01/2020", "Jan 3, 2020", "20200104"],
        ["13/01/2020", "01/13/2020", "31/02/2020"],
        # different timezones
        ["2020-01-01T00:00:00Z", "2020-01-01T00:00:00+02:00", "invalid"],
        # out of bounds in some versions of pandas, depending on the format
        ["20.10.2024", "04.12.1677", "09.04.2262", "01.01.0001", "-1"],
        # different types
        [pd.Timestamp("2020-01-01"), datetime.date(2020, 1, 2), 1, True, {}],
        ["invalid", "also invalid"],
        [],
    ],
    ids=str,
)
def test_datetime_coercible_matches_coerce_value(data_type, values):
    """Test that the result is the same as coercing the values one by one."""

    def coercible(value):
        try:
            data_type.coerce_value(value)
            return True
        except Exception:
            return False

    index = [0] * len(values)
    series = pd.Series(values, index=index, name="col", dtype=object)
    result = utils.numpy_pandas_coercible(series, data_type)

    assert result.to_list() == [coercible(value) for value in values]
    assert result.index.to_list() == index
    assert result.name == "col"


@pytest.mark.parametrize("dtype", [pandas_engine.DateTime, pandas_engine.Date])
def test_datetime_coercible_only_retries_unparsed_values(dtype, monkeypatch):
    """Test that values aren't parsed one by one if they are valid."""
    coerced = []
    coerce_value = dtype.coerce_value

    def spy(self, value):
        coerced.append(value)
        return coerce_value(self, value)

    monkeypatch.setattr(dtype, "coerce_value", spy)
    series = pd.Series(["2020-01-01"] * 100 + ["invalid"])
    failure_cases = utils.numpy_pandas_coerce_failure_cases(series, dtype())

    assert failure_cases["failure_case"].to_list() == ["invalid"]
    assert failure_cases["index"].to_list() == [100]
    assert coerced == ["invalid"]
