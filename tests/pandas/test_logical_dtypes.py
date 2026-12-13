"""Tests logical dtypes."""

from collections.abc import Iterable
from datetime import date, datetime
from decimal import Decimal
from typing import Any, cast
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

import pandera.pandas as pa
from pandera.backends.pandas.array import ArraySchemaBackend
from pandera.engines import pandas_engine
from pandera.errors import ParserError, SchemaErrorReason


@pa.dtypes.immutable
class SimpleDtype(pa.DataType):
    """Test data type."""

    def __str__(self) -> str:
        return "simple"


@pytest.mark.parametrize(
    "data, expected_datatype, expected_results",
    [
        (
            [
                Decimal("1"),
                Decimal("1.2"),
                Decimal(".3"),
                Decimal("12.3"),
                "foo.bar",
                None,
                pd.NA,
                np.nan,
            ],
            pandas_engine.Decimal(2, 1),
            [True, True, True, False, False, True, True, True],
        ),
        (
            [
                date(2022, 1, 1),
                datetime(2022, 1, 1),
                pd.Timestamp("20130101"),
                "foo.bar",
                None,
                pd.NA,
                np.nan,
                pd.NaT,
            ],
            pandas_engine.Date(),
            [True, False, False, False, True, True, True, True],
        ),
    ],
)
def test_logical_datatype_check(
    data,
    expected_datatype: pandas_engine.DataType,
    expected_results: list[bool],
):
    """Test decimal check."""
    data = pd.Series(data, dtype="object")  # type:ignore
    actual_datatype = pandas_engine.Engine.dtype(data.dtype)

    # wrong data type argument, should return all False
    assert not any(
        cast(Iterable[bool], expected_datatype.check(SimpleDtype(), data))
    )
    assert expected_datatype.check(SimpleDtype(), None) is False

    # No data container
    assert expected_datatype.check(actual_datatype, None) is True

    actual_results = expected_datatype.check(actual_datatype, data)
    assert list(expected_results) == list(cast(Iterable, actual_results))


@pytest.mark.parametrize(
    "data, expected_datatype, failure_cases",
    [
        (
            [Decimal("1.2"), Decimal("12.3")] * 100,
            pandas_engine.Decimal(2, 1),
            [Decimal("12.3")] * 100,
        ),
        (
            [Decimal("1.2"), None, pd.NA, np.nan] * 100,
            pandas_engine.Decimal(19, 5),
            [],
        ),
        (
            [
                date(2022, 1, 1),
                datetime(2022, 1, 2, 1, 1, 1),
                None,
                pd.NA,
                np.nan,
                pd.NaT,
            ]
            * 100,
            pandas_engine.Date(),
            [],
        ),
        (
            ["2022-01-01", "01/01/2022"] * 100,
            pandas_engine.Date(to_datetime_kwargs={"format": "%Y-%m-%d"}),
            ["01/01/2022"] * 100,
        ),
    ],
)
def test_logical_datatype_coerce(
    data,
    expected_datatype: pandas_engine.DataType,
    failure_cases: list[bool],
):
    """Test decimal coerce."""
    data = pd.Series(data)  # type:ignore
    failure_cases = pd.Series(failure_cases)

    if failure_cases.any():
        with pytest.raises(ParserError) as exc:
            expected_datatype.try_coerce(data)

        actual_failure_cases = pd.Series(
            exc.value.failure_cases["failure_case"].to_numpy()
        )
        assert_series_equal(
            failure_cases, actual_failure_cases, check_names=False
        )

        schema = pa.SeriesSchema(expected_datatype, coerce=True)
        try:
            schema.validate(data, lazy=True)
        except pa.errors.SchemaErrors as err:
            err_failure_cases = pd.Series(
                err.failure_cases.loc[
                    err.failure_cases["check"].str.contains("coerce"),
                    "failure_case",
                ].to_numpy()
            )
            assert_series_equal(
                failure_cases, err_failure_cases, check_names=False
            )

    else:
        coerced_data = expected_datatype.coerce(data)
        expected_datatype.check(
            pandas_engine.Engine.dtype(coerced_data.dtype), coerced_data
        )


@pytest.mark.parametrize(
    "data, datatype, expected_value",
    [
        (Decimal("1.2"), pandas_engine.Decimal(2, 1), Decimal("1.2")),
        ("1.2", pandas_engine.Decimal(2, 1), Decimal("1.2")),
        (1.2, pandas_engine.Decimal(2, 1), Decimal("1.2")),
        (1, pandas_engine.Decimal(2, 1), Decimal("1.0")),
        (1, pandas_engine.Decimal(), Decimal("1")),
        (pd.NA, pandas_engine.Decimal(2, 1), pd.NA),
        (None, pandas_engine.Decimal(2, 1), pd.NA),
        (np.nan, pandas_engine.Decimal(2, 1), pd.NA),
        (date(2022, 1, 1), pandas_engine.Date(), date(2022, 1, 1)),
        (
            "2022-01-01",
            pandas_engine.Date(to_datetime_kwargs={"format": "%Y-%m-%d"}),
            date(2022, 1, 1),
        ),
        (pd.NA, pandas_engine.Date(), pd.NaT),
        (None, pandas_engine.Date(), pd.NaT),
        (np.nan, pandas_engine.Date(), pd.NaT),
        (pd.NaT, pandas_engine.Date(), pd.NaT),
    ],
)
def test_logical_datatype_coerce_value(
    data,
    datatype: pandas_engine.DataType,
    expected_value: Any,
):
    """Test decimal coerce."""
    coerced_value = datatype.coerce_value(data)
    if pd.isna(expected_value):
        assert pd.isna(coerced_value)
    else:
        assert coerced_value == expected_value


@pytest.mark.parametrize(
    "value, datatype, expected",
    [
        # the sign is not a digit
        (Decimal("-12.34"), pandas_engine.Decimal(4, 2), True),
        (Decimal("-1"), pandas_engine.Decimal(1, 0), True),
        # the leading zero of a value below 1 is not a digit
        (Decimal("0.12"), pandas_engine.Decimal(2, 2), True),
        (Decimal("-0.12"), pandas_engine.Decimal(2, 2), True),
        # exponent notation: 0.0000001 has scale 7, 1E+2 is 100
        (Decimal("1E-7"), pandas_engine.Decimal(10, 2), False),
        (Decimal("1E-7"), pandas_engine.Decimal(10, 7), True),
        (Decimal("1E+2"), pandas_engine.Decimal(3, 0), True),
        (Decimal("1E+2"), pandas_engine.Decimal(2, 0), False),
        (Decimal("-123.45"), pandas_engine.Decimal(4, 2), False),
        (Decimal("Infinity"), pandas_engine.Decimal(28, 2), False),
    ],
)
def test_decimal_check_precision_and_scale(
    value: Decimal, datatype: pandas_engine.DataType, expected: bool
):
    """Test that the decimal check counts digits, not characters."""
    data = pd.Series([value], dtype="object")
    actual = datatype.check(pandas_engine.Engine.dtype(data.dtype), data)
    assert list(cast(Iterable, actual)) == [expected]


def test_decimal_coerced_negative_values_pass_check():
    """Test that negative values coerced to a decimal pass its dtype check."""
    schema = pa.DataFrameSchema(
        {"col": pa.Column(pa.Decimal(4, 2), coerce=True)}
    )
    validated = schema.validate(pd.DataFrame({"col": [-12.345, 1.5]}))
    assert validated["col"].tolist() == [Decimal("-12.34"), Decimal("1.50")]


@pytest.mark.parametrize("precision,scale", [(-1, None), (0, 0), (1, 2)])
def test_invalid_decimal_params(precision: int, scale: int):
    """Test invalid decimal params."""
    with pytest.raises(ValueError):
        pa.Decimal(precision, scale)


@pytest.mark.parametrize(
    "dtype, expected",
    [
        (pa.Decimal(), pandas_engine.Decimal()),
        (pa.Decimal(28, 2), pandas_engine.Decimal(28, 2)),
        (
            pa.Decimal(10, 4, rounding="ROUND_DOWN"),
            pandas_engine.Decimal(10, 4, rounding="ROUND_DOWN"),
        ),
    ],
)
def test_generic_decimal_to_pandas_engine(dtype, expected):
    """Test that a parametrized generic Decimal resolves to the pandas
    engine Decimal with the same parameters."""
    pandas_dtype = pandas_engine.Engine.dtype(dtype)
    assert isinstance(pandas_dtype, pandas_engine.Decimal)
    assert pandas_dtype == expected
    assert pandas_dtype.rounding == expected.rounding


def test_generic_decimal_schema_validation():
    """Test that schemas and models accept parametrized generic Decimals."""
    data = pd.DataFrame({"x": [Decimal("1.21"), Decimal("3.4")]})
    schema = pa.DataFrameSchema({"x": pa.Column(pa.Decimal(28, 2))})
    assert schema.validate(data).equals(data)

    class Model(pa.DataFrameModel):
        x: pa.typing.Series[pa.typing.Decimal] = pa.Field(
            dtype_kwargs={"precision": 28, "scale": 2}
        )

    assert Model.validate(data).equals(data)

    invalid = pd.DataFrame({"x": [Decimal("1.21"), Decimal("3.456")]})
    with pytest.raises(pa.errors.SchemaError, match="Decimal\\(28, 2\\)"):
        schema.validate(invalid)


@pytest.mark.parametrize(
    "value",
    [
        pd.Series([Decimal("1")]),
        pd.Series([Decimal("10")]),
        pd.Series([Decimal("100000")]),
    ],
)
def test_decimal_scale_zero(value):
    """Testing if a scale of 0 works."""
    check_type = pandas_engine.Decimal(28, 0)

    result = check_type.check(value.dtype, value)

    assert result.all()


@pytest.mark.parametrize(
    "value",
    [
        pd.Series([Decimal("1.1")]),
        pd.Series([Decimal("1.11")]),
        pd.Series(["1"]),
        pd.Series(["1.1"]),
        pd.Series([1]),
        pd.Series([1.1]),
    ],
)
def test_decimal_scale_zero_violations(value):
    """Make sure we get proper violations here.

    First half of regression test for #1008.
    """
    check_type = pandas_engine.Decimal(28, 0)

    result = check_type.check(value.dtype, value)

    assert not result.any()


def test_decimal_scale_zero_missing_violation():
    """Additional regression test for #1008: `Decimal.check` returned non-bool Series."""
    check_type = pandas_engine.Decimal(28, 0)
    value = pd.Series([1.1])

    result = check_type.check(value.dtype, value)

    assert result.dtype == bool


@pytest.mark.parametrize(
    "value",
    [
        pd.Series([Decimal("1")]),
        pd.Series([Decimal("1.1")]),
        pd.Series([Decimal("1.11")]),
        pd.Series(["1"]),
        pd.Series(["1.1"]),
        pd.Series([1]),
        pd.Series([1.1]),
    ],
)
def test_decimal_scale_zero_coercions(value):
    """Make sure coercions work.

    Other half of regression test for #1008.
    """
    check_type = pandas_engine.Decimal(28, 0)

    coerced = check_type.coerce(value)
    result = check_type.check(
        pandas_engine.Engine.dtype(coerced.dtype), coerced
    )

    assert result.all()


@pytest.mark.parametrize(
    "dtype, data",
    [
        (pandas_engine.Decimal(2, 1), [Decimal("1.2"), Decimal(".3")]),
        (pandas_engine.Date(), [date(2022, 1, 1), date(2022, 1, 2)]),
    ],
)
def test_logical_datatype_check_dtype_passes_without_failure_cases(
    dtype: pandas_engine.DataType, data: list[Any]
):
    """A passing element-wise dtype check builds no failure cases or
    message."""
    series = pd.Series(data, dtype="object", name="x")
    with mock.patch(
        "pandera.backends.pandas.array.reshape_failure_cases"
    ) as reshape_failure_cases:
        result = ArraySchemaBackend().check_dtype(
            series, pa.Column(dtype, name="x")
        )
    assert result.passed
    assert result.check == f"dtype('{dtype}')"
    assert result.failure_cases is None
    assert result.message is None
    reshape_failure_cases.assert_not_called()


def test_logical_datatype_check_dtype_failure_report():
    """A failing element-wise dtype check reports its failure cases."""
    data = pd.DataFrame(
        {"x": pd.Series([date(2022, 1, 1), "foo", 3], dtype="object")}
    )
    schema = pa.DataFrameSchema({"x": pa.Column(pandas_engine.Date())})

    with pytest.raises(pa.errors.SchemaError) as exc:
        schema.validate(data)
    assert exc.value.check == "dtype('date')"
    assert exc.value.reason_code == SchemaErrorReason.WRONG_DATATYPE
    assert str(exc.value) == (
        "expected series 'x' to have type date:\n"
        "failure cases:\n"
        "   index failure_case\n"
        "0      1          foo\n"
        "1      2            3"
    )
    assert exc.value.failure_cases.to_dict("list") == {
        "index": [1, 2],
        "failure_case": ["foo", 3],
    }

    with pytest.raises(pa.errors.SchemaErrors) as lazy_exc:
        schema.validate(data, lazy=True)
    failure_cases = lazy_exc.value.failure_cases
    assert failure_cases["check"].tolist() == ["dtype('date')"] * 2
    assert failure_cases["failure_case"].tolist() == ["foo", 3]
    assert failure_cases["index"].tolist() == [1, 2]
