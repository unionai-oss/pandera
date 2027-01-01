"""Tests for coercing whitespace-padded strings to numeric dtypes."""

from decimal import Decimal

import polars as pl
import pytest

import pandera.errors
from pandera.api.polars.types import PolarsData
from pandera.engines import polars_engine as pe


@pytest.mark.parametrize(
    "dtype",
    [
        pe.Int8(),
        pe.Int16(),
        pe.Int32(),
        pe.Int64(),
        pe.UInt8(),
        pe.UInt16(),
        pe.UInt32(),
        pe.UInt64(),
        pe.Float32(),
        pe.Float64(),
        pe.Decimal(precision=10, scale=2),
    ],
    ids=str,
)
@pytest.mark.parametrize("key", ["*", "a"])
def test_coerce_padded_string_to_numeric(dtype, key):
    """Surrounding whitespace is ignored, as it is in pandas."""
    lf = pl.LazyFrame({"a": [" 1", "2 ", "\t3\n", "4", None]})
    coerced = dtype.try_coerce(PolarsData(lf, key=key)).collect()
    assert coerced.schema["a"] == dtype.type
    assert coerced["a"].to_list() == [1, 2, 3, 4, None]


def test_coerce_padded_string_keeps_decimal_digits():
    """Padded strings are not parsed through a lossy float."""
    lf = pl.LazyFrame({"a": [" 12345678901234567.89 "]})
    coerced = pe.Decimal(precision=38, scale=2).try_coerce(lf).collect()
    assert coerced["a"].to_list() == [Decimal("12345678901234567.89")]


def test_coerce_padded_string_leaves_other_columns():
    """Only the coerced column is stripped."""
    lf = pl.LazyFrame({"a": [" 1"], "b": [" x "]})
    coerced = pe.Int64().try_coerce(PolarsData(lf, key="a")).collect()
    assert coerced.to_dict(as_series=False) == {"a": [1], "b": [" x "]}


@pytest.mark.parametrize(
    "dtype",
    [pe.Int64(), pe.Float64(), pe.Decimal(precision=10, scale=2)],
    ids=str,
)
def test_coerce_padded_string_failure_cases(dtype):
    """Only unparsable values are reported, with their original padding."""
    lf = pl.LazyFrame({"a": [" 1", " x ", "1 2", " "]})
    with pytest.raises(pandera.errors.ParserError) as exc_info:
        dtype.try_coerce(PolarsData(lf, key="a"))
    failure_cases = exc_info.value.failure_cases
    assert failure_cases["a"].to_list() == [" x ", "1 2", " "]
