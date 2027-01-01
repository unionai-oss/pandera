"""Tests for Polars schema inference."""

from typing import Any, cast

import polars as pl
import pytest

import pandera.polars as pa
from pandera.errors import SchemaError
from pandera.schema_inference.polars import (
    infer_dataframe_schema,
    infer_schema,
)


def test_infer_dataframe_schema_basic() -> None:
    """Infer a schema from a Polars DataFrame."""
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    schema = infer_dataframe_schema(df)
    assert isinstance(schema, pa.DataFrameSchema)
    assert schema.coerce is True
    assert set(schema.columns) == {"a", "b"}
    b_checks = schema.columns["b"].checks
    assert b_checks is not None
    assert any(c.name == "str_length" for c in b_checks)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64])
def test_infer_dataframe_schema_preserves_large_integer_bounds(
    dtype: type[pl.DataType],
) -> None:
    """Infer exact bounds for signed and unsigned integers."""
    lo, hi = 2**53 + 1, 2**53 + 3
    dtypes = {"a": dtype}
    df = pl.DataFrame({"a": [lo, hi]}, schema=dtypes)
    schema = infer_dataframe_schema(df)

    column_checks = schema.columns["a"].checks
    assert column_checks is not None
    checks = {check.name: check for check in column_checks}
    lower = checks["greater_than_or_equal_to"].statistics["min_value"]
    upper = checks["less_than_or_equal_to"].statistics["max_value"]
    assert type(lower) is int
    assert type(upper) is int
    assert (lower, upper) == (lo, hi)

    assert schema.validate(df).equals(df)
    with pytest.raises(SchemaError, match="greater_than_or_equal_to"):
        schema.validate(pl.DataFrame({"a": [lo - 1]}, schema=dtypes))
    with pytest.raises(SchemaError, match="less_than_or_equal_to"):
        schema.validate(pl.DataFrame({"a": [hi + 1]}, schema=dtypes))


def test_infer_schema_lazyframe() -> None:
    """LazyFrames are collected before inference."""
    lf = pl.LazyFrame({"a": [1, 2]})
    schema = infer_schema(lf)
    assert isinstance(schema, pa.DataFrameSchema)
    assert "a" in schema.columns


def test_infer_schema_type_error() -> None:
    """infer_schema rejects non-Polars objects."""
    with pytest.raises(TypeError, match="Expected polars"):
        infer_schema(cast(Any, 1))


def test_empty_dataframe() -> None:
    """Empty frame yields empty schema."""
    df = pl.DataFrame()
    schema = infer_dataframe_schema(df)
    assert isinstance(schema, pa.DataFrameSchema)
    assert schema.columns == {}


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_infer_schema_all_nan_float_column(
    dtype: type[pl.DataType],
) -> None:
    """All-NaN float columns are inferred as nullable with no bounds."""
    df = pl.DataFrame(
        {"a": pl.Series([float("nan"), float("nan")], dtype=dtype)}
    )
    schema = infer_schema(df)
    column = schema.columns["a"]
    assert column.nullable is True
    assert column.checks == []
    assert schema.validate(df).equals(df)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_infer_schema_null_and_nan_float_column(
    dtype: type[pl.DataType],
) -> None:
    """Float columns containing only null and NaN omit NaN bound checks."""
    df = pl.DataFrame({"a": pl.Series([None, float("nan")], dtype=dtype)})
    schema = infer_schema(df)
    column = schema.columns["a"]
    assert column.nullable is True
    assert column.checks == []
    assert schema.validate(df).equals(df)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_infer_schema_float_column_with_nan_is_nullable(
    dtype: type[pl.DataType],
) -> None:
    """Float columns with NaN values are inferred as nullable."""
    df = pl.DataFrame({"a": pl.Series([1.0, float("nan"), 3.0], dtype=dtype)})
    schema = infer_schema(df)
    column = schema.columns["a"]
    assert column.nullable is True
    checks = {check.name: check for check in column.checks}
    assert checks["greater_than_or_equal_to"].statistics["min_value"] == 1.0
    assert checks["less_than_or_equal_to"].statistics["max_value"] == 3.0
