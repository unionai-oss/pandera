# pylint: disable=W0212
"""Unit tests for schema inference module."""

from typing import Union

import pandas as pd
import pytest

import pandera.pandas as pa
from pandera.errors import SchemaError
from pandera.schema_inference.pandas import (
    infer_dataframe_schema,
    infer_schema,
    infer_series_schema,
)


def _create_dataframe(
    multi_index: bool = False, nullable: bool = False
) -> pd.DataFrame:
    if multi_index:
        index = pd.MultiIndex.from_arrays(
            [[1, 1, 2], ["a", "b", "c"]],
            names=["int_index", "str_index"],
        )
    else:
        index = pd.Index([10, 11, 12], name="int_index")  # type: ignore

    df = pd.DataFrame(
        data={
            "int": [1, 2, 3],
            "float": [1.0, 2.0, 3.0],
            "boolean": [True, False, True],
            "string": ["a", "b", "c"],
            "datetime": pd.to_datetime(["20180101", "20180102", "20180103"]),
        },
        index=index,
    )

    if nullable:
        df.iloc[0, :] = None  # type: ignore

    return df


@pytest.mark.parametrize(
    "pandas_obj, expectation",
    [
        [pd.DataFrame({"col": [1, 2, 3]}), pa.DataFrameSchema],
        [pd.Series([1, 2, 3]), pa.SeriesSchema],
        # error cases
        [int, TypeError],
        [pd.Index([1, 2, 3]), TypeError],
        ["foobar", TypeError],
        [1, TypeError],
        [[1, 2, 3], TypeError],
        [{"key": "value"}, TypeError],
    ],
)
def test_infer_schema(
    pandas_obj,
    expectation: type[Union[pa.DataFrameSchema, pa.SeriesSchema, TypeError]],
) -> None:
    """Test that convenience function correctly infers dataframe or series."""
    if expectation is TypeError:
        with pytest.raises(TypeError, match="^pandas_obj type not recognized"):
            infer_schema(pandas_obj)
    else:
        assert isinstance(infer_schema(pandas_obj), expectation)


@pytest.mark.parametrize(
    "multi_index",
    [False, True],
)
def test_infer_dataframe_schema(multi_index: bool) -> None:
    """Test dataframe schema is correctly inferred."""
    dataframe = _create_dataframe(multi_index=multi_index)
    schema = infer_dataframe_schema(dataframe)
    assert isinstance(schema, pa.DataFrameSchema)

    if multi_index:
        assert isinstance(schema.index, pa.MultiIndex)
    else:
        assert isinstance(schema.index, pa.Index)

    schema_with_added_cols = schema.add_columns({"foo": pa.Column(pa.String)})
    assert isinstance(
        schema_with_added_cols.validate(dataframe.assign(foo="a")),
        pd.DataFrame,
    )

    schema_with_removed_cols = schema.remove_columns(["int"])
    assert isinstance(
        schema_with_removed_cols.validate(dataframe.drop("int", axis=1)),
        pd.DataFrame,
    )


def test_infer_dataframe_schema_with_index_only() -> None:
    """Infer a schema from a DataFrame that has an index and no columns."""
    df = pd.DataFrame(index=pd.Index([7], name="id"))
    schema = infer_schema(df)
    assert isinstance(schema, pa.DataFrameSchema)
    assert schema.columns == {}
    assert schema.index.name == "id"
    assert schema.validate(df).equals(df)


@pytest.mark.parametrize(
    "series",
    [
        pd.Series([1, 2, 3]),
        pd.Series([1.0, 2.0, 3.0]),
        pd.Series([True, False, True]),
        pd.Series(list("abcdefg")),
        pd.Series(list("abcdefg"), dtype="category"),
        pd.Series(pd.to_datetime(["20180101", "20180102", "20180103"])),
    ],
)
def test_infer_series_schema(series: pd.Series) -> None:
    """Test series schema is correctly inferred."""
    schema = infer_series_schema(series)
    assert isinstance(schema, pa.SeriesSchema)

    schema_with_new_checks = schema.set_checks(
        [pa.Check(lambda x: x is not None)]
    )
    assert isinstance(schema_with_new_checks.validate(series), pd.Series)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_infer_schema_complex_series(dtype: str) -> None:
    series = pd.Series([1 - 2j, 2 + 4j], dtype=dtype, name="signal")
    schema = infer_schema(series)

    pd.testing.assert_series_equal(schema.validate(series), series)
    assert not schema.checks


def test_infer_schema_nullable_complex_column() -> None:
    frame = pd.DataFrame({"signal": [1j, None, 2j], "count": [1, 2, 3]})
    schema = infer_schema(frame)

    pd.testing.assert_frame_equal(schema.validate(frame), frame)
    assert schema.columns["signal"].nullable
    with pytest.raises(SchemaError, match="less_than_or_equal_to"):
        schema.validate(frame.assign(count=[1, 2, 4]))


@pytest.mark.filterwarnings("error:Casting complex values to real")
def test_infer_schema_real_valued_complex_series() -> None:
    series = pd.Series([1, None, 3], dtype="complex128")
    schema = infer_schema(series)

    pd.testing.assert_series_equal(schema.validate(series), series)
    with pytest.raises(SchemaError, match="greater_than_or_equal_to"):
        schema.validate(pd.Series([0j]))
    with pytest.raises(SchemaError, match="less_than_or_equal_to"):
        schema.validate(pd.Series([4 + 0j]))


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
def test_infer_series_schema_preserves_large_integer_bounds(
    dtype: str,
) -> None:
    """Infer exact bounds for signed, unsigned, and nullable integers."""
    lo, hi = 2**53 + 1, 2**53 + 3
    values = [lo, hi, pd.NA] if dtype in {"Int64", "UInt64"} else [lo, hi]
    series = pd.Series(values, dtype=dtype)
    schema = infer_series_schema(series)

    checks = {check.name: check for check in schema.checks}
    lower = checks["greater_than_or_equal_to"].statistics["min_value"]
    upper = checks["less_than_or_equal_to"].statistics["max_value"]
    assert type(lower) is int
    assert type(upper) is int
    assert (lower, upper) == (lo, hi)

    pd.testing.assert_series_equal(schema.validate(series), series)
    with pytest.raises(SchemaError, match="greater_than_or_equal_to"):
        schema.validate(pd.Series([lo - 1], dtype=dtype))
    with pytest.raises(SchemaError, match="less_than_or_equal_to"):
        schema.validate(pd.Series([hi + 1], dtype=dtype))
