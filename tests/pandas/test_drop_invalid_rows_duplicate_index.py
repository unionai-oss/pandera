"""Dropping invalid rows must keep valid rows which share an index label."""

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

import pandera.pandas as pa
from pandera.engines.pandas_engine import PydanticModel

INDEX = [0, 1, 0, 1]


@pytest.mark.parametrize(
    "column, values, expected",
    [
        (pa.Column(int, pa.Check.gt(0)), [10, 20, -1, 30], [0, 1, 3]),
        (
            pa.Column(int, [pa.Check.gt(0), pa.Check.lt(25)]),
            [10, 20, -1, 30],
            [0, 1],
        ),
        (pa.Column(float), [10, 20, np.nan, 30], [0, 1, 3]),
        # the check skips the null, so its output has no entry for that row
        (
            pa.Column(float, pa.Check.gt(0), nullable=True),
            [10, np.nan, -1, 30],
            [0, 1, 3],
        ),
        (pa.Column(int, unique=True), [5, 5, 6, 7], [2, 3]),
        (
            pa.Column(int, unique=True, report_duplicates="exclude_first"),
            [5, 5, 6, 7],
            [0, 2, 3],
        ),
    ],
)
@pytest.mark.parametrize("schema_type", ["dataframe", "column", "series"])
@pytest.mark.parametrize(
    "index", [INDEX, pd.MultiIndex.from_arrays([INDEX, INDEX])]
)
def test_field_checks(column, values, expected, schema_type, index):
    """Only the rows which fail are dropped."""
    data = pd.DataFrame({"x": values}, index=index)
    if schema_type == "dataframe":
        schema = pa.DataFrameSchema({"x": column}, drop_invalid_rows=True)
    else:
        kwargs = dict(
            checks=column.checks,
            nullable=column.nullable,
            unique=column.unique,
            report_duplicates=column.report_duplicates,
            drop_invalid_rows=True,
        )
        if schema_type == "column":
            schema = pa.Column(column.dtype, name="x", **kwargs)
        else:
            schema = pa.SeriesSchema(column.dtype, **kwargs)
            data = data["x"]

    actual = schema.validate(data, lazy=True)

    assert type(actual) is type(data)
    assert actual.equals(data.iloc[expected])


@pytest.mark.parametrize(
    "schema_kwargs, values, expected",
    [
        (
            {"checks": pa.Check(lambda df: df["x"] > 0)},
            [1, 2, -1, 3],
            [0, 1, 3],
        ),
        ({"checks": pa.Check(lambda df: df > 0)}, [1, 2, -1, 3], [0, 1, 3]),
        ({"unique": ["x"]}, [5, 5, 6, 7], [2, 3]),
    ],
)
def test_dataframe_checks(schema_kwargs, values, expected):
    """Dataframe-level checks drop rows by position too."""
    data = pd.DataFrame({"x": values}, index=INDEX)
    schema = pa.DataFrameSchema(
        {"x": pa.Column(int)}, drop_invalid_rows=True, **schema_kwargs
    )

    actual = schema.validate(data, lazy=True)

    pd.testing.assert_frame_equal(actual, data.iloc[expected])


@pytest.mark.parametrize("index", [INDEX, range(4)])
@pytest.mark.parametrize(
    "schema",
    [
        pa.DataFrameSchema(
            {"x": pa.Column(float, unique=True, nullable=True)}
        ),
        pa.DataFrameSchema({"x": pa.Column(nullable=True)}, unique=["x"]),
    ],
    ids=["column", "frame"],
)
def test_repeated_nulls_are_kept(schema, index):
    """Repeated nulls are not failure cases of the uniqueness checks."""
    schema.drop_invalid_rows = True
    data = pd.DataFrame({"x": [np.nan, 1.0, np.nan, 1.0]}, index=index)

    # keep one of the two valid copies, plus the nulls
    schema.columns["x"].report_duplicates = "exclude_first"
    schema.report_duplicates = "exclude_first"
    actual = schema.validate(data, lazy=True)

    assert actual.equals(data.iloc[[0, 1, 2]])


def test_parsed_values_are_kept():
    """Rows which remain keep the values their column parser returned."""
    data = pd.DataFrame({"x": [10, 20, -1, 30]}, index=INDEX)
    schema = pa.DataFrameSchema(
        {
            "x": pa.Column(
                int, pa.Check.gt(0), parsers=pa.Parser(lambda s: s * 2)
            )
        },
        drop_invalid_rows=True,
    )

    actual = schema.validate(data, lazy=True)

    assert actual["x"].tolist() == [20, 40, 60]


class Record(BaseModel):
    """Row model for the pydantic case."""

    x: int


@pytest.mark.parametrize(
    "schema",
    [
        pa.DataFrameSchema({"x": pa.Column(int, coerce=True)}),
        pa.DataFrameSchema({"x": pa.Column("Int64", coerce=True)}),
        pa.DataFrameSchema(dtype=PydanticModel(Record), coerce=True),
        pa.SeriesSchema(int, coerce=True),
    ],
    ids=["numpy", "pandas", "pydantic", "series"],
)
@pytest.mark.parametrize(
    "index", [INDEX, pd.MultiIndex.from_arrays([INDEX, INDEX])]
)
def test_coercion(schema, index):
    """Coercion failures only remove the rows with the bad values."""
    schema.drop_invalid_rows = True
    data = pd.DataFrame({"x": ["10", "bad", "bad", "30"]}, index=index)
    if isinstance(schema, pa.SeriesSchema):
        data = data["x"]

    actual = schema.validate(data, lazy=True)

    assert actual.equals(data.iloc[[0, 3]])


def test_frame_dtype_coercion():
    """A dtype for the whole frame drops a row if any of its values is bad."""
    data = pd.DataFrame(
        {"x": ["10", "bad", "20", "30"], "y": ["1", "2", "bad", "3"]},
        index=INDEX,
    )
    schema = pa.DataFrameSchema(dtype=int, coerce=True, drop_invalid_rows=True)

    actual = schema.validate(data, lazy=True)

    assert actual.equals(data.iloc[[0, 3]])


def test_generic_type_coercion():
    """Coercion failures of generic types only remove the bad rows."""
    data = pd.DataFrame({"x": [[1], ["bad"], ["bad"], [3]]}, index=INDEX)
    schema = pa.DataFrameSchema(
        {"x": pa.Column(list[int], coerce=True)}, drop_invalid_rows=True
    )

    actual = schema.validate(data, lazy=True)

    assert actual["x"].tolist() == [[1], [3]]
