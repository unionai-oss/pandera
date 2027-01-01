"""Tests that basic Pandera functionality works for Dask objects."""

from typing import cast

import dask.dataframe as dd
import pandas as pd
import pytest

import pandera.pandas as pa
from pandera.typing.dask import DataFrame, Series


class IntSchema(pa.DataFrameModel):  # pylint: disable=missing-class-docstring
    col: Series[int]


class StrSchema(pa.DataFrameModel):  # pylint: disable=missing-class-docstring
    col: Series[pd.StringDtype] = pa.Field(dtype_kwargs={"storage": "pyarrow"})


def test_model_validation() -> None:
    """
    Test that model based pandera validation works with Dask DataFrames.
    """
    df = pd.DataFrame(
        {"col": pd.Series(["1"], dtype=pd.StringDtype(storage="pyarrow"))}
    )
    ddf = dd.from_pandas(df, npartitions=1)

    ddf = StrSchema.validate(ddf)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(df, ddf.compute())  # type: ignore [attr-defined]

    ddf = IntSchema.validate(ddf)  # type: ignore[arg-type]

    with pytest.raises(pa.errors.SchemaError):
        ddf.compute()  # type: ignore [attr-defined]

    IntSchema.validate(ddf, inplace=True)  # type: ignore[arg-type]

    with pytest.raises(pa.errors.SchemaError):
        ddf.compute()  # type: ignore [attr-defined]


def test_dataframe_schema() -> None:
    """
    Test that DataFrameSchema based pandera validation works with Dask
    DataFrames.
    """
    int_schema = pa.DataFrameSchema({"col": pa.Column(int)})
    str_schema = pa.DataFrameSchema({"col": pa.Column(str)})

    df = pd.DataFrame(
        {"col": pd.Series(["1"], dtype=pd.StringDtype(storage="pyarrow"))}
    )
    ddf = dd.from_pandas(df, npartitions=1)

    ddf = str_schema.validate(ddf)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(df, ddf.compute())  # type: ignore[operator]

    ddf = int_schema.validate(ddf)

    with pytest.raises(pa.errors.SchemaError):
        ddf.compute()  # type: ignore[operator]

    IntSchema.validate(ddf, inplace=True)

    with pytest.raises(pa.errors.SchemaError):
        ddf.compute()  # type: ignore[operator]


def test_series_schema() -> None:
    """
    Test that SeriesSchema based pandera validation works with Dask Series.
    """
    integer_schema = pa.SeriesSchema(int)
    string_schema = pa.SeriesSchema(str)

    series = pd.Series(["1"], dtype=pd.StringDtype(storage="pyarrow"))
    dseries = dd.from_pandas(series, npartitions=1)

    dseries = string_schema.validate(dseries)  # type: ignore[arg-type]
    pd.testing.assert_series_equal(series, dseries.compute())

    dseries = integer_schema.validate(dseries)

    with pytest.raises(pa.errors.SchemaError):
        dseries.compute()

    integer_schema.validate(dseries, inplace=True)

    with pytest.raises(pa.errors.SchemaError):
        dseries.compute()


def test_decorator() -> None:
    """Test that pandera check_types decorator works with Dask DataFrames."""

    @pa.check_types
    def str_func(x: DataFrame[StrSchema]) -> DataFrame[StrSchema]:
        return x

    @pa.check_types
    def int_func(x: DataFrame[IntSchema]) -> DataFrame[IntSchema]:
        return x

    df = pd.DataFrame(
        {"col": pd.Series(["1"], dtype=pd.StringDtype(storage="pyarrow"))}
    )
    ddf = dd.from_pandas(df, npartitions=1)
    pd.testing.assert_frame_equal(
        df, str_func(cast(pa.typing.dask.DataFrame[StrSchema], ddf)).compute()
    )

    result = int_func(cast(pa.typing.dask.DataFrame[IntSchema], ddf))

    with pytest.raises(pa.errors.SchemaError):
        print(result.compute())


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("npartitions", [1, 2])
@pytest.mark.parametrize(
    "schema",
    [
        pa.DataFrameSchema({"b": pa.Column(int)}, strict="filter"),
        pa.DataFrameSchema(
            {"^b": pa.Column(int, regex=True)}, strict="filter"
        ),
        pa.DataFrameSchema(
            {
                "a": pa.Column(int),
                "new": pa.Column(float, default=1.0),
                "b": pa.Column(int),
            },
            add_missing_columns=True,
        ),
        pa.DataFrameSchema(
            {"b": pa.Column(int), "new": pa.Column(int, default=1)},
            strict="filter",
            add_missing_columns=True,
        ),
    ],
    ids=["filter", "filter_regex", "add_missing", "filter_and_add_missing"],
)
@pytest.mark.filterwarnings("ignore:Using ``strict='filter'``:FutureWarning")
def test_schema_changes_columns(schema, npartitions, inplace) -> None:
    """Columns removed or added by the schema match the pandas result."""
    df = pd.DataFrame({"a": [1, 3, 5], "b": [1, 2, 3]})
    ddf = dd.from_pandas(df, npartitions=npartitions)
    expected = schema.validate(df)

    validated = schema.validate(ddf, inplace=inplace)

    assert list(validated.columns) == list(expected.columns)
    pd.testing.assert_series_equal(validated.dtypes, expected.dtypes)
    pd.testing.assert_frame_equal(validated.compute(), expected)
    assert validated.pandera.schema == schema


def test_schema_adds_category_column(tmp_path) -> None:
    """The categories of an added column are known before it is computed."""
    schema = pa.DataFrameSchema(
        {"a": pa.Column(int), "new": pa.Column("category", default="x")},
        add_missing_columns=True,
    )
    ddf = dd.from_pandas(pd.DataFrame({"a": [1, 2, 3]}), npartitions=2)

    validated = schema.validate(ddf)  # type: ignore[arg-type]

    assert list(validated["new"].cat.categories) == ["x"]  # type: ignore[union-attr]
    validated.to_parquet(tmp_path)  # type: ignore[operator]
    assert dd.read_parquet(tmp_path)["new"].compute().tolist() == ["x"] * 3


@pytest.mark.parametrize(
    "schema",
    [
        pa.DataFrameSchema(
            {"x": pa.Column(), "y": pa.Column(), "z": pa.Column()},
            strict="filter",
        ),
        pa.DataFrameSchema(
            {"new": pa.Column(int, default=1)}, add_missing_columns=True
        ),
    ],
    ids=["filter", "add_missing"],
)
@pytest.mark.filterwarnings("ignore:Using ``strict='filter'``:FutureWarning")
def test_schema_changes_columns_keeps_other_columns(schema) -> None:
    """The metadata of the columns that stay is not changed."""
    df = pd.DataFrame(
        {
            "x": pd.Categorical(["a", "b", "b"], categories=["a", "b"]),
            "y": pd.Categorical(["a", "b", "b"], categories=["b", "a"]),
            "z": pd.interval_range(0, 3),
        }
    )
    ddf = dd.from_pandas(df, npartitions=1)

    validated = schema.validate(ddf)

    assert list(validated["x"].cat.categories) == ["a", "b"]
    assert list(validated["y"].cat.categories) == ["b", "a"]
    assert validated["z"].dtype == df["z"].dtype
    pd.testing.assert_frame_equal(validated.compute(), schema.validate(df))


@pytest.mark.parametrize(
    "columns, schema",
    [
        (
            ["a"],
            pa.DataFrameSchema(
                {"a": pa.Column(int), "new": pa.Column(int)},
                add_missing_columns=True,
            ),
        ),
        (
            ["a"],
            pa.DataFrameSchema(
                {"new": pa.Column(object, default=[1, 2, 3])},
                add_missing_columns=True,
            ),
        ),
        (
            pd.MultiIndex.from_tuples([("a", "b")]),
            pa.DataFrameSchema(
                {"a.*": pa.Column(int, regex=True)}, strict="filter"
            ),
        ),
    ],
    ids=["no_default", "list_default", "regex_on_multiindex"],
)
@pytest.mark.filterwarnings("ignore:Using ``strict='filter'``:FutureWarning")
def test_schema_changes_columns_error_is_deferred(columns, schema) -> None:
    """Errors while changing the columns are still raised on compute."""
    df = pd.DataFrame([[1], [2]], columns=columns)
    with pytest.raises(Exception) as pandas_error:
        schema.validate(df)

    validated = schema.validate(dd.from_pandas(df, npartitions=1))

    with pytest.raises(pandas_error.type):
        validated.compute()
