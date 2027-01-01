"""Unit tests for PySpark pydantic compatibility."""

import subprocess
import sys
import textwrap
from typing import Generic, Optional, TypeVar

import pyspark.pandas as ps
import pyspark.sql.types as T
import pytest
from pydantic import BaseModel, ValidationError

import pandera.pandas as pa_pd
import pandera.pyspark as pa
from pandera.config import CONFIG, config_context
from pandera.engines import PYDANTIC_V2
from pandera.typing import Series, pyspark, pyspark_sql

native_backend_only = pytest.mark.skipif(
    CONFIG.use_narwhals_backend,
    reason="The narwhals backend raises errors instead of collecting them",
)

SQL_GENERICS = [pyspark.DataFrame, pyspark_sql.DataFrame]


class SQLSchema(pa.DataFrameModel):
    """Schema for pyspark.sql dataframes."""

    product: T.StringType() = pa.Field(str_startswith="B")
    price: T.IntegerType() = pa.Field(gt=5)


class PandasSchema(pa_pd.DataFrameModel):
    """Schema for pyspark.pandas dataframes."""

    price: Series[int] = pa_pd.Field(gt=5)


def make_model(annotation):
    """Create a pydantic model with a single dataframe field."""

    class Model(BaseModel):
        df: annotation

    return Model


@pytest.fixture
def valid_df(spark):
    return spark.createDataFrame(
        [("Bread", 9), ("Butter", 15)], "product string, price int"
    )


@pytest.fixture
def invalid_df(spark):
    return spark.createDataFrame(
        [("Bread", 9), ("Milk", 1)], "product string, price int"
    )


@pytest.mark.parametrize("generic", SQL_GENERICS)
def test_valid_sql_dataframe(generic, valid_df):
    """Valid data is kept as a pyspark.sql dataframe."""
    model = make_model(generic[SQLSchema])(df=valid_df)
    assert model.df.collect() == valid_df.collect()
    assert not model.df.pandera.errors


@pytest.mark.parametrize("generic", SQL_GENERICS)
def test_invalid_sql_dataframe(generic, invalid_df):
    """All errors collected by pandera are reported by pydantic."""
    with pytest.raises(ValidationError) as exc_info:
        make_model(generic[SQLSchema])(df=invalid_df)
    assert "greater_than(5)" in str(exc_info.value)
    assert "str_startswith('B')" in str(exc_info.value)


def test_missing_column_and_wrong_dtype(spark):
    """Schema-level errors are reported too."""
    df = spark.createDataFrame([("9",)], "price string")
    with pytest.raises(ValidationError) as exc_info:
        make_model(pyspark_sql.DataFrame[SQLSchema])(df=df)
    assert "COLUMN_NOT_IN_DATAFRAME" in str(exc_info.value)
    assert "WRONG_DATATYPE" in str(exc_info.value)


def test_parsed_dataframe_is_returned(spark):
    """The model holds the dataframe that pandera returns, not the input."""

    class Schema(pa.DataFrameModel):
        price: T.IntegerType() = pa.Field()

        class Config:
            strict = "filter"

    df = spark.createDataFrame([(9, "x")], "price int, other string")
    model = make_model(pyspark_sql.DataFrame[Schema])(df=df)
    assert model.df.dtypes == [("price", "int")]


def test_pyspark_pandas_dataframe(spark):
    """pandera.pandas models validate pyspark.pandas dataframes."""
    model_cls = make_model(pyspark.DataFrame[PandasSchema])

    valid = ps.DataFrame({"price": [9, 15]})
    model = model_cls(df=valid)
    assert isinstance(model.df, ps.DataFrame)
    assert model.df["price"].to_numpy().tolist() == [9, 15]

    with pytest.raises(ValidationError, match="greater_than"):
        model_cls(df=ps.DataFrame({"price": [1]}))


@pytest.mark.parametrize("generic", SQL_GENERICS)
@pytest.mark.parametrize("value", [1, None, [("Bread", 9)], {"price": [9]}])
def test_not_a_dataframe(spark, generic, value):
    """Values that aren't pyspark dataframes are validation errors."""
    with pytest.raises(ValidationError):
        make_model(generic[SQLSchema])(df=value)


def test_dataframe_kind_must_match_schema(spark, valid_df):
    """The error names the kind of dataframe that the schema needs."""
    with pytest.raises(ValidationError, match="pyspark.sql.DataFrame"):
        make_model(pyspark.DataFrame[SQLSchema])(
            df=ps.DataFrame({"price": [9]})
        )
    with pytest.raises(ValidationError, match="pyspark.pandas.DataFrame"):
        make_model(pyspark.DataFrame[PandasSchema])(df=valid_df)


@pytest.mark.parametrize("generic", SQL_GENERICS)
def test_untyped_dataframe(generic, valid_df):
    """A DataFrame without a schema has a helpful error."""
    # pydantic v1 only finds out when it validates a value
    error = TypeError if PYDANTIC_V2 else ValidationError
    with pytest.raises(error, match=r"e\.g\. DataFrame\[Schema\]"):
        make_model(generic)(df=valid_df)


def test_invalid_dataframe_model(valid_df):
    """A model that can't be converted to a schema has a helpful error."""

    class InvalidSchema(pa.DataFrameModel):
        price: Series[int] = pa.Field()

    with pytest.raises(ValidationError, match="cannot be converted"):
        make_model(pyspark_sql.DataFrame[InvalidSchema])(df=valid_df)


def test_optional_field(valid_df, invalid_df):
    """Optional fields accept None and still validate dataframes."""
    model_cls = make_model(Optional[pyspark_sql.DataFrame[SQLSchema]])  # noqa: UP045
    assert model_cls(df=None).df is None
    assert model_cls(df=valid_df).df.count() == 2
    with pytest.raises(ValidationError):
        model_cls(df=invalid_df)


@native_backend_only
def test_validation_disabled(invalid_df):
    """Errors of an earlier validation don't count if validation is off."""
    assert SQLSchema.validate(invalid_df).pandera.errors
    with config_context(validation_enabled=False):
        model = make_model(pyspark_sql.DataFrame[SQLSchema])(df=invalid_df)
    assert model.df.count() == 2


@pytest.mark.skipif(not PYDANTIC_V2, reason="uses the pydantic v2 API")
def test_generic_model_and_dump(valid_df, invalid_df):
    """Generic models work, and dumping keeps the dataframe."""
    Schema = TypeVar("Schema")

    class Model(BaseModel, Generic[Schema]):
        df: pyspark_sql.DataFrame[Schema]

    model = Model[SQLSchema](df=valid_df)
    assert model.model_dump()["df"] is model.df
    with pytest.raises(ValidationError):
        Model[SQLSchema](df=invalid_df)


@native_backend_only
@pytest.mark.parametrize("generic", SQL_GENERICS)
def test_direct_validation_still_collects_errors(generic, invalid_df):
    """Outside of pydantic, pyspark.sql validation doesn't raise."""
    make_model(generic[SQLSchema])
    assert SQLSchema.validate(invalid_df).pandera.errors


def test_typing_modules_import_without_pyspark():
    """The typing modules can be imported if pyspark isn't installed."""
    code = """
        import sys
        sys.modules["pyspark"] = None
        from pandera.typing import pyspark, pyspark_sql
        assert not pyspark.PYSPARK_INSTALLED
        assert not pyspark_sql.PYSPARK_SQL_INSTALLED
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True)
