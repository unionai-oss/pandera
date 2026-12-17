"""Unit tests for pydantic datatype."""

import pandas as pd
import pytest
from pydantic import BaseModel, Field

import pandera.pandas as pa
from pandera.api.pandas.array import ArraySchema
from pandera.engines import pydantic_version
from pandera.engines.pandas_engine import PydanticModel

PYDANTIC_V2 = pydantic_version().release >= (2, 0, 0)
if PYDANTIC_V2:
    from pydantic import ConfigDict, model_validator


class Record(BaseModel):
    """Pydantic record model."""

    name: str
    xcoord: int
    ycoord: int


class PydanticSchema(pa.DataFrameModel):
    """Pandera schema using the pydantic model."""

    class Config:
        """Config with dataframe-level data type."""

        dtype = PydanticModel(Record)


class PanderaSchema(pa.DataFrameModel):
    """Pandera schema that's equivalent to PydanticSchema."""

    name: pa.typing.Series[str]
    xcoord: pa.typing.Series[int]
    ycoord: pa.typing.Series[int]


def test_pydantic_model():
    """Test that pydantic model correctly validates data."""

    @pa.check_types
    def func(df: pa.typing.DataFrame[PydanticSchema]):
        return df

    valid_df = pd.DataFrame(
        {
            "name": ["foo", "bar", "baz"],
            "xcoord": [1.0, 2, 3],
            "ycoord": [4, 5.0, 6],
        }
    )

    invalid_df = pd.DataFrame(
        {
            "name": ["foo", "bar", "baz"],
            "xcoord": [1, 2, "c"],
            "ycoord": [4, 5, "d"],
        }
    )

    validated = func(valid_df)
    PanderaSchema.validate(validated)

    expected_failure_cases = pd.DataFrame(
        {"index": [2], "failure_case": ["{'xcoord': 'c', 'ycoord': 'd'}"]}
    )

    try:
        func(invalid_df)
    except pa.errors.SchemaErrors as exc:
        pd.testing.assert_frame_equal(
            exc.schema_errors[0].failure_cases, expected_failure_cases
        )


@pytest.mark.parametrize("series_type", [pa.SeriesSchema, pa.Column, pa.Index])
def test_pydantic_model_init_errors(series_type: type[ArraySchema]):
    """
    Should raise SchemaInitError with PydanticModel as `SeriesSchemaBase.dtype`
    """
    with pytest.raises(pa.errors.SchemaInitError):
        series_type(dtype=PydanticModel(Record))


@pytest.mark.parametrize("coerce", [True, False])
def test_pydantic_model_coerce(coerce: bool):
    """Test that DataFrameSchema.coerce is always True with pydantic model"""

    dataframe_schema = pa.DataFrameSchema(
        dtype=PydanticModel(Record), coerce=coerce
    )
    assert dataframe_schema.coerce is True


@pytest.mark.skipif(
    not PYDANTIC_V2,
    reason="Pydantic <2 already coerces numbers to strings by default",
)
def test_pydantic_model_coerce_numbers_to_str():
    """Test that pydantic v2 string coercion can be enabled explicitly."""

    class Row(BaseModel):
        model_config = ConfigDict(coerce_numbers_to_str=True)

        name: str
        age: int
        city: str

    schema = pa.DataFrameSchema(dtype=PydanticModel(Row), coerce=True)
    data = pd.DataFrame(
        {
            "name": [1, "Bob", "Charlie"],
            "age": [25, 30, 22],
            "city": ["New York", "London", "Paris"],
        }
    )

    validated = schema.validate(data)
    assert validated.to_dict(orient="list") == {
        "name": ["1", "Bob", "Charlie"],
        "age": [25, 30, 22],
        "city": ["New York", "London", "Paris"],
    }


def test_pydantic_model_preserves_field_aliases_with_strict_schema():
    """Strict schemas should accept and preserve pydantic field aliases."""

    class Row(BaseModel):
        name: str = Field(alias="Name")
        amount: float = Field(alias="Amount in local currency")

    schema = pa.DataFrameSchema(
        dtype=PydanticModel(Row),
        coerce=True,
        strict=True,
    )
    data = pd.DataFrame(
        {
            "Name": ["foo", "bar"],
            "Amount in local currency": [1.32, 3.34],
        }
    )

    validated = schema.validate(data)
    assert validated.columns.tolist() == [
        "Name",
        "Amount in local currency",
    ]
    pd.testing.assert_frame_equal(validated, data)


def test_pydantic_model_validates_empty_dataframe_with_aliases():
    """Empty dataframes should validate against aliased pydantic fields."""

    class Row(BaseModel):
        name: str = Field(alias="Name")
        amount: float = Field(alias="Amount in local currency")

    schema = pa.DataFrameSchema(
        dtype=PydanticModel(Row), coerce=True, strict=True
    )
    data = pd.DataFrame(columns=["Name", "Amount in local currency"])
    validated = schema.validate(data)
    assert validated.columns.tolist() == [
        "Name",
        "Amount in local currency",
    ]
    assert validated.empty


@pytest.mark.skipif(
    not PYDANTIC_V2,
    reason="serialization_alias is only available in Pydantic v2",
)
def test_pydantic_model_preserves_serialization_aliases():
    """Schema columns should match Pydantic's serialized row keys."""

    class Row(BaseModel):
        dash_length: float = Field(
            default=1.0, serialization_alias="dashLength"
        )

    schema = pa.DataFrameSchema(dtype=PydanticModel(Row), coerce=False)
    data = pd.DataFrame({"dash_length": [2.0]})

    validated = schema.validate(data)
    assert validated.columns.tolist() == ["dashLength"]
    assert validated["dashLength"].tolist() == [2.0]

    empty = pd.DataFrame(columns=["dashLength"])
    with pytest.warns(
        UserWarning, match="PydanticModel cannot validate an empty dataframe"
    ):
        validated_empty = schema.validate(empty)
    assert validated_empty.columns.tolist() == ["dashLength"]


def test_pydantic_model_preserves_failure_cases_column():
    """A Pydantic model field literally named ``failure_cases`` must not be
    overwritten or dropped during coercion.
    """

    class AuditRow(BaseModel):
        rule_id: str
        failure_cases: int

    schema = pa.DataFrameSchema(dtype=PydanticModel(AuditRow), coerce=True)
    data = pd.DataFrame({"rule_id": ["R1", "R2"], "failure_cases": [0, 3]})

    validated = schema.validate(data)
    assert validated.columns.tolist() == ["rule_id", "failure_cases"]
    assert validated["failure_cases"].tolist() == [0, 3]


def test_pydantic_model_missing_required_field_raises_parser_error():
    """Missing required fields should raise ParserError instead of KeyError."""
    dtype = PydanticModel(Record)
    data = pd.DataFrame({"name": ["foo"], "xcoord": [1]})

    with pytest.raises(pa.errors.ParserError) as exc_info:
        dtype.coerce(data)

    failure_cases = exc_info.value.failure_cases
    assert failure_cases["index"].tolist() == [0]
    assert "ycoord" in failure_cases["failure_case"].iloc[0]
    assert "<missing>" in failure_cases["failure_case"].iloc[0]


@pytest.mark.skipif(
    not PYDANTIC_V2,
    reason="model_validator is only available in Pydantic v2",
)
def test_pydantic_model_validator_error_reports_only_failing_rows():
    """Model-level validators with empty error ``loc`` should not raise
    IndexError and should only report the failing rows.
    """

    class RangeRow(BaseModel):
        low: int
        high: int

        @model_validator(mode="after")
        def check_bounds(self):
            if self.low > self.high:
                raise ValueError("low must be <= high")
            return self

    dtype = PydanticModel(RangeRow)
    data = pd.DataFrame({"low": [1, 10], "high": [5, 2]})

    with pytest.raises(pa.errors.ParserError) as exc_info:
        dtype.coerce(data)

    failure_cases = exc_info.value.failure_cases
    assert failure_cases["index"].tolist() == [1]
    assert "__root__" in failure_cases["failure_case"].iloc[0]


def test_pydantic_model_preserves_custom_index():
    """Coercion preserves non-default DataFrame index labels on valid data and
    reports actual index labels in failure_cases.
    """
    schema = pa.DataFrameSchema(dtype=PydanticModel(Record), coerce=True)
    valid = pd.DataFrame(
        {"name": ["foo", "bar"], "xcoord": [1, 2], "ycoord": [3, 4]},
        index=pd.Index(["row_a", "row_b"], name="row_id"),
    )
    validated = schema.validate(valid)
    pd.testing.assert_index_equal(validated.index, valid.index)

    invalid = pd.DataFrame(
        {"name": ["foo", "bar"], "xcoord": [1, "bad"], "ycoord": [3, 4]},
        index=pd.Index(["row_a", "row_b"], name="row_id"),
    )
    with pytest.raises(pa.errors.SchemaErrors) as exc_info:
        schema.validate(invalid)
    assert exc_info.value.schema_errors[0].failure_cases["index"].tolist() == [
        "row_b"
    ]
