"""Tests for pandas checks that compare two columns."""

import pandas as pd
import pytest

import pandera.pandas as pa
from pandera.api.checks import COLUMN_COMPARISONS
from pandera.errors import SchemaError, SchemaErrors


@pytest.fixture
def df():
    return pd.DataFrame(
        {"left": [1.0, 2.0, 3.0, None], "right": [2, 2, 2, 2]},
        index=["a", "a", "b", "c"],
    )


@pytest.mark.parametrize("ignore_na", [True, False])
@pytest.mark.parametrize(
    "operator, expected",
    [
        ("equal_to", [False, True, False]),
        ("not_equal_to", [True, False, True]),
        ("greater_than", [False, False, True]),
        ("greater_than_or_equal_to", [False, True, True]),
        ("less_than", [True, False, False]),
        ("less_than_or_equal_to", [True, True, False]),
    ],
)
def test_compare_columns(df, operator, expected, ignore_na):
    """Check outputs are row-wise, and nulls follow ignore_na."""
    check = getattr(pa.CompareColumns("left"), operator)(
        "right", ignore_na=ignore_na
    )
    result = check(df)
    assert result.check_output.tolist() == [*expected, ignore_na]
    assert result.check_output.index.equals(df.index)
    assert not result.check_passed


@pytest.mark.parametrize(
    "left, right",
    [
        (["a", None, "c"], ["b", "b", None]),
        (pd.array([1, None, 3], "Int64"), pd.array([2, 2, None], "Int64")),
        (
            pd.to_datetime(["2020-01-01", None, "2020-01-03"]),
            pd.to_datetime(["2020-01-02", "2020-01-02", None]),
        ),
    ],
    ids=["object", "nullable-int", "datetime"],
)
def test_compare_columns_dtypes_with_nulls(left, right):
    """Nulls aren't compared, whatever the dtype."""
    data = pd.DataFrame({"left": left, "right": right})
    check = pa.CompareColumns("left").less_than("right")
    assert check(data).check_output.tolist() == [True, True, True]
    check = pa.CompareColumns("left").less_than("right", ignore_na=False)
    assert check(data).check_output.tolist() == [True, False, False]


def test_compare_columns_empty_dataframe(df):
    """An empty dataframe passes."""
    schema = pa.DataFrameSchema(
        checks=pa.CompareColumns("left").equal_to("right")
    )
    assert schema.validate(df.iloc[:0]).empty


def test_compare_columns_schema_errors(df):
    """The error names the comparison and the failing rows."""
    schema = pa.DataFrameSchema(
        checks=[
            pa.CompareColumns("left").less_than("right"),
            pa.CompareColumns("left").greater_than("right", error="custom"),
        ]
    )
    with pytest.raises(SchemaErrors) as exc_info:
        schema.validate(df, lazy=True)
    failures = exc_info.value.failure_cases
    assert failures["check"].unique().tolist() == [
        "compare_columns(left, less_than, right)",
        "custom",
    ]


def test_compare_columns_drop_invalid_rows(df):
    """Rows that fail the comparison can be dropped."""
    df = df.reset_index(drop=True)
    schema = pa.DataFrameSchema(
        checks=pa.CompareColumns("left").less_than_or_equal_to("right"),
        drop_invalid_rows=True,
    )
    assert schema.validate(df, lazy=True).index.tolist() == [0, 1, 3]


@pytest.mark.parametrize("operator", COLUMN_COMPARISONS)
@pytest.mark.parametrize("ignore_na", [True, False])
def test_compare_columns_yaml_round_trip(df, operator, ignore_na):
    """Comparisons keep their behavior when they are serialized."""
    pytest.importorskip("yaml")
    schema = pa.DataFrameSchema(
        checks=getattr(pa.CompareColumns("left"), operator)(
            "right", ignore_na=ignore_na
        )
    )
    loaded = pa.DataFrameSchema.from_yaml(schema.to_yaml())
    assert loaded == schema
    assert (
        loaded.checks[0](df).check_output.tolist()
        == schema.checks[0](df).check_output.tolist()
    )


def test_compare_columns_model_config():
    """The check can be used in the config of a DataFrameModel."""

    class Model(pa.DataFrameModel):
        low: int
        high: int

        class Config:
            compare_columns = ("low", "less_than", "high")

    Model.validate(pd.DataFrame({"low": [1], "high": [2]}))
    with pytest.raises(SchemaError, match="compare_columns"):
        Model.validate(pd.DataFrame({"low": [2], "high": [2]}))


def test_compare_columns_invalid_operator():
    """Unknown operators are rejected when the check is created."""
    with pytest.raises(ValueError, match="operator must be one of"):
        pa.Check.compare_columns("left", "similar_to", "right")


def test_compare_columns_in_column(df):
    """The check doesn't apply to a single column."""
    schema = pa.DataFrameSchema(
        {"left": pa.Column(checks=pa.CompareColumns("left").equal_to("right"))}
    )
    with pytest.raises(SchemaError, match="dataframe-level check"):
        schema.validate(df.dropna())
