"""Preserve column row-dropping configuration through schema transforms."""

import pyarrow
import pytest

import pandera.pyarrow as pa


@pytest.mark.parametrize("drop_invalid_rows", [False, True])
def test_column_properties_roundtrip_drop_invalid_rows(drop_invalid_rows):
    column = pa.Column(
        int, pa.Check.gt(0), name="x", drop_invalid_rows=drop_invalid_rows
    )
    assert column.properties["drop_invalid_rows"] is drop_invalid_rows
    assert (
        pa.Column(**column.properties).drop_invalid_rows is drop_invalid_rows
    )


@pytest.mark.parametrize("drop_invalid_rows", [False, True])
@pytest.mark.parametrize("updated", ["x", "y", None])
def test_update_columns_preserves_drop_invalid_rows(
    drop_invalid_rows, updated
):
    schema = pa.DataFrameSchema(
        {
            "x": pa.Column(
                int, pa.Check.gt(0), drop_invalid_rows=drop_invalid_rows
            ),
            "y": pa.Column(int),
        }
    )
    updates = {} if updated is None else {updated: {"nullable": True}}
    result = schema.update_columns(updates)
    assert result.columns["x"].drop_invalid_rows is drop_invalid_rows
    assert result.columns["y"].drop_invalid_rows is False
    assert schema.columns["x"].drop_invalid_rows is drop_invalid_rows


@pytest.mark.parametrize("updated", ["x", "y", None])
def test_update_columns_still_drops_invalid_rows(updated):
    schema = pa.DataFrameSchema(
        {
            "x": pa.Column(int, pa.Check.gt(0), drop_invalid_rows=True),
            "y": pa.Column(int),
        }
    )
    updates = {} if updated is None else {updated: {"nullable": True}}
    result = schema.update_columns(updates)
    data = pyarrow.table({"x": [1, -1, 2], "y": [1, 2, 3]})
    validated = result.validate(data, lazy=True)
    assert validated.column("x").to_pylist() == [1, 2]


@pytest.mark.parametrize("updated", ["x", "y"])
def test_update_column_preserves_drop_invalid_rows(updated):
    schema = pa.DataFrameSchema(
        {
            "x": pa.Column(int, pa.Check.gt(0), drop_invalid_rows=True),
            "y": pa.Column(int),
        }
    )
    result = schema.update_column(updated, nullable=True)
    assert result.columns["x"].drop_invalid_rows is True
    assert result.columns["y"].drop_invalid_rows is False
    assert schema.columns["x"].drop_invalid_rows is True
