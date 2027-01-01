"""Preserve Ibis column configuration through schema transforms."""

import ibis
import pytest

import pandera.ibis as pa


@pytest.mark.parametrize("drop_invalid_rows", [False, True])
def test_column_properties_roundtrip(drop_invalid_rows):
    column = pa.Column(
        int,
        pa.Check.gt(0),
        name="x",
        nullable=True,
        drop_invalid_rows=drop_invalid_rows,
    )
    assert column.properties["drop_invalid_rows"] is drop_invalid_rows
    restored = pa.Column(**column.properties)
    assert restored.drop_invalid_rows is drop_invalid_rows
    assert restored.nullable is True
    assert restored.name == "x"


@pytest.mark.parametrize("updated", ["x", "y", None])
def test_update_columns_preserves_drop_invalid_rows(updated):
    schema = pa.DataFrameSchema(
        {
            "x": pa.Column(int, pa.Check.gt(0), drop_invalid_rows=True),
            "y": pa.Column(int),
        }
    )
    updates = {} if updated is None else {updated: {"nullable": True}}
    result = schema.update_columns(updates)
    assert result.columns["x"].drop_invalid_rows is True
    assert result.columns["y"].drop_invalid_rows is False
    assert schema.columns["x"].drop_invalid_rows is True


def test_update_column_preserves_drop_invalid_rows():
    schema = pa.DataFrameSchema(
        {"x": pa.Column(int, pa.Check.gt(0), drop_invalid_rows=True)}
    )
    result = schema.update_column("x", nullable=True)
    assert result.columns["x"].drop_invalid_rows is True
    assert result.columns["x"].nullable is True


def test_updated_schema_still_validates():
    schema = pa.DataFrameSchema(
        {
            "x": pa.Column(int, pa.Check.gt(0), drop_invalid_rows=True),
            "y": pa.Column(int),
        }
    )
    result = schema.update_columns({"y": {"nullable": True}})
    table = ibis.memtable({"x": [1, 2], "y": [3, 4]})
    validated = result.validate(table)
    assert validated.execute()["x"].tolist() == [1, 2]
