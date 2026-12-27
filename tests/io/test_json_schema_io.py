"""Unit tests for importing JSON Schema / OpenAPI schemas."""

import json

import pandas as pd
import pytest

import pandera.pandas as pa
from pandera.io.pandas_io import from_json_schema

JSON_SCHEMA = {
    "title": "Person",
    "description": "A person.",
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "pattern": "^[A-Z]"},
        "age": {
            "type": ["integer", "null"],
            "minimum": 0,
            "exclusiveMaximum": 150,
        },
        "kind": {"enum": ["a", "b"]},
        "joined": {"type": "string", "format": "date-time"},
        "score": {"anyOf": [{"type": "number"}, {"type": "null"}]},
    },
    "required": ["name", "kind"],
}


def _df(**overrides):
    data = {
        "name": ["Al"],
        "age": [3],
        "kind": ["a"],
        "joined": ["2020-01-01T00:00:00"],
        "score": [None],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_from_json_schema_columns():
    schema = from_json_schema(JSON_SCHEMA)
    assert isinstance(schema, pa.DataFrameSchema)
    assert schema.name == "Person"
    assert list(schema.columns) == ["name", "age", "kind", "joined", "score"]
    assert schema.columns["name"].required
    assert not schema.columns["age"].required
    assert schema.columns["age"].nullable
    assert schema.columns["score"].nullable
    assert not schema.columns["name"].nullable
    validated = schema.validate(_df())
    assert str(validated["joined"].dtype).startswith("datetime64")


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": ["al"]},
        {"name": [""]},
        {"age": [-1]},
        {"age": [150]},
        {"kind": ["z"]},
    ],
)
def test_from_json_schema_constraints(overrides):
    schema = from_json_schema(JSON_SCHEMA)
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(_df(**overrides))


def test_from_json_schema_sources(tmp_path):
    expected = from_json_schema(JSON_SCHEMA)
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(JSON_SCHEMA), encoding="utf-8")
    for source in (json.dumps(JSON_SCHEMA), str(path), path):
        assert from_json_schema(source) == expected
    with path.open(encoding="utf-8") as f:
        assert from_json_schema(f) == expected
    assert pa.DataFrameSchema.from_json_schema(JSON_SCHEMA) == expected


def test_from_json_schema_legacy_exclusive_bounds():
    schema = from_json_schema(
        {
            "type": "object",
            "properties": {
                "x": {
                    "type": "number",
                    "minimum": 0,
                    "exclusiveMinimum": True,
                }
            },
        }
    )
    schema.validate(pd.DataFrame({"x": [0.5]}))
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(pd.DataFrame({"x": [0.0]}))


def test_from_json_schema_open_api_refs():
    document = {
        "openapi": "3.0.0",
        "components": {
            "schemas": {
                "Base": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"],
                },
                "Item": {
                    "allOf": [
                        {"$ref": "#/components/schemas/Base"},
                        {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string", "nullable": True}
                            },
                            "required": ["label"],
                        },
                    ],
                },
            }
        },
    }
    schema = from_json_schema(document, definition="Item")
    assert list(schema.columns) == ["id", "label"]
    assert schema.columns["label"].nullable
    schema.validate(pd.DataFrame({"id": [1], "label": [None]}))
    with pytest.raises(pa.errors.SchemaInitError):
        from_json_schema(document, definition="Missing")


def test_from_json_schema_columnar_roundtrip():
    class Model(pa.DataFrameModel):
        a: int
        b: str

    schema = from_json_schema(Model.to_json_schema())
    assert list(schema.columns) == ["a", "b"]
    schema.validate(pd.DataFrame({"a": [1], "b": ["x"]}))


@pytest.mark.parametrize("required", [None, []])
def test_from_json_schema_properties_optional_unless_required(required):
    """Properties that aren't listed in ``required`` are optional."""
    json_schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
    }
    if required is not None:
        json_schema["required"] = required
    schema = from_json_schema(json_schema)
    assert not schema.columns["a"].required
    assert not schema.columns["b"].required
    # optional columns can be absent from the dataframe
    schema.validate(pd.DataFrame({"a": [1]}))
    schema.validate(pd.DataFrame({"a": [1], "b": ["x"]}))

    json_schema["required"] = ["a"]
    schema = from_json_schema(json_schema)
    assert schema.columns["a"].required
    assert not schema.columns["b"].required
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(pd.DataFrame({"b": ["x"]}))


def test_from_json_schema_columnar_schema_columns_are_required():
    class Model(pa.DataFrameModel):
        a: int
        b: str

    json_schema = Model.to_json_schema()
    assert "required" not in json_schema
    schema = from_json_schema(json_schema)
    assert all(column.required for column in schema.columns.values())
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(pd.DataFrame({"a": [1]}))


def test_from_json_schema_any_of_keeps_null_type():
    """``anyOf``/``oneOf`` don't overwrite a nullable ``type``."""
    for key in ("anyOf", "oneOf"):
        schema = from_json_schema(
            {
                "type": "object",
                "properties": {
                    "x": {"type": ["null"], key: [{"type": "integer"}]}
                },
                "required": ["x"],
            }
        )
        assert schema.columns["x"].nullable


def test_from_json_schema_pattern_is_unanchored():
    """JSON Schema ``pattern`` is a search, not a match at the start."""
    schema = from_json_schema(
        {
            "type": "object",
            "properties": {"s": {"type": "string", "pattern": "[0-9]+"}},
            "required": ["s"],
        }
    )
    schema.validate(pd.DataFrame({"s": ["abc123", "42"]}))
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(pd.DataFrame({"s": ["abc"]}))


def test_from_json_schema_null_components():
    record = {"type": "object", "properties": {"a": {"type": "integer"}}}
    document = {"components": None, "$defs": {"Item": record}}
    assert list(from_json_schema(document, definition="Item").columns) == [
        "a"
    ]
    with pytest.raises(pa.errors.SchemaInitError):
        from_json_schema({"components": None, **record}, definition="Item")


def test_from_json_schema_strict():
    schema = from_json_schema(
        {
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "additionalProperties": False,
        }
    )
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        schema.validate(pd.DataFrame({"a": [1], "b": [2]}))


@pytest.mark.parametrize(
    "bad", [{"type": "string"}, {"type": "object"}, {"$ref": "#/nope"}]
)
def test_from_json_schema_invalid(bad):
    with pytest.raises(pa.errors.SchemaInitError):
        from_json_schema(bad)
