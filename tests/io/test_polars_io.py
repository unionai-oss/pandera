"""Tests for :mod:`pandera.io.polars_io`."""

import datetime

import polars as pl
import pytest

import pandera.polars as pa
from pandera.api import extensions
from pandera.errors import SchemaDefinitionError, SchemaError


def test_polars_yaml_json_roundtrip():
    schema = pa.DataFrameSchema(
        {
            "a": pa.Column(int, nullable=False),
            "b": pa.Column(str),
        },
        strict=True,
    )
    from pandera.io import polars_io

    y = polars_io.to_yaml(schema, minimal=True)
    assert "polars_dataframe" in y
    loaded = polars_io.from_yaml(y)
    assert isinstance(loaded, pa.DataFrameSchema)
    assert loaded == schema

    j = polars_io.to_json(schema, minimal=True)
    assert "polars_dataframe" in j
    loaded_j = polars_io.from_json(j)
    assert isinstance(loaded_j, pa.DataFrameSchema)
    assert loaded_j == schema


def test_polars_full_serdes_includes_version():
    """``minimal=False`` retains package version in the payload."""
    schema = pa.DataFrameSchema({"a": pa.Column(int)})
    from pandera.io import polars_io

    payload = polars_io.serialize_schema(schema, minimal=False)
    assert "version" in payload
    assert payload["api"] == "polars"
    assert (
        polars_io.from_yaml(polars_io.to_yaml(schema, minimal=False)) == schema
    )


def test_polars_rejects_pandas_schema_type():
    from pandera.io import polars_io

    bad = {"schema_type": "dataframe", "columns": {}}
    with pytest.raises(SchemaDefinitionError):
        polars_io.deserialize_schema(bad)


@pytest.mark.parametrize(
    "check_kwargs, expected_name, expected_error",
    [
        [{}, "greater_than", "greater_than(0)"],
        [{"name": "positive"}, "positive", "greater_than(0)"],
        [{"error": "boom"}, "greater_than", "boom"],
        [{"name": "positive", "error": "boom"}, "positive", "boom"],
    ],
)
def test_polars_check_options_survive_yaml_roundtrip(
    check_kwargs,
    expected_name,
    expected_error,
):
    """Flat check payloads must not read options back as check parameters."""
    from pandera.io import polars_io

    schema = pa.DataFrameSchema(
        {"a": pa.Column(int, checks=[pa.Check.gt(0, **check_kwargs)])}
    )
    loaded = polars_io.from_yaml(polars_io.to_yaml(schema, minimal=False))

    assert loaded == schema
    (check,) = loaded.columns["a"].checks
    assert check.name == expected_name
    assert check.error == expected_error
    with pytest.raises(SchemaError):
        loaded.validate(pl.DataFrame({"a": [-1]}))


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_polars_check_title_and_description_survive_roundtrip(fmt):
    """A check's ``title`` and ``description`` are read back on reload."""
    schema = pa.DataFrameSchema(
        {
            "a": pa.Column(
                int,
                checks=[
                    pa.Check.gt(0, title="Positive", description="must be > 0")
                ],
            )
        }
    )
    serialized = getattr(schema, f"to_{fmt}")()
    loaded = getattr(pa.DataFrameSchema, f"from_{fmt}")(serialized)

    assert loaded == schema
    (check,) = loaded.columns["a"].checks
    assert check.title == "Positive"
    assert check.description == "must be > 0"
    assert check.statistics == {"min_value": 0}
    with pytest.raises(SchemaError):
        loaded.validate(pl.DataFrame({"a": [-1]}))


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Categorical,
        pl.Enum(["a", "b"]),
        pl.Datetime("us", "UTC"),
        pl.Duration("ms"),
        pl.Decimal(10, 2),
        pl.Decimal(10, -2),
        pl.List(pl.Int64),
        pl.Array(pl.Int64, 3),
        pl.Struct({"a": pl.Int64, "b": pl.List(pl.String)}),
        pl.List(pl.Struct({"a": pl.Enum(["x", "y"])})),
    ],
    ids=str,
)
@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_polars_roundtrip_parametrized_dtypes(dtype, fmt):
    """Parametrized polars dtypes are read back with their parameters."""
    schema = pa.DataFrameSchema({"a": pa.Column(dtype)})

    serialized = getattr(schema, f"to_{fmt}")()
    restored = getattr(pa.DataFrameSchema, f"from_{fmt}")(serialized)

    restored_dtype = restored.columns["a"].dtype.type
    assert type(restored_dtype) is type(schema.columns["a"].dtype.type)
    assert str(restored_dtype) == str(schema.columns["a"].dtype.type)


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').getcwd()",
        "Int64.__class__",
        "NotADtype",
        "x**y",
        "List(**{'x': 1})",
        "Durat ion",
        "f'{x}'",
    ],
)
def test_polars_from_yaml_rejects_non_dtype_text(text):
    """Text that isn't a polars dtype fails as before and is never run."""
    yaml_text = (
        f'schema_type: polars_dataframe\ncolumns:\n  a:\n    dtype: "{text}"\n'
    )
    with pytest.raises(TypeError, match="cannot parse input"):
        pa.DataFrameSchema.from_yaml(yaml_text)


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_polars_unique_values_eq_survives_serialization(fmt):
    """The frozenset statistic of ``unique_values_eq`` round-trips."""
    from pandera.io import polars_io

    schema = pa.DataFrameSchema(
        {"a": pa.Column(int, checks=[pa.Check.unique_values_eq([3, 1, 2])])}
    )
    serialize = getattr(polars_io, f"to_{fmt}")
    deserialize = getattr(polars_io, f"from_{fmt}")
    loaded = deserialize(serialize(schema, minimal=False))

    assert loaded == schema
    (check,) = loaded.columns["a"].checks
    assert check.statistics == {"values": frozenset({1, 2, 3})}
    loaded.validate(pl.DataFrame({"a": [1, 2, 3]}))
    with pytest.raises(SchemaError):
        loaded.validate(pl.DataFrame({"a": [1, 2]}))


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_polars_unsortable_set_statistic_survives_serialization(fmt):
    """A set statistic whose values can't be sorted is written out as is."""
    from pandera.io import polars_io

    schema = pa.DataFrameSchema(
        {"a": pa.Column(str, checks=[pa.Check.unique_values_eq([1, "x"])])}
    )
    serialize = getattr(polars_io, f"to_{fmt}")
    deserialize = getattr(polars_io, f"from_{fmt}")
    loaded = deserialize(serialize(schema, minimal=False))

    (check,) = loaded.columns["a"].checks
    assert check.statistics == {"values": frozenset({1, "x"})}


@pytest.mark.parametrize("fmt", ["yaml", "json"])
@pytest.mark.parametrize(
    "dtype, bound, valid, invalid",
    [
        [
            datetime.date,
            datetime.date(2020, 1, 1),
            datetime.date(2020, 6, 1),
            datetime.date(2019, 6, 1),
        ],
        [
            datetime.time,
            datetime.time(9, 30),
            datetime.time(10),
            datetime.time(9),
        ],
    ],
)
def test_polars_date_and_time_statistics_survive_serialization(
    dtype, bound, valid, invalid, fmt
):
    """Date and time check statistics are written as iso strings and read
    back as dates and times."""
    from pandera.io import polars_io

    schema = pa.DataFrameSchema({"a": pa.Column(dtype, pa.Check.ge(bound))})
    serialized = getattr(polars_io, f"to_{fmt}")(schema)
    loaded = getattr(polars_io, f"from_{fmt}")(serialized)

    assert bound.isoformat() in serialized
    assert loaded == schema
    (check,) = loaded.columns["a"].checks
    assert check.statistics == {"min_value": bound}
    loaded.validate(pl.DataFrame({"a": [valid]}))
    with pytest.raises(SchemaError):
        loaded.validate(pl.DataFrame({"a": [invalid]}))


@pytest.mark.parametrize("fmt", ["yaml", "json"])
@pytest.mark.parametrize(
    "dtype, label", [[pl.Date, "2020-01-01"], [pl.Time, "12:30:00"]]
)
def test_polars_custom_check_string_statistic_is_not_parsed(
    fmt, dtype, label, monkeypatch
):
    """String statistics of custom checks are not parsed as dates or times."""
    monkeypatch.setattr(
        pa.Check,
        "REGISTERED_CUSTOM_CHECKS",
        dict(pa.Check.REGISTERED_CUSTOM_CHECKS),
    )

    @extensions.register_check_method(statistics=["label"])
    def temporal_label_check(data, *, label):
        return isinstance(label, str)

    schema = pa.DataFrameSchema(
        {"a": pa.Column(dtype, pa.Check.temporal_label_check(label))}
    )

    output = schema.to_yaml() if fmt == "yaml" else schema.to_json()
    loaded = (
        pa.DataFrameSchema.from_yaml(output)
        if fmt == "yaml"
        else pa.DataFrameSchema.from_json(output)
    )

    assert loaded.columns["a"].checks[0].statistics == {"label": label}


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_polars_python_timedelta_statistic_survives_serialization(fmt):
    """A ``datetime.timedelta`` statistic is written in nanoseconds."""
    from pandera.io import polars_io

    schema = pa.DataFrameSchema(
        {
            "a": pa.Column(
                datetime.timedelta,
                pa.Check.ge(datetime.timedelta(days=1, microseconds=5)),
            )
        }
    )
    serialized = getattr(polars_io, f"to_{fmt}")(schema)
    loaded = getattr(polars_io, f"from_{fmt}")(serialized)

    assert str(86_400_000_005_000) in serialized
    (check,) = loaded.columns["a"].checks
    assert check.statistics == {
        "min_value": datetime.timedelta(days=1, microseconds=5)
    }
    loaded.validate(pl.DataFrame({"a": [datetime.timedelta(days=2)]}))
    with pytest.raises(SchemaError):
        loaded.validate(pl.DataFrame({"a": [datetime.timedelta(days=1)]}))
