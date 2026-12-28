"""Polars dtype tests."""

import datetime
import decimal
from collections.abc import Sequence
from decimal import Decimal
from typing import Union

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from packaging import version
from polars.testing import assert_frame_equal
from polars.testing.parametric import dataframes

import pandera.backends.polars.utils as polars_utils
import pandera.errors
import pandera.polars as pa
from pandera import dtypes
from pandera.api.polars.types import PolarsData
from pandera.config import CONFIG
from pandera.constants import CHECK_OUTPUT_KEY
from pandera.engines import polars_engine as pe
from pandera.engines.polars_engine import (
    polars_object_coercible,
    polars_version,
)

POLARS_NUMERIC_DTYPES = [
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Float32,
    pl.Float64,
]

numeric_dtypes = [
    pe.Int8,
    pe.Int16,
    pe.Int32,
    pe.Int64,
    pe.UInt8,
    pe.UInt16,
    pe.UInt32,
    pe.UInt64,
    pe.Float32,
    pe.Float64,
]

temporal_types = [pe.Date, pe.DateTime, pe.Time, pe.Timedelta]

other_types = [
    pe.Categorical,
    pe.Bool,
    pe.String,
]

special_types = [
    pe.Decimal,
    pe.Object,
    pe.Null,
    pe.Category,
]

all_types = numeric_dtypes + temporal_types + other_types

pl_decimal_precision = 38 if polars_version().release >= (1, 34, 0) else 28


def test_backend_polars_version():
    """Test the backend polars_version helper."""
    assert polars_utils.polars_version() == version.parse(pl.__version__)


def test_horizontal_concat_uses_supported_mode(monkeypatch):
    """Test that horizontal_concat falls back only for unsupported modes."""
    captured = []
    items = [pl.LazyFrame({"a": [1]}), pl.LazyFrame({"b": [2]})]

    def _fake_concat(concat_items, how):
        captured.append((concat_items, how))
        if how == "horizontal_extend":
            raise ValueError(
                "LazyFrame `how` must be one of {'horizontal'}, "
                "got 'horizontal_extend'"
            )
        return pl.LazyFrame({"out": [True]})

    monkeypatch.setattr(pl, "concat", _fake_concat)

    result = polars_utils.horizontal_concat(items)

    assert isinstance(result, pl.LazyFrame)
    assert captured == [
        (items, "horizontal_extend"),
        (items, "horizontal"),
    ]


def test_horizontal_concat_reraises_unrelated_value_error(monkeypatch):
    """Test that horizontal_concat reraises unrelated concat failures."""

    def _fake_concat(items, how):
        raise ValueError("some other concat failure")

    monkeypatch.setattr(pl, "concat", _fake_concat)

    with pytest.raises(ValueError, match="some other concat failure"):
        polars_utils.horizontal_concat(
            [pl.LazyFrame({"a": [1]}), pl.LazyFrame({"b": [2]})]
        )


def get_dataframe_strategy(type_: pl.DataType) -> st.SearchStrategy:
    """Get a strategy for a polars dataframe of a given dtype."""
    return dataframes(
        cols=2,
        lazy=True,
        allowed_dtypes=type_,
        min_size=10,
        max_size=10,
    )


# Hypothesis slow if test is failing
@pytest.mark.parametrize("dtype", all_types)
@given(st.data())
@settings(max_examples=10)
def test_coerce_no_cast(dtype, data):
    """Test that dtypes can be coerced without casting."""
    if dtype is pe.Categorical:
        pl.enable_string_cache()
    pandera_dtype = dtype()
    df = data.draw(get_dataframe_strategy(type_=pandera_dtype.type))
    coerced = pandera_dtype.coerce(data_container=PolarsData(df))
    assert_frame_equal(df, coerced)


@pytest.mark.parametrize(
    "to_dtype, strategy",
    [
        (pe.Null(), pl.LazyFrame([[None, None, None]])),
        (pe.Object(), pl.LazyFrame([[1, 2, 3]]).cast(pl.Object)),
        (
            pe.Category(categories=["a", "b", "c"]),
            pl.LazyFrame([["a", "b", "c"]]).cast(pl.Utf8),
        ),
    ],
)
def test_coerce_no_cast_special(to_dtype, strategy):
    """Test that dtypes can be coerced without casting."""
    coerced = to_dtype.coerce(data_container=strategy)
    for dtype in coerced.collect_schema().dtypes():
        assert dtype == to_dtype.type


def test_category_coerce_on_named_column():
    """Category.coerce() on a named (non-"*") column (#1806).

    coerce() cast the whole lazyframe to Utf8 instead of scoping the cast
    to the target column, silently converting sibling columns to string;
    its own validity check then looked up the target column name in a
    frame that only has a "belongs" column, raising ColumnNotFoundError
    for every named-column coercion regardless of whether the data was
    actually coercible.
    """
    lf = pl.LazyFrame({"a": [datetime.datetime(2024, 1, 1)], "b": ["a"]})
    coerced = pe.Category(categories=["a", "b", "c"]).coerce(
        PolarsData(lf, key="b")
    )
    schema = coerced.collect_schema()
    assert schema["a"] == pl.Datetime("us")
    assert coerced.collect()["b"].to_list() == ["a"]


@pytest.mark.parametrize(
    "data_type_cls", list(pe.Engine.get_registered_dtypes())
)
def test_polars_data_type_coerce(data_type_cls):
    """
    Test that polars data type coercion will raise a ParserError on failure.
    """
    try:
        data_type = data_type_cls()
    except TypeError:
        # don't test data types that require parameters
        return
    if data_type.type == pl.Struct:
        pytest.skip(
            "Polars panics: pyo3_runtime.PanicException: called `Option::unwrap()` on a `None` value"
        )

    try:
        data_type.try_coerce(pl.LazyFrame([["1", "2", "a"]]))
    except pandera.errors.ParserError as exc:
        assert exc.failure_cases.shape[0] > 0


@pytest.mark.parametrize(
    "from_dtype, to_dtype, strategy",
    [
        (pe.UInt32(), pe.UInt64(), get_dataframe_strategy),
        (pe.Float32(), pe.Float64(), get_dataframe_strategy),
        (pe.String(), pe.Categorical(), get_dataframe_strategy),
        (pe.Int16(), pe.String(), get_dataframe_strategy),
    ],
)
@given(st.data())
@settings(max_examples=5)
def test_coerce_cast(from_dtype, to_dtype, strategy, data):
    """Test that dtypes can be coerced with casting."""
    s = data.draw(strategy(from_dtype.type))

    coerced = to_dtype.coerce(data_container=s)
    for dtype in coerced.collect_schema().dtypes():
        assert dtype == to_dtype.type


@pytest.mark.parametrize(
    "pandera_dtype, data_container",
    [
        (
            pe.Decimal(precision=3, scale=2),
            pl.LazyFrame([["1.11111", "2.22222", "3.33333"]]),
        ),
        (
            pe.Category(categories=["a", "b", "c"]),
            pl.LazyFrame([["a", "b", "c"]]),
        ),
    ],
)
def test_coerce_cast_special(pandera_dtype, data_container):
    """Test that dtypes can be coerced with casting."""
    coerced = pandera_dtype.coerce(data_container=data_container)

    for dtype in coerced.collect_schema().dtypes():
        assert dtype == pandera_dtype.type

    if isinstance(pandera_dtype, pe.Decimal):
        df = coerced.collect()
        for dtype in df.dtypes:
            assert dtype == pl.Decimal


@pytest.mark.parametrize(
    "data, from_dtype, to_dtype, expected",
    [
        (
            ["16809.76", "0.29", None],
            pl.String,
            pe.Decimal(precision=11, scale=2),
            [Decimal("16809.76"), Decimal("0.29"), None],
        ),
        (
            ["12345678901234567.89"],
            pl.String,
            pe.Decimal(precision=38, scale=2),
            [Decimal("12345678901234567.89")],
        ),
        (
            ["1e3", "-2.5"],
            pl.String,
            pe.Decimal(precision=11, scale=2),
            [Decimal("1000.00"), Decimal("-2.50")],
        ),
        (
            [123456789012345678, None],
            pl.Int64,
            pe.Decimal(precision=38, scale=0),
            [Decimal("123456789012345678"), None],
        ),
        (
            [Decimal("12345678901234567.8912")],
            pl.Decimal(precision=38, scale=4),
            pe.Decimal(precision=38, scale=2),
            [Decimal("12345678901234567.89")],
        ),
        (
            [1.5, 100.25],
            pl.Float64,
            pe.Decimal(precision=11, scale=2),
            [Decimal("1.50"), Decimal("100.25")],
        ),
        (
            [True, False],
            pl.Boolean,
            pe.Decimal(precision=11, scale=2),
            [Decimal("1.00"), Decimal("0.00")],
        ),
    ],
)
def test_coerce_decimal_keeps_precision(data, from_dtype, to_dtype, expected):
    """Test that coercing to a decimal keeps every digit of the input."""
    container = pl.LazyFrame({"0": data}, schema={"0": from_dtype})
    coerced = to_dtype.coerce(data_container=container).collect()
    assert coerced.schema["0"] == to_dtype.type
    assert coerced["0"].to_list() == expected


@pytest.mark.parametrize(
    "df",
    [
        pl.DataFrame({"amount": ["1.00"]}),
        pl.DataFrame({"amount": [1.0]}),
        pl.DataFrame({"amount": [1.0]}).cast(pl.Decimal(10, 1)),
    ],
)
def test_decimal_column_mismatch_is_schema_error(df):
    """Wrong dtypes fail validation instead of raising AssertionError.

    ``Decimal.check`` used to assert that the other dtype was a decimal.
    String and Float64 columns escaped that assert (#2594).
    """
    schema = pa.DataFrameSchema({"amount": pa.Column(pl.Decimal(11, 2))})
    with pytest.raises(pandera.errors.SchemaErrors) as exc_info:
        schema.validate(df, lazy=True)
    assert exc_info.value.failure_cases["check"].to_list() == [
        "dtype('Decimal(precision=11, scale=2)')"
    ]


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason=(
        "Narwhals has no Decimal dtype, so a matching decimal is reported "
        "as the wrong type."
    ),
    strict=True,
)
def test_decimal_column_matching_dtype_validates():
    """A decimal column with the declared precision and scale passes."""
    schema = pa.DataFrameSchema({"amount": pa.Column(pl.Decimal(11, 2))})
    df = pl.DataFrame(
        {"amount": [Decimal("1.00")]},
        schema={"amount": pl.Decimal(11, 2)},
    )
    validated = schema.validate(df, lazy=True)
    assert validated["amount"].to_list() == [Decimal("1.00")]


@pytest.mark.parametrize(
    "dtype, expected",
    [
        (dtypes.Decimal(), pe.Decimal()),
        (dtypes.Decimal(11, 2), pe.Decimal(precision=11, scale=2)),
    ],
)
def test_generic_decimal_to_polars_engine(dtype, expected):
    """Test that a parametrized generic Decimal resolves to the polars
    engine Decimal with the same precision and scale."""
    polars_dtype = pe.Engine.dtype(dtype)
    assert isinstance(polars_dtype, pe.Decimal)
    assert polars_dtype == expected
    assert polars_dtype.type == pl.Decimal(
        precision=expected.precision, scale=expected.scale
    )


def test_generic_decimal_with_rounding_not_supported():
    """Test that a rounding mode, which polars doesn't support, is not
    silently dropped."""
    with pytest.raises(TypeError):
        pe.Engine.dtype(dtypes.Decimal(11, 2, rounding="ROUND_DOWN"))


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Narwhals engine has no Decimal type, so Decimal columns fail the dtype check",
    strict=True,
)
def test_generic_decimal_schema_validation():
    """Test that a schema accepts a parametrized generic Decimal."""
    schema = pa.DataFrameSchema({"a": pa.Column(dtypes.Decimal(11, 2))})
    df = pl.DataFrame(
        {"a": [Decimal("16809.76"), Decimal("0.29")]},
        schema={"a": pl.Decimal(11, 2)},
    )
    assert_frame_equal(schema.validate(df), df)

    with pytest.raises(pandera.errors.SchemaError):
        schema.validate(df.cast({"a": pl.Decimal(11, 3)}))


def test_try_coerce_decimal_invalid_string():
    """Test that strings that are not numbers still fail decimal coercion."""
    container = pl.LazyFrame({"0": ["1.5", "abc"]})
    with pytest.raises(pandera.errors.ParserError) as exc_info:
        pe.Decimal(precision=11, scale=2).try_coerce(container)
    assert exc_info.value.failure_cases["0"].to_list() == ["abc"]


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="The narwhals backend does not apply coerce=True.",
    strict=True,
)
def test_coerce_decimal_keeps_precision_in_schema():
    """Test that schema-level coercion to a decimal keeps every digit."""
    schema = pa.DataFrameSchema(
        {
            "a": pa.Column(pl.Decimal(11, 2)),
            "b": pa.Column(pl.Decimal(38, 0)),
        },
        coerce=True,
    )
    df = pl.DataFrame(
        {"a": ["16809.76", "0.29"], "b": [123456789012345678, 1]},
        schema={"a": pl.String, "b": pl.Int64},
    )
    validated = schema.validate(df)
    assert validated["a"].to_list() == [Decimal("16809.76"), Decimal("0.29")]
    assert validated["b"].to_list() == [
        Decimal("123456789012345678"),
        Decimal("1"),
    ]


@pytest.mark.parametrize(
    "pl_to_dtype, container, exception_cls",
    [
        (
            pe.Int8(),
            pl.LazyFrame({"0": [1000, 100, 200]}),
            pl.exceptions.InvalidOperationError,
        ),
        (
            pe.Bool(),
            pl.LazyFrame({"0": ["a", "b", "c"]}),
            pl.exceptions.InvalidOperationError,
        ),
        (
            pe.Int64(),
            pl.LazyFrame({"0": ["1", "b"]}),
            pl.exceptions.InvalidOperationError,
        ),
        (
            pe.Decimal(precision=2, scale=1),
            pl.LazyFrame({"0": [100.11, 2, 3]}),
            pl.exceptions.InvalidOperationError,
        ),
        (
            pe.Category(categories=["a", "b", "c"]),
            pl.LazyFrame({"0": ["a", "b", "c", "f"]}),
            ValueError,
        ),
    ],
)
def test_coerce_cast_failed(pl_to_dtype, container, exception_cls):
    """Test that dtypes fail when not data is not coercible."""
    with pytest.raises(exception_cls):
        pl_to_dtype.coerce(data_container=container).collect()


@pytest.mark.parametrize(
    "to_dtype, container",
    [
        (pe.Int8(), pl.LazyFrame({"0": [1000, 100, 200]})),
        (pe.Bool(), pl.LazyFrame({"0": ["a", "b", "c"]})),
        (pe.Int64(), pl.LazyFrame({"0": ["1", "b"], "1": ["c", "d"]})),
    ],
)
def test_try_coerce_cast_failed(to_dtype, container):
    """Test that try_coerce() raises ParserError when not coercible."""
    with pytest.raises(pandera.errors.ParserError):
        to_dtype.try_coerce(data_container=container)


def test_try_coerce_category_cast_failed_sets_parser_output():
    """Category.try_coerce's ParserError must carry parser_output.

    failure_cases_metadata asserts SchemaError.check_output (populated from
    ParserError.parser_output) is not None; leaving it unset crashed lazy
    validation with a bare AssertionError instead of a SchemaErrors report
    (#1806).
    """
    to_dtype = pe.Category(categories=["a", "b", "c"])
    container = pl.LazyFrame({"0": ["a", "b", "f"]})
    with pytest.raises(pandera.errors.ParserError) as exc_info:
        to_dtype.try_coerce(data_container=container)
    assert exc_info.value.parser_output is not None


@pytest.mark.parametrize("dtype", all_types + special_types)
def test_check_not_equivalent(dtype):
    """Test that check() rejects non-equivalent dtypes."""
    if str(pe.Engine.dtype(dtype)) == "Object":
        actual_dtype = pe.Engine.dtype(int)
    else:
        actual_dtype = pe.Engine.dtype(object)
    expected_dtype = pe.Engine.dtype(dtype)
    assert not actual_dtype.check(expected_dtype)


@pytest.mark.parametrize("dtype", all_types + special_types)
def test_check_equivalent(dtype):
    """Test that check() accepts equivalent dtypes."""
    actual_dtype = pe.Engine.dtype(dtype)
    expected_dtype = pe.Engine.dtype(dtype)
    assert actual_dtype.check(expected_dtype)


@pytest.mark.parametrize(
    "first_dtype, second_dtype, equivalent",
    [
        (pe.Int8, pe.Int16, False),
        (pe.Category(categories=["a", "b"]), pe.String, False),
        (
            pe.Decimal(precision=2, scale=1),
            pe.Decimal(precision=3, scale=2),
            False,
        ),
        (
            pe.Decimal(precision=2, scale=1),
            pe.Decimal(precision=2, scale=1),
            True,
        ),
        (pe.DateTime(), pe.Date, False),
        (
            pe.Category(categories=["a", "b"]),
            pe.Category(categories=["a", "b"]),
            True,
        ),
        (pe.DateTime(time_unit="us"), pe.DateTime(time_unit="ns"), False),
        (pe.DateTime(time_unit="us"), pe.DateTime(time_unit="us"), True),
    ],
)
def test_check_equivalent_custom(first_dtype, second_dtype, equivalent):
    """Test that check() rejects non-equivalent dtypes."""
    first_engine_dtype = pe.Engine.dtype(first_dtype)
    second_engine_dtype = pe.Engine.dtype(second_dtype)
    assert first_engine_dtype.check(second_engine_dtype) is equivalent


@pytest.mark.parametrize(
    "first_dtype, second_dtype, equal",
    [
        (pl.Enum(["a", "b"]), pl.Enum(["a", "b"]), True),
        (pl.Enum(["a", "b"]), pl.Enum(["b", "a"]), False),
        (pl.Enum(["a", "b"]), pl.Enum(["a", "b", "c"]), False),
        (pl.Enum(["a", "b"]), pl.Categorical, False),
        (pl.Enum(["a", "b"]), pl.String, False),
        (pl.Enum, pl.Enum, True),
    ],
)
def test_enum_equality_and_hash(first_dtype, second_dtype, equal):
    """Enum dtypes compare and hash through their polars type.

    The ``categories`` attribute is a ``pl.Series``, which has no truth
    value and is unhashable, so comparing or hashing two Enum dtypes used
    to raise ``TypeError``.
    """
    first = pe.Engine.dtype(first_dtype)
    second = pe.Engine.dtype(second_dtype)

    assert (first == second) is equal
    assert (first != second) is not equal
    assert isinstance(hash(first), int)
    if equal:
        assert hash(first) == hash(second)
        assert len({first, second}) == 1


def test_enum_from_iterable_equals_parametrized_dtype():
    """``Enum(categories)`` equals the dtype built from ``pl.Enum``."""
    from_iterable = pe.Enum(["a", "b"])
    from_polars = pe.Engine.dtype(pl.Enum(["a", "b"]))

    assert from_iterable == from_polars
    assert hash(from_iterable) == hash(from_polars)


@pytest.mark.parametrize(
    "first_dtype, second_dtype, equivalent",
    [
        (pl.Enum(["a", "b"]), pl.Enum(["a", "b"]), True),
        (pl.Enum(["a", "b"]), pl.Enum(["a", "b", "c"]), False),
        (pl.Enum(["a", "b"]), pl.Enum(["b", "a"]), False),
        (pl.Enum(["a", "b"]), pl.Categorical, False),
        # an Enum without categories accepts any Enum, like List/Struct
        (pl.Enum, pl.Enum(["a", "b"]), True),
        (pl.Enum(["a", "b"]), pl.Enum, True),
        (pl.Enum, pl.String, False),
    ],
)
def test_enum_check(first_dtype, second_dtype, equivalent):
    """``check()`` handles Enum dtypes with and without categories."""
    first = pe.Engine.dtype(first_dtype)
    second = pe.Engine.dtype(second_dtype)
    assert first.check(second) is equivalent


@pytest.mark.parametrize(
    "dtype, other_dtype",
    [
        (pl.Enum(["a", "b"]), pl.Enum(["x"])),
        (pl.Enum(["a", "b"]), pl.String),
        (pl.Enum, pl.String),
    ],
)
def test_schema_equality_with_enum_column(dtype, other_dtype):
    """Schemas with Enum columns can be compared."""
    schema = pa.DataFrameSchema({"col": pa.Column(dtype)})

    assert schema == pa.DataFrameSchema({"col": pa.Column(dtype)})
    assert schema != pa.DataFrameSchema({"col": pa.Column(other_dtype)})


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason=(
        "The narwhals backend does not validate pl.Enum columns; a native "
        "pl.Enum column fails the same way on main."
    ),
    strict=True,
)
def test_enum_column_without_categories_validates():
    """``Column(pl.Enum)`` validates a column with any Enum categories."""
    schema = pa.DataFrameSchema({"col": pa.Column(pl.Enum)})
    data = pl.DataFrame({"col": pl.Series(["a"], dtype=pl.Enum(["a", "b"]))})

    assert_frame_equal(schema.validate(data), data)
    assert_frame_equal(schema.validate(data.lazy()).collect(), data)
    with pytest.raises(pandera.errors.SchemaError):
        schema.validate(pl.DataFrame({"col": ["a"]}))


@pytest.mark.parametrize(
    "to_dtype, container, result",
    [
        (
            pl.UInt32,
            pl.LazyFrame(
                data={"0": [1000, 100, 200], "1": [1000, 100, 200]},
                schema={"0": pl.Int32, "1": pl.Int32},
            ),
            pl.LazyFrame({CHECK_OUTPUT_KEY: [True, True, True]}),
        ),
        (
            pl.Int64,
            pl.LazyFrame(
                data={"0": [1000, 100, 200]},
                schema={"0": pl.Int32},
            ),
            pl.LazyFrame({CHECK_OUTPUT_KEY: [True, True, True]}),
        ),
        (
            pl.UInt32,
            pl.LazyFrame(
                data={"0": ["1000", "a", "200"], "1": ["1000", "100", "c"]},
                schema={"0": pl.Utf8, "1": pl.Utf8},
            ),
            pl.LazyFrame({CHECK_OUTPUT_KEY: [True, False, False]}),
        ),
        (
            pl.Int64,
            pl.LazyFrame(data={"0": ["d", "100", "200"]}),
            pl.LazyFrame({CHECK_OUTPUT_KEY: [False, True, True]}),
        ),
    ],
)
def test_polars_object_coercible(to_dtype, container, result):
    """
    Test that polars_object_coercible can detect that a polars object is
    coercible or not.
    """
    is_coercible = polars_object_coercible(PolarsData(container), to_dtype)
    assert_frame_equal(is_coercible, result)


@pytest.mark.parametrize(
    "polars_dtype, expected_dtype",
    [
        (pl.Decimal(5, 2), pe.Decimal(5, 2)),
        (pl.Decimal(None, 2), pe.Decimal(pl_decimal_precision, 2)),
    ],
)
def test_polars_decimal_from_parametrized_dtype(polars_dtype, expected_dtype):
    pandera_dtype = pe.Engine.dtype(polars_dtype)

    assert pandera_dtype.precision == expected_dtype.precision
    assert pandera_dtype.scale == expected_dtype.scale


@pytest.mark.parametrize(
    "inner_dtype_cls",
    [
        pl.Utf8,
        *POLARS_NUMERIC_DTYPES,
    ],
)
@given(st.integers(min_value=2, max_value=10))
@settings(max_examples=5)
def test_polars_array_nested_type(inner_dtype_cls, width):
    polars_dtype = pl.Array(inner_dtype_cls(), width)
    pandera_dtype = pe.Engine.dtype(polars_dtype)

    assert pandera_dtype.check(polars_dtype)
    assert pandera_dtype.check(pandera_dtype)
    assert not pandera_dtype.check(inner_dtype_cls)
    assert not pandera_dtype.check(inner_dtype_cls())


@pytest.mark.parametrize(
    "inner_dtype_cls",
    [
        pl.Utf8,
        *POLARS_NUMERIC_DTYPES,
    ],
)
def test_polars_list_nested_type(inner_dtype_cls):
    polars_dtype = pl.List(inner_dtype_cls())
    pandera_dtype = pe.Engine.dtype(polars_dtype)

    assert pandera_dtype.check(polars_dtype)
    assert pandera_dtype.check(pandera_dtype)
    assert not pandera_dtype.check(inner_dtype_cls)
    assert not pandera_dtype.check(inner_dtype_cls())


@pytest.mark.parametrize(
    "inner_dtype_cls",
    [
        pl.Utf8,
        *POLARS_NUMERIC_DTYPES,
    ],
)
def test_polars_struct_nested_type(inner_dtype_cls):
    polars_dtype = pl.Struct({k: inner_dtype_cls() for k in "abc"})
    pandera_dtype = pe.Engine.dtype(polars_dtype)

    assert pandera_dtype.check(polars_dtype)
    assert pandera_dtype.check(pandera_dtype)
    assert not pandera_dtype.check(inner_dtype_cls)
    assert not pandera_dtype.check(inner_dtype_cls())


@pytest.mark.parametrize(
    "coercible_dtype, noncoercible_dtype, data",
    [
        # Array
        [
            pl.Array(pl.Int64(), 2),
            pl.Array(pl.Int64(), 3),
            pl.LazyFrame({"a": [[1, 2], [3, 4]]}),
        ],
        [
            pl.Array(pl.Int32(), 1),
            pl.Array(pl.Int32(), 2),
            pl.LazyFrame({"a": [["1"], ["3"]]}),
        ],
        [
            pl.Array(pl.Float64(), 3),
            pl.Array(pl.Float64(), 5),
            pl.LazyFrame({"a": [[1.0, 2.0, 3.1], [3.0, 4.0, 5.1]]}),
        ],
        # List
        [
            pl.List(pl.Utf8()),
            pl.List(pl.Int64()),
            pl.LazyFrame({"0": [[*"abc"]]}),
        ],
        [
            pl.List(pl.Utf8()),
            pl.List(pl.Boolean()),
            pl.LazyFrame({"0": [[*"xyz"]]}),
        ],
        [
            pl.List(pl.Float64()),
            pl.List(pl.Object()),
            pl.LazyFrame({"0": [[1.0, 2.0, 3.0]]}),
        ],
        # Enum
        [
            pl.Enum(categories=["yes", "no"]),
            pl.Enum(categories=["yes", "no", "?"]),
            pl.LazyFrame({"0": ["yes", "yes", "no"]}),
        ],
        # Struct
        [
            pl.Struct({"a": pl.Utf8(), "b": pl.Int64(), "c": pl.Float64()}),
            pl.Struct({"a": pl.Utf8()}),
            pl.LazyFrame({"0": [{"a": "foo", "b": 1, "c": 1.0}]}),
        ],
        [
            pl.Struct({"a": pl.Utf8(), "b": pl.List(pl.Int64())}),
            pl.Struct({"c": pl.Float64()}),
            pl.LazyFrame({"0": [{"a": "foo", "b": [1, 2, 3]}]}),
        ],
        [
            pl.Struct({"a": pl.Array(pl.Int64(), 2), "b": pl.Utf8()}),
            pl.Struct({"d": pl.Utf8()}),
            pl.LazyFrame({"0": [{"a": [1, 2], "b": "foo"}]}),
        ],
    ],
)
def test_polars_nested_dtypes_try_coercion(
    coercible_dtype,
    noncoercible_dtype,
    data,
):
    pandera_dtype = pe.Engine.dtype(coercible_dtype)
    coerced_data = pandera_dtype.try_coerce(PolarsData(data))
    assert coerced_data.collect().equals(data.collect())

    # coercing data with invalid type should raise an error
    try:
        pe.Engine.dtype(noncoercible_dtype).try_coerce(PolarsData(data))
    except pandera.errors.ParserError as exc:
        col = pl.col(exc.failure_cases.columns[0])
        assert exc.failure_cases.select(col).equals(data.collect())


@pytest.mark.parametrize(
    "array",
    [
        pl.Array(pl.Int64(), (2, 2)),
        pl.Array(pl.Int64(), (2, 2, 2)),
        pl.Array(pl.Int64(), (2, 2, 2, 2)),
    ],
)
def test_polars_nested_dtypes_shape(array):
    pandera_dtype = pe.Engine.dtype(array)

    assert len(array.shape) == len(pandera_dtype.type.shape)
    assert array.shape == pandera_dtype.type.shape


@pytest.mark.parametrize(
    "dtype, shape",
    [
        (pl.Int64(), (2, 2)),
        (pl.Int64(), (2, 2, 2)),
        (pl.Int64(), (2, 2, 2, 2)),
    ],
)
def test_polars_from_parametrized_nested_dtype(dtype, shape):
    polars_array_type = pl.Array(dtype, shape=shape)
    pandera_dtype = pe.Array.from_parametrized_dtype(polars_array_type)

    assert pandera_dtype.type.shape == polars_array_type.shape
    assert pandera_dtype.type.shape == shape


@pytest.mark.parametrize(
    "dtype",
    [
        "datetime",
        datetime.datetime,
        pl.Datetime,
        pl.Datetime(),
        pl.Datetime(time_unit="ns"),
        pl.Datetime(time_unit="us"),
        pl.Datetime(time_unit="ms"),
        pl.Datetime(time_zone="UTC"),
    ],
)
def test_datetime_time_zone_agnostic(dtype):
    tz_agnostic = pe.DateTime(time_zone_agnostic=True)
    dtype = pe.Engine.dtype(dtype)

    if tz_agnostic.type.time_unit == getattr(dtype.type, "time_unit", "us"):
        # timezone agnostic pandera dtype should pass regardless of timezone
        assert tz_agnostic.check(dtype)
    else:
        # but fail if the time units don't match
        assert not tz_agnostic.check(dtype)

    tz_sensitive = pe.DateTime()
    if getattr(dtype.type, "time_zone", None) is not None:
        assert not tz_sensitive.check(dtype)

    tz_sensitive_utc = pe.DateTime(time_zone="UTC")
    if getattr(
        dtype.type, "time_zone", None
    ) is None and tz_sensitive_utc.type.time_zone != getattr(
        dtype.type, "time_zone", None
    ):
        assert not tz_sensitive_utc.check(dtype)


def test_polars_import_no_warnings():
    """Regression test for https://github.com/unionai-oss/pandera/issues/2104.

    Importing pandera.polars should not emit DeprecationWarning or
    FutureWarning related to polars Categorical/Enum changes.
    """
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            "-W",
            "error::FutureWarning",
            "-c",
            "import pandera.polars",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Import raised a warning:\n{result.stderr}"


POLARS_STRING_TEMPORAL_CAST_REMOVED = polars_version().major >= 2

requires_string_temporal_parser = pytest.mark.skipif(
    not POLARS_STRING_TEMPORAL_CAST_REMOVED,
    reason=(
        "String to temporal casts are only removed on Polars 2.x; "
        "Polars 1.x keeps its existing cast behavior."
    ),
)


def _string_frame(data, column="c"):
    return pl.DataFrame({column: data}, schema={column: pl.String})


@requires_string_temporal_parser
@pytest.mark.parametrize(
    "dtype, values, expected_dtype",
    [
        (pl.Date, ["2025-01-15", None], pl.Date),
        ("date", ["2025-01-15"], pl.Date),
        (datetime.date, ["2025-01-15"], pl.Date),
        (pl.Datetime, ["2025-01-15T10:30:00", None], pl.Datetime("us")),
        (pl.Datetime("ns"), ["2025-01-15T10:30:00"], pl.Datetime("ns")),
        (
            pl.Datetime("ms", "UTC"),
            ["2025-01-15T10:30:00", None],
            pl.Datetime("ms", "UTC"),
        ),
        ("datetime", ["2025-01-15T10:30:00"], pl.Datetime("us")),
        (datetime.datetime, ["2025-01-15T10:30:00"], pl.Datetime("us")),
        (pl.Time, ["10:30:00", None], pl.Time),
        ("time", ["10:30:00"], pl.Time),
        (datetime.time, ["10:30:00"], pl.Time),
    ],
)
def test_coerce_string_to_temporal(dtype, values, expected_dtype):
    """coerce=True parses ISO strings into temporal dtypes (#2875)."""
    schema = pa.DataFrameSchema(
        {"c": pa.Column(dtype, nullable=True)}, coerce=True
    )
    validated = schema.validate(_string_frame(values))
    assert validated.schema["c"] == expected_dtype
    assert validated["c"].null_count() == values.count(None)


@requires_string_temporal_parser
def test_coerce_string_to_temporal_dataframe_model():
    """DataFrameModel annotations coerce ISO strings to temporal dtypes."""

    class TemporalSchema(pa.DataFrameModel):
        d: datetime.date
        dt: datetime.datetime
        t: datetime.time

        class Config:
            coerce = True

    df = pl.DataFrame(
        {
            "d": ["2025-01-15"],
            "dt": ["2025-01-15T10:30:00"],
            "t": ["10:30:00"],
        }
    )
    validated = TemporalSchema.validate(df)
    assert validated.schema["d"] == pl.Date
    assert validated.schema["dt"] == pl.Datetime("us")
    assert validated.schema["t"] == pl.Time
    assert validated["d"].to_list() == [datetime.date(2025, 1, 15)]
    assert validated["dt"].to_list() == [
        datetime.datetime(2025, 1, 15, 10, 30)
    ]
    assert validated["t"].to_list() == [datetime.time(10, 30)]


@requires_string_temporal_parser
def test_coerce_string_to_date_wildcard_mixed_dtypes():
    """A dataframe-level Date dtype parses String columns and casts others."""
    lf = pl.LazyFrame(
        {
            "s": ["2025-01-15"],
            "d": [datetime.date(2025, 1, 2)],
            "i": [3],
        }
    )
    coerced = pe.Date().coerce(lf)
    assert isinstance(coerced, pl.LazyFrame)
    assert dict(coerced.collect_schema()) == {
        "s": pl.Date,
        "d": pl.Date,
        "i": pl.Date,
    }
    assert coerced.collect().to_dict(as_series=False) == {
        "s": [datetime.date(2025, 1, 15)],
        "d": [datetime.date(2025, 1, 2)],
        "i": [datetime.date(1970, 1, 4)],
    }

    validated = pa.DataFrameSchema(dtype=pl.Date, coerce=True).validate(
        pl.DataFrame({"d": ["2025-01-15"], "n": [1]})
    )
    assert validated["d"].to_list() == [datetime.date(2025, 1, 15)]
    assert validated["n"].to_list() == [datetime.date(1970, 1, 2)]


@requires_string_temporal_parser
def test_coerce_named_column_leaves_other_columns():
    """Coercing one named String column does not cast the others."""
    lf = pl.LazyFrame({"s": ["2025-01-15"], "i": [3]})
    coerced = pe.Date().coerce(PolarsData(lf, "s"))
    assert isinstance(coerced, pl.LazyFrame)
    assert dict(coerced.collect_schema()) == {"s": pl.Date, "i": pl.Int64}


@requires_string_temporal_parser
@pytest.mark.parametrize(
    "time_zone, value, expected",
    [
        (
            "UTC",
            "2025-01-15T10:30:00",
            datetime.datetime(
                2025, 1, 15, 10, 30, tzinfo=datetime.timezone.utc
            ),
        ),
        (
            "UTC",
            "2025-01-15T10:30:00Z",
            datetime.datetime(
                2025, 1, 15, 10, 30, tzinfo=datetime.timezone.utc
            ),
        ),
        (
            "UTC",
            "2025-01-15T10:30:00+02:00",
            datetime.datetime(
                2025, 1, 15, 8, 30, tzinfo=datetime.timezone.utc
            ),
        ),
    ],
)
def test_coerce_string_to_timezone_aware_datetime(time_zone, value, expected):
    """Timezone-aware targets accept naive and offset timestamp strings."""
    schema = pa.DataFrameSchema(
        {"c": pa.Column(pl.Datetime("us", time_zone))}, coerce=True
    )
    validated = schema.validate(_string_frame([value]))
    assert validated.schema["c"] == pl.Datetime("us", time_zone)
    result = validated["c"].to_list()[0]
    assert result == expected


@requires_string_temporal_parser
def test_coerce_string_temporal_nulls_and_nullable_check():
    """Nulls survive coercion and are rejected only by nullable=False."""
    df = _string_frame(["2025-01-15", None])
    nullable = pa.DataFrameSchema(
        {"c": pa.Column(pl.Date, nullable=True)}, coerce=True
    )
    validated = nullable.validate(df)
    assert validated["c"].to_list() == [datetime.date(2025, 1, 15), None]

    non_nullable = pa.DataFrameSchema(
        {"c": pa.Column(pl.Date, nullable=False)}, coerce=True
    )
    with pytest.raises(pandera.errors.SchemaError, match="non-nullable"):
        non_nullable.validate(df)


@requires_string_temporal_parser
@pytest.mark.parametrize(
    "dtype, values",
    [
        (pe.Date(), ["2025-01-15", "not-a-date"]),
        (pe.Date(), ["2025-01-15", "bad", None]),
        (pe.DateTime(), ["2025-01-15T10:30:00", "not-a-date"]),
        (pe.Time(), ["10:30:00", "not-a-date"]),
    ],
)
def test_try_coerce_string_temporal_reports_invalid_values(dtype, values):
    """Invalid strings are the only non-null failure cases (#2875)."""
    container = PolarsData(_string_frame(values).lazy(), "c")
    with pytest.raises(pandera.errors.ParserError) as exc_info:
        dtype.try_coerce(container)
    failures = exc_info.value.failure_cases["c"].to_list()
    assert "not-a-date" in failures or "bad" in failures
    assert "2025-01-15" not in failures
    assert "2025-01-15T10:30:00" not in failures
    assert "10:30:00" not in failures


@requires_string_temporal_parser
def test_schema_coerce_string_temporal_failure_cases():
    """Schema validation reports the invalid temporal string."""
    schema = pa.DataFrameSchema(
        {"c": pa.Column(pl.Date, nullable=True)}, coerce=True
    )
    with pytest.raises(pandera.errors.SchemaErrors) as exc_info:
        schema.validate(_string_frame(["2025-01-15", "not-a-date"]), lazy=True)
    failure_cases = exc_info.value.failure_cases["failure_case"].to_list()
    assert "not-a-date" in failure_cases
    assert "2025-01-15" not in failure_cases


def test_coerce_non_string_sources_to_date_still_cast():
    """Non-String sources keep the existing cast behavior."""
    already = pe.Date().coerce(
        pl.LazyFrame({"c": [datetime.date(2025, 1, 15)]})
    )
    assert already.collect()["c"].to_list() == [datetime.date(2025, 1, 15)]

    from_datetime = pe.Date().coerce(
        pl.LazyFrame({"c": [datetime.datetime(2025, 1, 15, 10, 30)]})
    )
    assert from_datetime.collect()["c"].to_list() == [
        datetime.date(2025, 1, 15)
    ]

    from_int = pe.Date().coerce(pl.LazyFrame({"c": [1, 2]}))
    assert from_int.collect()["c"].to_list() == [
        datetime.date(1970, 1, 2),
        datetime.date(1970, 1, 3),
    ]


@requires_string_temporal_parser
def test_coerce_all_null_string_to_temporal():
    """An all-null String column coerces to a temporal dtype."""
    df = pl.DataFrame({"c": [None, None]}, schema={"c": pl.String})
    for dtype in (pl.Date, pl.Datetime, pl.Time):
        schema = pa.DataFrameSchema(
            {"c": pa.Column(dtype, nullable=True)}, coerce=True
        )
        validated = schema.validate(df)
        assert validated["c"].null_count() == 2
