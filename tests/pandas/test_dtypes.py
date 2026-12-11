"""Tests a variety of python and pandas dtypes, and tests some specific
coercion examples."""

# pylint doesn't know about __init__ generated with dataclass

import dataclasses
import datetime
import inspect
import re
import sys
from decimal import Decimal
from typing import Any, NamedTuple

import hypothesis
import numpy as np
import pandas as pd
import pytest
from _pytest.mark.structures import ParameterSet
from _pytest.python import Metafunc
from hypothesis import strategies as st
from pandas import DatetimeTZDtype, to_datetime

import pandera.pandas as pa
from pandera.engines import numpy_engine, pandas_engine
from pandera.engines.pandas_engine import PANDAS_3_0_0_PLUS
from pandera.engines.utils import pandas_version
from pandera.system import FLOAT_128_AVAILABLE

# List dtype classes and associated pandas alias,
# except for parameterizable dtypes that should also list examples of
# instances.
from pandera.typing.geopandas import GEOPANDAS_INSTALLED

# register different TypedDict type depending on python version
if sys.version_info >= (3, 12):
    from typing import TypedDict
else:
    from typing_extensions import TypedDict  # noqa


int_dtypes = {
    int: "int64",
    pa.Int: "int64",
    pa.Int8: "int8",
    pa.Int16: "int16",
    pa.Int32: "int32",
    pa.Int64: "int64",
    np.int8: "int8",
    np.int16: "int16",
    np.int32: "int32",
    np.int64: "int64",
}

nullable_int_dtypes = {
    pandas_engine.INT8: "Int8",
    pandas_engine.INT16: "Int16",
    pandas_engine.INT32: "Int32",
    pandas_engine.INT64: "Int64",
}

uint_dtypes = {
    pa.UInt: "uint64",
    pa.UInt8: "uint8",
    pa.UInt16: "uint16",
    pa.UInt32: "uint32",
    pa.UInt64: "uint64",
    np.uint8: "uint8",
    np.uint16: "uint16",
    np.uint32: "uint32",
    np.uint64: "uint64",
}

nullable_uint_dtypes = {
    pandas_engine.UINT8: "UInt8",
    pandas_engine.UINT16: "UInt16",
    pandas_engine.UINT32: "UInt32",
    pandas_engine.UINT64: "UInt64",
}

float_dtypes = {
    float: "float",
    pa.Float: "float64",
    pa.Float16: "float16",
    pa.Float32: "float32",
    pa.Float64: "float64",
    np.float16: "float16",
    np.float32: "float32",
    np.float64: "float64",
}

complex_dtypes = {
    complex: "complex",
    pa.Complex: "complex128",
    pa.Complex64: "complex64",
    pa.Complex128: "complex128",
}

if FLOAT_128_AVAILABLE:
    float_dtypes.update(
        {
            pa.Float128: "float128",
            np.float128: "float128",
        }
    )
    complex_dtypes.update(
        {
            pa.Complex256: "complex256",
            np.complex256: "complex256",
        }
    )

NULLABLE_FLOAT_DTYPES = {
    pandas_engine.FLOAT32: "Float32",
    pandas_engine.FLOAT64: "Float64",
}

boolean_dtypes = {bool: "bool", pa.Bool: "bool", np.bool_: "bool"}
nullable_boolean_dtypes = {pd.BooleanDtype: "boolean", pa.BOOL: "boolean"}

_default_string_alias = str(pandas_engine.Engine.dtype(str))
string_dtypes = {
    str: _default_string_alias,
    pa.String: _default_string_alias,
    np.str_: np.str_,
}

if PANDAS_3_0_0_PLUS:
    nullable_string_dtypes = {pd.StringDtype: "str"}
    if pandas_engine.PYARROW_INSTALLED:
        nullable_string_dtypes.update(
            {pd.StringDtype(storage="pyarrow"): "str"}  # type: ignore
        )
else:
    nullable_string_dtypes = {pd.StringDtype: "string"}
    if pandas_engine.PYARROW_INSTALLED:
        nullable_string_dtypes.update(
            {pd.StringDtype(storage="pyarrow"): "string[pyarrow]"}  # type: ignore
        )

object_dtypes = {object: "object", np.object_: "object"}

category_dtypes = {
    pa.Category: "category",
    pa.Category(["A", "B"], ordered=True): pd.CategoricalDtype(
        ["A", "B"], ordered=True
    ),
    pd.CategoricalDtype(["A", "B"], ordered=True): pd.CategoricalDtype(
        ["A", "B"], ordered=True
    ),
}

timestamp_dtypes = {
    datetime.datetime: "datetime64[ns]",
    np.datetime64: "datetime64[ns]",
    pa.Timestamp: "datetime64[ns]",
    pd.DatetimeTZDtype(tz="CET"): "datetime64[ns, CET]",
    pandas_engine.DateTime: "datetime64[ns]",
    pandas_engine.DateTime(unit="ns", tz="CET"): "datetime64[ns, CET]",  # type: ignore
}

timedelta_dtypes = {
    datetime.timedelta: "timedelta64",
    np.timedelta64: "timedelta64",
    pd.Timedelta: "timedelta64",
    pa.Timedelta: "timedelta64",
}

period_dtypes = {pd.PeriodDtype(freq="D"): "period[D]"}
# Series.astype does not accept a string alias for SparseDtype.
sparse_dtypes = {
    pd.SparseDtype: pd.SparseDtype(),
    pd.SparseDtype(np.float64): pd.SparseDtype(np.float64),
}
interval_dtypes = {pd.IntervalDtype(subtype=np.int64): "interval[int64]"}

dtype_fixtures: list[tuple[dict, list]] = [
    (int_dtypes, [-1]),
    (nullable_int_dtypes, [-1, None]),
    (uint_dtypes, [1]),
    (nullable_uint_dtypes, [1, None]),
    (float_dtypes, [1.0]),
    *(
        []
        if NULLABLE_FLOAT_DTYPES is None
        else [(NULLABLE_FLOAT_DTYPES, [1.0, None])]
    ),
    (complex_dtypes, [complex(1)]),
    (boolean_dtypes, [True, False]),
    (nullable_boolean_dtypes, [True, None]),
    (string_dtypes, ["A", "B"]),
    (object_dtypes, ["A", "B"]),
    (nullable_string_dtypes, [1, 2, None]),
    (category_dtypes, [1, 2, None]),
    (  # type: ignore
        timestamp_dtypes,
        pd.to_datetime(["2019/01/01", "2018/05/21"]).to_series(),
    ),
    (  # type: ignore
        period_dtypes,
        pd.to_datetime(["2019/01/01", "2018/05/21"])
        .to_period("D")
        .to_series(),
    ),
    (sparse_dtypes, pd.Series([1, None], dtype=pd.SparseDtype(float))),  # type: ignore
    (interval_dtypes, pd.interval_range(-10.0, 10.0).to_series()),  # type: ignore
]


if GEOPANDAS_INSTALLED:
    from shapely.geometry import Polygon

    from pandera.engines.geopandas_engine import Geometry

    geometry_dtypes = {Geometry: "geometry"}
    dtype_fixtures.append(
        (geometry_dtypes, [Polygon(((0, 0), (0, 1), (1, 1)))])
    )


def pretty_param(*values: Any, **kw: Any) -> ParameterSet:
    """Return a pytest parameter with a human-readable id."""
    id_ = kw.pop("id", None)
    if not id_:
        id_ = "-".join(
            (
                f"{val.__module__}.{val.__name__}"
                if inspect.isclass(val)
                else repr(val)
            )
            for val in values
        )
    return pytest.param(*values, id=id_, **kw)


def pytest_generate_tests(metafunc: Metafunc) -> None:
    """Inject `dtype`, `data_type` (filter pandera DataTypes), `alias`, `data`
    fixtures from `dtype_fixtures`.
    """
    fixtures = [
        fixture
        for fixture in ("data_type", "dtype", "pd_dtype", "data")
        if fixture in metafunc.fixturenames
    ]
    arg_names = ",".join(fixtures)

    if arg_names:
        arg_values = []
        for dtypes, data in dtype_fixtures:
            for dtype, pd_dtype in dtypes.items():
                if "data_type" in fixtures and not (
                    isinstance(dtype, pa.DataType)
                    or (
                        inspect.isclass(dtype)
                        and issubclass(dtype, pa.DataType)
                    )
                ):
                    # not a pa.DataType class or instance
                    continue

                params = [dtype]
                if "pd_dtype" in fixtures:
                    params.append(pd_dtype)
                if "data" in fixtures:
                    params.append(data)
                arg_values.append(pretty_param(*params))

        metafunc.parametrize(arg_names, arg_values)


def test_datatype_init(data_type: Any):
    """Test that a default pa.DataType can be constructed."""
    if not inspect.isclass(data_type):
        pytest.skip(
            "test_datatype_init tests pa.DataType classes, not instances."
        )
    assert isinstance(data_type(), pa.DataType)

    with pytest.raises(TypeError, match="DataType may not be instantiated"):
        pa.dtypes.DataType()


def test_datatype_call():
    """Test DataType call method."""

    class CustomDataType(pa.dtypes.DataType):
        """Custom data type."""

        def coerce(self, data_container: list[int]) -> list[str]:
            """Convert list of ints into a list of strings."""
            return [str(x) for x in data_container]

    custom_dtype = CustomDataType()
    coerced_data = custom_dtype([1, 2, 3, 4, 5])
    assert coerced_data == ["1", "2", "3", "4", "5"]


def test_datatype_alias(data_type: Any, pd_dtype: Any):
    """Test that a default pa.DataType can be constructed."""
    assert str(pandas_engine.Engine.dtype(data_type)) == str(pd_dtype)


def test_frozen_datatype(data_type: Any):
    """Test that pa.DataType instances are immutable."""
    data_type = data_type() if inspect.isclass(data_type) else data_type
    with pytest.raises(dataclasses.FrozenInstanceError):
        data_type.foo = 1


def test_invalid_pandas_extension_dtype():
    """Test that an invalid dtype is rejected."""
    with pytest.raises(TypeError):
        pandas_engine.Engine.dtype(
            pd.PeriodDtype
        )  # PerioDtype has required parameters


def test_check_equivalent(dtype: Any, pd_dtype: Any):
    """Test that a pandas-compatible dtype can be validated by check()."""
    if pandas_engine.PYARROW_INSTALLED and dtype == "string[pyarrow]":
        pytest.skip("`string[pyarrow]` gets parsed to type `string` by pandas")
    actual_dtype = pandas_engine.Engine.dtype(pd_dtype)
    expected_dtype = pandas_engine.Engine.dtype(dtype)
    assert actual_dtype.check(expected_dtype)


def test_check_not_equivalent(dtype: Any):
    """Test that check() rejects non-equivalent dtypes."""
    if str(pandas_engine.Engine.dtype(dtype)) == "object":
        actual_dtype = pandas_engine.Engine.dtype(int)
    else:
        actual_dtype = pandas_engine.Engine.dtype(object)
    expected_dtype = pandas_engine.Engine.dtype(dtype)
    assert actual_dtype.check(expected_dtype) is False


def test_coerce_no_cast(dtype: Any, pd_dtype: Any, data: list[Any]):
    """Test that dtypes can be coerced without casting."""
    expected_dtype = pandas_engine.Engine.dtype(dtype)

    if isinstance(pd_dtype, str) and "datetime64" in pd_dtype:
        # handle dtype case
        tz_match = re.match(r"datetime64\[ns, (.+)\]", pd_dtype)
        tz = None if not tz_match else tz_match.group(1)
        # pandas 3.0 doesn't allow astype from timezone-naive to timezone-aware
        if PANDAS_3_0_0_PLUS and tz is not None:
            pytest.skip(
                "pandas 3.0 doesn't allow astype from timezone-naive to timezone-aware"
            )
        if pandas_version().release >= (2, 0, 0):
            series = pd.Series(data, dtype=pd_dtype).dt.tz_localize(tz)
        else:
            series = pd.Series(data, dtype=pd_dtype)  # type: ignore[assignment]
    else:
        series = pd.Series(data, dtype=pd_dtype)  # type: ignore[assignment]

    coerced_series = expected_dtype.coerce(series)

    # pandas 3.0 uses StringDtype(na_value=nan) for str; .equals() can be
    # False when comparing old string vs new str dtype even with same values
    if PANDAS_3_0_0_PLUS and dtype in (
        str,
        np.str_,
        pa.String,
        pd.StringDtype,
    ):
        pd.testing.assert_series_equal(
            series.astype(object),
            coerced_series.astype(object),
            check_dtype=False,
        )
    else:
        assert series.equals(coerced_series)
    assert expected_dtype.check(
        pandas_engine.Engine.dtype(coerced_series.dtype)
    )

    df = pd.DataFrame({"col": series})
    coerced_df = expected_dtype.coerce(df)

    if PANDAS_3_0_0_PLUS and dtype in (
        str,
        np.str_,
        pa.String,
        pd.StringDtype,
    ):
        pd.testing.assert_frame_equal(
            df.astype({"col": object}),
            coerced_df.astype({"col": object}),
            check_dtype=False,
        )
    else:
        assert df.equals(coerced_df)
    assert expected_dtype.check(
        pandas_engine.Engine.dtype(coerced_df["col"].dtype)
    )


def _flatten_dtypesdict(*dtype_kinds):
    return [
        (datatype, pd_dtype)
        for dtype_kind in dtype_kinds
        for datatype, pd_dtype in dtype_kind.items()
    ]


numeric_dtypes = _flatten_dtypesdict(
    int_dtypes,
    uint_dtypes,
    float_dtypes,
    complex_dtypes,
    boolean_dtypes,
)


nullable_numeric_dtypes = _flatten_dtypesdict(
    nullable_int_dtypes,
    nullable_uint_dtypes,
    NULLABLE_FLOAT_DTYPES,
    nullable_boolean_dtypes,
    *([NULLABLE_FLOAT_DTYPES] if NULLABLE_FLOAT_DTYPES else []),
)


nominal_dtypes = _flatten_dtypesdict(
    string_dtypes,
    nullable_string_dtypes,
    category_dtypes,
)


@pytest.mark.parametrize(
    "dtypes, examples",
    [
        (numeric_dtypes, [1]),
        (nullable_numeric_dtypes, [1, None]),
        (nominal_dtypes, ["A", "B"]),
    ],
)
@hypothesis.given(st.data())
def test_coerce_cast(dtypes, examples, data):
    """Test that dtypes can be coerced with casting."""
    _, from_pd_dtype = data.draw(st.sampled_from(dtypes))
    to_datatype, _ = data.draw(st.sampled_from(dtypes))

    expected_dtype = pandas_engine.Engine.dtype(to_datatype)

    series = pd.Series(examples, dtype=from_pd_dtype)
    coerced_dtype = expected_dtype.coerce(series).dtype
    assert expected_dtype.check(pandas_engine.Engine.dtype(coerced_dtype))
    df = pd.DataFrame({"col": examples}, dtype=from_pd_dtype)
    coerced_dtype = expected_dtype.coerce(df)["col"].dtype
    assert expected_dtype.check(pandas_engine.Engine.dtype(coerced_dtype))


dt_examples_to_coerce = [
    "2021-09-01",
    datetime.datetime(2021, 1, 7),
    pd.NaT,
    "not_a_date",
]


@pytest.mark.parametrize(
    "examples, type_, failure_indices",
    [
        (["a", 0, "b"], int, [0, 2]),
        (dt_examples_to_coerce, datetime.datetime, [3]),
        (dt_examples_to_coerce, DatetimeTZDtype(tz="UTC"), [3]),
    ],
)
def test_try_coerce(examples, type_, failure_indices):
    """Test that try_coerce raises a ParseError."""
    data_type = pandas_engine.Engine.dtype(type_)
    data = pd.Series(examples)

    with pytest.raises(pa.errors.ParserError):
        data_type.try_coerce(data)

    try:
        data_type.try_coerce(data)
    except pa.errors.ParserError as exc:
        assert exc.failure_cases["index"].to_list() == failure_indices


@pytest.mark.parametrize(
    "examples, type_, has_tz",
    [
        (
            ["2022-04-30T00:00:00Z", "2022-04-30T00:00:01Z"],
            DatetimeTZDtype(tz="UTC"),
            True,
        ),
        (
            ["2022-04-30T00:00:00Z", "2022-04-30T00:00:01Z"],
            DatetimeTZDtype(tz="CET"),
            True,
        ),
        (
            ["2022-04-30T00:00:00", "2022-04-30T00:00:01"],
            DatetimeTZDtype(tz="UTC"),
            True,
        ),
        (
            ["2022-04-30T00:00:00Z", "2022-04-30T00:00:01Z"],
            pandas_engine.DateTime,
            False,
        ),
        (
            ["2022-04-30T00:00:00", "2022-04-30T00:00:01"],
            pandas_engine.DateTime,
            False,
        ),
    ],
)
@pytest.mark.parametrize("is_index", [True, False])
def test_coerce_dt(examples, type_, has_tz, is_index):
    """Test coercion of Series and Indexes to DateTime with and without Time Zones."""
    data = pd.Index(examples) if is_index else pd.Series(examples)
    data_type = pandas_engine.Engine.dtype(type_)
    if has_tz:
        expected = [
            to_datetime("2022-04-30 00:00:00", utc=True),
            to_datetime("2022-04-30 00:00:01", utc=True),
        ]
    else:
        expected = [
            to_datetime("2022-04-30 00:00:00"),
            to_datetime("2022-04-30 00:00:01"),
        ]
    assert data_type.try_coerce(data).to_list() == expected


def test_coerce_dt_with_mixed_offsets():
    """Test coercion of mixed-offset strings to a timezone-naive DateTime."""
    data = pd.Series(
        [
            "2023-10-30T11:27:20.082372+01:00",
            "2023-10-27T15:37:25.562608+02:00",
        ]
    )
    data_type = pandas_engine.Engine.dtype(pandas_engine.DateTime)

    coerced = data_type.try_coerce(data)

    expected = [
        to_datetime("2023-10-30T10:27:20.082372"),
        to_datetime("2023-10-27T13:37:25.562608"),
    ]
    assert coerced.to_list() == expected


def test_coerce_string():
    """Test that strings can be coerced."""
    data = pd.Series([1, None], dtype="Int32")
    coerced = pandas_engine.Engine.dtype(str).coerce(data).to_list()
    assert isinstance(coerced[0], str)
    assert pd.isna(coerced[1])


class TestStringDtypeAlignment:
    """Tests for issue #2227: Series[str] should resolve to the correct
    string dtype depending on the pandas version."""

    def test_str_resolves_by_pandas_version(self):
        """str resolves to NpString for pandas < 3, STRING for pandas >= 3."""
        resolved = pandas_engine.Engine.dtype(str)
        if PANDAS_3_0_0_PLUS:
            assert isinstance(resolved, pandas_engine.STRING)
        else:
            assert isinstance(resolved, pandas_engine.NpString)

    def test_dtypes_string_resolves_by_pandas_version(self):
        """pa.String resolves to NpString for pandas < 3, STRING for pandas >= 3."""
        resolved = pandas_engine.Engine.dtype(pa.String)
        if PANDAS_3_0_0_PLUS:
            assert isinstance(resolved, pandas_engine.STRING)
        else:
            assert isinstance(resolved, pandas_engine.NpString)

    def test_np_str_always_resolves_to_npstring(self):
        """np.str_ should always resolve to NpString regardless of pandas
        version, preserving explicit numpy string semantics."""
        resolved = pandas_engine.Engine.dtype(np.str_)
        assert isinstance(resolved, pandas_engine.NpString)

    def test_str_alias_resolves_consistently(self):
        """Engine.dtype(str) and Engine.dtype('str') should resolve to the
        same type."""
        from_builtin = pandas_engine.Engine.dtype(str)
        from_string = pandas_engine.Engine.dtype("str")
        assert type(from_builtin) is type(from_string)
        assert from_builtin == from_string

    def test_schema_str_matches_dataframe_dtype(self):
        """Series[str] schema dtype should be compatible with the dtype
        pandas assigns to string data."""
        df = pd.DataFrame({"col": ["hello", "world"]})
        inferred_dtype = pandas_engine.Engine.dtype(df.dtypes["col"])
        schema_dtype = pandas_engine.Engine.dtype(str)
        assert schema_dtype.check(inferred_dtype)

    def test_dataframe_model_str_column(self):
        """A DataFrameModel with Series[str] should validate a DataFrame
        containing string data on any pandas version."""
        from pandera.pandas import DataFrameModel
        from pandera.typing import Series as TypedSeries

        class StrModel(DataFrameModel):
            col: TypedSeries[str]

        df = pd.DataFrame({"col": ["foo", "bar"]})
        StrModel.validate(df)

    def test_dataframe_model_str_column_schema_dtype(self):
        """Series[str] column dtype is NpString for pandas < 3, STRING for pandas >= 3."""
        from pandera.pandas import DataFrameModel
        from pandera.typing import Series as TypedSeries

        class StrModel(DataFrameModel):
            col: TypedSeries[str]

        schema = StrModel.to_schema()
        col_dtype = schema.columns["col"].dtype
        if PANDAS_3_0_0_PLUS:
            assert type(col_dtype) is pandas_engine.STRING
        else:
            assert type(col_dtype) is pandas_engine.NpString


@pytest.mark.skipif(
    not pandas_engine.PYARROW_INSTALLED,
    reason="pyarrow required",
)
class TestArrowStringSerializationRoundTrip:
    """ArrowString and STRING should be distinguishable after serialization round-trips."""

    def test_arrow_string_str_is_unique(self):
        """ArrowString's string representation should differ from STRING's
        when both use pyarrow storage, so serialization can distinguish them."""
        import pyarrow

        arrow_str = pandas_engine.Engine.dtype(pd.ArrowDtype(pyarrow.string()))
        pandas_str = pandas_engine.Engine.dtype(
            pd.StringDtype(storage="pyarrow")
        )
        assert str(arrow_str) != str(pandas_str)

    def test_arrow_string_roundtrip_via_alias(self):
        """The 'arrow_string' alias should round-trip through Engine.dtype."""
        resolved = pandas_engine.Engine.dtype("arrow_string")
        assert isinstance(resolved, pandas_engine.ArrowString)
        assert str(resolved) == "arrow_string"

    def test_string_pyarrow_resolves_to_STRING(self):
        """'string[pyarrow]' should resolve to STRING, not ArrowString."""
        resolved = pandas_engine.Engine.dtype("string[pyarrow]")
        assert isinstance(resolved, pandas_engine.STRING)

    def test_arrow_dtype_resolves_to_ArrowString(self):
        """pd.ArrowDtype(pyarrow.string()) should resolve to ArrowString."""
        import pyarrow

        resolved = pandas_engine.Engine.dtype(pd.ArrowDtype(pyarrow.string()))
        assert isinstance(resolved, pandas_engine.ArrowString)

    def test_schema_json_roundtrip_preserves_arrow_string(self):
        """Serializing and deserializing a schema with ArrowString should
        preserve the ArrowString dtype, not collapse it to STRING."""
        import pyarrow

        from pandera.pandas import DataFrameModel, DataFrameSchema
        from pandera.typing import Series as TypedSeries

        class ArrowModel(DataFrameModel):
            col: TypedSeries[pyarrow.string]

        original = ArrowModel.to_schema()
        assert isinstance(
            original.columns["col"].dtype, pandas_engine.ArrowString
        )

        roundtripped = DataFrameSchema.from_json(original.to_json())
        assert isinstance(
            roundtripped.columns["col"].dtype, pandas_engine.ArrowString
        )

    def test_schema_json_roundtrip_preserves_string_pyarrow(self):
        """Serializing and deserializing a schema with STRING(pyarrow)
        should preserve the STRING dtype, not turn into ArrowString."""
        from typing import Annotated

        from pandera.pandas import DataFrameModel, DataFrameSchema
        from pandera.typing import Series as TypedSeries

        # pandas >= 2.3 adds na_value; older versions only accept storage.
        if len(inspect.signature(pd.StringDtype).parameters) >= 2:
            str_dtype_ann = Annotated[pd.StringDtype, "pyarrow", pd.NA]
        else:
            str_dtype_ann = Annotated[pd.StringDtype, "pyarrow"]

        class PandasArrowModel(DataFrameModel):
            col: TypedSeries[str_dtype_ann]

        original = PandasArrowModel.to_schema()
        assert isinstance(original.columns["col"].dtype, pandas_engine.STRING)

        roundtripped = DataFrameSchema.from_json(original.to_json())
        assert isinstance(
            roundtripped.columns["col"].dtype, pandas_engine.STRING
        )

    def test_pyarrow_dtype_lookup_does_not_change_arrow_string_resolution(
        self,
    ):
        """Resolving another pyarrow-backed dtype should not replace
        pandas ArrowString with the pyarrow-engine variant."""
        import pyarrow

        pandas_engine.Engine.dtype(
            pd.ArrowDtype(pyarrow.list_(pyarrow.string()))
        )

        resolved = pandas_engine.Engine.dtype(pd.ArrowDtype(pyarrow.string()))

        assert isinstance(resolved, pandas_engine.ArrowString)
        assert str(resolved) == "arrow_string"

    def test_schema_arrow_string_stays_stable_after_pyarrow_dtype_lookup(
        self,
    ):
        """Schema construction should keep using pandas ArrowString after
        resolving another pyarrow-backed dtype."""
        import pyarrow

        from pandera.pandas import DataFrameModel
        from pandera.typing import Series as TypedSeries

        pandas_engine.Engine.dtype(
            pd.ArrowDtype(pyarrow.list_(pyarrow.string()))
        )

        class ArrowModel(DataFrameModel):
            col: TypedSeries[pyarrow.string]

        schema = ArrowModel.to_schema()

        assert isinstance(
            schema.columns["col"].dtype, pandas_engine.ArrowString
        )


def test_default_numeric_dtypes():
    """
    Test that default numeric dtypes int, float and complex are consistent.
    """
    default_int_dtype = pd.Series([1]).dtype
    assert (
        pandas_engine.Engine.dtype(default_int_dtype)
        == pandas_engine.Engine.dtype(int)
        == pandas_engine.Engine.dtype("int")
    )

    default_float_dtype = pd.Series([1.0]).dtype
    assert (
        pandas_engine.Engine.dtype(default_float_dtype)
        == pandas_engine.Engine.dtype(float)
        == pandas_engine.Engine.dtype("float")
    )

    default_complex_dtype = pd.Series([complex(1)]).dtype
    assert (
        pandas_engine.Engine.dtype(default_complex_dtype)
        == pandas_engine.Engine.dtype(complex)
        == pandas_engine.Engine.dtype("complex")
    )


@pytest.mark.parametrize(
    "alias, np_dtype",
    [
        (alias, np_dtype)
        for alias, np_dtype in np.sctypeDict.items()
        # int, uint have different bitwidth under pandas and numpy.
        # str is intentionally mapped to pandas StringDtype, not numpy str_.
        if np_dtype != np.void and alias not in ("int", "uint", "str")
    ],
)
def test_numpy_dtypes(alias, np_dtype):
    """Test that all pandas-compatible numpy dtypes are understood."""
    try:
        np.dtype(alias)
    except TypeError:
        # not a valid alias
        assert pandas_engine.Engine.dtype(np_dtype)
    else:
        assert pandas_engine.Engine.dtype(alias) == pandas_engine.Engine.dtype(
            np_dtype
        )


def test_numpy_string():
    """
    Test that numpy string dtype check identifies the correct failure case.
    """
    schema: pa.DataFrameSchema = pa.DataFrameSchema(
        columns={
            "col1": pa.Column(str),
        }
    )
    df: pd.DataFrame = pd.DataFrame({"col1": ["1", "2", 3]})
    try:
        print(schema(df, lazy=True))
    except pa.errors.SchemaErrors as exc:
        assert exc.failure_cases["failure_case"].item() == 3
        assert exc.failure_cases["index"].item() == 2


@pytest.mark.parametrize(
    "examples",
    [
        pretty_param(param)
        for param in [
            ["A", "B"],  # string
            [b"foo", b"bar"],  # bytes
            [1, 2, 3],  # integer
            ["a", datetime.date(2013, 1, 1)],  # mixed
            ["a", 1],  # mixed-integer
            [1, 2, 3.5, "foo"],  # mixed-integer-float
            [1.0, 2.0, 3.5],  # floating
            [Decimal(1), Decimal(2.0)],  # decimal
            [pd.Timestamp("20130101")],  # datetime
            [datetime.date(2013, 1, 1)],  # date
            [datetime.timedelta(0, 1, 1)],  # timedelta
            pd.Series(list("aabc")).astype("category"),  # categorical
            [datetime.date(2022, 1, 1)],  # date,
        ]
    ],
)
def test_inferred_dtype(examples: pd.Series):
    """Test compatibility with pd.api.types.infer_dtype's outputs."""
    alias = pd.api.types.infer_dtype(examples)
    if "mixed" in alias or alias == "string":
        # infer_dtype returns "string"
        # In pandas 3.0+, Series defaults to StringDtype, before it was object
        if PANDAS_3_0_0_PLUS and alias == "string":
            inferred_datatype = pandas_engine.Engine.dtype(pd.StringDtype())
        else:
            inferred_datatype = pandas_engine.Engine.dtype(object)
    else:
        inferred_datatype = pandas_engine.Engine.dtype(alias)

    if alias.startswith(("decimal", "date")):
        assert str(inferred_datatype).lower().startswith(alias)
    else:
        actual_dtype = pandas_engine.Engine.dtype(pd.Series(examples).dtype)
        assert actual_dtype.check(inferred_datatype)


@pytest.mark.parametrize(
    "int_dtype, expected",
    [(dtype, True) for dtype in (*int_dtypes, *nullable_int_dtypes)]
    + [("string", False)],  # type:ignore
)
def test_is_int(int_dtype: Any, expected: bool):
    """Test is_int."""
    pandera_dtype = pandas_engine.Engine.dtype(int_dtype)
    assert pa.dtypes.is_int(pandera_dtype) == expected


@pytest.mark.parametrize(
    "uint_dtype, expected",
    [(dtype, True) for dtype in (*uint_dtypes, *nullable_uint_dtypes)]
    + [("string", False)],  # type:ignore
)
def test_is_uint(uint_dtype: Any, expected: bool):
    """Test is_uint."""
    pandera_dtype = pandas_engine.Engine.dtype(uint_dtype)
    assert pa.dtypes.is_uint(pandera_dtype) == expected


@pytest.mark.parametrize(
    "schema_dtype, data_dtype",
    [
        ("int8", "uint8"),
        ("uint8", "int8"),
        ("int64", "uint64"),
        ("uint64", "int64"),
    ],
)
def test_integer_dtype_check_compares_signedness(schema_dtype, data_dtype):
    """Integers of equal width but different signedness are different dtypes.

    Without coercion the data must not validate: an unsigned schema would let
    negative values through, a signed one values above its maximum.
    """
    schema = pa.SeriesSchema(schema_dtype)
    data = pd.Series([0, 1], dtype=data_dtype)
    with pytest.raises(pa.errors.SchemaError, match="expected series"):
        schema.validate(data)
    assert schema.validate(data.astype(schema_dtype)) is not None


@pytest.mark.parametrize(
    "float_dtype, expected",
    [
        (dtype, True)
        for dtype in (
            *float_dtypes,
            *(NULLABLE_FLOAT_DTYPES if NULLABLE_FLOAT_DTYPES else []),
        )
    ]
    + [("string", False)],  # type: ignore
)
def test_is_float(float_dtype: Any, expected: bool):
    """Test is_float."""
    pandera_dtype = pandas_engine.Engine.dtype(float_dtype)
    assert pa.dtypes.is_float(pandera_dtype) == expected


@pytest.mark.parametrize(
    "complex_dtype, expected",
    [(dtype, True) for dtype in complex_dtypes] + [("string", False)],  # type: ignore
)
def test_is_complex(complex_dtype: Any, expected: bool):
    """Test is_complex."""
    pandera_dtype = pandas_engine.Engine.dtype(complex_dtype)
    assert pa.dtypes.is_complex(pandera_dtype) == expected


@pytest.mark.parametrize(
    "bool_dtype, expected",
    [(dtype, True) for dtype in (*boolean_dtypes, *nullable_boolean_dtypes)]
    + [("string", False)],
)
def test_is_bool(bool_dtype: Any, expected: bool):
    """Test is_bool."""
    pandera_dtype = pandas_engine.Engine.dtype(bool_dtype)
    assert pa.dtypes.is_bool(pandera_dtype) == expected


@pytest.mark.parametrize(
    "string_dtype, expected",
    [(dtype, True) for dtype in string_dtypes] + [("int", False)],  # type:ignore
)
def test_is_string(string_dtype: Any, expected: bool):
    """Test is_string."""
    pandera_dtype = pandas_engine.Engine.dtype(string_dtype)
    assert pa.dtypes.is_string(pandera_dtype) == expected


@pytest.mark.parametrize(
    "category_dtype, expected",
    [(dtype, True) for dtype in category_dtypes] + [("string", False)],
)
def test_is_category(category_dtype: Any, expected: bool):
    """Test is_category."""
    pandera_dtype = pandas_engine.Engine.dtype(category_dtype)
    assert pa.dtypes.is_category(pandera_dtype) == expected


@pytest.mark.parametrize(
    "datetime_dtype, expected",
    [(dtype, True) for dtype in timestamp_dtypes] + [("string", False)],
)
def test_is_datetime(datetime_dtype: Any, expected: bool):
    """Test is_datetime."""
    pandera_dtype = pandas_engine.Engine.dtype(datetime_dtype)
    assert pa.dtypes.is_datetime(pandera_dtype) == expected


@pytest.mark.parametrize(
    "timedelta_dtype, expected",
    [(dtype, True) for dtype in timedelta_dtypes] + [("string", False)],
)
def test_is_timedelta(timedelta_dtype: Any, expected: bool):
    """Test is_timedelta."""
    pandera_dtype = pandas_engine.Engine.dtype(timedelta_dtype)
    assert pa.dtypes.is_timedelta(pandera_dtype) == expected


def test_pandera_timedelta_dtype():
    """Test is pandera-native timedelta dtype."""
    assert pa.Timedelta().__str__() == "timedelta"


@pytest.mark.parametrize(
    "numeric_dtype, expected",
    [(dtype, True) for dtype, _ in numeric_dtypes] + [("string", False)],
)
def test_is_numeric(numeric_dtype: Any, expected: bool):
    """Test is_timedelta."""
    pandera_dtype = pandas_engine.Engine.dtype(numeric_dtype)
    assert pa.dtypes.is_numeric(pandera_dtype) == expected


def test_is_binary():
    """Test is_binary."""
    assert pa.dtypes.is_binary(pa.dtypes.Binary)
    assert pa.dtypes.is_binary(pa.dtypes.Binary())
    assert pa.dtypes.Binary().__str__() == "binary"


def test_python_typing_dtypes():
    """Test that supporting typing module dtypes work."""

    class PointDict(TypedDict):
        """Custom TypedDict type"""

        x: float
        y: float

    class PointTuple(NamedTuple):
        """Custom NamedTuple type"""

        x: float
        y: float

    schema = pa.DataFrameSchema(
        {
            "Dict_column": pa.Column(dict[str, int]),
            "List_column": pa.Column(list[float]),
            "Tuple_column": pa.Column(tuple[int, str, float]),
            "typeddict_column": pa.Column(PointDict),
            "namedtuple_column": pa.Column(PointTuple),
        },
    )

    class Model(pa.DataFrameModel):
        Dict_column: dict[str, int]
        List_column: list[float]
        Tuple_column: tuple[int, str, float]
        typeddict_column: PointDict
        namedtuple_column: PointTuple

    data = pd.DataFrame(
        {
            "Dict_column": [{"foo": 1, "bar": 2}],
            "List_column": [[1.0]],
            "Tuple_column": [(1, "bar", 1.0)],
            "typeddict_column": [PointDict(x=2.1, y=4.8)],
            "namedtuple_column": [PointTuple(x=9.2, y=1.6)],
        }
    )

    schema.validate(data)
    Model.validate(data)


@pytest.mark.skipif(
    sys.version_info < (3, 9),
    reason="standard collection generics are not supported in python < 3.9",
)
def test_python_std_list_dict_generics():
    """Test that supporting std list/dict generic dtypes work."""
    schema = pa.DataFrameSchema(
        {
            "dict_column": pa.Column(dict[str, int]),
            "list_column": pa.Column(list[float]),
            "tuple_column": pa.Column(tuple[int, str, float]),
        },
    )

    class Model(pa.DataFrameModel):
        dict_column: dict[str, int]
        list_column: list[float]
        tuple_column: tuple[int, str, float]

    data = pd.DataFrame(
        {
            "dict_column": [{"foo": 1, "bar": 2}],
            "list_column": [[1.0]],
            "tuple_column": [(1, "bar", 1.0)],
        }
    )
    schema.validate(data)
    Model.validate(data)


@pytest.mark.parametrize("nullable", [True, False])
@pytest.mark.parametrize(
    "data_dict",
    [
        {
            "dict_column": [{"foo": 1}, {"foo": 1, "bar": 2}, {}, None],
            "list_column": [[1.0], [1.0, 2.0], [], None],
        },
        {
            "dict_column": [{"foo": "1"}, {"foo": "1", "bar": "2"}, {}, None],
            "list_column": [["1.0"], ["1.0", "2.0"], [], None],
        },
    ],
)
def test_python_typing_handle_empty_list_dict_and_none(nullable, data_dict):
    """
    Test that None values for dicts and lists are handled by nullable check.
    """

    schema = pa.DataFrameSchema(
        {
            "dict_column": pa.Column(dict[str, int], nullable=nullable),
            "list_column": pa.Column(list[float], nullable=nullable),
        },
        coerce=True,
    )

    class Model(pa.DataFrameModel):
        dict_column: dict[str, int] = pa.Field(nullable=nullable)
        list_column: list[float] = pa.Field(nullable=nullable)

        class Config:
            coerce = True

    data = pd.DataFrame(data_dict)

    expected = pd.DataFrame(
        {
            "dict_column": [{"foo": 1}, {"foo": 1, "bar": 2}, {}, pd.NA],
            "list_column": [[1.0], [1.0, 2.0], [], pd.NA],
        }
    )

    if nullable:
        assert schema.validate(data).equals(expected)
        assert Model.validate(data).equals(expected)
    else:
        with pytest.raises(pa.errors.SchemaError):
            schema.validate(data)
        with pytest.raises(pa.errors.SchemaError):
            Model.validate(data)


@pytest.mark.skipif(
    sys.version_info < (3, 9),
    reason="standard collection generics are not supported in python < 3.9",
)
@pytest.mark.parametrize("nullable", [True, False])
@pytest.mark.parametrize(
    "data_dict",
    [
        {
            "dict_column": [{"foo": 1}, {"foo": 1, "bar": 2}, {}, None],
            "list_column": [[1.0], [1.0, 2.0], [], None],
        },
        {
            "dict_column": [{"foo": "1"}, {"foo": "1", "bar": "2"}, {}, None],
            "list_column": [["1.0"], ["1.0", "2.0"], [], None],
        },
    ],
)
def test_python_std_list_dict_empty_and_none(nullable, data_dict):
    """
    Test that None values for standard dicts and lists are handled by nullable
    check.
    """

    schema = pa.DataFrameSchema(
        {
            "dict_column": pa.Column(dict[str, int], nullable=nullable),
            "list_column": pa.Column(list[float], nullable=nullable),
        },
        coerce=True,
    )

    class Model(pa.DataFrameModel):
        dict_column: dict[str, int] = pa.Field(nullable=nullable)
        list_column: list[float] = pa.Field(nullable=nullable)

        class Config:
            coerce = True

    data = pd.DataFrame(data_dict)

    expected = pd.DataFrame(
        {
            "dict_column": [{"foo": 1}, {"foo": 1, "bar": 2}, {}, pd.NA],
            "list_column": [[1.0], [1.0, 2.0], [], pd.NA],
        }
    )

    if nullable:
        assert schema.validate(data).equals(expected)
        assert Model.validate(data).equals(expected)
    else:
        with pytest.raises(pa.errors.SchemaError):
            schema.validate(data)
        with pytest.raises(pa.errors.SchemaError):
            Model.validate(data)


def test_python_std_list_dict_error():
    """Test that non-standard dict/list invalid values raise Schema Error."""
    schema = pa.DataFrameSchema(
        {
            "dict_column": pa.Column(dict[str, int]),
            "list_column": pa.Column(list[float]),
        },
    )

    class Model(pa.DataFrameModel):
        dict_column: dict[str, int]
        list_column: list[float]

    data = pd.DataFrame(
        {
            "dict_column": [{"foo": 1}, {"foo": 1, "bar": "2"}, {}],
            "list_column": [[1.0], ["1.0", 2.0], []],
        }
    )

    for validator in (schema, Model):
        try:
            validator.validate(data, lazy=True)
        except pa.errors.SchemaErrors as exc:
            assert exc.failure_cases["failure_case"].iloc[0] == {
                "foo": 1,
                "bar": "2",
            }
            assert exc.failure_cases["failure_case"].iloc[1] == ["1.0", 2.0]


def test_python_tuple_dtype_type_and_validation():
    """PythonTuple should validate tuples rather than lists and coerce lists to tuples."""
    tuple_dtype = pandas_engine.Engine.dtype(tuple)
    assert tuple_dtype.type is tuple
    assert str(tuple_dtype) == str(tuple)
    assert tuple_dtype != pandas_engine.Engine.dtype(list)

    schema = pa.DataFrameSchema({"col": pa.Column(tuple)})
    validated = schema.validate(pd.DataFrame({"col": [(1, 2), ("a", "b")]}))
    assert validated["col"].tolist() == [(1, 2), ("a", "b")]

    with pytest.raises(pa.errors.SchemaError):
        schema.validate(pd.DataFrame({"col": [[1, 2]]}))

    coerce_schema = pa.DataFrameSchema({"col": pa.Column(tuple, coerce=True)})
    coerced = coerce_schema.validate(pd.DataFrame({"col": [[1, 2], (3, 4)]}))
    assert coerced["col"].tolist() == [(1, 2), (3, 4)]


@pytest.mark.parametrize("null_value", [None, pd.NA, np.nan])
@pytest.mark.parametrize("nullable", [True, False])
@pytest.mark.parametrize("coerce", [False, True])
def test_python_generic_dtypes_nullable_values(null_value, nullable, coerce):
    """Python generic dtypes should accept None, pd.NA, and np.nan when nullable=True."""

    class PointTD(TypedDict):
        x: int

    class PointNT(NamedTuple):
        x: int

    cases = [
        (dict, {"a": 1}, "bad"),
        (list, [1, 2], "bad"),
        (tuple, (1, 2), "bad"),
        (dict[str, int], {"a": 1}, {"a": "bad"}),
        (list[int], [1, 2], ["bad"]),
        (tuple[int, str], (1, "a"), ("bad", 1)),
        (PointTD, {"x": 1}, {"x": "bad"}),
        (PointNT, PointNT(1), ("bad",)),
    ]

    for dtype, valid, invalid in cases:
        schema = pa.DataFrameSchema(
            {"col": pa.Column(dtype, nullable=nullable)},
            coerce=coerce,
        )
        df = pd.DataFrame({"col": [valid, null_value]})

        if nullable:
            validated = schema.validate(df)
            assert validated["col"].iloc[0] == valid
            assert pd.isna(validated["col"].iloc[1])
        else:
            with pytest.raises(pa.errors.SchemaError):
                schema.validate(df)

        with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
            schema.validate(pd.DataFrame({"col": [valid, invalid]}))


def test_python_generic_dtypes_coerce_empty_all_null_and_namedtuple():
    """Coercion should handle empty, all-null, missing, and NamedTuple columns."""

    class PointTD(TypedDict):
        x: int

    class PointNT(NamedTuple):
        x: int

    # NamedTuple coercion should preserve NamedTuple instances
    nt_schema = pa.DataFrameSchema({"col": pa.Column(PointNT, coerce=True)})
    nt_out = nt_schema.validate(pd.DataFrame({"col": [("1",), PointNT(2)]}))
    assert nt_out["col"].tolist() == [PointNT(1), PointNT(2)]
    assert all(isinstance(v, PointNT) for v in nt_out["col"])

    for dtype in (
        dict,
        list,
        tuple,
        dict[str, int],
        list[int],
        tuple[int, str],
        PointTD,
        PointNT,
    ):
        schema = pa.DataFrameSchema(
            {"k": pa.Column(int), "col": pa.Column(dtype, nullable=True)},
            coerce=True,
            add_missing_columns=True,
        )
        for df in (
            pd.DataFrame({"k": [1], "col": [None]}),
            pd.DataFrame({"k": [1], "col": [np.nan]}),
            pd.DataFrame({"k": [1]}),
            pd.DataFrame({"k": pd.Series([], dtype=int), "col": []}),
        ):
            out = schema.validate(df)
            assert out["col"].dtype == object


def test_python_generic_dtype_equality():
    """Equal PythonGenericType instances should compare equal."""
    assert pandas_engine.Engine.dtype(dict) == pandas_engine.Engine.dtype(dict)
    assert pandas_engine.Engine.dtype(
        dict[str, int]
    ) == pandas_engine.Engine.dtype(dict[str, int])
    assert pandas_engine.Engine.dtype(
        list[float]
    ) == pandas_engine.Engine.dtype(list[float])
    assert pandas_engine.Engine.dtype(
        tuple[int, str]
    ) == pandas_engine.Engine.dtype(tuple[int, str])


def test_direct_pyarrow_engine_import_registers_pyarrow_dtypes():
    """Test direct pyarrow engine import without leaking registry mutation."""
    import copy

    import pyarrow

    from pandera.engines import engine

    registry_snapshot = copy.deepcopy(
        engine.Engine._registry[pandas_engine.Engine]
    )

    try:
        from pandera.engines import pyarrow_engine

        assert isinstance(
            pyarrow_engine.Engine.dtype(pd.ArrowDtype(pyarrow.string())),
            pyarrow_engine.ArrowString,
        )
        assert isinstance(
            pyarrow_engine.Engine.dtype(
                pd.ArrowDtype(pyarrow.list_(pyarrow.string()))
            ),
            pyarrow_engine.ArrowList,
        )
    finally:
        engine.Engine._registry[pandas_engine.Engine] = registry_snapshot


@pytest.mark.parametrize(
    "values, target_dtype",
    [
        ([1, 2, 300], "int8"),
        ([-1], "uint8"),
        ([70000], "int16"),
        ([-1], "uint64"),
    ],
)
def test_coerce_integer_overflow_is_reported(values, target_dtype):
    """Integer coercion that would wrap around is a coercion failure.

    numpy integer casts wrap silently, so ``astype`` "succeeds" while changing
    the value (300 -> int8 gives 44, -1 -> uint8 gives 255).
    """
    schema = pa.DataFrameSchema({"a": pa.Column(target_dtype, coerce=True)})
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        schema.validate(pd.DataFrame({"a": values}))


def test_coerce_integer_overflow_does_not_bypass_checks():
    """A wrapped value must not pass a check the original value violated."""
    schema = pa.DataFrameSchema(
        {"a": pa.Column("int8", checks=pa.Check.le(100), coerce=True)}
    )
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        schema.validate(pd.DataFrame({"a": [1, 2, 300]}))


@pytest.mark.parametrize(
    "values, target_dtype, expected",
    [
        ([1, 2, 3], "int8", [1, 2, 3]),
        ([1.7, 2.9], "int64", [1, 2]),
        (["1", "2"], "int64", [1, 2]),
        ([True, False], "int64", [1, 0]),
    ],
)
def test_coerce_valid_integer_conversions_still_work(
    values, target_dtype, expected
):
    """Legitimate coercions are unaffected: widening, float truncation,
    string parsing and bool conversion all still succeed."""
    schema = pa.DataFrameSchema({"a": pa.Column(target_dtype, coerce=True)})
    assert (
        schema.validate(pd.DataFrame({"a": values}))["a"].tolist() == expected
    )


def test_coerce_empty_integer_column_is_not_an_overflow():
    """An empty integer column has no values to wrap, so coercion succeeds.

    The bounds check reduces with ``.min()``/``.max()``, which are
    undefined on an empty container: pandas returns ``nan``, and
    ``int(nan)`` raises. Without the empty guard that surfaces as a
    spurious coercion failure.
    """
    schema = pa.DataFrameSchema({"a": pa.Column("int8", coerce=True)})
    validated = schema.validate(
        pd.DataFrame({"a": pd.Series([], dtype="int64")})
    )
    assert validated.empty
    assert validated["a"].dtype == "int8"


@pytest.mark.parametrize(
    "values",
    [
        ["True", "False", "False"],
        ["false"],
        ["0", "1"],
        ["no"],
        [True, "False"],
    ],
)
@pytest.mark.parametrize("schema_level", [False, True])
def test_coerce_strings_to_bool_is_reported(values, schema_level):
    """Coercing strings to the numpy ``bool`` dtype is a coercion failure.

    numpy casts every non-empty string to True, so ``astype(bool)``
    "succeeds" while turning "False", "0" and "no" into True.
    """
    schema = (
        pa.DataFrameSchema(dtype=bool, coerce=True)
        if schema_level
        else pa.DataFrameSchema({"a": pa.Column(bool, coerce=True)})
    )
    with pytest.raises(pa.errors.SchemaErrors) as exc_info:
        schema.validate(pd.DataFrame({"a": values}), lazy=True)
    failure_cases = exc_info.value.failure_cases
    coercion_failures = failure_cases[
        failure_cases["check"] == "coerce_dtype('bool')"
    ]["failure_case"].tolist()
    strings = [value for value in values if isinstance(value, str)]
    # schema-level failure cases are reported per row, as dicts
    assert len(coercion_failures) == len(strings)
    if not schema_level:
        assert coercion_failures == strings


@pytest.mark.parametrize(
    "values",
    [
        [True, False],
        [1, 0],
        [1.0, 0.0],
        pd.Series([True, False], dtype=object),
    ],
)
@pytest.mark.parametrize("schema_level", [False, True])
def test_coerce_valid_bool_conversions_still_work(values, schema_level):
    """Booleans, numbers and object columns holding booleans still coerce."""
    schema = (
        pa.DataFrameSchema(dtype=bool, coerce=True)
        if schema_level
        else pa.DataFrameSchema({"a": pa.Column(bool, coerce=True)})
    )
    assert schema.validate(pd.DataFrame({"a": values}))["a"].tolist() == [
        True,
        False,
    ]


def test_coerce_numpy_string_array_to_bool_raises():
    """A numpy array with a string dtype is rejected, not cast to True."""
    with pytest.raises(TypeError, match="strings cannot be coerced"):
        numpy_engine.Bool().coerce(np.array(["False", "0"]))
