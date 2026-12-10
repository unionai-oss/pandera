"""Unit tests for Ibis container."""

from types import SimpleNamespace
from typing import Optional

import ibis
import ibis.expr.datatypes as dt
import ibis.expr.types as ir
import pandas as pd
import pytest
from ibis import _
from ibis import selectors as s

import pandera as pa
from pandera.api.ibis.types import IbisData
from pandera.backends.ibis.base import IbisSchemaBackend
from pandera.config import CONFIG
from pandera.constants import CHECK_OUTPUT_KEY
from pandera.dtypes import UniqueSettings
from pandera.ibis import Column, DataFrameSchema


@pytest.fixture
def t_basic():
    """Basic Ibis table fixture."""
    return ibis.memtable(
        {
            "string_col": ["0", "1", "2"],
            "int_col": [0, 1, 2],
        },
    )


@pytest.fixture
def t_schema_basic():
    """Basic Ibis table schema fixture."""
    return DataFrameSchema(
        {
            "string_col": Column(dt.String),
            "int_col": Column(dt.Int64),
        }
    )


@pytest.fixture
def t_schema_with_check():
    """Ibis table schema with checks."""
    return DataFrameSchema(
        {
            "string_col": Column(dt.String, pa.Check.isin([*"012"])),
            "int_col": Column(dt.Int64, pa.Check.ge(0)),
        }
    )


@pytest.fixture
def t_for_regex_match():
    """Basic Ibis table fixture."""
    return ibis.memtable(
        {
            "string_col_0": [*"012"],
            "string_col_1": [*"012"],
            "string_col_2": [*"012"],
            "int_col_0": [0, 1, 2],
            "int_col_1": [0, 1, 2],
            "int_col_2": [0, 1, 2],
        },
    )


@pytest.fixture
def t_schema_with_regex_name():
    """Ibis table schema with checks."""
    return DataFrameSchema(
        {
            r"^string_col_\d+$": Column(
                dt.String, pa.Check.isin([*"012"]), required=False
            ),
            r"^int_col_\d+$": Column(dt.Int64, pa.Check.ge(0), required=False),
        }
    )


@pytest.fixture
def t_schema_with_regex_option():
    """Ibis table schema with checks."""
    return DataFrameSchema(
        {
            r"string_col_\d+": Column(
                dt.String, pa.Check.isin([*"012"]), regex=True, required=False
            ),
            r"int_col_\d+": Column(
                dt.Int64, pa.Check.ge(0), regex=True, required=False
            ),
        }
    )


def test_basic_ibis_table(t_basic, t_schema_basic):
    """Test basic Ibis table."""
    query = t_schema_basic.validate(t_basic)
    assert isinstance(query, ir.Table)


def test_basic_ibis_table_dtype_error(t_basic, t_schema_basic):
    """Test basic Ibis table."""
    t = t_basic.mutate(int_col=t_basic.int_col.cast("int32"))
    with pytest.raises(pa.errors.SchemaError):
        # type check errors occur even before collection
        t_schema_basic.validate(t)


def test_basic_ibis_table_check_error(
    t_basic,
    t_schema_with_check,
):
    """Test basic Ibis table."""
    query = t_basic.pipe(t_schema_with_check.validate, lazy=True)

    validated_df = query.execute()
    assert validated_df.equals(t_basic.execute())


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Coercion not supported in Narwhals backend for Ibis",
    strict=True,
)
def test_coerce_column_dtype(t_basic, t_schema_basic):
    """Test coerce dtype via column-level dtype specification."""
    t_schema_basic.coerce = True
    modified_data = t_basic.cast({"int_col": dt.String})
    query = modified_data.pipe(t_schema_basic.validate)
    coerced_df = query.execute()
    assert coerced_df.equals(t_basic.execute())


def test_strict_filter(t_basic, t_schema_basic):
    """Test strictness and filtering schema logic."""
    # by default, strict is False, so by default it should pass
    modified_data = t_basic.mutate(extra_col=1)
    validated_data = modified_data.pipe(t_schema_basic.validate)
    assert validated_data.execute().equals(modified_data.execute())

    # setting strict to True should raise an error
    t_schema_basic.strict = True
    with pytest.raises(pa.errors.SchemaError):
        modified_data.pipe(t_schema_basic.validate)

    # setting strict to "filter" should remove the extra column
    t_schema_basic.strict = "filter"
    filtered_data = modified_data.pipe(t_schema_basic.validate)
    assert filtered_data.execute().equals(t_basic.execute())


def test_required_columns():
    """Test required columns."""
    schema = DataFrameSchema(
        {
            "a": Column(dt.Int64, required=True),
            "b": Column(dt.String, required=False),
        }
    )
    t = ibis.memtable({"a": [1, 2, 3]})
    assert schema.validate(t).execute().equals(t.execute())
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(t.rename({"c": "a"})).execute()


def test_missing_required_column_when_lazy_is_true():
    """Test missing required columns when lazy=True."""
    schema = DataFrameSchema(
        {
            "a": Column(dt.Int32),
            "b": Column(dt.Int32),
        }
    )

    t = ibis.memtable({"a": [1, 2, 3]})

    with pytest.raises(pa.errors.SchemaErrors) as exc:
        schema.validate(t, lazy=True)

    first_error = exc.value.schema_errors[0]

    assert (
        first_error.reason_code
        == pa.errors.SchemaErrorReason.COLUMN_NOT_IN_DATAFRAME
    )


def test_unique_column_names():
    """Test unique column names."""
    with pytest.warns(
        match="unique_column_names=True will have no effect on validation"
    ):
        DataFrameSchema(unique_column_names=True)


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Error message format differs: 'not in dataframe' (Narwhals backend) vs 'not found' (native Ibis backend)",
    strict=True,
)
def test_column_absent_error(t_basic, t_schema_basic):
    """Test column presence."""
    with pytest.raises(
        pa.errors.SchemaError, match="column 'int_col' not found"
    ):
        t_basic.drop("int_col").pipe(t_schema_basic.validate)


def test_column_values_are_unique(t_basic, t_schema_basic):
    """Test column values are unique."""
    t_schema_basic.unique = ["string_col", "int_col"]
    modified_data = t_basic.mutate(
        string_col=ibis.literal("a"), int_col=ibis.literal(0).cast("int64")
    )
    with pytest.raises(pa.errors.SchemaError):
        modified_data.pipe(t_schema_basic.validate)


@pytest.mark.parametrize(
    "unique,answers",
    [
        ("exclude_first", [4, 5, 6, 7]),
        ("all", [0, 1, 2, 4, 5, 6, 7]),
        ("exclude_last", [0, 1, 2, 4]),
    ],
)
@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="failure_cases structure differs in Narwhals backend (missing 'index' field)",
    strict=True,
)
def test_different_unique_settings(unique: UniqueSettings, answers: list[int]):
    """Test that different unique settings work as expected"""
    df: pd.DataFrame = pd.DataFrame({"a": [1, 2, 3, 4, 1, 1, 2, 3]})
    t = ibis.memtable(df.reset_index())
    schemas = [
        DataFrameSchema(
            {"a": Column(int)}, unique="a", report_duplicates=unique
        ),
        # TODO(deepyaman): Implement `ColumnBackend.check_unique` check.
        # DataFrameSchema(
        #     {"a": Column(int, unique=True, report_duplicates=unique)}
        # ),
    ]

    for schema in schemas:
        with pytest.raises(pa.errors.SchemaError) as err:
            schema.validate(t)

        assert sorted(err.value.failure_cases["index"].to_list()) == answers


@pytest.mark.parametrize(
    "report_duplicates", ["all", "exclude_first", "exclude_last", "invalid"]
)
@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="failure_cases is pyarrow.lib.Table in Narwhals backend; .count() not available",
    strict=True,
)
def test_valid_unique_settings(report_duplicates):
    """Test that valid unique settings work and invalid ones will raise a ValueError"""
    schema = DataFrameSchema(
        {"a": Column(str)}, unique="a", report_duplicates=report_duplicates
    )
    t = ibis.memtable({"a": ["A", "BC", "C", "C", "BC"]})

    # If we're given an invalid value for report_duplicates, then it should raise a ValueError
    if report_duplicates == "invalid":
        with pytest.raises(ValueError):
            schema.validate(t)
    else:
        with pytest.raises(pa.errors.SchemaError) as err:
            schema.validate(t)

        # There are unique errors--assert that pandera reports them properly
        # Actual content of the unique errors is tested in test_different_unique_settings
        assert err.value.failure_cases.count().execute()


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Ibis-style custom check functions incompatible with Narwhals backend",
    strict=True,
)
def test_dataframe_level_checks():
    def custom_check(data: IbisData):
        return data.table.select(s.across(s.all(), _ == 0))

    schema = DataFrameSchema(
        columns={"a": Column(dt.Int64), "b": Column(dt.Int64)},
        checks=[
            pa.Check(custom_check),
            pa.Check(lambda d: d.table.select(s.across(s.all(), _ == 0))),
        ],
    )
    t = ibis.memtable({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1]})
    with pytest.raises(pa.errors.SchemaError):
        t.pipe(schema.validate)

    try:
        t.pipe(schema.validate, lazy=True)
    except pa.errors.SchemaErrors as err:
        assert err.failure_cases.shape[0] == 6


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Row index not preserved in Narwhals backend lazy/SQL failure_cases path",
    strict=True,
)
def test_failed_cases_index_for_column_check():
    """Failure cases should keep original row positions."""
    schema = DataFrameSchema(
        {
            "a": Column(int, checks=pa.Check.gt(0)),
        }
    )
    t = ibis.memtable({"a": [10, 0, 20, 0, 30]})

    with pytest.raises(pa.errors.SchemaErrors) as err:
        schema.validate(t, lazy=True)

    assert err.value.failure_cases["index"].to_list() == [1, 3]


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="IbisData-style custom check functions incompatible with Narwhals backend",
    strict=True,
)
def test_failed_cases_index_for_dataframe_check():
    """Dataframe checks should keep original row positions."""

    def custom_check(data: IbisData):
        return data.table.select((data.table.a > 0).name("a"))

    schema = DataFrameSchema(
        columns={"a": Column(dt.Int64)},
        checks=[pa.Check(custom_check)],
    )
    t = ibis.memtable({"a": [10, 0, 20, 0, 30]})

    with pytest.raises(pa.errors.SchemaErrors) as err:
        schema.validate(t, lazy=True)

    assert err.value.failure_cases["index"].to_list() == [1, 3]


@pytest.mark.parametrize(
    "check_output",
    [
        pd.Series([True, False, True, False], name=CHECK_OUTPUT_KEY),
        pd.DataFrame({CHECK_OUTPUT_KEY: [True, False, True, False]}),
    ],
)
def test_run_check_preserves_failed_index_for_materialized_output(
    check_output,
):
    """run_check should preserve failed row positions in failure_cases."""

    class _FakeExpr:
        def __init__(self, pandas_obj=None, execute_value=None):
            self._pandas_obj = pandas_obj
            self._execute_value = execute_value

        def execute(self):
            return self._execute_value

        def to_pandas(self):
            return self._pandas_obj

    class _FakeCheck:
        ignore_na = True
        raise_warning = False

        def __init__(self, result):
            self._result = result

        def __call__(self, *_args, **_kwargs):
            return self._result

    check_result = SimpleNamespace(
        check_passed=_FakeExpr(execute_value=False),
        failure_cases=_FakeExpr(pandas_obj=pd.DataFrame({"a": [0, 0]})),
        check_output=_FakeExpr(pandas_obj=check_output),
    )
    schema = SimpleNamespace(name="schema")

    result = IbisSchemaBackend().run_check(
        check_obj=ibis.memtable({"a": [10, 0, 20, 0]}),
        schema=schema,
        check=_FakeCheck(check_result),
        check_index=0,
    )

    assert result.failure_cases["index"].to_list() == [1, 3]


@pytest.mark.parametrize(
    "column_mod,filter_expr",
    [
        ({"int_col": [-1, 1, 1]}, _.int_col >= 0),
        ({"string_col": [*"013"]}, _.string_col != "3"),
        (
            {
                "int_col": [-1, 1, 1],
                "string_col": [*"013"],
            },
            (_.int_col >= 0) & (_.string_col != "3"),
        ),
        ({"int_col": -1}, _.int_col >= 0),
        ({"string_col": "d"}, _.string_col != "d"),
        (
            {"int_col": [None, 1, 1]},
            # not ``notnull()``: with sqlglot>=30.34 ibis compiles it to
            # ``IS (NOT NULL)``, which DuckDB rejects.
            ~_.int_col.isnull(),
        ),
    ],
)
@pytest.mark.parametrize("backend", ["duckdb", "sqlite"])
def test_drop_invalid_rows(
    column_mod,
    filter_expr,
    t_schema_with_check,
    monkeypatch,
    backend,
):
    monkeypatch.setattr(ibis.options, "default_backend", None)
    ibis.set_backend(backend)

    t_schema_with_check.drop_invalid_rows = True
    data = {
        "string_col": ["0", "1", "2"],
        "int_col": [0, 1, 2],
    }
    modified_data = ibis.memtable(
        data | column_mod,
        schema=ibis.schema([("string_col", "string"), ("int_col", "int64")]),
    )
    validated_data = modified_data.pipe(
        t_schema_with_check.validate,
        lazy=True,
    )
    expected_valid_data = modified_data.filter(filter_expr)
    got = validated_data.execute()
    expected = expected_valid_data.execute()
    assert got.equals(expected)


def _failure_value(column: str, dtype: ibis.DataType | None = None):
    if column.startswith("string"):
        return ibis.literal("9", type=dtype or dt.String)
    elif column.startswith("int"):
        return ibis.literal(-1, type=dtype or dt.Int64)
    raise ValueError(f"unexpected column name: {column}")


def _failure_type(column: str):
    if column.startswith("string"):
        return _failure_value(column, dtype=dt.Int64)
    elif column.startswith("int"):
        return _failure_value(column, dtype=dt.String)
    raise ValueError(f"unexpected column name: {column}")


@pytest.mark.parametrize(
    "transform_fn,exception_msg",
    [
        [
            lambda t, col: t.mutate(
                **{col: ibis.literal(None, type=t[col].type())}
            ),
            None,
        ],
        pytest.param(
            lambda t, col: t.mutate(**{col: _failure_value(col)}),
            "Column '.+' failed element-wise validator number",
            marks=pytest.mark.xfail(
                condition=CONFIG.use_narwhals_backend,
                reason="Regex column selection broken in Narwhals backend",
                strict=True,
            ),
        ),
        [
            lambda t, col: t.mutate(**{col: _failure_type(col)}),
            "expected column '.+' to have type",
        ],
    ],
)
def test_regex_selector(
    transform_fn,
    exception_msg,
    t_for_regex_match: ibis.Table,
    t_schema_with_regex_name: DataFrameSchema,
    t_schema_with_regex_option: DataFrameSchema,
):
    for schema in (
        t_schema_with_regex_name,
        t_schema_with_regex_option,
    ):
        result = t_for_regex_match.pipe(schema.validate).execute()

        assert result.equals(t_for_regex_match.execute())

        for column in t_for_regex_match.columns:
            # this should raise an error since columns are not nullable by default
            modified_data = transform_fn(t_for_regex_match, column)
            with pytest.raises(pa.errors.SchemaError, match=exception_msg):
                modified_data.pipe(schema.validate)


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="failure_cases.shape[0] fails; ibis.Table has no .shape in Narwhals backend",
    strict=True,
)
def test_lazy_validation_errors():
    schema = DataFrameSchema(
        {
            "a": Column(int),
            "b": Column(str, pa.Check.isin([*"abc"])),
            "c": Column(float, [pa.Check.ge(0.0), pa.Check.le(1.0)]),
        }
    )

    invalid_t = ibis.memtable(
        {
            "a": ["1", "2", "3"],  # 1 dtype error
            "b": ["d", "e", "f"],  # 3 value errors
            "c": [0.0, 1.1, -0.1],  # 2 value errors
        }
    )

    try:
        schema.validate(invalid_t, lazy=True)
    except pa.errors.SchemaErrors as exc:
        assert exc.failure_cases.shape[0] == 6


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Coercion not supported in Narwhals backend for Ibis",
    strict=True,
)
def test_ibis_dataframe_schema_coerce():
    """Test DataFrameSchema with coerce=True coercing column dtypes."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["10", "20", "30"]})
    table = ibis.memtable(df)

    schema = DataFrameSchema(
        {
            "a": Column(dt.float64),
            "b": Column(dt.int64),
        },
        coerce=True,
    )
    validated = schema.validate(table)
    assert validated.schema()["a"] == dt.float64
    assert validated.schema()["b"] == dt.int64
    assert validated.execute()["a"].tolist() == [1.0, 2.0, 3.0]
    assert validated.execute()["b"].tolist() == [10, 20, 30]


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Coercion not supported in Narwhals backend for Ibis",
    strict=True,
)
def test_ibis_dataframe_model_coerce():
    """Test DataFrameModel with field-level and model-level coercion."""
    from pandera.ibis import DataFrameModel as IbisDataFrameModel

    class CoerceModel(IbisDataFrameModel):
        a: dt.Float64 = pa.Field(coerce=True)
        b: dt.Int64 = pa.Field(coerce=True)

    df = pd.DataFrame({"a": [1, 2], "b": ["100", "200"]})
    table = ibis.memtable(df)

    validated = CoerceModel.validate(table)
    assert validated.schema()["a"] == dt.float64
    assert validated.schema()["b"] == dt.int64


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Coercion not supported in Narwhals backend for Ibis",
    strict=True,
)
def test_ibis_coerce_empty_table():
    """Test coercion on an empty Ibis table (edge case)."""
    df = pd.DataFrame({"a": pd.Series([], dtype="int64")})
    table = ibis.memtable(df)

    schema = DataFrameSchema({"a": Column(dt.float64)}, coerce=True)
    validated = schema.validate(table)
    assert validated.schema()["a"] == dt.float64
    assert len(validated.execute()) == 0


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Coercion not supported in Narwhals backend for Ibis",
    strict=True,
)
def test_ibis_coerce_with_nulls():
    """Test coercion preserves nulls for nullable columns (edge case)."""
    df = pd.DataFrame({"a": pd.Series([1, None, 3], dtype="Int64")})
    table = ibis.memtable(df)

    schema = DataFrameSchema(
        {"a": Column(dt.float64, nullable=True)}, coerce=True
    )
    validated = schema.validate(table)
    assert validated.schema()["a"] == dt.float64
    res = validated.execute()["a"].tolist()
    assert res[0] == 1.0 and pd.isna(res[1]) and res[2] == 3.0


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Coercion not supported in Narwhals backend for Ibis",
    strict=True,
)
def test_ibis_coerce_failure_raises_schema_error():
    """Test that invalid values raise SchemaError with DATATYPE_COERCION."""
    df = pd.DataFrame({"a": ["valid", "invalid_number"]})
    table = ibis.memtable(df)

    schema = DataFrameSchema({"a": Column(dt.int64)}, coerce=True)
    with pytest.raises(pa.errors.SchemaError) as exc_info:
        schema.validate(table)
    assert (
        exc_info.value.reason_code
        == pa.errors.SchemaErrorReason.DATATYPE_COERCION
    )
