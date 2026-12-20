"""Container-level tests for the narwhals backend.

Tests cover:
  CONTAINER-01: NarwhalsSchemaBackend has failure_cases_metadata, drop_invalid_rows
  CONTAINER-02: schema.validate(pl.DataFrame/pl.LazyFrame) works end-to-end
  CONTAINER-03: strict=True raises SchemaError; strict="filter" drops extra columns
  CONTAINER-04: lazy=True collects all errors before raising SchemaErrors
  REGISTER-01: register_polars_backends() is idempotent via lru_cache
  REGISTER-02: DataFrameSchema backend for pl.DataFrame/pl.LazyFrame is narwhals after registration
  REGISTER-04: narwhals backend activated when PANDERA_USE_NARWHALS_BACKEND=True (opt-in)
  SchemaError.failure_cases is a native pl.DataFrame, not nw.DataFrame
"""

import narwhals.stable.v1 as nw
import pytest

pl = pytest.importorskip("polars")

from pandera.api.checks import Check
from pandera.api.polars.components import Column
from pandera.api.polars.container import DataFrameSchema
from pandera.errors import SchemaError, SchemaErrors, SchemaWarning

# ---------------------------------------------------------------------------
# CONTAINER-01: NarwhalsSchemaBackend.failure_cases_metadata / drop_invalid_rows
# ---------------------------------------------------------------------------


def test_failure_cases_metadata():
    """NarwhalsSchemaBackend.failure_cases_metadata returns object with .failure_cases."""
    from pandera.api.polars.container import DataFrameSchema as Schema
    from pandera.backends.narwhals.base import NarwhalsSchemaBackend

    schema = Schema(columns={"a": Column(pl.Int64)})
    failure_cases_df = pl.DataFrame({"a": [0]})
    err = SchemaError(
        schema=schema,
        data=failure_cases_df,
        message="test error",
        failure_cases=failure_cases_df,
    )
    backend = NarwhalsSchemaBackend()
    result = backend.failure_cases_metadata("test", [err])
    assert hasattr(result, "failure_cases")
    assert isinstance(result.failure_cases, pl.DataFrame)


# ---------------------------------------------------------------------------
# CONTAINER-02: schema.validate end-to-end
# ---------------------------------------------------------------------------


def test_validate_polars_dataframe():
    """schema.validate(pl.DataFrame) returns a native pl.DataFrame."""
    schema = DataFrameSchema(columns={"a": Column(pl.Int64)})
    result = schema.validate(pl.DataFrame({"a": [1, 2, 3]}))
    assert isinstance(result, pl.DataFrame)


def test_validate_polars_lazyframe():
    """schema.validate(pl.LazyFrame) returns a native pl.LazyFrame."""
    schema = DataFrameSchema(columns={"a": Column(pl.Int64)})
    result = schema.validate(pl.LazyFrame({"a": [1, 2, 3]}))
    assert isinstance(result, pl.LazyFrame)


def test_validate_invalid_raises_schema_error():
    """schema.validate raises SchemaError when a check fails."""
    schema = DataFrameSchema(
        columns={"a": Column(pl.Int64, checks=[Check.greater_than(10)])}
    )
    try:
        schema.validate(pl.DataFrame({"a": [1, 2, 3]}))
        pytest.fail("Expected SchemaError was not raised")
    except SchemaError:
        pass


# ---------------------------------------------------------------------------
# CONTAINER-03: strict mode
# ---------------------------------------------------------------------------


def test_strict_true_rejects_extra_columns():
    """schema.validate raises when extra columns present and strict=True."""
    schema = DataFrameSchema(columns={"a": Column(pl.Int64)}, strict=True)
    with pytest.raises((SchemaError, SchemaErrors)):
        schema.validate(pl.DataFrame({"a": [1], "b": [2]}))


def test_strict_filter_drops_extra_columns():
    """schema.validate drops extra columns when strict='filter'."""
    schema = DataFrameSchema(columns={"a": Column(pl.Int64)}, strict="filter")
    result = schema.validate(pl.DataFrame({"a": [1], "b": [2]}))
    assert "b" not in result.columns
    assert "a" in result.columns


# ---------------------------------------------------------------------------
# CONTAINER-04: lazy mode collects all errors
# ---------------------------------------------------------------------------


def test_lazy_mode_collects_all_errors():
    """schema.validate(lazy=True) raises SchemaErrors with multiple failures."""
    schema = DataFrameSchema(
        columns={
            "a": Column(pl.Int64, checks=[Check.greater_than(10)]),
            "b": Column(pl.Int64, checks=[Check.greater_than(10)]),
        }
    )
    with pytest.raises(SchemaErrors) as exc_info:
        schema.validate(pl.DataFrame({"a": [1, 2], "b": [3, 4]}), lazy=True)
    assert len(exc_info.value.schema_errors) > 1
    from pandera.errors import SchemaErrorReason

    for err in exc_info.value.schema_errors:
        assert err.reason_code == SchemaErrorReason.DATAFRAME_CHECK, (
            f"Expected DATAFRAME_CHECK but got {err.reason_code}"
        )


# ---------------------------------------------------------------------------
# REGISTER-01: register_polars_backends is idempotent
# ---------------------------------------------------------------------------


def test_register_is_idempotent():
    """Calling register_polars_backends() twice does not raise or corrupt state.

    lru_cache ensures the second call is a no-op — registry state is preserved.
    """
    from pandera.backends.polars.register import register_polars_backends
    from pandera.config import CONFIG

    register_polars_backends(use_narwhals_backend=CONFIG.use_narwhals_backend)
    register_polars_backends(use_narwhals_backend=CONFIG.use_narwhals_backend)
    # No exception should be raised; lru_cache makes second call a no-op


# ---------------------------------------------------------------------------
# REGISTER-02: DataFrameSchema backend is narwhals after registration
# ---------------------------------------------------------------------------


def test_polars_backends_registered():
    """After register_polars_backends(), pl.DataFrame uses narwhals DataFrameSchemaBackend."""
    from pandera.backends.narwhals.container import DataFrameSchemaBackend

    backend = DataFrameSchema.get_backend(pl.DataFrame({}))
    assert isinstance(backend, DataFrameSchemaBackend)


# ---------------------------------------------------------------------------
# REGISTER-04: narwhals backend activated when PANDERA_USE_NARWHALS_BACKEND=True
# ---------------------------------------------------------------------------


def test_polars_narwhals_activated_when_opted_in(monkeypatch, request):
    """register_polars_backends() registers narwhals backends when opt-in is enabled."""
    from pandera.backends.narwhals.container import (
        DataFrameSchemaBackend as NarwhalsDataFrameSchemaBackend,
    )
    from pandera.backends.polars.register import register_polars_backends
    from pandera.config import CONFIG

    monkeypatch.setattr(CONFIG, "use_narwhals_backend", True)
    request.addfinalizer(register_polars_backends.cache_clear)
    register_polars_backends.cache_clear()
    register_polars_backends(use_narwhals_backend=True)
    backend = DataFrameSchema.get_backend(pl.DataFrame({}))
    assert isinstance(backend, NarwhalsDataFrameSchemaBackend)


# ---------------------------------------------------------------------------
# SchemaError.failure_cases is nw.DataFrame
# ---------------------------------------------------------------------------


def test_failure_cases_is_native():
    """SchemaError.failure_cases is a native pl.DataFrame for polars inputs.

    failure_cases is native (pl.DataFrame for polars) — not nw.DataFrame.
    """
    schema = DataFrameSchema(
        columns={"a": Column(pl.Int64, checks=[Check.greater_than(10)])}
    )
    try:
        schema.validate(pl.DataFrame({"a": [1, 2, 3]}))
        pytest.fail("Expected SchemaError was not raised")
    except SchemaError as err:
        fc = err.failure_cases
        assert isinstance(fc, pl.DataFrame), (
            f"failure_cases should be native pl.DataFrame, got {type(fc)}"
        )


def test_container_inplace_warns():
    """The narwhals container warns that ``inplace=True`` is a no-op, like the native one."""
    schema = DataFrameSchema(columns={"a": Column(pl.Int64)})
    with pytest.warns(
        UserWarning,
        match="setting inplace=True will have no effect",
    ):
        schema.validate(pl.DataFrame({"a": [1, 2, 3]}), inplace=True)


def test_check_raise_warning_warns_and_passes():
    """``raise_warning=True`` turns a failing check into a warning on the
    narwhals backend too.

    ``NarwhalsSchemaBackend.run_check`` carries its own copy of that branch.
    No test outside ``tests/pandas/`` passes ``raise_warning=True``, and
    Codecov reported the ``warnings.warn`` in it as uncovered, so the narwhals
    copy was pinned only by accident of sharing a contract with pandas.

    A builtin check is used deliberately: an element-wise lambda is not
    evaluable against ``PolarsData`` on the narwhals path and fails with
    ``TypeError: '>' not supported between instances of 'PolarsData' and
    'int'``, which would make this test assert the wrong thing.
    """
    schema = DataFrameSchema(
        columns={"a": Column(pl.Int64, checks=Check.gt(0, raise_warning=True))}
    )
    data = pl.DataFrame({"a": [-1, 2]})

    with pytest.warns(SchemaWarning, match="failed"):
        result = schema.validate(data)

    assert result.equals(data)

    # without the flag the same schema fails rather than warning
    strict = DataFrameSchema(
        columns={"a": Column(pl.Int64, checks=Check.gt(0))}
    )
    with pytest.raises(SchemaError):
        strict.validate(data)


# ---------------------------------------------------------------------------
# Nested Column drop_invalid_rows (issue #2529)
# ---------------------------------------------------------------------------


def test_nested_column_drop_invalid_rows(monkeypatch, request):
    """A nested Column with drop_invalid_rows drops its failing rows.

    Regression test for issue #2529: the filtered frame returned by
    Column.validate was discarded when the column was validated inside a
    DataFrameSchema, so invalid rows survived in the validated output. The
    column must keep dropping its failing rows even when the DataFrameSchema
    itself does not set drop_invalid_rows.
    """
    from pandera.backends.polars.register import register_polars_backends
    from pandera.config import CONFIG

    monkeypatch.setattr(CONFIG, "use_narwhals_backend", True)
    request.addfinalizer(register_polars_backends.cache_clear)
    register_polars_backends.cache_clear()
    register_polars_backends(use_narwhals_backend=True)

    schema = DataFrameSchema(
        columns={
            "numbers": Column(
                pl.Int64,
                checks=[Check.greater_than_or_equal_to(3)],
                drop_invalid_rows=True,
            ),
            "letters": Column(pl.String),
        }
    )
    out = schema.validate(
        pl.DataFrame({"numbers": [1, 2, 3, 4, 5, 6], "letters": ["a"] * 6}),
        lazy=True,
    )
    assert out["numbers"].to_list() == [3, 4, 5, 6]
    assert out["letters"].to_list() == ["a", "a", "a", "a"]


@pytest.mark.parametrize("as_lazy", [False, True])
def test_nested_column_drop_invalid_rows_multiple_columns(
    monkeypatch, request, as_lazy
):
    """Multiple nested drop_invalid_rows columns work on eager and lazy frames."""
    from pandera.backends.polars.register import register_polars_backends
    from pandera.config import CONFIG

    monkeypatch.setattr(CONFIG, "use_narwhals_backend", True)
    request.addfinalizer(register_polars_backends.cache_clear)
    register_polars_backends.cache_clear()
    register_polars_backends(use_narwhals_backend=True)

    schema = DataFrameSchema(
        columns={
            "a": Column(
                pl.Int64,
                checks=[Check.greater_than_or_equal_to(3)],
                drop_invalid_rows=True,
            ),
            "b": Column(
                pl.Int64,
                checks=[Check.less_than_or_equal_to(4)],
                drop_invalid_rows=True,
            ),
        }
    )
    frame = pl.DataFrame({"a": [1, 2, 3, 4, 5, 6], "b": [1, 2, 3, 4, 5, 6]})
    if as_lazy:
        frame = frame.lazy()

    out = schema.validate(frame, lazy=True)
    if as_lazy:
        assert isinstance(out, pl.LazyFrame)
        out = out.collect()
    assert out["a"].to_list() == [3, 4]
    assert out["b"].to_list() == [3, 4]


@pytest.mark.parametrize("as_lazy", [False, True])
def test_nested_column_drop_invalid_rows_with_schema_drop(
    monkeypatch, request, as_lazy
):
    """Schema-level and nested column-level drop_invalid_rows combine cleanly."""
    from pandera.backends.polars.register import register_polars_backends
    from pandera.config import CONFIG

    monkeypatch.setattr(CONFIG, "use_narwhals_backend", True)
    request.addfinalizer(register_polars_backends.cache_clear)
    register_polars_backends.cache_clear()
    register_polars_backends(use_narwhals_backend=True)

    schema = DataFrameSchema(
        columns={
            "a": Column(
                pl.Int64,
                checks=[Check.greater_than_or_equal_to(3)],
                drop_invalid_rows=True,
            ),
            "b": Column(
                pl.Int64,
                checks=[Check.less_than_or_equal_to(4)],
            ),
        },
        drop_invalid_rows=True,
    )
    frame = pl.DataFrame({"a": [1, 2, 3, 4, 5, 6], "b": [1, 2, 3, 4, 5, 6]})
    if as_lazy:
        frame = frame.lazy()

    out = schema.validate(frame, lazy=True)
    if as_lazy:
        assert isinstance(out, pl.LazyFrame)
        out = out.collect()
    assert out["a"].to_list() == [3, 4]
    assert out["b"].to_list() == [3, 4]


def test_nested_column_drop_invalid_rows_mixed_failure(monkeypatch, request):
    """A failing non-drop column raises SchemaErrors with unmodified data."""
    from pandera.backends.polars.register import register_polars_backends
    from pandera.config import CONFIG

    monkeypatch.setattr(CONFIG, "use_narwhals_backend", True)
    request.addfinalizer(register_polars_backends.cache_clear)
    register_polars_backends.cache_clear()
    register_polars_backends(use_narwhals_backend=True)

    schema = DataFrameSchema(
        columns={
            "a": Column(
                pl.Int64,
                checks=[Check.greater_than_or_equal_to(3)],
                drop_invalid_rows=True,
            ),
            "b": Column(
                pl.Int64,
                checks=[Check.less_than_or_equal_to(4)],
            ),
        }
    )
    frame = pl.DataFrame({"a": [1, 2, 3, 4, 5, 6], "b": [1, 2, 3, 4, 5, 6]})
    with pytest.raises(SchemaErrors) as exc_info:
        schema.validate(frame, lazy=True)
    assert len(exc_info.value.data) == 6


# ---------------------------------------------------------------------------
# Schema-wide nullable default
# ---------------------------------------------------------------------------


def test_schema_nullable_default():
    """Unset columns inherit the schema's nullable; explicit ones win."""
    schema = DataFrameSchema(
        {"a": Column(pl.Float64), "b": Column(pl.Float64, nullable=False)},
        nullable=True,
    )
    schema.validate(pl.DataFrame({"a": [1.0, None], "b": [1.0, 2.0]}))
    with pytest.raises(SchemaError, match="non-nullable column 'b'"):
        schema.validate(pl.DataFrame({"a": [1.0, 2.0], "b": [1.0, None]}))
    with pytest.raises(SchemaError, match="non-nullable column 'a'"):
        schema.update_column("a", nullable=False).validate(
            pl.DataFrame({"a": [1.0, None], "b": [1.0, 2.0]})
        )
